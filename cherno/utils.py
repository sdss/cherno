#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2022-02-08
# @Filename: utils.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import asyncio
import concurrent.futures
import multiprocessing
import os
import pathlib
import pickle
import threading
import warnings
from concurrent.futures.process import BrokenProcessPool
from functools import partial

from typing import TYPE_CHECKING, Any, Callable

import matplotlib.pyplot as plt
import numpy
import polars
import seaborn

from coordio.exceptions import CoordIOUserWarning

from cherno import config
from cherno.exceptions import ChernoError


if TYPE_CHECKING:
    from cherno.extraction import ExtractionData


warnings.simplefilter("ignore", category=CoordIOUserWarning)


# One process for each GFA camera.
N_WORKERS = 6


def get_mp_context():
    """Returns the ``multiprocessing`` context to use to start processes.

    Always uses ``spawn``. The actor is a multithreaded process and forking it can copy
    a lock that is being held by another thread, in which case the new process never
    finishes (see https://github.com/sdss/cherno/issues/38). Processes created with
    ``spawn`` do not see changes to the configuration done at runtime (e.g., with the
    ``config set`` command). `.run_in_executor` sends them the current configuration.

    """

    return multiprocessing.get_context("spawn")


def set_worker_config(pickled_config: bytes):
    """Replaces the configuration in a worker process."""

    new_config = pickle.loads(pickled_config)

    config.clear()
    config.update(new_config)


def exit_with_parent():
    """Exits the worker if the main process dies.

    Otherwise the workers would keep running if the actor is killed.

    """

    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def wait_parent():
        parent.join()
        os._exit(1)

    threading.Thread(target=wait_parent, daemon=True).start()


def _run_in_worker(pickled_config: bytes, fn: Callable[[], Any]):
    """Runs a function in a worker process with the configuration of the main process.

    Returns the result of the function and a list with the message, category, file name,
    and line number of the warnings issued.

    """

    set_worker_config(pickled_config)

    with warnings.catch_warnings(record=True) as records:
        result = fn()

    return result, [(w.message, w.category, w.filename, w.lineno) for w in records]


class WorkerPool:
    """A persistent pool of processes that is replaced if a worker gets stuck or dies.

    The processes are started the first time that they are needed and then reused.
    None of the methods wait for the processes, so they do not block the event loop.

    """

    def __init__(self, max_workers: int = N_WORKERS):
        self.max_workers = max_workers
        self._executor: concurrent.futures.ProcessPoolExecutor | None = None

    async def run(self, fn: Callable[[], Any], timeout: float | None = None):
        """Runs a function in one of the processes.

        Parameters
        ----------
        fn
            The function to run. Must be possible to pickle it.
        timeout
            Time to wait for the function to complete, in seconds, including the time
            that it is queued. If it is exceeded all the processes are killed, because
            there is no other way of stopping the function, and any other function
            that was running fails.

        """

        if self._executor is None:
            self._executor = concurrent.futures.ProcessPoolExecutor(
                self.max_workers,
                mp_context=get_mp_context(),
                initializer=exit_with_parent,
            )

        executor = self._executor

        try:
            # Pickle the configuration now in case it changes before the job is sent.
            future = asyncio.get_running_loop().run_in_executor(
                executor,
                _run_in_worker,
                pickle.dumps(config),
                fn,
            )

            # Do not use wait_for(). We would not be able to distinguish the timeout
            # from a TimeoutError raised by the function.
            try:
                done, _ = await asyncio.wait([future], timeout=timeout)
            except asyncio.CancelledError:
                future.cancel()
                raise

            if not done:
                future.cancel()
                self._discard(executor)
                raise ChernoError(f"Process timed out after {timeout} seconds.")

            result, records = future.result()

        except BrokenProcessPool as err:
            self._discard(executor)
            raise ChernoError("A process in the pool died or was killed.") from err

        # Without a registry, repeated warnings are not ignored.
        for message, category, filename, lineno in records:
            warnings.warn_explicit(message, category, filename, lineno)

        return result

    def close(self):
        """Kills the processes. New ones are started if the pool is used again."""

        if self._executor is not None:
            self._discard(self._executor)

    def _discard(self, executor: concurrent.futures.ProcessPoolExecutor):
        """Kills the processes of an executor and stops using it."""

        # Several functions can fail at the same time. Do not discard the new executor.
        if self._executor is executor:
            self._executor = None

        # There is not a public method to do this before Python 3.14. This needs to be
        # done before shutdown(), which clears the list of processes.
        for process in list((executor._processes or {}).values()):
            process.kill()

        executor.shutdown(wait=False, cancel_futures=True)


_worker_pool = WorkerPool()


async def run_in_executor(
    fn,
    *args,
    catch_warnings=False,
    executor="thread",
    timeout: float | None = None,
    **kwargs,
):
    """Runs a function in an executor.

    In addition to streamlining the use of the executor, this function
    catches any warning issued during the execution and reissues them
    after the executor is done. This is important when using the
    actor log handler since inside the executor there is no loop that
    CLU can use to output the warnings. With ``executor="process"`` the
    warnings are always reissued.

    In general, note that the function must not try to do anything with
    the actor since they run on different loops.

    With ``executor="process"`` the function runs in a persistent pool of
    processes, with the current configuration. If it takes longer than
    ``timeout`` seconds, or the process dies, it raises a `.ChernoError` and the
    pool is replaced. ``timeout`` cannot be used with ``executor="thread"``.

    """

    fn = partial(fn, *args, **kwargs)

    if executor == "process":
        return await _worker_pool.run(fn, timeout=timeout)
    elif executor != "thread":
        raise ValueError("Invalid executor name.")
    elif timeout is not None:
        raise ValueError("Threads cannot be stopped after a timeout.")

    loop = asyncio.get_running_loop()
    pool = concurrent.futures.ThreadPoolExecutor(1)

    try:
        if catch_warnings:
            with warnings.catch_warnings(record=True) as records:
                result = await loop.run_in_executor(pool, fn)

            for ww in records:
                warnings.warn(ww.message, ww.category)

        else:
            result = await loop.run_in_executor(pool, fn)

    finally:
        # Do not wait. If the task is cancelled that would block the event loop.
        pool.shutdown(wait=False)

    return result


def focus_fit(
    e_data: list[ExtractionData],
    plot: pathlib.Path | str | bool | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Determines the optimal focus.

    Performs a least-squares polynomial fit to the focus data using
    a quadratic polynomial. Also calculates the r2 coefficient.

    Parameters
    ----------
    e_data
        Extraction data. Must include the observatory, FWHM, focus offset for each
        camera, and camera name.
    plot
        The path where to save the generated plot. If `None`, does not generate
        a plot.

    Returns
    -------
    results
        A tuple with the fitted FWHM, offset to the optimal focus in microns,
        coefficients of the fitted quadratic polynomial, and r2 coefficient.

    """

    def f(x, a, b, c):
        return a * x**2 + b * x + c

    cam = []
    x = []
    y = []
    weights = []

    for e_d in e_data:
        valid = e_d.regions.filter(polars.col("fwhm_valid") == 1)
        if len(valid) == 0 or e_d.fwhm_median < 0:
            continue

        cam += [int(e_d.camera[-1])] * len(valid)
        x += [e_d.focus_offset] * len(valid)

        y += valid["fwhm"].to_list()

        # Calculate the weights as the inverse variance of the FWHM measurement.
        # Also add a subjective estimation of how reliable each camera is.
        if "residual_fit" in e_d.regions.columns:
            residual_fit = valid["residual_fit"].to_numpy()
            ivar = 1 / (residual_fit**2)
            ivar_camera = config["cameras"]["focus_weight"][e_d.camera] * ivar
            weights += ivar_camera.tolist()
        else:
            weights += [1.0] * len(valid)

    cam = numpy.array(cam)
    x = numpy.array(x)
    y = numpy.array(y)
    weights = numpy.array(weights)
    weights = weights / weights.max()

    if len(numpy.unique(x)) < 3:
        raise ChernoError("Not enough data points to fit focus.")

    # Perform polynomial fit.
    a, b, c = numpy.polyfit(x, y, 2, w=weights, full=False)

    # Determine the r2 coefficient. See https://bit.ly/3LmH76j
    f_i = a * x**2 + b * x + c
    ybar = numpy.sum(y) / len(y)
    ss_res = numpy.sum((y - f_i) ** 2)
    ss_tot = numpy.sum((y - ybar) ** 2)
    r2 = 1 - ss_res / ss_tot

    # Calculate the focus of the parabola and the associated FWHM.
    x_min = -b / 2 / a
    fwhm_fit = a * x_min**2 + x_min * b + c

    if plot is not None:
        if isinstance(plot, (str, pathlib.Path)):
            outpath = pathlib.Path(plot)
        else:
            path = e_data[0].path.parent
            mjd = e_data[0].mjd
            seq = e_data[0].exposure_no
            outpath = path / "focus" / f"focus-{mjd}-{seq}.pdf"

        outpath.parent.mkdir(exist_ok=True, parents=True)

        seaborn.set_theme(style="darkgrid", palette="dark")

        with plt.ioff():
            fig, ax = plt.subplots()

            for icam in sorted(numpy.unique(cam)):
                x_cam = x[cam == icam]
                y_cam = y[cam == icam]
                ax.scatter(
                    x_cam,
                    y_cam,
                    marker="o",
                    edgecolor="None",
                    s=5,
                    label=f"GFA{icam}",
                )

            x0 = numpy.min(x)
            x1 = numpy.max(x)
            xs = numpy.linspace(x0 - 0.1 * (x1 - x0), x1 + 0.1 * (x1 - x0))
            ys = a * xs**2 + b * xs + c
            ax.plot(
                xs,
                ys,
                "r-",
                lw=2.0,
                label="Fitted polynomial",
            )

            ax.axvline(
                x=x_min,
                ls="--",
                c="b",
                lw=0.5,
                label="Focus offset (" + str(numpy.round(x_min, 1)) + r"$\rm \,\mu m$)",
            )

            ax.legend()

            ax.set_xlabel("Focus offset [microns]")
            ax.set_ylabel("FWHM [arcsec]")
            ax.set_title(
                f"MJD: {e_data[0].mjd} - Exp No: {e_data[0].exposure_no} - "
                f"FWHM: {numpy.round(fwhm_fit, 3)}  arcsec"
            )

            fig.savefig(str(outpath))

        seaborn.reset_orig()
        plt.close("all")

    return fwhm_fit, x_min, a, b, c, r2
