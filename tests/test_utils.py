#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_utils.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the focus fit, executors, exceptions, and the command line interface."""

from __future__ import annotations

import asyncio
import os
import pathlib
import pickle
import signal
import subprocess
import sys
import threading
import time
import warnings
from functools import partial
from types import SimpleNamespace

from typing import Any

import numpy
import polars
import pytest
from click.testing import CliRunner

import cherno.__main__
from cherno import config
from cherno.exceptions import ChernoError, ChernoNotImplemented
from cherno.utils import (
    WorkerPool,
    _run_in_worker,
    exit_with_parent,
    focus_fit,
    get_mp_context,
    run_in_executor,
)


# Focus offsets similar to the initial ones at APO.
FOCUS_OFFSETS = [-35.5, -50, -305, 0, 185, 300]


def get_focus_data(path: pathlib.Path, best: float = 40.0, noise: float = 0.0):
    """Returns simulated data for a parabola with minimum at 1.2 arcsec."""

    rng = numpy.random.default_rng(1)

    data = []
    for ii, offset in enumerate(FOCUS_OFFSETS):
        fwhm = 1.2 + 1e-5 * (offset - best) ** 2 + rng.normal(0, noise, 20)
        regions = polars.DataFrame({"fwhm": fwhm, "fwhm_valid": [1] * len(fwhm)})
        data.append(
            SimpleNamespace(
                camera=f"gfa{ii + 1}",
                focus_offset=offset,
                regions=regions,
                fwhm_median=numpy.median(fwhm),
                path=path / "gimg-gfa1n-0001.fits",
                mjd=61055,
                exposure_no=1,
            )
        )

    return data


@pytest.mark.parametrize("best", [-100.0, 0.0, 40.0])
def test_focus_fit(tmp_path: pathlib.Path, best: float):
    fwhm, x_min, a, b, c, r2 = focus_fit(get_focus_data(tmp_path, best))

    assert fwhm == pytest.approx(1.2)
    assert x_min == pytest.approx(best, abs=1e-6)
    assert (a, b, c) == pytest.approx((1e-5, -2e-5 * best, 1.2 + 1e-5 * best**2))
    assert r2 == pytest.approx(1)


def test_focus_fit_noise(tmp_path: pathlib.Path):
    fwhm, x_min, a, *_, r2 = focus_fit(get_focus_data(tmp_path, noise=0.1))

    assert fwhm == pytest.approx(1.2, abs=0.05)
    assert x_min == pytest.approx(40, abs=20)
    assert a > 0
    assert 0.7 < r2 < 1


def test_focus_fit_ignores_invalid(tmp_path: pathlib.Path):
    data = get_focus_data(tmp_path)
    invalid = polars.int_range(polars.len()) <= 10
    data[0].regions = data[0].regions.with_columns(
        fwhm=polars.when(invalid).then(10.0).otherwise("fwhm"),
        fwhm_valid=polars.when(invalid).then(0).otherwise("fwhm_valid"),
    )
    data[1].regions = data[1].regions.with_columns(fwhm=polars.lit(10.0))
    data[1].fwhm_median = -999.0
    data[2].regions = data[2].regions.with_columns(fwhm_valid=polars.lit(0))

    assert focus_fit(data)[1] == pytest.approx(40)


def test_focus_fit_few_cameras(tmp_path: pathlib.Path):
    with pytest.raises(ChernoError, match="Not enough data points"):
        focus_fit(get_focus_data(tmp_path)[0:2])


@pytest.mark.parametrize("method", ["parabola", "fixed_curvature"])
def test_focus_fit_plot(tmp_path: pathlib.Path, method: str):
    focus_fit(get_focus_data(tmp_path), plot=True, method=method)
    assert (tmp_path / "focus" / "focus-61055-1.pdf").exists()

    focus_fit(get_focus_data(tmp_path), plot=tmp_path / "test.pdf", method=method)
    assert (tmp_path / "test.pdf").exists()


def get_defocus_data(path: pathlib.Path, best: float, noise: float = 0.0):
    """Returns data in which the seeing and the defocus are added in quadrature."""

    data = get_focus_data(path)
    rng = numpy.random.default_rng(1)

    for camera in data:
        fwhm = numpy.hypot(1.2, config["focus_blur"] * (camera.focus_offset - best))
        fwhm = fwhm + rng.normal(0, noise, len(camera.regions))
        camera.regions = camera.regions.with_columns(fwhm=polars.Series(fwhm))
        camera.fwhm_median = numpy.median(fwhm)

    return data


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
def test_focus_fit_default_method(tmp_path: pathlib.Path, observatory: str):
    """The new method must be enabled in the configuration."""

    data = get_defocus_data(tmp_path, 200, noise=0.05)

    assert config["guider"]["focus_fit_method"] == "parabola"
    assert focus_fit(data) == focus_fit(data, method="parabola")

    config["guider"]["focus_fit_method"] = "fixed_curvature"
    assert focus_fit(data) == focus_fit(data, method="fixed_curvature")
    assert focus_fit(data) != focus_fit(data, method="parabola")


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
@pytest.mark.parametrize("best", [-800.0, -100.0, 0.0, 40.0, 800.0])
def test_focus_fit_fixed_curvature(
    tmp_path: pathlib.Path,
    observatory: str,
    best: float,
):
    """Recovers the focus, even when it is outside the range of the cameras."""

    fwhm, x_min, a, b, c, r2 = focus_fit(
        get_defocus_data(tmp_path, best),
        method="fixed_curvature",
    )

    assert fwhm == pytest.approx(1.2)
    assert x_min == pytest.approx(best, abs=1e-6)
    assert r2 == pytest.approx(1)

    # The coefficients are consistent with the focus and FWHM.
    assert a > 0
    assert -b / (2 * a) == pytest.approx(best, abs=1e-6)
    assert a * best**2 + b * best + c == pytest.approx(1.2)


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
@pytest.mark.parametrize("best", [-800.0, 800.0])
def test_focus_fit_fixed_curvature_noise(
    tmp_path: pathlib.Path,
    observatory: str,
    best: float,
):
    """Far from focus the parabola is biased but the fixed curvature is not."""

    data = get_defocus_data(tmp_path, best, noise=0.03)

    assert focus_fit(data, method="fixed_curvature")[1] == pytest.approx(best, abs=60)
    assert abs(focus_fit(data, method="parabola")[1] - best) > 100


def test_focus_fit_fixed_curvature_number_stars(tmp_path: pathlib.Path):
    """All cameras have the same weight regardless of the number of stars."""

    data = get_defocus_data(tmp_path, 40)
    data[0].regions = data[0].regions.with_columns(fwhm=polars.lit(2.0))
    results = focus_fit(data, method="fixed_curvature")

    data[0].regions = data[0].regions.head(1)
    assert focus_fit(data, method="fixed_curvature") == pytest.approx(results)


def test_focus_fit_fixed_curvature_invalid(tmp_path: pathlib.Path):
    """The defocus cannot be larger than what is allowed by the measured FWHM."""

    data = get_defocus_data(tmp_path, 40)
    for camera, fwhm in zip(data, [0.5, 0.5, 2.0, 0.4, 0.3, 0.2]):
        camera.regions = camera.regions.with_columns(fwhm=polars.lit(fwhm))

    with pytest.raises(ChernoError, match="fitted FWHM is not valid"):
        focus_fit(data, method="fixed_curvature")


def test_focus_fit_invalid_method(tmp_path: pathlib.Path):
    with pytest.raises(ChernoError, match="Invalid focus fit method 'bad'"):
        focus_fit(get_focus_data(tmp_path), method="bad")


def test_get_mp_context():
    """The processes cannot be forked because that can cause a deadlock. See #38."""

    assert get_mp_context().get_start_method() == "spawn"


@pytest.mark.parametrize("executor", ["thread", "process"])
async def test_run_in_executor(executor: str):
    result = await run_in_executor(partial(divmod, 7), 2, executor=executor)

    assert result == (3, 1)


async def test_run_in_executor_errors():
    with pytest.raises(ValueError, match="Invalid executor"):
        await run_in_executor(divmod, 1, 1, executor="bad")

    with pytest.raises(ZeroDivisionError):
        await run_in_executor(divmod, 1, 0)

    with pytest.raises(ValueError, match="cannot be stopped"):
        await run_in_executor(divmod, 1, 1, timeout=1)


async def test_run_in_executor_warnings():
    def func():
        warnings.warn("A warning", UserWarning)
        return 1

    with pytest.warns(UserWarning, match="A warning"):
        assert await run_in_executor(func, catch_warnings=True) == 1


async def test_run_in_executor_cancel_thread():
    """The event loop does not wait for the thread if the task is cancelled."""

    event = threading.Event()
    task = asyncio.create_task(run_in_executor(event.wait, 10))
    await asyncio.sleep(0.1)

    start = time.time()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    event.set()
    assert time.time() - start < 5


# These functions run in the processes of the pool so they need to be in the module.


def get_value(key: str):
    return os.getpid(), config[key]


def issue_warning(message: str):
    warnings.warn(message, UserWarning)
    return 1


def sleep_and_get_pid(delay: float):
    time.sleep(delay)
    return os.getpid()


def raise_timeout():
    raise TimeoutError("from the function")


@pytest.fixture()
async def pool():
    pool = WorkerPool(2)
    yield pool
    pool.close()


async def test_pool_is_reused(pool: WorkerPool):
    """The processes are reused and see the changes to the configuration."""

    config["test"] = {"value": 1}
    pid, value = await pool.run(partial(get_value, "test"))
    assert pid != os.getpid()
    assert value == {"value": 1}

    config["test"]["value"] = 2
    results = [await pool.run(partial(get_value, "test")) for _ in range(5)]

    assert all(value == {"value": 2} for _, value in results)
    assert len({pid, *[pid for pid, _ in results]}) <= 2


async def test_pool_errors(pool: WorkerPool):
    """An error in the function does not replace the processes."""

    pid = await pool.run(partial(sleep_and_get_pid, 0))
    executor = pool._executor

    with pytest.raises(ZeroDivisionError):
        await pool.run(partial(divmod, 1, 0))

    with pytest.raises(TimeoutError, match="from the function"):
        await pool.run(raise_timeout, timeout=30)

    assert pool._executor is executor
    os.kill(pid, 0)  # Fails if the process does not exist.


async def test_pool_warnings(pool: WorkerPool):
    """Warnings are reissued every time, even if they are the same."""

    for _ in range(2):
        with pytest.warns(UserWarning, match="From the process") as records:
            assert await pool.run(partial(issue_warning, "From the process")) == 1

        assert len(records) == 1
        assert records[0].filename == __file__


async def test_pool_timeout(pool: WorkerPool):
    """A stuck process does not block the event loop and the pool recovers."""

    old_pid = await pool.run(partial(sleep_and_get_pid, 0))
    assert pool._executor
    processes = list(pool._executor._processes.values())

    max_lag = 0.0

    async def measure_lag():
        nonlocal max_lag
        while True:
            start = time.time()
            await asyncio.sleep(0.01)
            max_lag = max(max_lag, time.time() - start)

    lag_task = asyncio.create_task(measure_lag())

    results = await asyncio.gather(
        pool.run(partial(sleep_and_get_pid, 1000), timeout=1),
        pool.run(partial(sleep_and_get_pid, 1000)),
        return_exceptions=True,
    )
    lag_task.cancel()

    assert isinstance(results[0], ChernoError) and "timed out" in str(results[0])
    assert isinstance(results[1], ChernoError) and "died" in str(results[1])
    assert max_lag < 1

    assert await pool.run(partial(sleep_and_get_pid, 0)) != old_pid

    for process in processes:
        await asyncio.to_thread(process.join, 10)
        assert process.exitcode is not None


async def test_pool_process_dies(pool: WorkerPool):
    """The pool recovers if a process dies, for example if it is out of memory."""

    with pytest.raises(ChernoError, match="died or was killed"):
        await pool.run(partial(os._exit, 1))

    assert await pool.run(partial(divmod, 7, 2)) == (3, 1)


async def test_pool_cancel(pool: WorkerPool):
    """Cancelling does not block, and does not affect the other processes."""

    await pool.run(partial(divmod, 7, 2))
    executor = pool._executor

    task = asyncio.create_task(pool.run(partial(sleep_and_get_pid, 1000)))
    await asyncio.sleep(0.1)

    start = time.time()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.time() - start < 5

    assert await pool.run(partial(divmod, 7, 2)) == (3, 1)
    assert pool._executor is executor


def test_pool_close_unused():
    WorkerPool().close()


def test_run_in_worker():
    """Runs in this process the code that normally runs in the workers."""

    pickled_config = pickle.dumps({**config, "test": 1})
    (_, value), records = _run_in_worker(pickled_config, partial(get_value, "test"))
    assert value == config["test"] == 1
    assert records == []

    _, records = _run_in_worker(pickled_config, partial(issue_warning, "A warning"))
    assert str(records[0][0]) == "A warning"
    assert records[0][1:3] == (UserWarning, __file__)


def testexit_with_parent(mocker):
    exit = mocker.patch("cherno.utils.os._exit")
    parent_process = mocker.patch("cherno.utils.multiprocessing.parent_process")
    thread = mocker.patch("cherno.utils.threading.Thread")

    parent_process.return_value = None
    exit_with_parent()
    thread.assert_not_called()

    parent_process.return_value = parent = mocker.MagicMock()
    exit_with_parent()
    thread.call_args.kwargs["target"]()
    parent.join.assert_called_once_with()
    exit.assert_called_once_with(1)


PARENT_SCRIPT = """
import asyncio, os, signal
from cherno.utils import run_in_executor

async def main():
    print(await run_in_executor(os.getpid, executor="process"), flush=True)
    os.kill(os.getpid(), signal.SIGKILL)

if __name__ == "__main__":
    asyncio.run(main())
"""


def test_pool_exits_if_parent_killed(tmp_path: pathlib.Path):
    """The processes do not keep running if the actor is killed."""

    script = tmp_path / "parent.py"
    script.write_text(PARENT_SCRIPT)

    # The output is a file because the processes would keep a pipe open.
    with open(tmp_path / "output", "w") as output:
        subprocess.run([sys.executable, str(script)], stdout=output, timeout=60)

    pid = int((tmp_path / "output").read_text())

    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)

    os.kill(pid, signal.SIGKILL)
    pytest.fail("The process is still running.")


def test_exceptions():
    assert str(ChernoError()) == "There has been an error"
    assert str(ChernoError("A message")) == "A message"
    assert "not implemented" in str(ChernoNotImplemented()).lower()


def test_cli_help():
    result = CliRunner().invoke(cherno.__main__.cherno, ["actor", "--help"])

    assert result.exit_code == 0
    assert "start" in result.output and "stop" in result.output


@pytest.mark.parametrize("args,observatory", [([], "APO"), (["-o", "LCO"], "LCO")])
async def test_cli_actor(args: list[str], observatory: str, mocker):
    """The actor starts with the configuration file for the observatory."""

    ChernoActor = mocker.patch.object(cherno.__main__, "ChernoActor")
    actor = ChernoActor.from_config.return_value
    for method in ["start", "run_forever", "stop"]:
        setattr(actor, method, mocker.AsyncMock())
    actor.run_forever.side_effect = asyncio.CancelledError

    loop = mocker.MagicMock()
    mocker.patch.object(cherno.__main__.asyncio, "get_event_loop", return_value=loop)

    # Get the function without the click and cli_coro decorators.
    group: Any = cherno.__main__.actor
    func = group.group_cb.__wrapped__.__wrapped__
    context = SimpleNamespace(obj={"observatory": args[1] if args else None})
    await func(context)

    (path,) = ChernoActor.from_config.call_args.args
    assert path.endswith(f"etc/cherno_{observatory}.yml")
    assert os.path.exists(path)

    actor.start.assert_awaited_once()
    actor.stop.assert_awaited_once()
    assert loop.add_signal_handler.call_count == 3
