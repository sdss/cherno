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
import multiprocessing
import os
import pathlib
import sys
import warnings
from functools import partial
from types import SimpleNamespace

from typing import Any

import numpy
import pandas
import pytest
from click.testing import CliRunner

import cherno.__main__
from cherno.exceptions import ChernoError, ChernoNotImplemented
from cherno.utils import focus_fit, get_mp_context, run_in_executor


# Focus offsets similar to those at APO.
FOCUS_OFFSETS = [-35.5, -50, -305, 0, 185, 300]


def get_focus_data(path: pathlib.Path, best: float = 40.0, noise: float = 0.0):
    """Returns simulated data for a parabola with minimum at 1.2 arcsec."""

    rng = numpy.random.default_rng(1)

    data = []
    for ii, offset in enumerate(FOCUS_OFFSETS):
        fwhm = 1.2 + 1e-5 * (offset - best) ** 2 + rng.normal(0, noise, 20)
        regions = pandas.DataFrame({"fwhm": fwhm, "fwhm_valid": 1})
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
    data[0].regions.loc[0:10, ["fwhm", "fwhm_valid"]] = (10, 0)
    data[1].regions["fwhm"] = 10
    data[1].fwhm_median = -999.0
    data[2].regions["fwhm_valid"] = 0

    assert focus_fit(data)[1] == pytest.approx(40)


def test_focus_fit_weights(tmp_path: pathlib.Path):
    """Regions for which the fit has large residuals have less weight."""

    data = get_focus_data(tmp_path)
    for camera_data in data:
        camera_data.regions["residual_fit"] = 0.01
        camera_data.regions.loc[0, ["fwhm", "residual_fit"]] = (5, 100)

    assert focus_fit(data)[1] == pytest.approx(40, abs=0.1)


def test_focus_fit_few_cameras(tmp_path: pathlib.Path):
    with pytest.raises(ChernoError, match="Not enough data points"):
        focus_fit(get_focus_data(tmp_path)[0:2])


def test_focus_fit_plot(tmp_path: pathlib.Path):
    focus_fit(get_focus_data(tmp_path), plot=True)
    assert (tmp_path / "focus" / "focus-61055-1.pdf").exists()

    focus_fit(get_focus_data(tmp_path), plot=tmp_path / "test.pdf")
    assert (tmp_path / "test.pdf").exists()


@pytest.mark.parametrize(
    "platform,method",
    [("linux", "fork"), ("darwin", multiprocessing.get_start_method())],
)
def test_get_mp_context(platform: str, method: str, mocker):
    mocker.patch.object(sys, "platform", platform)

    assert get_mp_context().get_start_method() == method


@pytest.mark.parametrize("executor", ["thread", "process"])
async def test_run_in_executor(executor: str):
    result = await run_in_executor(partial(divmod, 7), 2, executor=executor)

    assert result == (3, 1)


async def test_run_in_executor_errors():
    with pytest.raises(ValueError, match="Invalid executor"):
        await run_in_executor(divmod, 1, 1, executor="bad")

    with pytest.raises(ZeroDivisionError):
        await run_in_executor(divmod, 1, 0)


async def test_run_in_executor_warnings():
    def func():
        warnings.warn("A warning", UserWarning)
        return 1

    with pytest.warns(UserWarning, match="A warning"):
        assert await run_in_executor(func, catch_warnings=True) == 1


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
