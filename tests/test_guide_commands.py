#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_guide_commands.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the commands that run the guide loop."""

from __future__ import annotations

import asyncio
import pathlib
from types import SimpleNamespace

from typing import Any

import pytest

import cherno.actor.commands.guide
import cherno.actor.commands.reprocess
from cherno import config
from cherno.actor.commands.acquire import acquire
from cherno.actor.exposer import Exposer
from cherno.guider import AstrometricSolution
from cherno.maskbits import GuiderStatus


FILENAMES = ["gimg-gfa1n-0001.fits", "gimg-gfa2n-0001.fits"]


@pytest.fixture()
def solution():
    """The result of processing each exposure."""

    guide_data: list[Any] = [SimpleNamespace(solved=True)] * 6

    return AstrometricSolution(True, guide_data, rms=0.5)


@pytest.fixture()
def guider(actor, solution, mocker):
    """Mocks the guider."""

    async def process(*args, **kwargs):
        actor.state.rms_history.append(solution.rms)
        return solution

    Guider = mocker.patch.object(cherno.actor.commands.guide, "Guider")
    Guider.return_value.process = mocker.AsyncMock(side_effect=process)
    Guider.return_value.init = Guider

    return Guider.return_value


@pytest.fixture()
def expose(actor, mocker):
    """Mocks the communication with fliswarm. Returns the exposure command."""

    done = SimpleNamespace(status=SimpleNamespace(did_fail=False))

    expose = mocker.AsyncMock(return_value=done)
    mocker.patch.object(Exposer, "send_exposure_command", expose)
    mocker.patch.object(Exposer, "update_status", mocker.AsyncMock(return_value=done))
    mocker.patch.object(Exposer, "_get_filename_bundle", return_value=FILENAMES)
    mocker.patch.object(Exposer, "_check_ffs")

    return expose


async def test_previous_guider_is_closed(actor, guider, expose):
    """The processes of the previous guider are stopped by the next command."""

    await actor.invoke_mock_command("guide --no-continuous -t 10")
    guider.close.assert_not_called()

    await actor.invoke_mock_command("guide --no-continuous -t 10")
    guider.close.assert_called_once_with()


async def test_guide_one(actor, guider, expose):
    command = await actor.invoke_mock_command("guide --no-continuous -t 10")

    assert command.status.did_succeed
    assert actor.state.exposure_time == 10.0
    assert actor.state.status == GuiderStatus.IDLE
    assert actor.state._guider_obj is guider

    expose.assert_awaited_once()
    assert expose.call_args.args[0] == config["cameras"]["enabled"]

    guider.process.assert_awaited_once()
    assert guider.process.call_args.args == (command, FILENAMES)

    # Default options
    expected = {
        "correct": True,
        "full_correction": False,
        "offset": None,
        "only_radec": False,
        "auto_radec_min": -1,
        "fit_all_detections": True,
        "fit_focus": True,
        "use_astrometry_net": True,
        "use_gaia": True,
    }
    assert expected.items() <= guider.process.call_args.kwargs.items()


@pytest.mark.parametrize(
    "option,expected",
    [
        ("--no-apply", {"correct": False}),
        ("--full", {"full_correction": True}),
        ("--only-radec", {"only_radec": True}),
        ("--auto-radec-min 3", {"auto_radec_min": 3}),
        ("--mode gaia", {"use_astrometry_net": False, "use_gaia": True}),
        ("--mode astrometrynet", {"use_astrometry_net": True, "use_gaia": False}),
        ("--gaia-max-mag 15", {"gaia_phot_g_mean_mag_max": 15}),
        ("--cross-match-blur 2", {"gaia_cross_correlation_blur": 2}),
        ("--no-fit-all-detections", {"fit_all_detections": False}),
        ("--plot", {"plot": True}),
    ],
)
async def test_guide_options(actor, guider, expose, option: str, expected: dict):
    command = await actor.invoke_mock_command(f"guide --no-continuous {option}")

    assert command.status.did_succeed
    assert expected.items() <= guider.process.call_args.kwargs.items()


async def test_guide_count_and_cameras(actor, guider, expose):
    await actor.invoke_mock_command("guide --no-continuous -n 3 -m gfa1,gfa2")

    assert expose.await_count == guider.process.await_count == 3
    assert expose.call_args.args[0] == ["gfa1", "gfa2"]


@pytest.mark.parametrize("options", ["-n 3", "--no-continuous -t 0.5"])
async def test_guide_invalid_options(actor, guider, expose, options: str):
    command = await actor.invoke_mock_command(f"guide {options}")

    assert command.status.did_fail
    expose.assert_not_awaited()


async def test_guide_continuous_and_stop(actor, guider, expose, solution):
    """The guide command runs until it is stopped."""

    third = asyncio.Event()

    async def process(*args, **kwargs):
        await asyncio.sleep(0)
        if guider.process.await_count >= 3:
            third.set()
        return solution

    guider.process.side_effect = process

    command = actor.invoke_mock_command("guide")
    await asyncio.wait_for(third.wait(), 5)
    assert not command.status.is_done

    stop = await actor.invoke_mock_command("stop")
    assert stop.status.did_succeed

    await asyncio.wait_for(command, 5)
    assert command.status.did_succeed
    assert actor.state.status == GuiderStatus.IDLE


async def test_guide_replaces_active_loop(actor, guider, expose):
    """A new guide command cancels a loop that did not finish."""

    active = asyncio.create_task(asyncio.sleep(100))
    actor.state._exposure_loop = active
    actor.state.set_status(GuiderStatus.EXPOSING)
    await asyncio.sleep(0)

    command = await actor.invoke_mock_command("guide --no-continuous")

    assert active.cancelled()
    assert command.status.did_succeed


async def test_guide_fails(actor, guider, expose):
    guider.process.side_effect = ValueError("bad image")

    command = await actor.invoke_mock_command("guide")

    assert command.status.did_fail
    assert "bad image" in str(command.replies[-1].message)
    assert actor.state.status & GuiderStatus.FAILED


@pytest.mark.parametrize(
    "current,valid,n_solved,expected",
    [
        (10.0, True, 6, 10.0),
        (10.0, True, 3, 15.0),
        (10.0, False, 0, 20.0),
        (20.0, False, 0, 30.0),  # The maximum
        (40.0, False, 0, 40.0),  # Set by the user
    ],
)
async def test_dynamic_exposure_time(
    actor, guider, expose, solution, current, valid, n_solved, expected
):
    solution.valid_solution = valid
    solution.guide_data = [SimpleNamespace(solved=ii < n_solved) for ii in range(6)]

    await actor.invoke_mock_command(f"guide --no-continuous -d -t {current}")

    assert actor.state.exposure_time == expected


RADEC = [1.0, 0, 0, 0, 0]
ROTATOR = [1.0, 0, 20.0, 0, 0]


@pytest.mark.parametrize("observatory", ["LCO"], indirect=True)
@pytest.mark.parametrize(
    "correction,wait,expected",
    [
        (RADEC, 5, 5.0),
        (ROTATOR, 5, 12.0),  # The minimum after a rotation
        ([0, 0, -20.0, 0, 0], 5, 12.0),
        (ROTATOR, 20, 20.0),
        (ROTATOR, 0, None),
        ([0.0] * 5, 5, None),
    ],
)
async def test_lco_wait(
    actor, guider, expose, solution, mocker, correction, wait, expected
):
    """At LCO wait after a correction, and longer if it included the rotator."""

    sleep = mocker.patch.object(cherno.actor.commands.guide.asyncio, "sleep")
    solution.correction_applied = correction

    command = await actor.invoke_mock_command(f"guide --no-continuous -w {wait}")

    assert command.status.did_succeed
    waits = [call.args[0] for call in sleep.await_args_list if call.args[0] >= 5]
    assert waits == ([] if expected is None else [expected])


@pytest.mark.parametrize("observatory", ["APO"], indirect=True)
async def test_apo_does_not_wait(actor, guider, expose, solution, mocker):
    sleep = mocker.patch.object(cherno.actor.commands.guide.asyncio, "sleep")
    solution.correction_applied = ROTATOR

    await actor.invoke_mock_command("guide --no-continuous -w 12")

    assert mocker.call(12.0) not in sleep.await_args_list


async def test_acquire(actor, guider, expose):
    """By default only one iteration and applies the full correction."""

    command = await actor.invoke_mock_command("acquire")

    assert command.status.did_succeed
    guider.process.assert_awaited_once()
    assert guider.process.call_args.kwargs["full_correction"] is True


async def test_acquire_target_rms(actor, guider, expose, solution):
    rms = iter([2.0, 0.9, 0.4])

    async def process(*args, **kwargs):
        actor.state.rms_history.append(next(rms))
        return solution

    guider.process.side_effect = process

    command = await actor.invoke_mock_command("acquire -r 0.5")

    assert command.status.did_succeed
    assert guider.process.await_count == 3
    assert guider.init.call_args.kwargs["target_rms"] == 0.5


@pytest.mark.parametrize(
    "options,default,expected",
    [
        ("-r 0.5", True, False),
        ("-r 0.5", False, True),
        ("-r 0.5 --no-correct-at-target-rms", True, True),
        ("-r 0.5 --correct-at-target-rms", False, False),
        ("", False, False),
    ],
)
async def test_acquire_correct_at_target_rms(
    actor,
    guider,
    expose,
    monkeypatch,
    options: str,
    default: bool,
    expected: bool,
):
    """The default is in the configuration. Only applies if there is a target RMS."""

    option = next(p for p in acquire.params if p.name == "correct_at_target_rms")
    monkeypatch.setattr(option, "default", default)

    command = await actor.invoke_mock_command(f"acquire {options}")

    assert command.status.did_succeed
    assert guider.process.call_args.kwargs["stop_at_target_rms"] is expected


async def test_guide_does_not_stop_at_target_rms(actor, guider, expose):
    await actor.invoke_mock_command("guide --no-continuous")
    assert guider.process.call_args.kwargs["stop_at_target_rms"] is False


async def test_acquire_max_iterations(actor, guider, expose):
    command = await actor.invoke_mock_command("acquire -r 0.1 -x 2")

    assert command.status.did_fail
    assert guider.process.await_count == 2


class TestReprocess:
    @pytest.fixture()
    def process(self, tmp_path: pathlib.Path, mocker):
        module = cherno.actor.commands.reprocess

        # The path to the images is hardcoded in the command.
        mocker.patch.object(
            module.pathlib,
            "Path",
            side_effect=lambda path: tmp_path / pathlib.PurePath(path).name,
        )

        Guider = mocker.patch.object(module, "Guider")
        Guider.return_value.process = mocker.AsyncMock()

        return Guider.return_value.process

    async def test_reprocess(self, actor, tmp_path, process):
        (tmp_path / "61055").mkdir()
        for name in ["gimg-gfa1n-0012.fits", "gimg-gfa1n-0013.fits"]:
            (tmp_path / "61055" / name).touch()

        command = await actor.invoke_mock_command("reprocess 61055 12")

        assert command.status.did_succeed
        (_, images), kwargs = process.await_args
        assert images == [str(tmp_path / "61055" / "gimg-gfa1n-0012.fits")]
        assert kwargs == {"overwrite": True, "correct": False}
        cherno.actor.commands.reprocess.Guider.return_value.close.assert_called_once()  # ty: ignore[missing-attribute]  # Mock.

    async def test_no_images(self, actor, process):
        command = await actor.invoke_mock_command("reprocess 61055 12")

        assert command.status.did_fail
        process.assert_not_awaited()
