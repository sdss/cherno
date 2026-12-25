#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_exposer.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the exposure loop."""

from __future__ import annotations

import asyncio
import pathlib
from types import SimpleNamespace

import pytest

import cherno.actor.exposer
from cherno import config
from cherno.actor.exposer import Exposer
from cherno.exceptions import ExposerError
from cherno.maskbits import GuiderStatus


FILENAMES = ["/data/gcam/61055/gimg-gfa1n-0001.fits"]


def get_reply(**keywords):
    """Returns a finished command with a reply with the given keywords."""

    keys = [
        SimpleNamespace(name=name, values=[SimpleNamespace(native=vv) for vv in values])
        for name, values in keywords.items()
    ]

    return SimpleNamespace(
        status=SimpleNamespace(did_fail=False),
        replies=[SimpleNamespace(keywords=keys)],
    )


@pytest.fixture()
def fliswarm(actor, mocker):
    """Mocks the commands to fliswarm. The FFS are open."""

    # Do not wait between retries.
    mocker.patch("sdsstools.retrier.asyncio.sleep", new=mocker.AsyncMock())

    actor.models["mcp"] = {"ffsStatus": SimpleNamespace(value=["10"] * 8)}

    async def send_command(target: str, command_string: str):
        assert target == "fliswarm"
        return get_reply(filename_bundle=FILENAMES)

    actor.tron.send_command = mocker.AsyncMock(side_effect=send_command)

    return actor.tron.send_command


@pytest.fixture()
def exposer(actor, command, fliswarm, mocker):
    actor.state.set_status(GuiderStatus.IDLE)
    mocker.patch.object(Exposer, "_get_num", return_value=5)

    return Exposer(command, callback=mocker.AsyncMock())


async def test_one(actor, command, exposer, fliswarm):
    await exposer.one(10.0)

    names = "gfa1,gfa2,gfa3,gfa4,gfa5,gfa6"
    assert [call.args for call in fliswarm.call_args_list] == [
        ("fliswarm", f"talk -n {names} status"),
        ("fliswarm", f"talk -n {names} -- expose -n 5 10.0"),
    ]

    exposer.callback.assert_awaited_once_with(command, FILENAMES)
    assert actor.state.exposure_time == 10.0
    assert actor.state.status == GuiderStatus.IDLE


async def test_one_count(exposer):
    with pytest.raises(ExposerError, match="Cannot specify count"):
        await exposer.one(10.0, count=2)


async def test_count_and_names(exposer, fliswarm):
    await exposer.loop(count=3, names=["gfa1", "gfa3"], delay=0.01)

    # A status and an expose command for each iteration.
    assert fliswarm.await_count == 6
    assert all("-n gfa1,gfa3 " in call.args[1] for call in fliswarm.call_args_list)
    assert exposer.callback.await_count == 3


async def test_status_during_loop(actor, exposer, fliswarm):
    status = {}

    async def callback(*args):
        status["callback"] = actor.state.status

    async def send_command(target, command_string):
        status["expose"] = actor.state.status
        return get_reply(filename_bundle=FILENAMES)

    fliswarm.side_effect = send_command

    await exposer.loop(count=1, callback=callback)

    assert status["expose"] == GuiderStatus.EXPOSING
    assert status["callback"] == GuiderStatus.PROCESSING


async def test_stop_condition(actor, exposer):
    results = iter([False, False, True])
    await exposer.loop(stop_condition=lambda: next(results))

    assert exposer.stop_reached
    assert exposer.callback.await_count == 3
    assert actor.state.status == GuiderStatus.IDLE


async def test_max_iterations(actor, exposer):
    with pytest.raises(ExposerError, match="Maximum number of iterations"):
        await exposer.loop(stop_condition=lambda: False, max_iterations=2)

    assert exposer.callback.await_count == 2
    assert not exposer.stop_reached
    assert actor.state.status & GuiderStatus.FAILED


async def test_stop_while_exposing(actor, exposer, fliswarm):
    """If the loop is stopped during an exposure the image is not processed."""

    async def send_command(target, command_string):
        if "expose" in command_string:
            actor.state.set_status(GuiderStatus.STOPPING, mode="add")
        return get_reply(filename_bundle=FILENAMES)

    fliswarm.side_effect = send_command

    await exposer.loop()

    exposer.callback.assert_not_awaited()
    assert actor.state.status == GuiderStatus.IDLE


async def test_already_exposing(actor, exposer):
    actor.state.set_status(GuiderStatus.EXPOSING)

    with pytest.raises(ExposerError, match="already exposing"):
        await exposer.loop()


async def test_no_tron(actor, exposer):
    actor.tron = None

    with pytest.raises(ExposerError, match="Tron is not connected"):
        await exposer.loop()


async def test_no_cameras(actor, exposer):
    actor.state.enabled_cameras = []

    with pytest.raises(ExposerError, match="No cameras defined"):
        await exposer.loop()


@pytest.mark.parametrize(
    "step,message",
    [
        ("status", "Failed updating camera status"),
        ("expose", "Expose command failed"),
    ],
)
async def test_command_fails(actor, exposer, fliswarm, step: str, message: str):
    async def send_command(target, command_string):
        reply = get_reply(filename_bundle=FILENAMES)
        reply.status.did_fail = step in command_string
        return reply

    fliswarm.side_effect = send_command

    with pytest.raises(ExposerError, match=message):
        await exposer.loop(count=1)

    exposer.callback.assert_not_awaited()
    assert actor.state.status & GuiderStatus.FAILED
    assert actor.state.status & GuiderStatus.IDLE


@pytest.mark.parametrize(
    "step,message,attempts",
    [
        ("status", "Timed out updating camera status", 3),
        ("expose", "Timed out waiting for the exposure to finish", 2),
    ],
)
async def test_command_times_out(exposer, fliswarm, step, message, attempts):
    n_attempts = 0

    async def send_command(target, command_string):
        nonlocal n_attempts
        if step in command_string:
            n_attempts += 1
            raise asyncio.TimeoutError()
        return get_reply(filename_bundle=FILENAMES)

    fliswarm.side_effect = send_command

    with pytest.raises(ExposerError, match=message):
        await exposer.loop(count=1, timeout=1)

    assert n_attempts == attempts


async def test_recovers_after_timeout(exposer, fliswarm):
    """A command that times out once is sent again."""

    good = get_reply(filename_bundle=FILENAMES)
    fliswarm.side_effect = [asyncio.TimeoutError(), good, asyncio.TimeoutError(), good]

    await exposer.loop(count=1)

    exposer.callback.assert_awaited_once()


@pytest.mark.parametrize(
    "keywords,message",
    [({}, "was not output"), ({"filename_bundle": []}, "is empty")],
)
async def test_bad_filename_bundle(exposer, fliswarm, keywords, message):
    fliswarm.side_effect = None
    fliswarm.return_value = get_reply(**keywords)

    with pytest.raises(ExposerError, match=message):
        await exposer.loop(count=1)


async def test_callback_fails(actor, exposer):
    exposer.callback.side_effect = ValueError("callback error")

    with pytest.raises(ExposerError, match="callback error"):
        await exposer.loop(count=1)

    assert actor.state.status & GuiderStatus.FAILED


async def test_failed_status_is_cleared(actor, exposer):
    actor.state.set_status(GuiderStatus.FAILED | GuiderStatus.IDLE)

    await exposer.loop(count=1)

    assert actor.state.status == GuiderStatus.IDLE


async def test_callback_function(command, exposer):
    """A callback that is not a coroutine runs in an executor."""

    calls = []
    await exposer.loop(count=1, callback=lambda *args: calls.append(args))

    assert calls == [(command, FILENAMES)]


async def test_no_callback(command, exposer):
    exposer.callback = None
    await exposer.loop(count=1)

    assert any("no callback" in str(reply.message) for reply in command.replies)


async def test_non_blocking_callback(exposer):
    event = asyncio.Event()

    async def callback(*args):
        await event.wait()

    exposer.set_blocking(False)
    await asyncio.wait_for(exposer.invoke_callback(FILENAMES, callback), 1)

    event.set()


@pytest.mark.parametrize(
    "values,warning",
    [
        (["10"] * 8, None),
        (["10"] * 7 + ["01"], "FFS petals are not open"),
        ([], "FFS status unknown"),
        pytest.param(
            [None] * 8,
            "FFS status unknown",
            marks=pytest.mark.xfail(
                raises=TypeError,
                strict=True,
                reason="#34: _check_ffs tries to convert the None values to integers.",
            ),
        ),
    ],
)
async def test_check_ffs(actor, command, exposer, values, warning):
    actor.models["mcp"]["ffsStatus"].value = values
    exposer._check_ffs()

    messages = [str(reply.message) for reply in command.replies if reply.message]
    if warning is None:
        assert messages == []
    else:
        assert any(warning in message for message in messages)


@pytest.mark.parametrize("observatory", ["LCO"], indirect=True)
async def test_check_ffs_lco(actor, command, exposer):
    """There are no FFS at LCO."""

    del actor.models["mcp"]
    exposer._check_ffs()

    assert not any(reply.message for reply in command.replies)


class TestGetNum:
    @pytest.fixture()
    def path(self, tmp_path: pathlib.Path, mocker):
        mocker.patch.object(cherno.actor.exposer, "get_sjd", return_value=61055)
        config["cameras"]["path"] = str(tmp_path)

        return tmp_path / "61055"

    async def test_no_directory(self, command, path):
        assert Exposer(command)._get_num(["gfa1"]) == 1

    async def test_next(self, command, path):
        path.mkdir()
        for filename in ["gimg-gfa1n-0009.fits", "gimg-gfa2n-0010.fits.gz", "a.fits"]:
            (path / filename).touch()

        assert Exposer(command)._get_num(["gfa1"]) == 11

    @pytest.mark.xfail(
        raises=ValueError,
        strict=True,
        reason="#35: _get_num fails if the directory exists but has no images.",
    )
    async def test_empty_directory(self, command, path):
        path.mkdir()

        assert Exposer(command)._get_num(["gfa1"]) == 1
