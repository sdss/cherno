#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_corrections.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the corrections sent to the telescope at APO (tcc) and LCO (lcotcc)."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from clu import Command

from cherno import config
from cherno.exceptions import ChernoError, CorrectionTimeoutError
from cherno.guider import AxesPID
from cherno.lcotcc import apply_correction_lco
from cherno.tcc import apply_axes_correction, apply_focus_correction


@pytest.fixture()
def pids(actor):
    return AxesPID(actor)


def get_commands(command):
    """Returns the commands sent to other actors."""

    return [call.args for call in command.send_command.call_args_list]


@pytest.fixture()
def no_reply(command):
    """The telescope does not reply to the commands that include one of the strings.

    Returns a function to select the commands, which returns the list where the commands
    without a reply will be added.

    """

    config["guider"]["tcc_timeout"] = 0.05
    done = command.send_command.return_value

    def _no_reply(*strings: str):
        commands: list[Command] = []

        def send_command(target: str, command_string: str):
            tcc_command = Command(command_string)
            if any(string in command_string for string in strings):
                commands.append(tcc_command)
            else:
                tcc_command.set_result(done)
            return tcc_command

        # In the actor send_command() is not a coroutine.
        command.send_command = MagicMock(side_effect=send_command)

        return commands

    return _no_reply


@pytest.mark.parametrize(
    "string,n_commands,name,applied",
    [
        ("offset arc", 1, "RA/Dec", [0.0, 0.0, 0.0, 0.0]),
        ("offset guide", 2, "rotator", [-3.6, 7.2, 0.0, 0.0]),
    ],
)
async def test_apo_timeout(command, pids, no_reply, string, n_commands, name, applied):
    """Returns the corrections confirmed before the timeout. Nothing is sent again."""

    no_reply(string)

    with pytest.raises(CorrectionTimeoutError, match=f"Timed out .*{name}") as err:
        await apply_axes_correction(command, pids, (3.6, -7.2), 36.0, full=True)

    assert err.value.correction_applied == applied
    assert len(get_commands(command)) == n_commands


async def test_apo_focus_timeout(command, pids, no_reply):
    no_reply("set focus")

    with pytest.raises(CorrectionTimeoutError, match="focus") as err:
        await apply_focus_correction(command, pids, -100.0)

    assert err.value.correction_applied == 0.0
    assert len(get_commands(command)) == 1


async def test_late_reply(command, pids, no_reply, recwarn):
    """The telescope can reply after the timeout without causing an error."""

    commands = no_reply("offset arc")
    with pytest.raises(CorrectionTimeoutError):
        await apply_axes_correction(command, pids, (3.6, -7.2), full=True)

    # This is what clu does when it receives the replies.
    (tcc_command,) = commands
    tcc_command.set_status("RUNNING")
    tcc_command.set_status("DONE")

    assert len(recwarn) == 0


async def test_timeout_disabled(command, pids, no_reply):
    no_reply("offset arc")
    config["guider"]["tcc_timeout"] = None

    task = asyncio.create_task(
        apply_axes_correction(command, pids, (3.6, -7.2), full=True)
    )
    await asyncio.sleep(0.2)
    assert not task.done()

    task.cancel()


async def test_apo_radec(command, pids):
    applied = await apply_axes_correction(command, pids, (3.6, -7.2), full=True)

    # Command in degrees. Returns the corrections in arcsec.
    assert get_commands(command) == [("tcc", "offset arc -0.001, 0.002 /computed")]
    assert applied == [-3.6, 7.2, 0.0, 0.0]


async def test_apo_rot(command, pids):
    applied = await apply_axes_correction(command, pids, delta_rot=36.0, full=True)

    assert get_commands(command) == [("tcc", "offset guide 0.0, 0.0, -0.01 /computed")]
    assert applied == [0.0, 0.0, -36.0, 0.0]


async def test_apo_radec_rot(command, pids):
    applied = await apply_axes_correction(command, pids, (3.6, 0), 36.0, full=True)

    assert [cmd[1].split()[1] for cmd in get_commands(command)] == ["arc", "guide"]
    assert applied == [-3.6, 0.0, -36.0, 0.0]


async def test_apo_pid(command, pids):
    """Without ``full`` the correction is scaled by the K term."""

    applied = await apply_axes_correction(command, pids, (10.0, -10.0), 100.0)

    assert applied == pytest.approx([-7.0, 7.0, -60.0, 0.0], abs=0.01)


async def test_apo_axes_disabled(command, pids, actor):
    actor.state.enabled_axes = ["dec"]

    applied = await apply_axes_correction(command, pids, (3.6, 3.6), 36.0, full=True)

    assert get_commands(command) == [("tcc", "offset arc 0.0, -0.001 /computed")]
    assert applied == [0.0, -3.6, 0.0, 0.0]


@pytest.mark.parametrize("radec,rot", [((0.04, -0.04), 0.9), ((-999.0, -999.0), -999)])
async def test_apo_no_correction(command, pids, radec, rot):
    """Small or undefined offsets are not corrected."""

    applied = await apply_axes_correction(command, pids, radec, rot, full=True)

    assert get_commands(command) == []
    assert applied == [0.0, 0.0, 0.0, 0.0]


async def test_apo_small_rot(command, pids):
    """Rotations just above the minimum correction are applied (see #51)."""

    applied = await apply_axes_correction(command, pids, delta_rot=1.1, full=True)

    assert len(get_commands(command)) == 1
    assert applied == [0.0, 0.0, -1.1, 0.0]


@pytest.mark.parametrize(
    "radec,rot,message",
    [
        ((601, 0), None, "RA correction too large"),
        ((0, -601), None, "DEC correction too large"),
        (None, 7201, "Rotator correction too large"),
    ],
)
async def test_apo_too_large(command, pids, radec, rot, message):
    with pytest.raises(ChernoError, match=message):
        await apply_axes_correction(command, pids, radec, rot, full=True)

    assert get_commands(command) == []


@pytest.mark.parametrize("radec,rot", [((3.6, 3.6), None), (None, 36.0)])
async def test_apo_command_fails(command, pids, radec, rot):
    command.send_command.return_value.status.did_fail = True

    applied = await apply_axes_correction(command, pids, radec, rot, full=True)

    assert applied == [0.0, 0.0, 0.0, 0.0]
    assert "Failed applying" in command.replies[-1].message["error"]


async def test_apo_focus(command, pids):
    applied = await apply_focus_correction(command, pids, -100.0)

    ((actor, command_string),) = get_commands(command)
    assert actor == "tcc"
    assert command_string.startswith("set focus=30")
    assert command_string.endswith("/incremental")
    assert applied == pytest.approx(30.0)


@pytest.mark.parametrize("delta_focus", [30.0, 1000.0, -999.0])
async def test_apo_focus_no_correction(command, pids, delta_focus: float):
    """Small, large, and undefined focus offsets are not corrected."""

    assert await apply_focus_correction(command, pids, delta_focus) == 0.0
    assert get_commands(command) == []


async def test_apo_focus_disabled(command, pids, actor):
    actor.state.enabled_axes = ["ra", "dec", "rot"]

    assert await apply_focus_correction(command, pids, -100.0) == 0.0
    assert get_commands(command) == []


async def test_apo_focus_command_fails(command, pids):
    command.send_command.return_value.status.did_fail = True

    assert await apply_focus_correction(command, pids, -100.0) == 0.0


def parse_lco(command):
    """Returns the ra, dec, rot, and focus values commanded to the lcotcc."""

    ((actor, command_string),) = get_commands(command)
    assert actor == "lcotcc"

    verb, values, *flags = command_string.split()
    assert verb == "guideoffset"

    return [float(value) for value in values.split(",")], flags


@pytest.mark.parametrize("observatory", ["LCO"], indirect=True)
class TestLCO:
    async def test_correction(self, command, pids, actor):
        actor.state.enabled_axes = ["ra", "dec", "rot", "focus"]

        applied = await apply_correction_lco(
            command,
            pids,
            delta_radec=(3.6, -7.2),
            delta_rot=36.0,
            delta_focus=-50.0,
            full=True,
        )

        # All the axes are sent in a single command. RA, Dec, and rotation in degrees.
        values, flags = parse_lco(command)
        assert values == pytest.approx([-0.001, 0.002, -0.01, 50.0])
        assert flags == []
        assert applied == pytest.approx([-3.6, 7.2, -36.0, 0.0, 50.0])

    async def test_no_wait(self, command, pids):
        await apply_correction_lco(
            command,
            pids,
            (3.6, 0),
            full=True,
            wait_for_correction=False,
        )

        assert parse_lco(command)[1] == ["/waittime=0"]

    async def test_pid(self, command, pids, actor):
        actor.state.enabled_axes = ["ra", "dec", "rot", "focus"]
        loop = actor.state.guide_loop

        applied = await apply_correction_lco(command, pids, (10, -10), 100, -50)

        expected = [
            -10 * loop["ra"]["pid"]["k"],
            10 * loop["dec"]["pid"]["k"],
            -100 * loop["rot"]["pid"]["k"],
            0.0,
            50 * loop["focus"]["pid"]["k"],
        ]
        assert applied == pytest.approx(expected, abs=0.1)

    async def test_axes_disabled(self, command, pids, actor):
        actor.state.enabled_axes = ["ra"]

        applied = await apply_correction_lco(
            command, pids, (3.6, 3.6), 36.0, -50.0, full=True
        )

        assert parse_lco(command)[0] == pytest.approx([-0.001, 0.0, 0.0, 0.0])
        assert applied == pytest.approx([-3.6, 0.0, 0.0, 0.0, 0.0])

    @pytest.mark.parametrize(
        "radec,rot,focus",
        [((0.02, -0.02), 14, 1), ((-999.0, -999.0), -999.0, -999.0), (None, None, 1e4)],
    )
    async def test_no_correction(self, command, pids, actor, radec, rot, focus):
        actor.state.enabled_axes = ["ra", "dec", "rot", "focus"]

        applied = await apply_correction_lco(
            command, pids, radec, rot, focus, full=True
        )

        assert get_commands(command) == []
        assert applied == [0.0, 0.0, 0.0, 0.0, 0.0]

    @pytest.mark.parametrize(
        "radec,rot,message",
        [
            ((61, 0), None, "RA correction too large"),
            ((0, -61), None, "DEC correction too large"),
            (None, 1001, "Rotator correction too large"),
        ],
    )
    async def test_too_large(self, command, pids, radec, rot, message):
        with pytest.raises(ChernoError, match=message):
            await apply_correction_lco(command, pids, radec, rot, full=True)

        assert get_commands(command) == []

    async def test_timeout(self, command, pids, no_reply):
        no_reply("guideoffset")

        with pytest.raises(CorrectionTimeoutError) as err:
            await apply_correction_lco(command, pids, (3.6, 3.6), full=True)

        assert err.value.correction_applied == [0.0, 0.0, 0.0, 0.0, 0.0]
        assert len(get_commands(command)) == 1

    async def test_command_fails(self, command, pids):
        command.send_command.return_value.status.did_fail = True

        applied = await apply_correction_lco(command, pids, (3.6, 3.6), full=True)

        assert applied == [0.0, 0.0, 0.0, 0.0, 0.0]
