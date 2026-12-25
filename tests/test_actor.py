#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_actor.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import time

import pytest

from cherno import config
from cherno.maskbits import GuiderStatus


@pytest.mark.parametrize(
    "command_string",
    [
        "ping",
        "version",
        "status",
        "show",
        "config list guider",
        "config get pixel_scale",
        "offset 1 2 3",
        "set axes ra dec",
        "set pid ra k 0.5",
        "stop",
        "guide --help",
        "acquire --help",
    ],
)
async def test_command(actor, command_string: str):
    command = await actor.invoke_mock_command(command_string)

    assert command.status.did_succeed


async def test_config_set(actor):
    command = await actor.invoke_mock_command("config set guider.cpulimit 20")

    assert command.status.did_succeed
    assert config["guider"]["cpulimit"] == 20


async def test_get_scale(actor):
    now = time.time()
    actor.state.scale_history = [(now - ii - 1, 1.0001) for ii in range(20)]
    actor.state.scale_history.append((now - 30, 1.1))  # Outlier

    command = await actor.invoke_mock_command("get-scale")

    assert command.status.did_succeed
    assert command.replies.get("scale_median") == pytest.approx(1.0001)


async def test_get_scale_no_outliers(actor):
    now = time.time()
    actor.state.scale_history = [(now - ii - 1, 1.0001) for ii in range(20)]

    command = await actor.invoke_mock_command("get-scale")

    assert command.replies.get("scale_median") == pytest.approx(1.0001)


async def test_get_scale_not_enough_points(actor):
    command = await actor.invoke_mock_command("get-scale")

    assert command.status.did_succeed
    assert command.replies.get("scale_median") == -999.0


def test_guider_status_names():
    status = GuiderStatus.EXPOSING | GuiderStatus.PROCESSING

    assert status.get_names() == ["EXPOSING", "PROCESSING"]
    assert repr(GuiderStatus.IDLE) == "IDLE"
