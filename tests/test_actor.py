#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_actor.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the actor, its state, and the commands that do not guide."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

from typing import Any

import pytest

import clu.legacy.actor

import cherno
from cherno import config, set_observatory
from cherno.actor.actor import ChernoActor
from cherno.guider import AxesPID
from cherno.maskbits import CameraStatus, GuiderStatus


def get_text(command):
    """Returns all the output of a command as a string."""

    return " ".join(str(reply.message) for reply in command.replies)


@pytest.fixture()
def run(actor):
    """Returns a function that runs a command and checks that it succeeded."""

    async def _run(command_string: str, succeeds: bool = True):
        command = await actor.invoke_mock_command(command_string)
        assert command.status.did_succeed is succeeds, get_text(command)
        assert "Failed validating" not in get_text(command)

        return command

    return _run


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
@pytest.mark.parametrize(
    "command_string",
    ["ping", "version", "status", "show", "config list", "guide --help"],
)
async def test_command(observatory, run, command_string: str):
    await run(command_string)


async def test_unknown_command(run):
    await run("bad-command", succeeds=False)


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
async def test_init(observatory: str, actor):
    assert actor.observatory == actor.state.observatory == observatory
    assert actor.state.status == GuiderStatus.IDLE
    assert actor.state.enabled_axes == config["enabled_axes"]
    assert actor.state.exposure_time == 15.0

    # The connection to Tron is a mock.
    TronConnection: Any = clu.legacy.actor.TronConnection
    models = TronConnection.call_args.kwargs["models"]
    assert "fliswarm" in models
    assert ("boss" in models) is (observatory == "APO")
    assert ("yao" in models) is (observatory == "LCO")
    assert ("lcotcc" in models) is (observatory == "LCO")


async def test_version(run):
    command = await run("version")

    assert command.replies.get("version") == cherno.__version__
    assert command.replies.get("coordio_version")


async def test_status(actor, run):
    actor.state.offset = (1.0, 2.0, 3.0)
    replies = (await run("status")).replies

    assert replies.get("guider_status") == "0x1"
    assert replies.get("enabled_axes") == ["ra", "dec", "rot", "focus"]
    assert list(replies.get("offset")) == [1.0, 2.0, 3.0]
    assert replies.get("default_offset") == config["default_offset"]
    assert len(replies.get("pid_ra")) == 3
    assert len(replies.get("astrometrynet_index_paths")) > 0


class TestState:
    async def test_set_status(self, actor):
        state = actor.state

        # Being active is incompatible with IDLE.
        state.set_status(GuiderStatus.EXPOSING, mode="add")
        assert state.status == GuiderStatus.EXPOSING

        state.set_status(GuiderStatus.PROCESSING, mode="add")
        assert state.status == GuiderStatus.EXPOSING | GuiderStatus.PROCESSING

        state.set_status(GuiderStatus.EXPOSING, mode="remove")
        state.set_status(GuiderStatus.PROCESSING, mode="remove")
        assert state.status == GuiderStatus.IDLE

        state.set_status(GuiderStatus.FAILED | GuiderStatus.IDLE)
        assert state.status == GuiderStatus.FAILED | GuiderStatus.IDLE

    async def test_report(self, actor, mocker):
        write = mocker.patch.object(actor, "write")

        actor.state.set_status(GuiderStatus.EXPOSING)
        write.assert_called_once_with("i", message={"guider_status": "0x2"})

        # Do not report if there are no changes or if asked not to.
        actor.state.set_status(GuiderStatus.EXPOSING)
        actor.state.set_status(GuiderStatus.IDLE, report=False)
        write.assert_called_once()

    async def test_invalid_mode(self, actor):
        actor.state.set_status(GuiderStatus.EXPOSING, mode="bad")
        assert actor.state.status == GuiderStatus.IDLE

    def test_names(self):
        status = GuiderStatus.EXPOSING | GuiderStatus.PROCESSING

        assert status.get_names() == ["EXPOSING", "PROCESSING"]
        assert repr(GuiderStatus.IDLE) == "IDLE"

    async def test_fliswarm(self, actor):
        async def update(name, value):
            key: Any = SimpleNamespace(name=name, value=value)
            await actor._process_fliswarm_status({}, key)

        await update("exposure_state", ["gfa1", "", "integrating", 1])
        await update("status", ["gfa1", *[""] * 15, "-9.5"])
        await update("status", ["gfa2", *[""] * 15, "-8.5"])
        await update("other", [])

        cameras = actor.state.camera_state
        assert cameras["gfa1"].status == CameraStatus.EXPOSURE_INTEGRATING
        assert cameras["gfa1"].temperature == -9.5
        assert cameras["gfa2"].temperature == -8.5

    @pytest.mark.parametrize(
        "state,expected",
        [
            ([], (False, -999)),
            (["IDLE"], (False, -999)),
            (["INTEGRATING"], (True, 101)),
        ],
    )
    async def test_boss(self, actor, state, expected):
        actor.models["boss"] = {
            "exposureState": SimpleNamespace(value=state),
            "exposureId": SimpleNamespace(value=["100"]),
        }

        # The keyword has the last exposure completed.
        assert actor._process_boss_status() == expected

    @pytest.mark.parametrize("observatory", ["LCO"], indirect=True)
    async def test_yao(self, actor):
        actor.models["yao"] = {
            "sp2_status_names": SimpleNamespace(value=["ACTIVE", "EXPOSING"]),
            "next_exposure_no": SimpleNamespace(value=["100"]),
        }

        assert actor._process_boss_status() == (True, 100)

    async def test_relative_schema(self, tmp_path, mocker):
        mocker.patch("clu.legacy.actor.TronConnection")
        schema = os.path.join(os.path.dirname(cherno.__file__), "etc/schema.json")

        for path in ["etc/schema.json", schema]:
            actor = ChernoActor(
                "cherno",
                "localhost",
                9999,
                tron_host="localhost",
                tron_port=9998,
                log_dir=tmp_path,
                schema=path,
            )
            assert actor.model is not None
            assert "guide_rms" in actor.model.schema["properties"]


class TestConfig:
    async def test_get(self, run):
        for key in ["pixel_scale", "guider.cpulimit", "cameras.focus_offset.gfa1"]:
            command = await run(f"config get {key}")
            value = config
            for part in key.split("."):
                value = value[part]
            assert f"{key}={value}" in get_text(command)

        assert "gfa1, gfa2" in get_text(await run("config get cameras.enabled"))

    @pytest.mark.parametrize("key", ["bad", "guider.bad", "pixel_scale.bad", "guider"])
    async def test_get_fails(self, run, key: str):
        await run(f"config get {key}", succeeds=False)

    @pytest.mark.parametrize(
        "args,expected",
        [
            ("20", 20),
            ("2.5", 2.5),
            ("True", True),
            ("--cast int 20", 20),
            ("--cast float 20", 20.0),
            ("--cast str 20", "20"),
            ("--cast bool 1", True),
            pytest.param(
                "--cast bool False",
                False,
                marks=pytest.mark.xfail(
                    strict=True, reason='#33: bool("False") is True.'
                ),
            ),
            pytest.param(
                "--cast list gfa1,gfa2",
                ["gfa1", "gfa2"],
                marks=pytest.mark.xfail(
                    strict=True,
                    reason="#33: The string is converted to a list of characters.",
                ),
            ),
        ],
    )
    async def test_set(self, run, args: str, expected):
        await run(f"config set guider.cpulimit {args}")

        assert config["guider"]["cpulimit"] == expected
        assert type(config["guider"]["cpulimit"]) is type(expected)

    async def test_set_default(self, run):
        original = config["guider"]["cpulimit"]

        await run("config set guider.cpulimit 99")
        await run("config set guider.cpulimit")

        assert config["guider"]["cpulimit"] == original

    @pytest.mark.parametrize(
        "args",
        [
            "bad 1",
            "guider.bad 1",
            "pixel_scale.bad 1",
            "observatory 1",
            "pixel_scale (",
        ],
    )
    async def test_set_fails(self, run, args: str):
        await run(f"config set {args}", succeeds=False)

    async def test_list(self, run):
        text = get_text(await run("config list"))
        assert "pixel_scale" in text and "guide_loop.ra.pid.k" in text

        text = get_text(await run("config list guide_loop.ra"))
        assert "guide_loop.ra.pid.k" in text and "pixel_scale" not in text

        await run("config list pixel_scale", succeeds=False)

    @pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
    async def test_reset(self, run, observatory: str):
        original = config["pixel_scale"]

        await run("config set pixel_scale 99")
        await run("config reset")

        assert config["pixel_scale"] == original
        assert config["observatory"] == observatory

    def test_set_observatory(self):
        """The same dictionary is updated so that all the modules see the changes."""

        id_ = id(config)

        set_observatory("lco")
        assert config["observatory"] == "LCO"
        assert config["pixel_scale"] == 0.146
        assert os.environ["OBSERVATORY"] == "LCO"
        assert id(config) == id(cherno.config) == id_

        with pytest.warns(UserWarning, match="Defaulting to APO"):
            set_observatory(None)
        assert config["pixel_scale"] == 0.216


class TestSet:
    async def test_exposure_time(self, actor, run):
        await run("set exposure-time 5")
        assert actor.state.exposure_time == 5.0

    async def test_axes(self, actor, run):
        await run("set axes ra dec")
        assert actor.state.enabled_axes == ["ra", "dec"]

        await run("set axes off")
        assert actor.state.enabled_axes == []

    @pytest.mark.parametrize("term,attr", [("k", "Kp"), ("ti", "Ki"), ("td", "Kd")])
    async def test_pid(self, actor, run, term: str, attr: str):
        """The PID coefficients change for the current and future guide loops."""

        guider = SimpleNamespace(pids=AxesPID(actor))
        actor.state._guider_obj = guider

        command = await run(f"set pid rot {term} 0.123")

        assert 0.123 in command.replies.get("pid_rot")
        assert actor.state.guide_loop["rot"]["pid"][term] == 0.123
        assert getattr(guider.pids.rot, attr) == 0.123
        assert getattr(AxesPID(actor).rot, attr) == 0.123

    async def test_odds(self, actor, run):
        await run("set odds 7")
        assert actor.state.astrometry_net_odds == 7

    async def test_cameras(self, actor, run):
        await run("set cameras gfa1 gfa2")
        assert actor.state.enabled_cameras == ["gfa1", "gfa2"]

        await run("set cameras guide gfa1")
        assert actor.state.guide_cameras == ["gfa1"]

        await run("set cameras focus gfa3 gfa4")
        assert actor.state.focus_cameras == ["gfa3", "gfa4"]

    @pytest.mark.xfail(
        strict=True,
        reason='#32: "set cameras guide gfa1" sets enabled_cameras to [guide, gfa1].',
    )
    @pytest.mark.parametrize("group", ["guide", "focus"])
    async def test_cameras_group_keeps_enabled(self, actor, run, group: str):
        enabled = actor.state.enabled_cameras.copy()
        await run(f"set cameras {group} gfa1")

        assert actor.state.enabled_cameras == enabled

    @pytest.mark.parametrize(
        "args",
        [
            "",
            "bad 1",
            "exposure-time",
            "pid ra k",
            "pid bad k 1",
            "pid ra bad 1",
            "cameras",
            "cameras guide",
            "cameras focus",
            "odds",
            "odds 0",
            "odds 11",
        ],
    )
    async def test_fails(self, run, args: str):
        await run(f"set {args}", succeeds=False)


class TestOffset:
    async def test_offset(self, actor, run):
        command = await run("offset 1 -2 3")

        assert actor.state.offset == (1.0, -2.0, 3.0)
        assert command.replies.get("offset") == [1.0, -2.0, 3.0]

    async def test_no_pa(self, actor, run):
        await run("offset 1 2")
        assert actor.state.offset == (1.0, 2.0, 0.0)

    async def test_clear(self, actor, run):
        actor.state.offset = (1.0, 2.0, 3.0)
        await run("offset")
        assert actor.state.offset == (0.0, 0.0, 0.0)

    async def test_only_ra(self, actor, run):
        await run("offset 1", succeeds=False)
        assert actor.state.offset == (0.0, 0.0, 0.0)

    async def test_reset_pid(self, actor, run):
        pids = AxesPID(actor)
        pids.ra(1.0, dt=100)
        actor.state._guider_obj = SimpleNamespace(pids=pids)

        await run("offset 1 2")
        assert pids.ra.components[1] != 0

        await run("offset 1 2 --reset")
        assert pids.ra.components == (0, 0, 0)


class TestStop:
    async def test_idle(self, actor, run):
        assert "idle" in get_text(await run("stop"))
        assert actor.state.status == GuiderStatus.IDLE

    async def test_stop(self, actor, run):
        actor.state.set_status(GuiderStatus.EXPOSING)
        await run("stop")
        assert actor.state.status == GuiderStatus.EXPOSING | GuiderStatus.STOPPING


class TestGetScale:
    """The scale is used by jaeger to correct the configurations."""

    @staticmethod
    def get_history(scale: float, n_points: int = 20, age: float = 0):
        now = time.time()
        return [(now - age - ii - 1, scale) for ii in range(n_points)]

    async def test_outliers(self, actor, run):
        actor.state.scale_history = self.get_history(1.0001)
        actor.state.scale_history += self.get_history(1.1, 1, age=30)

        replies = (await run("get-scale")).replies
        assert replies.get("scale_median") == pytest.approx(1.0001)

    async def test_no_outliers(self, actor, run):
        actor.state.scale_history = self.get_history(1.0001)

        replies = (await run("get-scale")).replies
        assert replies.get("scale_median") == pytest.approx(1.0001)

    async def test_prefers_recent(self, actor, run):
        actor.state.scale_history = self.get_history(1.001, age=1000)
        actor.state.scale_history += self.get_history(1.0001)

        replies = (await run("get-scale")).replies
        assert replies.get("scale_median") == pytest.approx(1.0001)

    @pytest.mark.parametrize(
        "scale,n_points,age",
        [(1.0, 0, 0), (1.0, 5, 0), (1.0, 20, 2000), (1.01, 20, 0), (0.99, 20, 0)],
        ids=["empty", "few-points", "old", "large", "small"],
    )
    async def test_undefined(self, actor, run, scale, n_points, age):
        actor.state.scale_history = self.get_history(scale, n_points, age)

        replies = (await run("get-scale")).replies
        assert replies.get("scale_median") == -999.0

    async def test_options(self, actor, run):
        actor.state.scale_history = self.get_history(1.0001, 5, age=2000)

        replies = (await run("get-scale --max-age 3000 --min-points 4")).replies
        assert replies.get("scale_median") == pytest.approx(1.0001)
