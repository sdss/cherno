#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: conftest.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import os
import pathlib
from collections import defaultdict


# These need to be set before importing cherno.
os.environ["OBSERVATORY"] = "APO"
os.environ["MPLBACKEND"] = "agg"

# Use a single thread for linear algebra. Otherwise the pytest-xdist workers compete for
# the CPU and the tests take twice as long.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy
import pandas
import pytest
from astropy.io import fits

import clu.legacy.actor
from clu import Command
from clu.testing import setup_test_actor
from coordio import calibration

import cherno
import cherno.guider
from cherno import set_observatory
from cherno.actor import ChernoActor
from cherno.guider import Guider
from cherno.maskbits import GuiderStatus

from .simulation import CAMERAS, FakeAstrometryNet, SimulatedField


@pytest.fixture(autouse=True)
def restore_config():
    """Restores the configuration, which is global, after each test."""

    yield

    # Do not use copies of the configuration. The Configuration object grows each time
    # it is copied and that makes the tests progressively slower.
    set_observatory("APO")


@pytest.fixture()
def observatory(request):
    """Loads the configuration for an observatory.

    Defaults to APO. To change it parametrize ``observatory`` with ``indirect=True``.

    """

    observatory = getattr(request, "param", "APO")
    if observatory != "APO":
        set_observatory(observatory)

    return observatory


@pytest.fixture()
async def actor(observatory: str, tmp_path: pathlib.Path, mocker):
    """A `.ChernoActor` with mocked client and Tron connections."""

    tron = mocker.patch.object(clu.legacy.actor, "TronConnection").return_value
    tron.models = defaultdict(mocker.MagicMock)

    actor_config = {**cherno.config["actor"], "log_dir": str(tmp_path / "logs")}

    yield await setup_test_actor(ChernoActor.from_config({"actor": actor_config}))


@pytest.fixture()
def command(actor, mocker, monkeypatch):
    """A running command. The commands sent to other actors always succeed."""

    command = Command("", actor=actor)
    command.set_status("RUNNING")

    send_command = mocker.AsyncMock()
    send_command.return_value.status.did_fail = False

    # mocker.patch.object() does not work with commands in Python 3.11 and older.
    monkeypatch.setattr(command, "send_command", send_command)

    # The guider only corrects while it is not idle.
    actor.state.set_status(GuiderStatus.EXPOSING)
    actor._process_boss_status = lambda: (False, -999)

    yield command

    # The actor replaces a keyword with an error if it does not match the schema.
    for reply in command.replies:
        assert "Failed validating" not in str(reply.message.get("error", ""))


@pytest.fixture()
def calibs(observatory: str, tmp_path: pathlib.Path):
    """Creates calibration files that do not modify the data."""

    for name, value in [("bias", 0.0), ("dark", 0.0), ("flat", 1.0)]:
        path = tmp_path / f"{name}.fits"
        fits.PrimaryHDU(numpy.full((2048, 2048), value, dtype="f4")).writeto(path)
        for camera in CAMERAS:
            cherno.config["calib"][f"gfa{camera}"][name] = str(path)


@pytest.fixture()
def simulate(observatory: str, tmp_path: pathlib.Path, mocker):
    """Returns a function to create a `.SimulatedField`.

    The queries to the Gaia database will return the stars in the simulated field.

    """

    if observatory not in calibration.gfaCoords.index.get_level_values(0):
        pytest.skip(f"$WOKCALIB_DIR does not include calibrations for {observatory}.")

    def _simulate(**kwargs):
        field = SimulatedField(tmp_path, observatory=observatory, **kwargs)
        mocker.patch.object(pandas, "read_sql", side_effect=field.read_sql)

        return field

    return _simulate


@pytest.fixture()
def get_guider(observatory: str, command, mocker):
    """Returns a function to create a `.Guider` for a simulated field.

    The guider does not extract the images or run astrometry.net. Instead it uses the
    true positions of the stars and WCS.

    """

    async def run_in_executor(fn, *args, executor=None, timeout=None, **kwargs):
        return fn(*args, **kwargs)

    guiders: list[Guider] = []

    def _get_guider(field: SimulatedField, **kwargs):
        # The simulated extractor does not need to run in a different process.
        mocker.patch.object(cherno.guider, "run_in_executor", new=run_in_executor)

        kwargs.setdefault("command", command)
        guider = Guider(
            observatory,
            astrometry=FakeAstrometryNet(field),  # ty: ignore[invalid-argument-type]
            **kwargs,
        )
        mocker.patch.object(guider.extractor, "process", side_effect=field.extract)
        guiders.append(guider)

        return guider

    yield _get_guider

    for guider in guiders:
        guider.write_executor.shutdown()
