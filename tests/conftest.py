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
from copy import deepcopy


# These need to be set before importing cherno.
os.environ["OBSERVATORY"] = "APO"
os.environ["MPLBACKEND"] = "agg"

import pytest

import clu.legacy.actor
from clu.testing import setup_test_actor

import cherno
from cherno.actor import ChernoActor


@pytest.fixture(autouse=True)
def restore_config():
    """Restores the configuration, which is global, after each test."""

    original = deepcopy(cherno.config)

    yield

    cherno.config.clear()
    cherno.config.update(original)


@pytest.fixture()
async def actor(tmp_path: pathlib.Path, mocker):
    """A `.ChernoActor` with mocked client and Tron connections."""

    tron = mocker.patch.object(clu.legacy.actor, "TronConnection").return_value
    tron.models = defaultdict(mocker.MagicMock)

    actor_config = deepcopy(cherno.config["actor"])
    actor_config["log_dir"] = str(tmp_path / "logs")

    yield await setup_test_actor(ChernoActor.from_config({"actor": actor_config}))
