#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_astrometry.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the wrapper for astrometry.net, using a script instead of solve-field."""

from __future__ import annotations

import asyncio
import os
import pathlib
import time

import pytest

from cherno.astrometry import AstrometryNet
from cherno.exceptions import ChernoError


# If the file is called "slow" starts another process, as solve-field does, and waits.
SOLVE_FIELD = """#!/bin/sh
for last; do :; done
echo "args: $@"
echo "an error" >&2
case "$last" in
    *slow)
        sleep 1000 &
        echo "$$ $!" > "$last.tmp"
        mv "$last.tmp" "$last.pids"
        wait
        ;;
esac
"""


@pytest.fixture()
def astrometry(tmp_path: pathlib.Path, monkeypatch):
    script = tmp_path / "bin" / "solve-field"
    script.parent.mkdir()
    script.write_text(SOLVE_FIELD)
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}:{os.environ['PATH']}")

    return AstrometryNet(width=2048, cpulimit=15)


async def get_pids(path: pathlib.Path):
    """Returns the PIDs of the script and its child once they are running."""

    pids_path = path.with_suffix(".pids")
    for _ in range(100):
        if pids_path.exists():
            return [int(pid) for pid in pids_path.read_text().split()]
        await asyncio.sleep(0.1)

    pytest.fail("The process did not start.")


async def check_killed(pids: list[int]):
    for _ in range(50):
        if not any(is_running(pid) for pid in pids):
            return
        await asyncio.sleep(0.1)

    pytest.fail("Some processes are still running.")


def is_running(pid: int):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("shell", [True, False])
async def test_run_async(astrometry, tmp_path: pathlib.Path, shell: bool):
    stdout = tmp_path / "file.stdout"
    stderr = tmp_path / "file.stderr"

    result = await astrometry.run_async(
        tmp_path / "file",
        shell=shell,
        stdout=stdout,
        stderr=stderr,
        timeout=30,
        ra=10.5,
    )

    assert result.process.returncode == 0
    assert 0 < result.elapsed < 30

    # The timeout is not passed to solve-field.
    command, output = stdout.read_text().splitlines()
    options = "--width 2048 --ra 10.5 --overwrite --cpulimit 15"
    assert command == f"{astrometry.solve_field_cmd} {options} {tmp_path / 'file'}"
    assert output == f"args: {options} {tmp_path / 'file'}"
    assert stderr.read_text() == "an error\n"


async def test_run_async_no_output(astrometry, tmp_path: pathlib.Path):
    await astrometry.run_async([tmp_path / "file"])

    assert [path.name for path in tmp_path.iterdir()] == ["bin"]


async def test_timeout(astrometry, tmp_path: pathlib.Path):
    """The process and its children are killed after the timeout."""

    path = tmp_path / "slow"
    task = asyncio.create_task(astrometry.run_async([path], timeout=2))
    pids = await get_pids(path)

    start = time.time()
    with pytest.raises(ChernoError, match="solve-field timed out after 2 seconds"):
        await task

    assert time.time() - start < 10
    await check_killed(pids)


async def test_cancel(astrometry, tmp_path: pathlib.Path):
    """The process and its children are killed if the command is cancelled."""

    path = tmp_path / "slow"
    task = asyncio.create_task(astrometry.run_async([path]))
    pids = await get_pids(path)
    assert all(is_running(pid) for pid in pids)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await check_killed(pids)
