#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: astrometry.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import asyncio
import os
import pathlib
import signal
import time
from contextlib import suppress

import coordio.astrometry
from coordio.astrometry import TimedProcess

from cherno.exceptions import ChernoError


__all__ = ["AstrometryNet"]


def kill_process_group(process: asyncio.subprocess.Process):
    """Kills a process, started in a new session, and all its children."""

    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)


class AstrometryNet(coordio.astrometry.AstrometryNet):
    """A wrapper for ``solve-field`` that does not leave processes running.

    See ``coordio.astrometry.AstrometryNet`` for the parameters.

    """

    async def run_async(
        self,
        files,
        shell: bool = True,
        stdout=None,
        stderr=None,
        timeout: float | None = None,
        **kwargs,
    ) -> TimedProcess:
        """Runs astrometry.net asynchronously.

        If the task is cancelled, or after ``timeout`` seconds, ``solve-field`` and all
        the processes that it started are killed. In the latter case raises a
        `.ChernoError`. Note that this is different from the ``cpulimit`` option, which
        does not include the time that the process is waiting, for example for a disk.

        See ``coordio.astrometry.AstrometryNet.run_async`` for the other parameters.

        """

        options = self._options.copy()
        options.update(self._format_options(kwargs))

        if not isinstance(files, (tuple, list)):
            files = [files]

        args = self._build_command(list(map(str, files)), options=options)

        start_time = time.time()

        # With a new session the process and its children are in their own group.
        pipe = asyncio.subprocess.PIPE
        if shell:
            process = await asyncio.create_subprocess_shell(
                " ".join(args),
                stdout=pipe,
                stderr=pipe,
                start_new_session=True,
            )
        else:
            process = await asyncio.create_subprocess_exec(
                *args,
                stdout=pipe,
                stderr=pipe,
                start_new_session=True,
            )

        output = asyncio.create_task(process.communicate())

        try:
            done, _ = await asyncio.wait([output], timeout=timeout)
        except asyncio.CancelledError:
            kill_process_group(process)
            raise

        if not done:
            kill_process_group(process)

            # Normally immediate, but do not wait forever if it cannot be killed.
            await asyncio.wait([output], timeout=1)
            output.cancel()

            raise ChernoError(f"solve-field timed out after {timeout} seconds.")

        stdout_bytes, stderr_bytes = output.result()
        elapsed = time.time() - start_time

        if stdout:
            header = " ".join(args).encode() + b"\n"
            pathlib.Path(stdout).write_bytes(header + stdout_bytes)

        if stderr:
            pathlib.Path(stderr).write_bytes(stderr_bytes)

        return TimedProcess(process, elapsed)
