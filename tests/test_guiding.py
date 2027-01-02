#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_guiding.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the full guide loop, from the images to the corrections."""

from __future__ import annotations

import asyncio
import os
import re
import socket
import time
from functools import partial
from unittest.mock import patch

from typing import Any, Callable

import numpy
import pandas
import polars
import polars.testing
import pytest
from sqlalchemy.exc import OperationalError

import cherno.guider
from cherno import config
from cherno.exceptions import ChernoError
from cherno.guider import Guider
from cherno.utils import run_in_executor

from .simulation import CAMERAS, FakeAstrometryNet, SimulatedField


BOTH = pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)


@BOTH
async def test_images_to_correction(
    observatory: str,
    command,
    calibs,
    simulate,
    mocker,
):
    """Extracts the images, cross-matches with Gaia, fits, and applies a correction."""

    async def run_in_executor(fn, *args, executor=None, timeout=None, **kwargs):
        return fn(*args, **kwargs)

    mocker.patch.object(cherno.guider, "run_in_executor", new=run_in_executor)

    field = simulate(ra_error=0.5, dec_error=-0.6, best_focus=50)
    images = field.write_images()

    astrometry: Any = FakeAstrometryNet(field)
    guider = Guider(observatory, command=command, astrometry=astrometry)
    solution = await guider.process(
        command,
        images,
        use_astrometry_net=False,
        full_correction=True,
        write_proc=False,
        fit_focus=config["guider"]["fit_focus"],
    )

    assert astrometry.calls == []

    assert solution.valid_solution
    assert solution.n_solved == len(CAMERAS)
    assert solution.rms == pytest.approx(numpy.hypot(0.5, 0.6), abs=0.1)
    assert solution.delta_ra == pytest.approx(0.5, abs=0.05)
    assert solution.delta_dec == pytest.approx(-0.6, abs=0.05)
    assert solution.delta_rot == pytest.approx(0, abs=2)
    assert solution.correction_applied[0:2] == pytest.approx([-0.5, 0.6], abs=0.05)

    for guide_data in solution.guide_data:
        fwhm = field.get_fwhm(guide_data.camera_id)
        assert guide_data.solve_method == "coordio"
        assert guide_data.e_data.nvalid == field.n_stars
        assert guide_data.e_data.fwhm_median == pytest.approx(fwhm, rel=0.1)

    assert solution.focus_r2 > 0.9
    delta_focus = -50 / config["focus_sensitivity"]
    assert solution.delta_focus == pytest.approx(delta_focus, abs=2)


@BOTH
@pytest.mark.parametrize(
    "errors",
    [
        {},
        {"ra_error": 0.7},
        {"dec_error": -0.8},
        {"ra_error": 0.7, "pa": 90.0},
        {"dec_error": -0.8, "pa": 90.0},
        {"rot_error": 40.0},
        {"scale_error": 1.0002},
        {"ra_error": -5.0, "dec_error": 3.0, "rot_error": -100.0},
    ],
    ids=lambda errors: ",".join(f"{kk}={vv}" for kk, vv in errors.items()) or "none",
)
async def test_measured_offsets(command, simulate, get_guider, errors):
    """The guider measures the errors that were introduced in the pointing."""

    field = simulate(**errors)
    images = field.write_images(simulate_data=False)

    guider = get_guider(field)
    solution = await guider.process(command, images, correct=False, write_proc=False)

    assert solution.valid_solution
    assert solution.fit_mode == "full"

    # In arcsec. Tolerances are 2% or 0.02 arcsec for RA/Dec, and 3 arcsec for the PA.
    ra_error = errors.get("ra_error", 0.0)
    dec_error = errors.get("dec_error", 0.0)
    assert solution.delta_ra == pytest.approx(ra_error, abs=0.02, rel=0.02)
    assert solution.delta_dec == pytest.approx(dec_error, abs=0.02, rel=0.02)
    assert solution.delta_rot == pytest.approx(errors.get("rot_error", 0.0), abs=3)
    assert solution.delta_scale == pytest.approx(field.focal_scale, abs=1e-5)

    # Nothing was corrected
    assert solution.correction_applied == [0.0, 0.0, 0.0, 0.0, 0.0]
    command.send_command.assert_not_called()


@BOTH
@pytest.mark.parametrize(
    "errors",
    [
        {},
        {"ra_error": 0.7, "dec_error": -0.8},
        {"rot_error": 40.0},
        {"scale_error": 1.0002},
    ],
    ids=lambda errors: ",".join(errors) or "none",
)
async def test_measured_offsets_guider_fitter(simulate, get_guider, errors):
    """As above but using ``GuiderFitter``, used when few cameras solve."""

    field = simulate(**errors)
    guider = get_guider(field)

    images = field.write_images(simulate_data=False)
    guide_data = [await guider._astrometry_one(field.extract(im)) for im in images]

    result = await guider.fit(guide_data, list(config["default_offset"]))

    assert result
    assert sorted(result.cameras) == list(CAMERAS)
    assert result.delta_ra == pytest.approx(errors.get("ra_error", 0.0), abs=0.03)
    assert result.delta_dec == pytest.approx(errors.get("dec_error", 0.0), abs=0.03)
    assert result.delta_rot == pytest.approx(errors.get("rot_error", 0.0), abs=3)

    assert result.delta_scale == pytest.approx(field.focal_scale, abs=1e-5)


@BOTH
async def test_user_offset(command, simulate, get_guider, actor):
    """The guider reports how far it is from the position with the offset applied."""

    actor.state.offset = (1.0, -2.0, 0.0)

    field = simulate()
    images = field.write_images(simulate_data=False)

    solution = await get_guider(field).process(
        command,
        images,
        correct=False,
        write_proc=False,
    )

    assert solution.delta_ra == pytest.approx(1.0, abs=0.05)
    assert solution.delta_dec == pytest.approx(-2.0, abs=0.05)


@BOTH
@pytest.mark.parametrize("best_focus", [-600.0, 200.0, 600.0])
async def test_fixed_curvature_focus(command, simulate, get_guider, actor, best_focus):
    """Measures the focus with a known curvature and moves M2 in the right direction."""

    config["guider"]["focus_fit_method"] = "fixed_curvature"
    actor.state.enabled_axes = ["focus"]

    field = simulate(best_focus=best_focus, focus_blur=config["focus_blur"])
    images = field.write_images(simulate_data=False)

    solution = await get_guider(field).process(command, images, write_proc=False)

    # Movement of M2 that places the best focus at zero offset.
    expected = best_focus / config["focus_sensitivity"]
    gain = config["guide_loop"]["focus"]["pid"]["k"]

    assert solution.focus_r2 == pytest.approx(1, abs=0.01)
    assert solution.fwhm_fit == pytest.approx(field.fwhm, abs=0.01)
    assert solution.delta_focus == pytest.approx(-expected, abs=0.2)

    # The correction moves M2 to the best focus at the fibres, not at the GFAs.
    # Corrections smaller than the minimum are not applied.
    correction = (expected + config["focus_zero_point"]) * gain
    if abs(correction) < config["guide_loop"]["focus"]["min_correction"]:
        correction = 0.0
    assert solution.correction_applied[4] == pytest.approx(correction, abs=0.2)


@BOTH
@pytest.mark.parametrize("method", ["parabola", "fixed_curvature"])
@pytest.mark.parametrize("zero_point", [None, 0.0, -60.0, 60.0])
@pytest.mark.parametrize("start", [-120.0, 0.0, 120.0])
async def test_focus_zero_point(
    command, simulate, get_guider, actor, method: str, zero_point: float | None, start
):
    """The focus converges to the zero point from both sides.

    ``start`` is the initial position of M2 relative to the best focus of the GFAs.

    """

    config["guider"]["focus_fit_method"] = method
    if zero_point is None:
        zero_point = config["focus_zero_point"]
    else:
        config["focus_zero_point"] = zero_point
    actor.state.enabled_axes = ["focus"]

    sensitivity = config["focus_sensitivity"]
    focus = config["guide_loop"]["focus"]
    max_error = focus["min_correction"] / focus["pid"]["k"]

    # Only the fixed curvature method needs a simulation with a realistic blur.
    blur = {"focus_blur": config["focus_blur"]} if method == "fixed_curvature" else {}
    field = simulate(best_focus=-start * sensitivity, **blur)
    guider = get_guider(field)

    m2 = start
    for exposure_no in range(1, 11):
        images = field.write_images(exposure_no, simulate_data=False)
        solution = await guider.process(command, images, write_proc=False)

        # The measured value is always relative to the GFAs.
        assert solution.delta_focus == pytest.approx(m2, abs=0.2)

        correction = solution.correction_applied[4]
        error = m2 - zero_point
        if abs(error) > max_error + 1:
            assert correction * error < 0
        elif abs(error) < max_error - 1:
            assert correction == 0

        m2 += correction
        field.best_focus = -m2 * sensitivity

    assert abs(m2 - zero_point) <= max_error + 1


class Telescope:
    """Applies the corrections commanded by the guider to a simulated field."""

    def __init__(self, field):
        self.field = field

    def apply(self, actor: str, command_string: str):
        num = r"([-+\d.e]+)"

        if actor == "lcotcc":
            pattern = rf"guideoffset {num},{num},{num},{num}"
            ra, dec, rot = self.parse(pattern, command_string)[:3]
        elif command_string.startswith("offset arc"):
            pattern = rf"offset arc {num}, {num} /computed"
            (ra, dec), rot = self.parse(pattern, command_string), 0.0
        elif command_string.startswith("offset guide"):
            pattern = rf"offset guide 0.0, 0.0, {num} /computed"
            ra, dec, rot = 0.0, 0.0, self.parse(pattern, command_string)[0]
        else:
            assert re.fullmatch(rf"set focus={num} /incremental", command_string)
            return

        self.field.move(ra=ra * 3600, dec=dec * 3600, rot=rot * 3600)

    @staticmethod
    def parse(pattern: str, command_string: str):
        match = re.match(pattern, command_string)
        assert match, command_string

        return tuple(map(float, match.groups()))


@BOTH
async def test_closed_loop(command, simulate, get_guider):
    """The corrections converge to the nominal pointing."""

    # Start with errors that are larger than the minimum correction for the rotator.
    field = simulate(ra_error=3.0, dec_error=-2.0, rot_error=60.0)
    telescope = Telescope(field)
    guider = get_guider(field)

    # The integral term depends on the time between exposures. Use one second instead of
    # the actual time, which depends on how fast the computer is.
    exposure_no = 0
    for pid in (guider.pids.ra, guider.pids.dec, guider.pids.rot):
        pid.time_fn = lambda: float(exposure_no)
        pid.reset()

    methods = []
    rms = []
    for exposure_no in range(1, 9):
        images = field.write_images(exposure_no, simulate_data=False)

        command.send_command.reset_mock()
        solution = await guider.process(
            command,
            images,
            write_proc=False,
            fit_focus=False,
        )
        assert solution.valid_solution

        methods.append(solution.guide_data[0].solve_method)
        rms.append(solution.rms)

        for call in command.send_command.call_args_list:
            telescope.apply(*call.args)

    assert abs(field.ra_error) < 0.1
    assert abs(field.dec_error) < 0.1
    assert abs(field.rot_error) < 15

    assert rms[-1] < 0.3
    assert rms[-1] < rms[0]

    # Once it converges the guider reuses the previous solution.
    assert methods[0] == "coordio"
    assert methods[-1] == "coordio-fast"


async def test_fast_solution_lost(command, simulate, get_guider):
    """If the telescope jumps the guider reverts to the slow solution."""

    field = simulate(ra_error=0.2)
    guider = get_guider(field)

    images = field.write_images(1, simulate_data=False)
    await guider.process(command, images, correct=False, write_proc=False)
    assert guider.solve_pointing is not None

    field.move(ra=2.3)

    images = field.write_images(2, simulate_data=False)
    solution = await guider.process(command, images, correct=False, write_proc=False)

    assert solution.guide_data[0].solve_method == "coordio"
    assert solution.delta_ra == pytest.approx(2.5, abs=0.1)


@BOTH
@pytest.mark.parametrize("remove", [True, False])
async def test_fast_solution_guide_cameras(
    observatory: str,
    actor,
    command,
    simulate,
    get_guider,
    remove: bool,
):
    """Changing the guide cameras has effect when the guider has converged."""

    all_cameras = [f"gfa{camera}" for camera in CAMERAS]
    cameras = [all_cameras, all_cameras[:-1]]
    if not remove:
        cameras.reverse()

    field = simulate(ra_error=0.2)
    guider = get_guider(field)

    async def process(exposure_no: int):
        images = field.write_images(exposure_no, simulate_data=False)
        solution = await guider.process(
            command,
            images,
            correct=False,
            write_proc=False,
        )
        assert solution.delta_ra == pytest.approx(0.2, abs=0.05)
        assert solution.guider_fit is not None

        used = [f"gfa{camera}" for camera in sorted(solution.guider_fit.cameras)]
        return solution.guide_data[0].solve_method, used

    actor.state.guide_cameras = cameras[0]
    assert await process(1) == ("coordio", cameras[0])
    assert await process(2) == ("coordio-fast", cameras[0])

    # The first exposure after the change needs a new solution.
    actor.state.guide_cameras = cameras[1]
    assert await process(3) == ("coordio", cameras[1])
    assert await process(4) == ("coordio-fast", cameras[1])

    # The order does not matter.
    actor.state.guide_cameras = cameras[1][::-1]
    assert await process(5) == ("coordio-fast", cameras[1])


async def test_fast_solution_camera_without_sources(command, simulate, get_guider):
    """A guide camera without detections does not prevent the fast solution."""

    field = simulate(ra_error=0.2)
    guider = get_guider(field)
    extract = guider.extractor.process.side_effect

    def extract_no_sources(image, **kwargs):
        data = extract(image, **kwargs)
        if data.camera == "gfa6":
            data.regions = data.regions.clear()
            data.nregions = data.nvalid = 0
        return data

    guider.extractor.process.side_effect = extract_no_sources

    methods = []
    for exposure_no in [1, 2]:
        images = field.write_images(exposure_no, simulate_data=False)
        solution = await guider.process(
            command,
            images,
            correct=False,
            write_proc=False,
        )
        assert sorted(solution.guider_fit.cameras) == [1, 2, 3, 4, 5]
        methods.append(solution.guide_data[0].solve_method)

    assert methods == ["coordio", "coordio-fast"]


def displace_camera(field: SimulatedField, camera: int, offset: float):
    """Displaces a camera in the focal plane with respect to the others, in arcsec."""

    pixels = offset / config["pixel_scale"]
    field.stars[camera] = field.stars[camera].with_columns(y=polars.col("y") + pixels)


@BOTH
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("camera", [1, 6])
async def test_reject_camera(
    observatory: str,
    command,
    simulate,
    get_guider,
    camera: int,
    enabled: bool,
):
    """A camera that does not agree with the others is not used in any solution."""

    config["guider"]["camera_rejection"]["enabled"] = enabled

    field = simulate(ra_error=0.3, dec_error=-0.2)
    guider = get_guider(field)

    async def process(exposure_no: int):
        command.replies.clear()
        solution = await guider.process(
            command,
            field.write_images(exposure_no, simulate_data=False),
            correct=False,
            write_proc=False,
        )
        assert solution.valid_solution
        assert solution.guider_fit is not None

        # All the cameras have a WCS, including the one rejected.
        assert all(data.wcs is not None for data in solution.guide_data)

        cameras = sorted(solution.guider_fit.cameras)
        fit_rms = command.replies.get("fit_rms_camera")
        assert [cc for cc in CAMERAS if fit_rms[2 * cc]] == cameras

        warned = f"Refitting without camera {camera}" in str(
            [reply.message for reply in command.replies]
        )
        assert warned == (camera not in cameras)

        return solution, solution.guide_data[0].solve_method, cameras, fit_rms

    others = [cc for cc in CAMERAS if cc != camera]
    displace_camera(field, camera, 2)

    for exposure_no, method in [(1, "coordio"), (2, "coordio-fast")]:
        solution, solve_method, cameras, fit_rms = await process(exposure_no)
        assert solve_method == method

        error = numpy.hypot(solution.delta_ra - 0.3, solution.delta_dec + 0.2)
        if enabled:
            assert cameras == others
            assert error < 0.05
            assert abs(solution.delta_rot) < 1
            assert fit_rms[0] < 0.1
        else:
            assert cameras == list(CAMERAS)
            assert error > 0.15
            assert fit_rms[0] > 0.4

        # The RMS of the camera is reported even if it is not used. In that case it is
        # the actual offset.
        camera_rms = fit_rms[2 * camera - 1]
        assert camera_rms == (
            pytest.approx(2, abs=0.1) if enabled else pytest.approx(1.3, abs=0.2)
        )

    # When the camera agrees again it is used in the next exposure.
    displace_camera(field, camera, -2)
    solution, solve_method, cameras, _ = await process(3)

    assert solve_method == "coordio-fast"
    assert cameras == list(CAMERAS)
    assert solution.delta_ra == pytest.approx(0.3, abs=0.05)
    assert solution.delta_dec == pytest.approx(-0.2, abs=0.05)


async def test_reject_two_cameras(command, simulate, get_guider):
    """The cameras are rejected one at a time, until the others agree."""

    config["guider"]["camera_rejection"]["enabled"] = True

    field = simulate(ra_error=0.3)
    guider = get_guider(field)
    displace_camera(field, 2, 2.5)
    displace_camera(field, 5, 15)

    solution = await guider.process(
        command,
        field.write_images(1, simulate_data=False),
        correct=False,
        write_proc=False,
    )

    assert sorted(solution.guider_fit.cameras) == [1, 3, 4, 6]
    assert solution.delta_ra == pytest.approx(0.3, abs=0.05)
    assert solution.delta_dec == pytest.approx(0, abs=0.05)


@BOTH
async def test_reject_camera_processes(
    observatory: str,
    command,
    gaia_guider,
):
    """The full solution rejects cameras in another process, with the configuration."""

    config["guider"]["camera_rejection"]["enabled"] = True

    field, guider, pids = gaia_guider
    displace_camera(field, 4, 2)

    solution = await guider.process(
        command,
        field.write_images(simulate_data=False),
        correct=False,
        write_proc=False,
    )

    assert len(pids) == 1 and os.getpid() not in pids
    assert sorted(solution.guider_fit.cameras) == [1, 2, 3, 5, 6]


async def test_extraction_processes(command, calibs, simulate, mocker):
    """The images are extracted in other processes with the current configuration."""

    field = simulate()
    images = field.write_images()

    # calibs changes the configuration, so this also checks that the processes see it.
    # Without the correct calibration files the extraction would fail.
    config["cameras"]["focus_offset"]["gfa1"] = 1234

    astrometry: Any = FakeAstrometryNet(field)
    guider = Guider("APO", command=command, astrometry=astrometry)
    check = mocker.patch.object(guider, "try_rapid_solve", side_effect=ChernoError)

    with pytest.raises(ChernoError):
        await guider.process(command, images)

    check.assert_called_once()

    data = check.call_args.args[1]
    assert [dd.camera for dd in data] == [f"gfa{ii}" for ii in range(1, 7)]
    assert data[0].focus_offset == 1234

    local = guider.extractor.process(images[0])
    polars.testing.assert_frame_equal(data[0].regions, local.regions)


async def test_extraction_timeout(command, calibs, simulate):
    """If the extraction gets stuck the guider fails instead of hanging."""

    field = simulate()
    images = field.write_images()
    config["extraction"]["timeout"] = 0.001

    astrometry: Any = FakeAstrometryNet(field)
    guider = Guider("APO", command=command, astrometry=astrometry)

    with pytest.raises(ChernoError, match="timed out"):
        await guider.process(command, images)

    command.send_command.assert_not_called()


# These functions run in other processes so they need to be in the module.


def run_with_database(field: SimulatedField, fn: Callable[[], Any]):
    """Runs a function replacing the Gaia database with a simulated field."""

    # The process is reused by other tests, so the mock must be removed.
    with patch.object(pandas, "read_sql", new=field.read_sql):
        return os.getpid(), fn()


def run_forever(*args):
    time.sleep(1000)


@pytest.fixture()
def gaia_guider(command, get_guider, simulate, mocker):
    """A guider that runs the Gaia queries in other processes.

    Returns the simulated field, the guider, and the ID of the processes used.

    """

    field = simulate(ra_error=0.5, dec_error=-0.6)
    guider = get_guider(field)

    pids: list[int] = []

    async def run(fn, *args, executor=None, timeout=None, **kwargs):
        if fn == guider.extractor.process:
            return fn(*args, **kwargs)

        assert executor == "process" and timeout == 20
        pid, result = await run_in_executor(
            run_with_database,
            field,
            partial(fn, *args, **kwargs),
            executor=executor,
            timeout=timeout,
        )
        pids.append(pid)
        return result

    mocker.patch.object(cherno.guider, "run_in_executor", new=run)

    return field, guider, pids


@BOTH
@pytest.mark.parametrize("use_astrometry_net", [True, False])
async def test_gaia_processes(
    observatory: str,
    command,
    gaia_guider,
    get_guider,
    use_astrometry_net: bool,
):
    """The solution is the same if the queries run in other processes."""

    field, guider, pids = gaia_guider
    images = {ii: field.write_images(ii, simulate_data=False) for ii in [1, 2]}

    async def process(guider: Guider, exposure_no: int = 1):
        return await guider.process(
            command,
            images[exposure_no],
            use_astrometry_net=use_astrometry_net,
            correct=False,
            write_proc=False,
        )

    solution = await process(guider)

    assert solution.valid_solution
    assert len(pids) == (1 if use_astrometry_net else 7)
    assert os.getpid() not in pids

    # The object that comes from the other process is used for the next exposure.
    assert guider.solve_pointing is not None
    assert len(guider.solve_pointing.matchedSources) > 0
    n_pids = len(pids)
    assert (await process(guider, 2)).valid_solution
    assert len(pids) == n_pids

    # This guider runs everything in this process.
    expected = await process(get_guider(field))
    for name in ["delta_ra", "delta_dec", "delta_rot", "delta_scale", "rms"]:
        value = getattr(expected, name)
        assert getattr(solution, name) == pytest.approx(value, abs=1e-5)


@pytest.mark.parametrize("use_astrometry_net", [True, False])
async def test_gaia_timeout(command, get_guider, simulate, mocker, use_astrometry_net):
    """If the database does not reply the guider fails but the actor is not blocked."""

    field = simulate()
    guider = get_guider(field)

    async def run(fn, *args, executor=None, timeout=None, **kwargs):
        if fn == guider.extractor.process:
            return fn(*args, **kwargs)
        return await run_in_executor(run_forever, executor=executor, timeout=timeout)

    mocker.patch.object(cherno.guider, "run_in_executor", new=run)
    config["guider"]["gaia_timeout"] = 0.5

    task = asyncio.create_task(
        guider.process(
            command,
            field.write_images(simulate_data=False),
            use_astrometry_net=use_astrometry_net,
            write_proc=False,
        )
    )

    if use_astrometry_net:
        with pytest.raises(ChernoError, match="fitting the Gaia sources.+timed out"):
            await task
    else:
        # In this case it is a warning, and there is no solution.
        assert not (await task).valid_solution
        assert "timed out" in str([reply.message for reply in command.replies])

    assert guider.solve_pointing is None
    command.send_command.assert_not_called()


async def test_gaia_no_reply():
    """Tests the query with a server that accepts the connection but never replies."""

    # The system accepts the connections but nothing reads from them.
    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]

    max_lag = 0.0

    async def measure_lag():
        nonlocal max_lag
        while True:
            start = time.time()
            await asyncio.sleep(0.01)
            max_lag = max(max_lag, time.time() - start)

    url = f"postgresql://user@127.0.0.1:{port}/db"
    lag_task = asyncio.create_task(measure_lag())

    with pytest.raises(ChernoError, match="timed out"):
        await run_in_executor(
            cherno.guider._query_gaia,
            "SELECT 1",
            url,
            executor="process",
            timeout=5,
        )

    lag_task.cancel()
    server.close()

    assert max_lag < 2


async def test_gaia_no_connection():
    """Errors from the database can be sent to the main process."""

    with pytest.raises(OperationalError, match="refused"):
        await run_in_executor(
            cherno.guider._query_gaia,
            "SELECT 1",
            "postgresql://user@127.0.0.1:1/db",
            executor="process",
            timeout=30,
        )
