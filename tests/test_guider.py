#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_guider.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the individual steps in the guider."""

from __future__ import annotations

import asyncio
import os
import pathlib
from collections import deque
from functools import partial
from types import SimpleNamespace

from typing import Any

import numpy
import pandas
import polars
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import coordio.guide
from coordio import defaults

import cherno.guider
from cherno import config
from cherno.exceptions import ChernoError
from cherno.guider import (
    AstrometricSolution,
    AxesPID,
    _get_outlier_camera,
    get_focus_error,
    get_proc_data,
    get_proc_headers,
    write_proc_image,
)
from cherno.maskbits import GuiderStatus

from .simulation import CAMERAS


@pytest.fixture()
def field(simulate):
    return simulate(ra_error=0.5, dec_error=-0.4)


@pytest.fixture()
def guider(field, get_guider):
    return get_guider(field)


@pytest.fixture()
def process(command, field, guider):
    """Returns a function to process a set of images of the field."""

    async def _process(exposure_no: int = 1, **kwargs):
        kwargs.setdefault("write_proc", False)
        images = field.write_images(exposure_no, simulate_data=False)

        return await guider.process(command, images, **kwargs)

    return _process


def get_messages(command):
    """Returns the text of all the replies."""

    return [str(reply.message) for reply in command.replies]


def test_axes_pid(actor):
    actor.state.guide_loop["ra"]["pid"] = {"k": 0.5, "ti": 0.1, "td": 0.2}
    pids = AxesPID(actor)

    assert (pids.ra.Kp, pids.ra.Ki, pids.ra.Kd) == (0.5, 0.1, 0.2)
    assert pids.ra.setpoint == 0
    assert AxesPID().ra.Kp == config["guide_loop"]["ra"]["pid"]["k"]


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
@pytest.mark.parametrize("axis", ["ra", "dec"])
def test_pid_step_response(observatory: str, axis: str):
    """The default gains do not move the telescope far past the target (see #50)."""

    pid = getattr(AxesPID(), axis)

    offset = 1.0
    offsets = []
    for _ in range(30):
        # The PID returns the correction. The integral depends on the cycle time.
        offset += pid(offset, dt=40)
        offsets.append(offset)

    assert min(offsets) > -0.15
    assert max(numpy.abs(offsets[1:])) < 0.15
    assert abs(offsets[-1]) < 0.02


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
@pytest.mark.parametrize("axis", ["ra", "dec"])
def test_pid_drift(observatory: str, axis: str):
    """The integral term removes the offset caused by a constant drift."""

    pid = getattr(AxesPID(), axis)

    offset = 0.0
    for _ in range(60):
        offset += 0.05 + pid(offset, dt=40)

    assert offset == pytest.approx(0, abs=0.005)


async def test_keywords(command, process):
    """Tests the keywords output by the guider while processing an exposure."""

    await process(exposure_no=7, full_correction=True)
    replies = command.replies

    fwhm = replies.get("fwhm_camera")
    assert fwhm[0:2] == ["gfa1", 7]

    solutions = [r.message for r in replies if "camera_solution" in r.message]
    assert len(solutions) == len(CAMERAS)

    camera, exp_no, solved, ra, dec, *_ = solutions[0]["camera_solution"]
    assert (camera, exp_no, solved) == ("gfa1", 7, True)
    assert abs(ra - 120) < 3 and abs(dec - 30) < 3

    exp_no, xrms, yrms, rms = replies.get("guide_rms")
    assert exp_no == 7
    assert rms == pytest.approx(numpy.hypot(xrms, yrms), abs=0.002)

    # Global RMS followed by the RMS for each camera and whether it was used.
    fit_rms = replies.get("fit_rms_camera")
    assert len(fit_rms) == 13
    assert fit_rms[2::2] == [True] * 6

    astrometry_fit = replies.get("astrometry_fit")
    assert astrometry_fit[0:2] == [7, 6]
    assert astrometry_fit[2:4] == pytest.approx([120, 30], abs=0.01)
    assert astrometry_fit[7:9] == pytest.approx([0.5, -0.4], abs=0.02)

    # Exposure number followed by camera, FWHM, and focus offset.
    focus_data = replies.get("focus_data")
    assert len(focus_data) == 1 + 3 * 6
    assert focus_data[0:2] == [7, 1]

    assert replies.get("focus_fit")[0] == 7
    assert replies.get("acquisition_valid") is True
    assert replies.get("did_correct") is True
    correction = replies.get("correction_applied")
    assert correction[0:2] == pytest.approx([-0.5, 0.4], abs=0.02)


async def test_camera_rotation(process):
    """The rotation of the cameras matches the values in the configuration."""

    solution = await process(correct=False)

    # The rotation is reported relative to the expected one for the camera. It is not
    # exactly zero because the direction of North changes across the field.
    for guide_data in solution.guide_data:
        assert abs(guide_data.rotation) < 2
        assert (guide_data.xrot - guide_data.yrot) % 360 == pytest.approx(90, abs=1)


async def test_history(actor, process):
    await process(correct=False)

    assert len(actor.state.rms_history) == 1
    assert actor.state.rms_history[0] == pytest.approx(0.64, abs=0.03)

    ((_, scale),) = actor.state.scale_history
    assert scale == pytest.approx(0.9998082, abs=1e-5)


async def test_large_fwhm_not_in_scale_history(actor, field, process):
    field.fwhm = 3.0
    await process(correct=False)

    assert len(actor.state.scale_history) == 0


async def test_astrometry_net_options(actor, field, guider, process, monkeypatch):
    # The guider uses the current time. Use the time of the simulated images because the
    # refraction changes the coordinates by up to 0.2 degrees during the day.
    gfa_to_radec = partial(cherno.guider.gfa_to_radec, obstime=field.obstime.jd)
    monkeypatch.setattr(cherno.guider, "gfa_to_radec", gfa_to_radec)

    actor.state.astrometry_net_odds = 8
    await process(correct=False)

    calls = guider.astrometry.calls
    assert len(calls) == len(CAMERAS)
    assert calls[0]["odds_to_solve"] == 10**8

    # The coordinates passed are the approximate centre of the camera. They are observed
    # coordinates while the WCS is in ICRS, so they differ by about 0.07 degrees.
    for camera, call in zip(CAMERAS, calls):
        ra, dec = map(float, field.get_wcs(camera).pixel_to_world_values(1024, 1024))
        assert (call["ra"], call["dec"]) == pytest.approx((ra, dec), abs=0.1)
        assert call["files"][0].name == f"gimg-gfa{camera}n-0001.xyls"

    xyls = fits.getdata(calls[0]["files"][0])
    assert xyls["X"] == pytest.approx(field.stars[1]["x"].to_numpy())


@pytest.mark.parametrize("use_all", [True, False])
async def test_astrometry_net_regions(field, guider, use_all: bool):
    """Only one of the sites uses the invalid detections."""

    config["guider"]["astrometry_net_use_all_regions"] = use_all

    data = field.extract(str(field.get_path(1)))
    data.regions[0, "valid"] = 0
    await guider._astrometry_one(data)

    xyls = fits.getdata(guider.astrometry.calls[0]["files"][0])
    assert len(xyls) == field.n_stars - (0 if use_all else 1)


async def test_astrometry_net_timeout(command, field, guider, process, mocker):
    """If astrometry.net times out for a camera the others are used."""

    config["guider"]["astrometry_net_timeout"] = 12
    run_async = guider.astrometry.run_async

    async def run(files, timeout=None, **kwargs):
        assert timeout == 12
        result = await run_async(files, **kwargs)
        if "gfa1" in files[0].name:
            # The WCS has been written but it cannot be trusted.
            assert files[0].with_suffix(".wcs").exists()
            raise ChernoError("solve-field timed out after 12 seconds.")
        return result

    mocker.patch.object(guider.astrometry, "run_async", new=run)
    check_wcs = mocker.spy(guider, "check_wcs")
    solution = await process(correct=False)

    message = "gfa1: solve-field timed out after 12 seconds."
    assert message in str(get_messages(command))
    assert check_wcs.spy_return == [f"gfa{camera}" for camera in CAMERAS[1:]]
    assert solution.valid_solution
    assert solution.delta_ra == pytest.approx(0.5, abs=0.05)


async def test_gaia_for_unsolved(command, field, guider, process, mocker):
    """If fewer than two cameras solve with astrometry.net, Gaia is used."""

    field.solved_cameras = (1,)
    gaia = mocker.spy(guider, "_gaia_cross_match_one")
    solution = await process(correct=False)

    assert gaia.await_count == 5
    assert solution.n_solved == 6
    assert solution.delta_ra == pytest.approx(0.5, abs=0.05)


async def test_gaia_not_used(field, guider, process, mocker):
    """Two solved cameras are enough to match all of them to Gaia."""

    field.solved_cameras = (1, 4)
    gaia = mocker.spy(guider, "_gaia_cross_match_one")
    solution = await process(correct=False)

    gaia.assert_not_called()
    assert solution.n_solved == 6
    assert solution.delta_ra == pytest.approx(0.5, abs=0.03)
    assert solution.delta_dec == pytest.approx(-0.4, abs=0.03)


async def test_one_camera_solved(command, field, process):
    """With only one camera only RA and Dec are corrected."""

    field.solved_cameras = (2,)
    solution = await process(use_gaia=False, auto_radec_min=2, full_correction=True)

    assert solution.n_solved == 1
    assert solution.valid_solution
    assert solution.fit_mode == "radec"
    assert solution.correction_applied[2] == 0.0
    assert any("Only fitting RA/Dec" in message for message in get_messages(command))


async def test_no_cameras_solved(command, field, process):
    field.solved_cameras = ()
    solution = await process(use_gaia=False)

    assert not solution.valid_solution
    assert solution.n_solved == 0
    assert solution.delta_ra == -999.0
    assert command.replies.get("acquisition_valid") is False
    assert command.replies.get("did_correct") is False
    command.send_command.assert_not_called()


async def test_guide_cameras(actor, process):
    """Only the cameras selected for guiding are used in the fit."""

    actor.state.guide_cameras = ["gfa1", "gfa3", "gfa5"]
    solution = await process(correct=False)

    assert solution.guider_fit is not None
    assert sorted(solution.guider_fit.cameras) == [1, 3, 5]
    assert solution.delta_ra == pytest.approx(0.5, abs=0.03)


class TestGaiaCrossMatch:
    @pytest.fixture()
    def guide_data(self, field):
        data = field.extract(str(field.get_path(1)))

        return cherno.guider.GuideData(data.camera, data)

    async def test_solves(self, field, guider, guide_data):
        await guider._gaia_cross_match_one(guide_data)

        assert guide_data.solved
        assert guide_data.solve_method == "gaia"

        stars = field.stars[1]
        ra, dec = guide_data.wcs.pixel_to_world_values(stars["x"], stars["y"])
        # The WCS does not include the distortion of the field.
        assert ra == pytest.approx(stars["ra"].to_numpy(), abs=0.25 / 3600)
        assert dec == pytest.approx(stars["dec"].to_numpy(), abs=0.25 / 3600)

    async def test_sources_are_cached(self, guider, guide_data):
        read_sql: Any = pandas.read_sql  # A mock

        await guider._gaia_cross_match_one(guide_data)
        await guider._gaia_cross_match_one(guide_data)
        assert read_sql.call_count == 1

        # Not if we don't know in what field we are.
        guide_data.extraction_data.field_id = -999
        await guider._gaia_cross_match_one(guide_data)
        await guider._gaia_cross_match_one(guide_data)
        assert read_sql.call_count == 3

    async def test_query(self, guider, guide_data):
        read_sql: Any = pandas.read_sql  # A mock

        await guider._gaia_cross_match_one(
            guide_data,
            gaia_phot_g_mean_mag_max=15,
            gaia_table_name="catalogdb.table",
            gaia_connection_string="postgresql://db",
        )

        query, connection = read_sql.call_args.args
        assert "FROM catalogdb.table" in query
        assert "phot_g_mean_mag < 15" in query
        assert connection == "postgresql://db"

    async def test_too_few_sources(self, command, guider, guide_data):
        regions = guide_data.extraction_data.regions
        guide_data.extraction_data.regions = regions.with_columns(
            valid=(polars.int_range(polars.len()) < 3).cast(polars.Int64)
        )
        await guider._gaia_cross_match_one(guide_data)

        assert not guide_data.solved
        assert "too few sources" in get_messages(command)[-1]

    @pytest.mark.parametrize("n_stars", [4, 8, 12])
    async def test_few_stars(self, field, guider, guide_data, n_stars: int):
        """The solution is accepted regardless of the number of stars (see #36)."""

        guide_data.extraction_data.regions = guide_data.extraction_data.regions[
            :n_stars
        ]
        field.stars[1] = field.stars[1][:n_stars]
        await guider._gaia_cross_match_one(guide_data)

        assert guide_data.solved

    @pytest.mark.parametrize("offset,solved", [(0, True), (3, True), (50, False)])
    async def test_wrong_match(
        self, command, guider, guide_data, mocker, offset: float, solved: bool
    ):
        """Rejects solutions in which the detections are not close to Gaia stars."""

        def cross_match(*args, **kwargs):
            wcs, error = coordio.guide.cross_match(*args, **kwargs)
            assert wcs is not None
            wcs.wcs.crpix += [offset, 0]
            return wcs, error

        mocker.patch.object(cherno.guider, "cross_match", side_effect=cross_match)
        await guider._gaia_cross_match_one(guide_data)

        assert guide_data.solved is solved
        rejected = [msg for msg in get_messages(command) if "sources match Gaia" in msg]
        assert len(rejected) == (0 if solved else 1)

    @pytest.mark.parametrize(
        "key,value",
        [
            ("gaia_matched_distance", 0),
            ("gaia_min_matched_fraction", 1.1),
            ("gaia_min_matched_stars", 1000),
        ],
    )
    async def test_match_config(self, guider, guide_data, key: str, value: float):
        config["guider"][key] = value
        await guider._gaia_cross_match_one(guide_data)

        assert not guide_data.solved

    async def test_no_match(self, guider, guide_data, mocker):
        mocker.patch.object(cherno.guider, "cross_match", return_value=(None, 0))
        await guider._gaia_cross_match_one(guide_data)

        assert not guide_data.solved

    async def test_database_error(self, command, field, process, mocker):
        """Problems with the database do not stop the guider."""

        mocker.patch.object(
            pandas,
            "read_sql",
            side_effect=ConnectionError("no database"),
        )
        solution = await process(use_astrometry_net=False)

        assert not solution.valid_solution
        messages = get_messages(command)
        assert sum("failed: no database" in msg for msg in messages) == len(CAMERAS)


class TestCheckConvergence:
    """A solution is only reused for the next exposure of the same field."""

    @pytest.fixture()
    async def next_data(self, field, process):
        await process(correct=False)

        return [field.extract(str(field.get_path(cc, 2))) for cc in CAMERAS]

    async def test_converged(self, guider, next_data):
        assert guider.check_convergence(next_data, None) is True

    async def test_no_solution(self, guider, next_data):
        guider.solve_pointing = None
        assert guider.check_convergence(next_data, None) is False

    @pytest.mark.parametrize(
        "attribute,value",
        [
            ("exposure_no", 3),
            ("field_ra", 121.0),
            ("field_dec", 31.0),
            ("field_pa", 1.0),
        ],
    )
    async def test_different(self, guider, next_data, attribute, value):
        setattr(next_data[0], attribute, value)
        assert guider.check_convergence(next_data, None) is False

    @pytest.mark.parametrize("offset", [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    async def test_offset_changed(self, guider, next_data, offset):
        assert guider.check_convergence(next_data, offset) is False

    async def test_few_sources(self, guider, next_data):
        for data in next_data:
            data.regions = data.regions[0:0]
        assert guider.check_convergence(next_data, None) is False


class TestFit:
    @pytest.fixture()
    async def guide_data(self, field, guider):
        images = [str(field.get_path(camera)) for camera in CAMERAS]
        for image in images:
            pathlib.Path(image).parent.mkdir(exist_ok=True)

        return [await guider._astrometry_one(field.extract(im)) for im in images]

    @staticmethod
    def offset_wcs(guide_data, offset: float):
        """Offsets the solution of a camera in Dec, in arcsec."""

        ra, dec = guide_data.wcs.wcs.crval
        guide_data.wcs.wcs.crval = [ra, dec + offset / 3600]

    @pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
    @pytest.mark.parametrize("camera", CAMERAS)
    async def test_outlier_camera(self, command, guider, guide_data, camera: int):
        """A camera with a bad solution is rejected."""

        config["guider"]["camera_rejection"]["enabled"] = True
        self.offset_wcs(guide_data[camera - 1], 3)

        result = await guider.fit(guide_data, config["default_offset"])

        assert sorted(result.cameras) == [cc for cc in CAMERAS if cc != camera]
        assert result.delta_ra == pytest.approx(0.5, abs=0.03)
        assert result.delta_dec == pytest.approx(-0.4, abs=0.03)
        assert f"Refitting without camera {camera}" in str(get_messages(command))

    async def test_outlier_camera_disabled(self, guider, guide_data):
        """By default all the cameras are used."""

        self.offset_wcs(guide_data[2], 3)

        result = await guider.fit(guide_data, config["default_offset"])

        assert sorted(result.cameras) == list(CAMERAS)
        assert abs(result.delta_dec + 0.4) > 0.3

    async def test_keeps_three_cameras(self, guider, guide_data):
        config["guider"]["camera_rejection"]["enabled"] = True
        self.offset_wcs(guide_data[2], 20)

        result = await guider.fit(guide_data[0:3], config["default_offset"])

        assert sorted(result.cameras) == [1, 2, 3]

    async def test_only_radec(self, guider, guide_data):
        result = await guider.fit(guide_data, config["default_offset"], only_radec=True)

        assert result.only_radec
        assert result.delta_ra == pytest.approx(0.5, abs=0.05)
        assert result.delta_dec == pytest.approx(-0.4, abs=0.05)

    async def test_camera_centres(self, guider, guide_data):
        """Fit using only the centre of each camera."""

        result = await guider.fit(
            guide_data,
            config["default_offset"],
            fit_all_detections=False,
        )

        assert len(result.gfa_wok) == len(CAMERAS)
        assert result.delta_ra == pytest.approx(0.5, abs=0.05)

    async def test_fit_fails(self, guider, guide_data, mocker):
        mocker.patch.object(guider.fitter, "fit", return_value=False)

        assert await guider.fit(guide_data, config["default_offset"]) is False


class TestOutlierCamera:
    """The rule to find the camera that does not agree with the others."""

    @pytest.fixture(autouse=True)
    def enable(self, actor):
        config["guider"]["camera_rejection"].update(
            {"enabled": True, "max_median_ratio": 3, "min_rms": 0.8}
        )

    @staticmethod
    def get_outlier(
        observatory: str,
        offsets: dict[int, float],
        cameras=CAMERAS,
        noise: float = 0.15,
    ):
        """Returns the outlier, and its RMS in arcsec, when some cameras are offset.

        The offsets and the noise in each axis are in arcsec. There is also a shift,
        rotation, and scale common to all the cameras, which must have no effect.

        """

        rng = numpy.random.default_rng(1)
        arcsec_to_mm = defaults.PLATE_SCALE[observatory] / 3600

        ids = numpy.repeat(cameras, 30)
        angle = numpy.radians(60 * ids)
        predicted = 300 * numpy.column_stack([numpy.cos(angle), numpy.sin(angle)])
        predicted += rng.uniform(-10, 10, predicted.shape)

        rotation = numpy.array([[1, -1e-3], [1e-3, 1]])
        measured = 1.0002 * predicted @ rotation.T + [0.5, -0.2]
        measured += rng.normal(0, noise * arcsec_to_mm, measured.shape)
        for camera, offset in offsets.items():
            measured[ids == camera, 1] += offset * arcsec_to_mm

        outlier = _get_outlier_camera(ids, measured, predicted, observatory)
        if outlier is None:
            return None

        return outlier[0], outlier[1] / arcsec_to_mm

    @pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
    @pytest.mark.parametrize("n_cameras", [4, 5, 6])
    @pytest.mark.parametrize("offset", [1.2, 3, 50])
    def test_outlier(self, observatory: str, n_cameras: int, offset: float):
        outlier = self.get_outlier(observatory, {2: offset}, CAMERAS[:n_cameras])

        assert outlier is not None
        assert outlier[0] == 2

        # The RMS is the actual offset, which is only in the y axis.
        xrms, yrms, rms = outlier[1]
        assert xrms == pytest.approx(0.15, abs=0.15)
        assert yrms == pytest.approx(offset, abs=0.2)
        assert rms == pytest.approx(numpy.hypot(xrms, yrms))

    @pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
    @pytest.mark.parametrize(
        "offsets,cameras,noise",
        [
            ({}, CAMERAS, 0.15),
            ({}, CAMERAS, 1.5),  # Bad, but all of them are similar.
            ({2: 0.5}, CAMERAS, 0.15),  # Smaller than min_rms.
            ({2: 1.2}, CAMERAS, 0.5),  # Less than three times the median.
            ({2: 5}, (1, 2, 3), 0.15),  # Too few cameras.
        ],
    )
    def test_no_outlier(self, observatory: str, offsets, cameras, noise: float):
        assert self.get_outlier(observatory, offsets, cameras, noise) is None

    def test_config(self, observatory: str):
        options = config["guider"]["camera_rejection"]
        assert self.get_outlier(observatory, {2: 1.2}) is not None

        options["min_rms"] = 1.5
        assert self.get_outlier(observatory, {2: 1.2}) is None

        options.update({"min_rms": 0.8, "max_median_ratio": 10})
        assert self.get_outlier(observatory, {2: 1.2}) is None

        options.update({"max_median_ratio": 3, "enabled": False})
        assert self.get_outlier(observatory, {2: 1.2}) is None

        del config["guider"]["camera_rejection"]
        assert self.get_outlier(observatory, {2: 1.2}) is None


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
def test_camera_rejection_default(observatory: str, actor):
    assert config["guider"]["camera_rejection"]["enabled"] is False


class TestRejection:
    """Fits that exceed the limits in the configuration are not applied."""

    async def test_scale(self, command, process):
        config["guider"]["max_delta_scale_ppm"] = 100  # The nominal scale is ~190
        solution = await process()

        assert not solution.valid_solution
        assert "Scale change exceeds limits" in str(get_messages(command))
        command.send_command.assert_not_called()

        # But the measurements are reported
        assert solution.delta_ra == pytest.approx(0.5, abs=0.02)

    async def test_fit_rms(self, command, process):
        config["guider"]["max_fit_rms"] = 0.0
        solution = await process()

        assert not solution.valid_solution
        assert "exceeds threshold" in str(get_messages(command))
        command.send_command.assert_not_called()

    async def test_no_fit(self, command, guider, process, mocker):
        mocker.patch.object(guider, "fit_SP", return_value=False)
        solution = await process()

        assert not solution.valid_solution
        assert solution.rms == solution.delta_ra == -999.0
        command.send_command.assert_not_called()


async def test_field_not_defined(command, field, guider, mocker):
    """Without a field the images cannot be fit."""

    data = field.extract(str(field.get_path(1)))
    data.field_ra = "NaN"
    guide_data = cherno.guider.GuideData("gfa1", data, solved=True)

    solution, is_ok = guider.validate_astrometry([guide_data], None)

    assert not is_ok
    assert not solution.valid_solution
    assert "Field not defined" in get_messages(command)[-1]


async def test_target_rms(command, guider, process):
    """The correction is not applied if the target RMS has been reached."""

    guider.target_rms = 1.0
    await process(stop_at_target_rms=True)
    command.send_command.assert_not_called()

    await process(exposure_no=5, stop_at_target_rms=False)
    command.send_command.assert_called()


async def test_target_rms_not_in_history(command, actor, guider, process):
    """If the acquisition is not going to stop the correction is applied."""

    # The RMS is ~0.64 but the acquisition only stops if it is in the history.
    guider.target_rms = 1.0
    actor.state.rms_history = deque(maxlen=0)

    await process(stop_at_target_rms=True)
    command.send_command.assert_called()


async def test_target_rms_not_reached(command, guider, process):
    guider.target_rms = 0.1
    await process(stop_at_target_rms=True)
    command.send_command.assert_called()


@pytest.mark.parametrize(
    "temperature,message",
    [(None, "CCD temperature not found"), (0.0, "CCD temperature is too high")],
)
async def test_ccd_temperature(command, field, guider, process, temperature, message):
    extract = guider.extractor.process.side_effect

    def extract_temperature(*args, **kwargs):
        data = extract(*args, **kwargs)
        data.ccd_temperature = temperature
        return data

    guider.extractor.process.side_effect = extract_temperature
    await process(correct=False)

    assert message in str(get_messages(command))


async def test_boss_status(actor, process, mocker):
    """The status of the spectrograph is saved to the header."""

    actor._process_boss_status = lambda: (True, 1234)
    write = mocker.patch.object(cherno.guider, "write_proc_image")
    guider_submit = mocker.patch("cherno.guider.ProcessPoolExecutor.submit")

    await process(correct=False, write_proc=True)

    assert guider_submit.call_count == len(CAMERAS)
    func = guider_submit.call_args.args[0]
    assert func.func is write
    assert func.keywords["bossExposing"] is True
    assert func.keywords["bossExpNum"] == 1234
    assert "R_ZPT" in [header[0] for header in func.keywords["header_updates"]]
    assert len(func.keywords["gaia_matches"]) == 6 * 12


class TestCorrect:
    """Tests what corrections are applied for a given solution."""

    @pytest.fixture()
    def solution(self):
        return AstrometricSolution(
            True,
            [],
            delta_ra=1.0,
            delta_dec=-2.0,
            delta_rot=10.0,
            delta_focus=-100.0,
            focus_r2=0.9,
            focus_coeff=[1e-5, 0.0, 1.0],
        )

    @staticmethod
    def get_verbs(command):
        """Returns the type of the commands sent to the TCC."""

        calls = command.send_command.call_args_list
        return [" ".join(call.args[1].split()[0:2]).split("=")[0] for call in calls]

    async def test_apo(self, actor, command, guider, solution):
        await guider.correct(solution, full=True)

        assert sorted(self.get_verbs(command)) == [
            "offset arc",
            "offset guide",
            "set focus",
        ]
        assert solution.correction_applied == pytest.approx([-1, 2, -10, 0, 30])
        assert actor.state.status == GuiderStatus.EXPOSING

    @pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
    @pytest.mark.parametrize("zero_point", [None, 0.0, -25.0, 40.0])
    async def test_focus_zero_point(
        self, observatory: str, actor, command, guider, solution, zero_point
    ):
        """The focus corrections move M2 to the zero point."""

        if zero_point is None:
            zero_point = {"APO": 0, "LCO": -25}[observatory]
            assert config["focus_zero_point"] == zero_point
        else:
            config["focus_zero_point"] = zero_point

        actor.state.enabled_axes = ["focus"]
        await guider.correct(solution, full=observatory == "LCO")

        # At LCO full corrections do not use the PID loop.
        gain = 1 if observatory == "LCO" else 0.3
        expected = (100 + zero_point) * gain

        assert solution.correction_applied[4] == pytest.approx(expected)
        assert solution.delta_focus == -100

        command_string = command.send_command.call_args.args[1]
        if observatory == "LCO":
            assert float(command_string.split(",")[3].split()[0]) == expected
        else:
            value = command_string.removeprefix("set focus=").split()[0]
            assert float(value) == pytest.approx(expected)

    @pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
    async def test_focus_not_measured(self, observatory, command, guider, solution):
        """The zero point is not applied if the focus was not measured."""

        config["focus_zero_point"] = -25
        assert get_focus_error(-999.0) == -999.0

        solution.delta_focus = -999.0
        await guider.correct(solution, full=True)

        assert solution.correction_applied[4] == 0

    def test_focus_zero_point_not_defined(self, guider):
        """The zero point is optional."""

        config.pop("focus_zero_point")
        assert get_focus_error(-100.0) == -100

    @pytest.fixture()
    def timeouts(self, command):
        """The telescope does not reply to commands that include these strings."""

        config["guider"]["tcc_timeout"] = 0.02
        done = command.send_command.return_value
        timeouts: list[str] = []

        async def send_command(target: str, command_string: str):
            if any(string in command_string for string in timeouts):
                await asyncio.sleep(100)
            return done

        command.send_command.side_effect = send_command

        return timeouts

    @pytest.mark.parametrize(
        "observatory,string,applied",
        [
            ("APO", "offset arc", [0, 0, 0, 0, 30]),
            ("APO", "offset guide", [-1, 2, 0, 0, 30]),
            ("APO", "set focus", [-1, 2, -10, 0, 0]),
            ("LCO", "guideoffset", [0, 0, 0, 0, 0]),
        ],
        indirect=["observatory"],
    )
    async def test_timeouts(
        self, actor, command, guider, solution, timeouts, string, applied
    ):
        """The guider fails after three consecutive exposures with timeouts."""

        timeouts.append(string)

        for ii in range(2):
            await guider.correct(solution, full=True)

            # The other corrections are applied.
            assert solution.correction_applied == pytest.approx(applied)
            assert command.replies.get("did_correct") is any(applied)
            assert actor.state.status == GuiderStatus.EXPOSING

            messages = str(get_messages(command))
            assert "It may have been applied." in messages
            assert f"{ii + 1} consecutive timeouts" in messages

        with pytest.raises(ChernoError, match="3 consecutive timeouts"):
            await guider.correct(solution, full=True)

        assert actor.state.status == GuiderStatus.EXPOSING

        # Each correction was sent only once per exposure.
        calls = [call.args[1] for call in command.send_command.call_args_list]
        assert sum(string in call for call in calls) == 3

    async def test_timeouts_same_exposure(self, command, guider, solution, timeouts):
        """Several timeouts in one exposure count as one."""

        timeouts += ["offset arc", "set focus"]
        await guider.correct(solution, full=True)

        assert guider.n_tcc_timeouts == 1

    async def test_timeouts_reset(self, command, guider, solution, timeouts):
        """Only a confirmed correction resets the number of timeouts."""

        config["guider"]["max_tcc_timeouts"] = 4

        timeouts[:] = ["offset", "focus"]
        await guider.correct(solution, full=True)
        await guider.correct(solution, full=True)
        assert guider.n_tcc_timeouts == 2

        # The telescope rejects the corrections.
        timeouts.clear()
        command.send_command.return_value.status.did_fail = True
        solution.correction_applied = [0.0] * 5
        await guider.correct(solution, full=True)
        assert guider.n_tcc_timeouts == 2

        command.send_command.return_value.status.did_fail = False
        await guider.correct(solution, full=True)
        assert guider.n_tcc_timeouts == 0

        timeouts[:] = ["offset", "focus"]
        for _ in range(3):
            await guider.correct(solution, full=True)
        with pytest.raises(ChernoError, match="4 consecutive timeouts"):
            await guider.correct(solution, full=True)

    async def test_large_rotation(self, command, guider, solution):
        """Large rotator corrections are applied alone."""

        solution.delta_rot = 50.0
        await guider.correct(solution, full=True, apply_focus=False)

        assert self.get_verbs(command) == ["offset guide"]
        assert solution.correction_applied == [0, 0, -50, 0, 0]

    async def test_radec_mode(self, command, guider, solution):
        solution.fit_mode = "radec"
        await guider.correct(solution, full=True, apply_focus=False)

        assert self.get_verbs(command) == ["offset arc"]

    @pytest.mark.parametrize(
        "focus",
        [{"focus_r2": 0.1}, {"focus_coeff": [-1e-5, 0.0, 1.0]}],
    )
    async def test_bad_focus(self, command, guider, solution, focus):
        for key, value in focus.items():
            setattr(solution, key, value)

        await guider.correct(solution, full=True)

        assert "set focus" not in self.get_verbs(command)
        assert solution.correction_applied[4] == 0.0
        assert "Focus fit poorly constrained" in str(get_messages(command))

    @pytest.mark.parametrize("status", [GuiderStatus.IDLE, GuiderStatus.STOPPING])
    async def test_stopping(self, actor, command, guider, solution, status):
        actor.state.set_status(status)
        await guider.correct(solution)

        command.send_command.assert_not_called()
        assert command.replies.get("did_correct") is False

    async def test_command_is_done(self, command, guider, solution):
        command.finish()

        with pytest.raises(ChernoError, match="valid running command"):
            await guider.correct(solution)

    @pytest.mark.parametrize("observatory", ["LCO"], indirect=True)
    @pytest.mark.parametrize("enabled", [True, False])
    async def test_lco(self, actor, command, guider, solution, enabled: bool):
        """The corrections are sent in one command. Focus is enabled by default."""

        assert "focus" in actor.state.enabled_axes
        if not enabled:
            actor.state.enabled_axes = ["ra", "dec", "rot"]
        # The focus is corrected to the zero point.
        focus = 100.0 + config["focus_zero_point"] if enabled else 0.0

        solution.delta_rot = 20.0
        await guider.correct(solution, full=True, wait_for_correction=False)

        ((name, command_string),) = [c.args for c in command.send_command.mock_calls]
        assert name == "lcotcc"
        assert command_string.endswith(f",{focus} /waittime=0")
        assert solution.correction_applied == pytest.approx([-1, 2, -20, 0, focus])
        assert actor.state.status == GuiderStatus.EXPOSING

    @pytest.mark.parametrize("observatory", ["LCO"], indirect=True)
    async def test_lco_too_large(self, actor, command, guider, solution):
        solution.delta_ra = 1000.0
        await guider.correct(solution, full=True)

        assert solution.correction_applied == [0.0] * 5
        assert "RA correction too large" in str(get_messages(command))
        assert actor.state.status == GuiderStatus.EXPOSING


async def test_full_offset(actor, command, guider):
    config["default_offset"] = [1.0, 2.0, 3.0]
    actor.state.offset = (0.1, 0.2, 0.3)

    assert guider.get_full_offset(None).tolist() == pytest.approx([1.1, 2.2, 3.3])
    assert command.replies.get("offset") == [0.1, 0.2, 0.3]

    # An explicit offset replaces the one in the state.
    assert guider.get_full_offset([5, 5, 5]).tolist() == pytest.approx([6, 7, 8])


async def test_proc_image(actor, field, process, mocker):
    """Tests the image written to disk."""

    # The real images need to have calibrations.
    for name, value in [("bias", 0.0), ("dark", 0.0), ("flat", 2.0)]:
        path = field.path / f"{name}.fits"
        fits.PrimaryHDU(numpy.full((8, 8), value)).writeto(path)
        config["calib"]["gfa1"][name] = str(path)

    actor.state.offset = (1.0, 2.0, 3.0)
    solution = await process(full_correction=True)
    guide_data = solution.guide_data[0]

    nice = mocker.patch.object(os, "nice", return_value=0)
    write_proc_image(
        guide_data,
        header_updates=get_proc_headers(solution, actor.state, guide_data),
        gaia_matches=field.stars[1],
        bossExposing=True,
        bossExpNum=99,
    )
    nice.assert_called_with(5)

    path = field.path / "61055" / "proc-gimg-gfa1n-0001.fits"
    assert guide_data.proc_image == path

    with fits.open(path) as hdus:
        names = [hdu.name for hdu in hdus]
        assert names[2:] == ["CENTROIDS", "GFACOORD", "GAIAMATCH"]
        assert len(hdus["CENTROIDS"].data) == field.n_stars
        assert len(hdus["GAIAMATCH"].data) == field.n_stars

        # The pixels are not saved.
        assert hdus[1].data is None
        assert hdus[1].header["NAXIS"] == 0
        header = hdus[1].header
        wcs = WCS(header)

    assert header["BKG_ADU"] == 0.0

    # Keywords from the raw image are kept.
    assert header["CAMNAME"] == "gfa1n"

    assert header["SOLVED"] is True
    assert header["SOLVMODE"] == "coordio"
    assert header["FITMODE"] == "full"
    assert header["EXTMETH"] == "marginal"
    assert (header["OFFRA"], header["OFFDEC"], header["OFFPA"]) == (1, 2, 3)
    assert (header["AOFFRA"], header["AOFFDEC"], header["AOFFPA"]) == (1, 2, -417)
    assert header["RAK"] == config["guide_loop"]["ra"]["pid"]["k"]
    assert header["E_RA"] is True
    assert header["RMS"] == solution.rms
    assert header["DELTARA"] == solution.delta_ra
    assert header["CORR_RA"] == solution.correction_applied[0] != 0
    assert header["FWHM"] == guide_data.e_data.fwhm_median
    assert header["FOCUSFIT"] == "parabola"
    assert header["SPEXPNG"] is True
    assert header["SPIMGNO"] == 99
    assert header["BIASFILE"].endswith("bias.fits")

    stars = field.stars[1]
    ra, dec = wcs.pixel_to_world_values(stars["x"], stars["y"])
    assert ra == pytest.approx(stars["ra"].to_numpy(), abs=0.2 / 3600)
    assert dec == pytest.approx(stars["dec"].to_numpy(), abs=0.2 / 3600)

    with pytest.raises(OSError):
        write_proc_image(guide_data, overwrite=False)


@pytest.mark.parametrize("compression", ["RICE_1", "GZIP_2"])
async def test_get_proc_data(field, process, mocker, tmp_path, compression):
    """Tests recreating the calibrated image from the raw image."""

    rng = numpy.random.default_rng(1)
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()

    calibs = {}
    for name, value in [("bias", 900.0), ("dark", 5.0), ("flat", 1.0)]:
        calibs[name] = rng.normal(value, 0.01, (32, 32))
        fits.PrimaryHDU(calibs[name]).writeto(calib_dir / f"{name}.fits")
        config["calib"]["gfa1"][name] = str(calib_dir / f"{name}.fits")

    solution = await process()
    guide_data = solution.guide_data[0]

    # Replace the raw image with a compressed one, as written by flicamera.
    raw_path = pathlib.Path(guide_data.path)
    raw_header = fits.getheader(raw_path, 1)
    raw = rng.normal(1000, 25, (32, 32)).astype("uint16")
    raw_hdu = fits.CompImageHDU(raw, header=raw_header, compression_type=compression)
    fits.HDUList([fits.PrimaryHDU(), raw_hdu]).writeto(
        raw_path,
        overwrite=True,
        checksum=True,
    )

    mocker.patch.object(os, "nice", return_value=0)
    write_proc_image(guide_data)
    proc_path = guide_data.proc_image

    dark = calibs["dark"] / raw_header["GAIN"] * raw_header["EXPTIMEN"]
    expected = (raw - calibs["bias"] - dark) / calibs["flat"]

    data = get_proc_data(proc_path)
    numpy.testing.assert_allclose(data, expected)

    # The keywords that describe the pixels of the raw image are not copied.
    header = fits.getheader(proc_path, 1)
    assert not {"BSCALE", "BZERO", "CHECKSUM", "DATASUM"} & set(header)
    assert header["BKG_ADU"] == pytest.approx(numpy.median(expected))

    # The raw image and the calibrations are in a different place.
    new_raw_path = raw_path.rename(tmp_path / "raw.fits")
    new_calib_dir = calib_dir.rename(tmp_path / "new_calib")
    with pytest.raises(FileNotFoundError):
        get_proc_data(proc_path)

    data = get_proc_data(proc_path, raw_path=new_raw_path, calib_dir=new_calib_dir)
    numpy.testing.assert_allclose(data, expected)


def test_get_proc_data_old_files(tmp_path):
    """Files from older versions have the image."""

    data = numpy.arange(16.0).reshape(4, 4)
    path = tmp_path / "proc-gimg-gfa1n-0001.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data)]).writeto(path)

    numpy.testing.assert_array_equal(get_proc_data(path), data)


async def test_proc_headers_disabled_axes(actor):
    actor.state.enabled_axes = ["ra"]

    guide_data = SimpleNamespace(
        solved=False,
        solve_method="",
        solve_time=1.0,
        e_data=SimpleNamespace(algorithm="marginal", fwhm_median=1.0),
    )
    headers = get_proc_headers(
        AstrometricSolution(False, []),
        actor.state,
        guide_data,  # ty: ignore[invalid-argument-type]  # Only what is needed.
    )
    values = {key: value for key, value, _ in headers}

    assert len(values) == len(headers)  # No repeated keywords.
    assert [values[f"E_{axis}"] for axis in ["RA", "DEC", "ROT", "FOCUS"]] == [
        True,
        False,
        False,
        False,
    ]
    assert values["DELTARA"] == -999.0
    assert values["FOCUSZP"] == config["focus_zero_point"]


async def test_no_command(field, get_guider):
    """Tests the guider without an actor, as when it is used as a library."""

    guider = get_guider(field, command=None)

    assert guider.command.actor is None
    assert guider.get_full_offset(None).tolist() == config["default_offset"]
