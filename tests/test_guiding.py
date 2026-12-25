#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_guiding.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the full guide loop, from the images to the corrections."""

from __future__ import annotations

import re

from typing import Any

import numpy
import pandas
import pytest

import cherno.guider
from cherno import config
from cherno.exceptions import ChernoError
from cherno.guider import Guider

from .simulation import CAMERAS, FakeAstrometryNet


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
        fit_focus=observatory == "APO",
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

    if observatory == "APO":
        assert solution.focus_r2 > 0.9
        assert solution.delta_focus == pytest.approx(-50 / 5.94, abs=2)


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
    pandas.testing.assert_frame_equal(data[0].regions, local.regions)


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
