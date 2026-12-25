#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_guider.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import multiprocessing
import os
import pathlib
import sys
from functools import partial

import numpy
import pandas
import pytest
from astropy.io import fits
from astropy.time import Time, TimeDelta

from coordio import calibration
from coordio.guide import gfa_to_radec

import cherno.guider
from cherno import config
from cherno.extraction import Extraction
from cherno.guider import Guider, write_proc_image
from cherno.maskbits import GuiderStatus
from cherno.utils import get_mp_context, run_in_executor


CAMERAS = [1, 2, 3, 4, 5, 6]
N_STARS = 15

FIELD = (120.0, 30.0, 0.0)
DATE_OBS = "2026-01-15 08:00:00.000"
EXPTIME = 15.0

# Pointing error in declination, in arcsec, used to simulate the images. It needs to
# be smaller than 1 arcsec to allow reusing the solution of the previous exposure.
DEC_ERROR = 0.8


needs_calibrations = pytest.mark.skipif(
    len(calibration.gfaCoords) == 0,
    reason="$WOKCALIB_DIR is not set.",
)


def create_image(path: pathlib.Path, camera: int, x, y, flux):
    """Writes a raw GFA image with Gaussian stars at the given positions."""

    rng = numpy.random.default_rng(camera)
    data = rng.normal(1000, 5, (2048, 2048))

    # The FWHM changes with the camera to simulate a focus curve.
    sigma = 2.5 + (config["cameras"]["focus_offset"][f"gfa{camera}"] / 300) ** 2

    yy, xx = numpy.mgrid[-25:26, -25:26]
    for x0, y0, f0 in zip(x, y, flux):
        ix, iy = int(x0), int(y0)
        dx, dy = xx - (x0 - ix), yy - (y0 - iy)
        # Slightly elliptical. Perfectly round detections are rejected.
        star = f0 * numpy.exp(-(dx**2 / sigma**2 + dy**2 / (1.1 * sigma) ** 2) / 2)
        data[iy - 25 : iy + 26, ix - 25 : ix + 26] += star

    header = fits.Header()
    header["CAMNAME"] = f"gfa{camera}n"
    header["OBSERVAT"] = "APO"
    header["CCDTEMP"] = -10.0
    header["DATE-OBS"] = DATE_OBS
    header["EXPTIMEN"] = EXPTIME
    header["GAIN"] = 1.0
    header["RAFIELD"], header["DECFIELD"], header["FIELDPA"] = FIELD
    header["IPA"] = 0.0
    header["ALT"] = 70.0
    header["AZ"] = 100.0

    hdus = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(data.astype("f4"), header=header),
        ]
    )
    hdus.writeto(path)


@pytest.fixture()
def calibs(tmp_path: pathlib.Path):
    """Creates calibration files that do not modify the data."""

    for name, value in [("bias", 0.0), ("dark", 0.0), ("flat", 1.0)]:
        path = tmp_path / f"{name}.fits"
        fits.PrimaryHDU(numpy.full((2048, 2048), value, dtype="f4")).writeto(path)
        for camera in CAMERAS:
            config["calib"][f"gfa{camera}"][name] = str(path)


@pytest.fixture()
def images(tmp_path: pathlib.Path, calibs, mocker):
    """Creates a set of images and mocks the Gaia query to return their stars."""

    mjd_path = tmp_path / "61055"
    mjd_path.mkdir()

    obstime = Time(DATE_OBS, format="iso", scale="tai")
    obstime += TimeDelta(EXPTIME / 2, format="sec")

    paths = []
    gaia = []

    for camera in CAMERAS:
        rng = numpy.random.default_rng(100 + camera)

        # Stars in a perturbed grid, to prevent them from overlapping.
        grid = rng.permutation(25)[:N_STARS]
        x = 300 + 350 * (grid % 5) + rng.uniform(-100, 100, N_STARS)
        y = 300 + 350 * (grid // 5) + rng.uniform(-100, 100, N_STARS)
        flux = rng.uniform(2000, 20000, N_STARS)

        path = mjd_path / f"gimg-gfa{camera}n-0001.fits"
        create_image(path, camera, x, y, flux)
        paths.append(str(path))

        for ii in range(N_STARS):
            ra, dec = gfa_to_radec(
                "APO",
                x[ii],
                y[ii],
                camera,
                FIELD[0],
                FIELD[1] + DEC_ERROR / 3600,
                FIELD[2],
                *config["default_offset"],
                obstime=obstime.jd,
                icrs=True,
            )
            mag = 25 - 2.5 * numpy.log10(flux[ii])
            gaia.append((len(gaia), ra, dec, 0.0, 0.0, 0.01, mag, 1.0))

    gaia = pandas.DataFrame(
        gaia,
        columns=[
            "source_id",
            "ra",
            "dec",
            "pmra",
            "pmdec",
            "parallax",
            "phot_g_mean_mag",
            "bp_rp",
        ],
    )

    mocker.patch.object(pandas, "read_sql", side_effect=lambda *_: gaia.copy())

    return paths


@pytest.mark.parametrize("method", ["marginal", "sextractor"])
def test_extraction(tmp_path: pathlib.Path, calibs, method: str):
    path = tmp_path / "61055" / "gimg-gfa1n-0001.fits"
    path.parent.mkdir()

    x = numpy.array([500.3, 1000.6, 1500.2])
    y = numpy.array([700.1, 1200.4, 400.8])
    create_image(path, 1, x, y, [5000, 10000, 20000])

    data = Extraction("APO", method=method).process(path, plot=True)

    assert data.camera == "gfa1"
    assert data.exposure_no == 1
    assert data.nvalid == 3

    regions = data.regions.sort_values("x")
    assert regions.x.to_numpy() == pytest.approx(x, abs=0.1)
    assert regions.y.to_numpy() == pytest.approx(y, abs=0.1)

    suffix = "marginal" if method == "marginal" else "centroids"
    assert (path.parent / "extraction" / f"gimg-gfa1n-0001-{suffix}.pdf").exists()


@needs_calibrations
@pytest.mark.parametrize("fit_mode", ["SolvePointing", "GuiderFitter"])
async def test_guide(actor, images: list[str], fit_mode: str, mocker):
    # On systems that spawn the processes these would not see the patched config.
    async def run_in_thread(fn, *args, executor, **kwargs):
        return await run_in_executor(fn, *args, executor="thread", **kwargs)

    mocker.patch.object(cherno.guider, "run_in_executor", new=run_in_thread)

    if fit_mode == "GuiderFitter":
        # With fewer than two cameras solved cherno does not use SolvePointing.
        mocker.patch.object(Guider, "check_wcs", return_value=[])

    command = mocker.MagicMock()
    command.actor = actor
    command.status.is_done = False
    command.send_command = mocker.AsyncMock()
    command.send_command.return_value.status.did_fail = False

    actor._process_boss_status = lambda: (False, -999)
    actor.state.set_status(GuiderStatus.EXPOSING)

    # Mock astrometry.net, which may not be installed.
    guider = Guider("APO", command=command, astrometry=mocker.MagicMock())
    solution = await guider.process(
        command,
        images,
        use_astrometry_net=False,
        full_correction=True,
        write_proc=False,
    )

    assert solution.valid_solution
    assert solution.n_solved == len(CAMERAS)
    # The RMS is measured before applying the correction.
    assert solution.rms == pytest.approx(DEC_ERROR, abs=0.1)
    assert abs(solution.delta_ra) < 0.2
    assert abs(solution.delta_dec) == pytest.approx(DEC_ERROR, abs=0.1)

    assert solution.correction_applied[1] == pytest.approx(
        -solution.delta_dec, abs=0.01
    )
    assert command.send_command.call_args_list[0].args[0] == "tcc"

    if fit_mode == "SolvePointing":
        # Once converged, the next exposure reuses the previous solution.
        mocker.patch.object(guider, "check_convergence", return_value=True)
        solution = await guider.process(command, images, write_proc=False)

        assert solution.valid_solution
        assert solution.guide_data[0].solve_method == "coordio-fast"
        assert abs(solution.delta_dec) == pytest.approx(DEC_ERROR, abs=0.1)

    # Check that the proc- image can be written.
    mocker.patch.object(os, "nice", return_value=5)
    write_proc_image(solution.guide_data[0], header_updates=[("RMS", 1.0, "RMS")])

    proc_image = solution.guide_data[0].proc_image
    assert proc_image is not None and proc_image.exists()


@pytest.mark.parametrize(
    "platform,method",
    [("linux", "fork"), ("darwin", multiprocessing.get_start_method())],
)
def test_get_mp_context(platform: str, method: str, mocker):
    mocker.patch.object(sys, "platform", platform)

    assert get_mp_context().get_start_method() == method


@pytest.mark.parametrize("executor", ["thread", "process"])
async def test_run_in_executor(executor: str):
    result = await run_in_executor(partial(divmod, 7), 2, executor=executor)

    assert result == (3, 1)
