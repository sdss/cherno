#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_real_data.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Repeats the extraction and the astrometric fit of real exposures.

The results are compared with the values measured at the telescope, which are stored in
the headers of the ``proc-gimg`` images. See ``data/create_data.py`` for how the files
were created. The focus is not tested because the files do not include the focus offsets
of the cameras that were used.

"""

from __future__ import annotations

import pathlib
import re
import shutil
from types import SimpleNamespace

from typing import Any

import numpy
import pandas
import polars
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time, TimeDelta

from coordio import calibration

import cherno.extraction
import cherno.guider
from cherno import config
from cherno.dataframes import from_pandas
from cherno.extraction import Extraction, ExtractionData
from cherno.guider import AstrometricSolution, Guider

from .simulation import CAMERAS


DATA = pathlib.Path(__file__).parent / "data"

# In these exposures coordio<1.19.2 matched two detections to the same Gaia star, which
# biased the fit at the telescope (see https://github.com/sdss/coordio/pull/38). These
# are the results with only the closest detection.
WITHOUT_DUPLICATES: dict[str, dict[str, float]] = {
    "lco-61398-0161": {
        "DELTARA": -0.01288,
        "DELTADEC": -0.14653,
        "DELTAROT": -33.3191,
        "DELTASCL": 0.9999825,
        "RMS": 0.626,
    },
    "lco-61398-0271": {
        "DELTARA": -0.52792,
        "DELTADEC": -14.02681,
        "DELTAROT": -69.2087,
        "DELTASCL": 0.9999778,
        "RMS": 14.357,
    },
}


class RealExposure:
    """An exposure taken at the telescope."""

    def __init__(self, name: str):
        observatory, _, exposure_no = name.split("-")
        self.observatory = observatory.upper()
        self.exposure_no = int(exposure_no)

        self.headers: dict[int, fits.Header] = {}
        self.regions: dict[int, polars.DataFrame] = {}
        self.wcs: dict[int, fits.Header] = {}

        with fits.open(DATA / f"{name}.fits.gz") as hdul:
            for camera in CAMERAS:
                hdu = hdul[f"GFA{camera}"]
                self.headers[camera] = hdu.header.copy()
                self.regions[camera] = from_pandas(Table(hdu.data).to_pandas())
                if f"WCS{camera}" in hdul:
                    header = hdul[f"WCS{camera}"].header.copy()
                    self.wcs[camera] = header

            self.gaia = Table(hdul["GAIA"].data).to_pandas()
            self.gfa_coords = Table(hdul["GFACOORD"].data).to_pandas()

        # The results of the fit are the same for all the cameras.
        self.header = self.headers[CAMERAS[0]]

    def get_path(self, path: pathlib.Path, camera: int):
        hemisphere = "n" if self.observatory == "APO" else "s"
        return path / f"gimg-gfa{camera}{hemisphere}-{self.exposure_no:04d}.fits"

    def write_images(self, path: pathlib.Path):
        """Writes images without data. Only the headers are used to fit."""

        paths = []
        for camera, header in self.headers.items():
            image = fits.ImageHDU(name="RAW")
            for key in header:
                if not re.match("XTENSION|BITPIX|NAXIS|[PG]COUNT|T[A-Z]+|EXTNAME", key):
                    image.header[key] = header[key]

            paths.append(self.get_path(path, camera))
            fits.HDUList([fits.PrimaryHDU(), image]).writeto(paths[-1])

        return paths

    def extract(self, path: pathlib.Path, plot: bool | None = None):
        """Replaces `.Extraction.process`. Returns the original detections."""

        match = re.search(r"gfa(\d)", path.name)
        assert match

        camera = int(match.group(1))
        header, regions = self.headers[camera], self.regions[camera]

        obstime = Time(header["DATE-OBS"], format="iso", scale="tai")
        obstime += TimeDelta(header["EXPTIMEN"] / 2.0, format="sec")

        return ExtractionData(
            str(path),
            path,
            f"gfa{camera}",
            self.exposure_no,
            int(obstime.mjd),
            obstime,
            self.observatory,
            field_id=-999,
            field_ra=header["RAFIELD"],
            field_dec=header["DECFIELD"],
            field_pa=header["FIELDPA"],
            algorithm="marginal",
            regions=regions,
            nregions=len(regions),
            nvalid=int((regions["valid"] == 1).sum()),
            fwhm_median=header["FWHM"],
            focus_offset=0.0,
            gain=header["GAIN"],
            exptime=header["EXPTIMEN"],
            ccd_temperature=header["CCDTEMP"],
        )

    async def run_async(self, files: list[pathlib.Path], **kwargs):
        """Replaces `.AstrometryNet.run_async`. Writes the original solution."""

        xyls = pathlib.Path(files[0])
        match = re.search(r"gfa(\d)", xyls.name)
        assert match

        if (camera := int(match.group(1))) in self.wcs:
            header = fits.Header({"WCSAXES": 2})
            header.update(self.wcs[camera])
            for key in ["XTENSION", "BITPIX", "NAXIS", "PCOUNT", "GCOUNT", "EXTNAME"]:
                header.remove(key, ignore_missing=True)
            xyls.with_suffix(".wcs").write_text(header.tostring())

        return SimpleNamespace(elapsed=1.0)

    def read_sql(self, query: str, connection: str):
        """Replaces ``pandas.read_sql``. Returns the stars that were matched."""

        match = re.search(r"\(ra, dec, ([\d.-]+), ([\d.-]+), ([\d.-]+)\)", query)
        assert match, f"Not a radial query: {query}"
        ra, dec, radius = map(float, match.groups())

        stars = SkyCoord(self.gaia.ra.to_numpy(), self.gaia.dec.to_numpy(), unit="deg")
        separation = stars.separation(SkyCoord(ra, dec, unit="deg")).deg

        return self.gaia.loc[separation < radius].reset_index(drop=True)


@pytest.fixture()
def process(observatory: str, command, tmp_path: pathlib.Path, mocker):
    """Returns a function to repeat the astrometric fit of an exposure."""

    if observatory not in calibration.gfaCoords.index.get_level_values(0):
        pytest.skip(f"$WOKCALIB_DIR does not include calibrations for {observatory}.")

    async def run_in_executor(fn, *args, executor=None, timeout=None, **kwargs):
        return fn(*args, **kwargs)

    mocker.patch.object(cherno.guider, "run_in_executor", new=run_in_executor)

    astrometry: Any = SimpleNamespace(_options={"dir": None})
    guider = Guider(observatory, astrometry=astrometry, command=command)

    async def _process(exposure: RealExposure) -> AstrometricSolution:
        header = exposure.header

        # Use the position of the cameras when the exposure was taken.
        gfa_coords = calibration.gfaCoords.copy()
        original = exposure.gfa_coords.set_index("id")
        for camera in CAMERAS:
            for column in original.columns:
                value = float(original.loc[camera, column])
                if gfa_coords[column].dtype.kind != "f":
                    gfa_coords[column] = gfa_coords[column].astype(float)
                gfa_coords.loc[(observatory, camera), column] = value

        mocker.patch.object(calibration, "gfaCoords", gfa_coords)
        mocker.patch.object(pandas, "read_sql", side_effect=exposure.read_sql)
        mocker.patch.object(guider.extractor, "process", side_effect=exposure.extract)
        astrometry.run_async = exposure.run_async

        config["default_offset"] = [header[f"AOFF{ax}"] for ax in ["RA", "DEC", "PA"]]

        return await guider.process(
            command,
            exposure.write_images(tmp_path),
            offset=[header[f"OFF{ax}"] for ax in ["RA", "DEC", "PA"]],
            correct=False,
            write_proc=False,
            fit_focus=False,
        )

    yield _process

    guider.write_executor.shutdown()


def check_solution(
    solution: AstrometricSolution,
    header: fits.Header,
    radec: float,
    rot: float,
    rms: float = 0.005,
):
    """Compares a solution with the one measured at the telescope, in arcsec."""

    assert solution.delta_ra == pytest.approx(header["DELTARA"], abs=radec)
    assert solution.delta_dec == pytest.approx(header["DELTADEC"], abs=radec)
    assert solution.delta_rot == pytest.approx(header["DELTAROT"], abs=rot)
    assert solution.delta_scale == pytest.approx(header["DELTASCL"], abs=5e-6)
    assert solution.rms == pytest.approx(header["RMS"], abs=rms)

    for data in solution.guide_data:
        assert data.solve_method == header["SOLVMODE"]


@pytest.mark.parametrize(
    "observatory,name",
    [
        ("APO", "apo-61399-0018"),  # Acquisition, 33 arcsec from the field.
        ("APO", "apo-61399-0021"),  # Converged. One camera without astrometry.net.
        ("APO", "apo-61399-0064"),  # A different field, 2 arcsec away.
        ("LCO", "lco-61398-0161"),
        ("LCO", "lco-61398-0271"),  # Acquisition, 14 arcsec from the field.
    ],
    indirect=["observatory"],
)
async def test_solution(process, observatory: str, name: str):
    """Solutions from astrometry.net, from the acquisition to converged."""

    exposure = RealExposure(name)
    solution = await process(exposure)

    assert solution.valid_solution

    header = exposure.header.copy()
    if name in WITHOUT_DUPLICATES:
        # The change with respect to the values measured at the telescope is small.
        check_solution(solution, header, radec=0.03, rot=1, rms=0.1)
        header.update(WITHOUT_DUPLICATES[name])

    check_solution(solution, header, radec=0.001, rot=0.01)


@pytest.mark.parametrize("observatory", ["LCO"], indirect=True)
async def test_few_stars(process, observatory: str):
    """Astrometry.net did not solve any camera and one of them has no detections."""

    exposure = RealExposure("lco-61398-0021")
    assert exposure.wcs == {}
    assert len(exposure.regions[1]) == 0

    solution = await process(exposure)

    assert solution.valid_solution
    check_solution(solution, exposure.header, radec=0.001, rot=0.01)


async def test_fast_solution(process):
    """Consecutive exposures, in which the previous solution is reused."""

    await process(RealExposure("apo-61399-0021"))

    for name in ["apo-61399-0022", "apo-61399-0023"]:
        exposure = RealExposure(name)
        solution = await process(exposure)

        # The Gaia stars are those matched in each exposure, not all the stars in the
        # field, so the result is not exactly the same.
        assert solution.valid_solution
        check_solution(solution, exposure.header, radec=0.005, rot=0.1)


@pytest.mark.parametrize(
    "observatory,name",
    [("APO", "gimg-gfa5n-0030"), ("LCO", "gimg-gfa6s-0041")],
    indirect=["observatory"],
)
def test_extraction(observatory: str, name: str, tmp_path: pathlib.Path, mocker):
    """Extracts a section of a real image, which is already calibrated."""

    mocker.patch.object(cherno.extraction, "apply_calibs", lambda data, *_: data)

    path = tmp_path / "61399" / f"{name}.fits.gz"
    path.parent.mkdir()
    shutil.copy(DATA / path.name, path)

    with fits.open(path) as hdul:
        expected = from_pandas(Table(hdul["CENTROIDS"].data).to_pandas())
        size = hdul["RAW"].data.shape[0]

    data = Extraction(observatory, method="marginal").process(path)

    # Exclude the stars near the borders, which cannot be fit in the section.
    inside = polars.all_horizontal(polars.col("x", "y").is_between(60, size - 60))
    expected = expected.filter(inside)
    assert len(expected) > 5

    # The expected values were measured with coordio<=1.19.0, which swapped the fits of
    # the two axes (see #31). Swap them back.
    x0, y0 = polars.col("x").floor(), polars.col("y").floor()
    expected = expected.with_columns(
        x1=x0 + (polars.col("y1") - y0),
        y1=y0 + (polars.col("x1") - x0),
    )

    regions = data.regions
    for star in expected.iter_rows(named=True):
        distance = numpy.hypot(regions["x"] - star["x"], regions["y"] - star["y"])
        assert distance.min() < 0.1

        found = regions.row(int(numpy.argmin(distance)), named=True)
        assert found["x1"] == pytest.approx(star["x1"], abs=0.1)
        assert found["y1"] == pytest.approx(star["y1"], abs=0.1)
        assert found["fwhm"] == pytest.approx(star["fwhm"], abs=0.1)
        assert found["flux"] == pytest.approx(star["flux"], rel=0.03)
        assert found["valid"] == star["valid"]
