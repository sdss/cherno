#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: simulation.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Simulation of fields observed with the GFA cameras.

A `.SimulatedField` defines the field that the telescope is supposed to be observing
and the errors in the pointing. From that it creates a random set of stars with known
pixel and on-sky coordinates for each camera, which can be used to generate raw images,
extraction data, astrometry.net solutions, and the results of the queries to Gaia.

The sky coordinates are calculated with ``wokxy2radec``, which is the inverse of the
function that `coordio` uses to fit the pointing.
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy
import polars
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.wcs.utils import fit_wcs_from_points

from coordio.defaults import SITE_TO_SCALE
from coordio.guide import gfa_to_wok
from coordio.utils import radec2wokxy, wokxy2radec

from cherno import config
from cherno.dataframes import to_pandas
from cherno.extraction import ExtractionData


CAMERAS = (1, 2, 3, 4, 5, 6)
DATE_OBS = "2026-01-15 08:00:00.000"
EXPTIME = 15.0
MJD = 61055

BACKGROUND = 1000.0
READ_NOISE = 5.0

# Ratio between the axes of the stars. Perfectly round detections are rejected.
AXIS_RATIO = 1.1

FWHM_TO_SIGMA = 1 / 2.3548200450309493


def add_stars(data: numpy.ndarray, x, y, peak, sigma: float):
    """Adds Gaussian stars to an image, in place."""

    half = 25
    yy, xx = numpy.mgrid[-half : half + 1, -half : half + 1]

    for x0, y0, p0 in zip(x, y, peak):
        ix, iy = int(x0), int(y0)
        dx, dy = xx - (x0 - ix), yy - (y0 - iy)
        r2 = dx**2 / sigma**2 + dy**2 / (AXIS_RATIO * sigma) ** 2
        data[iy - half : iy + half + 1, ix - half : ix + half + 1] += p0 * numpy.exp(
            -r2 / 2
        )


def get_header(observatory: str, camera: int, field_centre=(120.0, 30.0, 0.0), **extra):
    """Returns the header of a raw image."""

    header = fits.Header()
    header["CAMNAME"] = f"gfa{camera}{'n' if observatory == 'APO' else 's'}"
    header["OBSERVAT"] = observatory
    header["CCDTEMP"] = -10.0
    header["DATE-OBS"] = DATE_OBS
    header["EXPTIMEN"] = EXPTIME
    header["GAIN"] = 1.0
    header["FIELDID"] = 1234
    header["RAFIELD"], header["DECFIELD"], header["FIELDPA"] = field_centre
    header["IPA"] = 0.0
    header["ALT"] = 70.0
    header["AZ"] = 100.0
    header.update(extra)

    return header


def write_image(path: pathlib.Path, data: numpy.ndarray, header: fits.Header):
    """Writes a raw image. As in the real ones, the data is in the first extension."""

    path.parent.mkdir(exist_ok=True, parents=True)

    hdu = fits.ImageHDU(data.astype("f4"), header=header)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)


@dataclass
class SimulatedField:
    """A field observed with some pointing errors.

    Parameters
    ----------
    path
        Directory where to write the images.
    observatory
        The observatory. The configuration must have been loaded for it.
    pa
        The position angle of the field.
    ra_error,dec_error,rot_error
        The error in the pointing, in arcsec. The RA error is on the sky.
    scale_error
        Relative change to the focal plane scale with respect to the nominal one.
    n_stars
        Number of stars in each camera.
    best_focus
        Focus offset, in microns, at which the FWHM is minimal.
    focus_blur
        If set, the blur due to the defocus, in arcsec per micron, is added in
        quadrature to the FWHM. Otherwise the FWHM is a parabola.

    """

    path: pathlib.Path
    observatory: str = "APO"
    pa: float = 0.0
    ra_error: float = 0.0
    dec_error: float = 0.0
    rot_error: float = 0.0
    scale_error: float = 1.0
    n_stars: int = 12
    best_focus: float = 0.0
    focus_blur: float | None = None
    fwhm: float = 1.3
    seed: int = 1
    solved_cameras: tuple[int, ...] = CAMERAS

    stars: dict[int, polars.DataFrame] = field(init=False)

    def __post_init__(self):
        self.ra = 120.0
        self.dec = 30.0 if self.observatory == "APO" else -30.0

        self.obstime = Time(DATE_OBS, format="iso", scale="tai")
        self.obstime += TimeDelta(EXPTIME / 2, format="sec")

        self.create_stars()

    @property
    def field_centre(self):
        return (self.ra, self.dec, self.pa)

    def get_pointing(self):
        """Returns the RA, Dec, and PA where the telescope is actually pointing."""

        # The nominal pointing includes the offsets.
        offset = config["default_offset"]
        cos_dec = numpy.cos(numpy.radians(self.dec))
        ra = self.ra + (self.ra_error - offset[0]) / cos_dec / 3600
        dec = self.dec + (self.dec_error - offset[1]) / 3600
        pa = self.pa + (self.rot_error - offset[2]) / 3600

        return ra, dec, pa

    def create_stars(self):
        """Creates stars at random pixels and calculates their sky coordinates."""

        rng = numpy.random.default_rng(self.seed)

        self.stars = {}
        for camera in CAMERAS:
            # Stars in a perturbed grid, to prevent them from overlapping.
            grid = rng.permutation(25)[: self.n_stars]
            x = 300 + 350 * (grid % 5) + rng.uniform(-100, 100, self.n_stars)
            y = 300 + 350 * (grid // 5) + rng.uniform(-100, 100, self.n_stars)
            peak = rng.uniform(2000, 20000, self.n_stars)

            wok = numpy.array(
                [
                    gfa_to_wok(self.observatory, float(xx), float(yy), camera)[:2]
                    for xx, yy in zip(x, y)
                ]
            )
            ra, dec, *_ = wokxy2radec(
                wok[:, 0],
                wok[:, 1],
                "GFA",
                *self.get_pointing(),
                self.observatory,
                self.obstime.jd,
                focalScale=self.focal_scale,
            )

            self.stars[camera] = polars.DataFrame(
                {"x": x, "y": y, "peak": peak, "ra": ra, "dec": dec}
            )

    @property
    def focal_scale(self):
        return self.scale_error * SITE_TO_SCALE[self.observatory]

    def move(self, ra: float = 0.0, dec: float = 0.0, rot: float = 0.0):
        """Offsets the telescope, in arcsec. Updates the pixel position of the stars."""

        self.ra_error += ra
        self.dec_error += dec
        self.rot_error += rot

        for camera, stars in self.stars.items():
            x_wok, y_wok, *_ = radec2wokxy(
                stars["ra"].to_numpy(writable=True),
                stars["dec"].to_numpy(writable=True),
                None,
                "GFA",
                *self.get_pointing(),
                self.observatory,
                self.obstime.jd,
                focalScale=self.focal_scale,
            )

            # The conversion from pixels to wok is an affine transformation. Invert it.
            origin, x_unit, y_unit = (
                numpy.array(gfa_to_wok(self.observatory, *xy, camera)[:2])
                for xy in [(0, 0), (1, 0), (0, 1)]
            )
            matrix = numpy.array([x_unit - origin, y_unit - origin]).T
            wok = numpy.array([x_wok, y_wok]) - origin[:, numpy.newaxis]
            x, y = numpy.linalg.solve(matrix, wok)
            self.stars[camera] = stars.with_columns(x=x, y=y)

    def get_fwhm(self, camera: int):
        """Returns the FWHM for a camera, in arcsec."""

        focus_offset = config["cameras"]["focus_offset"][f"gfa{camera}"]

        if self.focus_blur is not None:
            blur = self.focus_blur * (focus_offset - self.best_focus)
            return float(numpy.hypot(self.fwhm, blur))

        return self.fwhm + 0.7 * ((focus_offset - self.best_focus) / 300) ** 2

    def get_path(self, camera: int, exposure_no: int = 1):
        """Returns the path to an image."""

        suffix = "n" if self.observatory == "APO" else "s"
        filename = f"gimg-gfa{camera}{suffix}-{exposure_no:04d}.fits"

        return self.path / str(MJD) / filename

    def write_images(self, exposure_no: int = 1, simulate_data: bool = True):
        """Writes the images for all the cameras. Returns the list of paths."""

        paths: list[str] = []
        for camera in CAMERAS:
            if simulate_data:
                rng = numpy.random.default_rng(self.seed + camera)
                data = rng.normal(BACKGROUND, READ_NOISE, (2048, 2048))
                stars = self.stars[camera]
                sigma = self.get_fwhm(camera) / config["pixel_scale"] * FWHM_TO_SIGMA
                add_stars(data, stars["x"], stars["y"], stars["peak"], sigma)
            else:
                data = numpy.zeros((8, 8))

            path = self.get_path(camera, exposure_no)
            header = get_header(self.observatory, camera, self.field_centre)
            write_image(path, data, header)

            paths.append(str(path))

        return paths

    def extract(self, image: str, plot: bool | None = None):
        """Replaces `.Extraction.process`. Returns the true positions of the stars."""

        path = pathlib.Path(image)
        camera, exposure_no = re.findall(r"gfa(\d)[ns]-(\d+)", path.name)[0]
        camera = int(camera)

        stars = self.stars[camera]
        fwhm = self.get_fwhm(camera)
        sigma = fwhm / config["pixel_scale"] * FWHM_TO_SIGMA

        flux = 2 * numpy.pi * sigma**2 * polars.col("peak")
        regions = stars.select(
            "x",
            "y",
            "peak",
            x1="x",
            y1="y",
            flux=flux,
            aperflux=flux,
            fwhm=polars.lit(fwhm, polars.Float64),
            valid=polars.lit(1, polars.Int64),
            fwhm_valid=polars.lit(1, polars.Int64),
        )

        return ExtractionData(
            image,
            path,
            f"gfa{camera}",
            int(exposure_no),
            MJD,
            self.obstime,
            self.observatory,
            1234,
            *self.field_centre,
            algorithm="marginal",
            regions=regions,
            nregions=len(regions),
            nvalid=len(regions),
            fwhm_median=fwhm,
            focus_offset=config["cameras"]["focus_offset"][f"gfa{camera}"],
            exptime=EXPTIME,
            ccd_temperature=-10.0,
        )

    def read_sql(self, query: str, connection: str):
        """Replaces ``pandas.read_sql``. Performs a radial query."""

        match = re.search(r"\(ra, dec, ([\d.-]+), ([\d.-]+), ([\d.-]+)\)", query)
        assert match, f"Not a radial query: {query}"
        ra, dec, radius = map(float, match.groups())

        gaia = polars.concat(self.stars.values())
        mag = 25 - 2.5 * numpy.log10(gaia["peak"].to_numpy())
        gaia = gaia.select(
            polars.int_range(polars.len()).alias("source_id"),
            "ra",
            "dec",
            pmra=polars.lit(0.0),
            pmdec=polars.lit(0.0),
            parallax=polars.lit(0.01),
            phot_g_mean_mag=mag,
            bp_rp=polars.lit(1.0),
        )

        centre = SkyCoord(ra, dec, unit="deg")
        coords = SkyCoord(gaia["ra"].to_numpy(), gaia["dec"].to_numpy(), unit="deg")

        return to_pandas(gaia.filter(coords.separation(centre).deg < radius))

    def get_wcs(self, camera: int):
        """Returns the WCS of a camera."""

        stars = self.stars[camera]

        return fit_wcs_from_points(
            (stars["x"].to_numpy(), stars["y"].to_numpy()),
            SkyCoord(stars["ra"].to_numpy(), stars["dec"].to_numpy(), unit="deg"),
        )


class FakeAstrometryNet:
    """Replaces `.AstrometryNet`. Writes the WCS of the simulated field."""

    def __init__(self, simulated_field: SimulatedField):
        self.field = simulated_field
        self.calls: list[dict] = []
        self._options = {"dir": None}

    async def run_async(self, files: list[pathlib.Path], **kwargs):
        self.calls.append({"files": files, **kwargs})

        xyls = pathlib.Path(files[0])
        assert xyls.exists()

        match = re.search(r"gfa(\d)", xyls.name)
        assert match

        camera = int(match.group(1))
        if camera in self.field.solved_cameras:
            wcs = self.field.get_wcs(camera)

            # astrometry.net uses a CD matrix but astropy writes PC and CDELT.
            header = fits.Header({"WCSAXES": 2})
            for ii in range(2):
                header[f"CTYPE{ii + 1}"] = wcs.wcs.ctype[ii]
                header[f"CRPIX{ii + 1}"] = wcs.wcs.crpix[ii]
                header[f"CRVAL{ii + 1}"] = wcs.wcs.crval[ii]
                for jj in range(2):
                    header[f"CD{ii + 1}_{jj + 1}"] = wcs.wcs.cd[ii, jj]

            xyls.with_suffix(".wcs").write_text(header.tostring())

        return SimpleNamespace(elapsed=0.5)
