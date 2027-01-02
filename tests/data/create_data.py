#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: create_data.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Creates the files with real exposures used by ``test_real_data.py``.

Reads the ``proc-gimg`` images and the astrometry.net outputs from a directory with the
data from one night, and keeps only the tables and headers needed to repeat the fit.

"""

from __future__ import annotations

import argparse
import pathlib
import re
from collections.abc import Sequence

import numpy
from astropy.io import fits

from cherno.guider import get_proc_data


HERE = pathlib.Path(__file__).parent

# Inputs of the guider, and the results that were measured at the telescope.
KEYS = """CAMNAME EXPTIME EXPTIMEN DATE-OBS CCDTEMP GAIN OBSERVAT ALT AZ IPA RAFIELD
DECFIELD FIELDPA OFFRA OFFDEC OFFPA AOFFRA AOFFDEC AOFFPA SOLVED SOLVMODE FWHM RMS
FITMODE DELTARA DELTADEC DELTAROT DELTASCL""".split()

CENTROIDS = """x y a b flux cpeak x1 xstd y1 ystd aperflux valid fwhm mjd exposure
camera fwhm_valid""".split()

GAIA = "source_id ra dec pmra pmdec parallax phot_g_mean_mag bp_rp".split()

# Does not include the comments and history, which have paths and user names.
WCS_KEYS = re.compile(
    r"^(WCSAXES|CTYPE\d|EQUINOX|LONPOLE|LATPOLE|CRVAL\d|CRPIX\d|CUNIT\d|CD\d_\d|"
    r"(A|B|AP|BP)_(ORDER|\d_\d)|IMAGE[WH])$"
)


def select(hdu, columns: Sequence[str], name: str, header: fits.Header | None = None):
    """Returns a table with only some of the columns."""

    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name=col, format=hdu.columns[col].format, array=hdu.data[col])
            for col in columns
            if col in hdu.columns.names  # Tables without detections have less columns.
        ],
        name=name,
    )
    if header is not None:
        table.header.update({key: header[key] for key in KEYS if key in header})

    return table


def create_exposure(path: pathlib.Path, exposure_no: int):
    """Creates a file with the tables of all the cameras for an exposure."""

    hdus = fits.HDUList([fits.PrimaryHDU()])
    for camera in range(1, 7):
        proc = next(path.glob(f"proc-gimg-gfa{camera}?-{exposure_no:04d}.fits"))
        with fits.open(proc) as hdul:
            header = hdul[1].header
            hdus.append(select(hdul["CENTROIDS"], CENTROIDS, f"GFA{camera}", header))

            # These are the same for all the cameras.
            if camera == 1:
                gaia = select(hdul["GAIAMATCH"], GAIA, "GAIA")
                _, unique = numpy.unique(gaia.data["source_id"], return_index=True)
                gaia.data = gaia.data[numpy.sort(unique)]

                coords = "id xWok yWok zWok ix iy iz jx jy jz kx ky kz".split()
                hdus += [gaia, select(hdul["GFACOORD"], coords, "GFACOORD")]
                observatory = header["OBSERVAT"].lower()

        name = proc.with_suffix(".wcs").name.removeprefix("proc-")
        if (wcs_path := path / "astrometry" / name).exists():
            wcs = fits.getheader(wcs_path)
            cards = [card for card in wcs.cards if WCS_KEYS.match(card.keyword)]
            hdus.append(fits.ImageHDU(header=fits.Header(cards), name=f"WCS{camera}"))

    outpath = HERE / f"{observatory}-{path.name}-{exposure_no:04d}.fits.gz"
    hdus.writeto(outpath, overwrite=True)


def create_cutout(
    path: pathlib.Path,
    exposure_no: int,
    camera: int,
    x0: int,
    y0: int,
    size: int = 700,
):
    """Creates a file with a section of a calibrated image and its detections."""

    proc = next(path.glob(f"proc-gimg-gfa{camera}?-{exposure_no:04d}.fits"))
    with fits.open(proc) as hdul:
        header = hdul[1].header

        # The rounding is much smaller than the noise. Some pixels are negative, so do
        # not use unsigned integers.
        data = get_proc_data(proc)[y0 : y0 + size, x0 : x0 + size]
        data = data.round().astype("float32")
        image = fits.ImageHDU(data, name="RAW")
        image.header.update({key: header[key] for key in KEYS if key in header})

        table = select(hdul["CENTROIDS"], CENTROIDS, "CENTROIDS")
        for axis, start in [("x", x0), ("y", y0)]:
            table.data[axis] -= start
            table.data[f"{axis}1"] -= start

    inside = numpy.all(
        [(table.data[ax] > 0) & (table.data[ax] < size) for ax in "xy"],
        axis=0,
    )
    table.data = table.data[inside]

    name = proc.name.removeprefix("proc-") + ".gz"
    fits.HDUList([fits.PrimaryHDU(), image, table]).writeto(HERE / name, overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=pathlib.Path, help="Directory of the night.")
    parser.add_argument("exposures", type=int, nargs="+")
    parser.add_argument("--cutout", type=int, nargs=3, metavar=("CAMERA", "X0", "Y0"))
    args = parser.parse_args()

    for exposure in args.exposures:
        if args.cutout:
            create_cutout(args.path, exposure, *args.cutout)
        else:
            create_exposure(args.path, exposure)
