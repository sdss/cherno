#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-24
# @Filename: test_extraction.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests of the extraction, centroiding, and measurement of the FWHM."""

from __future__ import annotations

import pathlib
import pickle

import numpy
import polars
import pytest
from astropy.io import fits

import cherno.extraction
from cherno import config
from cherno.extraction import (
    Extraction,
    apply_calibs,
    calculate_fwhm_from_ellipse,
)
from cherno.utils import set_worker_config

from .simulation import (
    AXIS_RATIO,
    BACKGROUND,
    EXPTIME,
    FWHM_TO_SIGMA,
    MJD,
    READ_NOISE,
    add_stars,
    get_header,
    write_image,
)


METHODS = pytest.mark.parametrize("method", ["marginal", "sextractor"])

X = numpy.array([500.3, 1000.6, 1500.2, 700.5, 1300.1])
Y = numpy.array([700.1, 1200.4, 400.8, 1600.5, 900.9])
PEAK = numpy.array([2000, 5000, 10000, 20000, 30000])


@pytest.fixture()
def create_image(observatory: str, tmp_path: pathlib.Path, calibs):
    """Returns a function to write an image with stars."""

    def _create_image(
        x=X,
        y=Y,
        peak=PEAK,
        fwhm: float = 1.3,
        camera: int = 1,
        noise: float = READ_NOISE,
        **header,
    ):
        data = numpy.random.default_rng(1).normal(BACKGROUND, noise, (2048, 2048))
        add_stars(data, x, y, peak, fwhm / config["pixel_scale"] * FWHM_TO_SIGMA)

        suffix = "n" if observatory == "APO" else "s"
        path = tmp_path / str(MJD) / f"gimg-gfa{camera}{suffix}-0012.fits"
        write_image(path, data, get_header(observatory, camera, **header))

        return path

    return _create_image


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
@METHODS
def test_centroids(observatory: str, create_image, method: str):
    """The centroids and fluxes of the stars are recovered."""

    data = Extraction(observatory, method=method).process(create_image())

    assert data.nregions == data.nvalid == len(X)

    # Regions are sorted by descending flux.
    regions = data.regions
    assert numpy.all(numpy.diff(regions["flux"]) < 0)

    order = numpy.argsort(-PEAK)
    assert regions["x"].to_numpy() == pytest.approx(X[order], abs=0.05)
    assert regions["y"].to_numpy() == pytest.approx(Y[order], abs=0.05)

    sigma = 1.3 / config["pixel_scale"] * FWHM_TO_SIGMA
    flux = 2 * numpy.pi * sigma**2 * AXIS_RATIO * PEAK[order]
    column = "aperflux" if method == "marginal" else "flux"
    assert regions[column].to_numpy() == pytest.approx(flux, rel=0.05)


@pytest.mark.parametrize(
    "method,tolerance",
    [
        ("sextractor", 0.05),
        ("marginal", 1.0),
        pytest.param(
            "marginal",
            0.05,
            marks=pytest.mark.xfail(
                strict=True,
                reason="#31: coordio<=1.19.0 swaps the axes in extract_marginal: x1 "
                "has the fractional part of the y coordinate and vice versa.",
            ),
        ),
    ],
)
def test_centroids_x1_y1(create_image, method: str, tolerance: float):
    """Tests the centroids used for astrometry.net and to cross-match with Gaia."""

    regions = Extraction("APO", method=method).process(create_image()).regions

    order = numpy.argsort(-PEAK)
    x1 = regions["x1"].to_numpy()
    y1 = regions["y1"].to_numpy()

    assert x1 == pytest.approx(X[order], abs=tolerance)
    assert y1 == pytest.approx(Y[order], abs=tolerance)


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
@METHODS
@pytest.mark.parametrize("fwhm", [1.0, 1.5, 2.0])
def test_fwhm(observatory: str, create_image, method: str, fwhm: float):
    data = Extraction(observatory, method=method).process(create_image(fwhm=fwhm))

    # The simulated stars are slightly wider along the y axis.
    expected = fwhm * (1 + AXIS_RATIO) / 2
    assert data.fwhm_median == pytest.approx(expected, rel=0.08)


@pytest.mark.parametrize("observatory", ["APO", "LCO"], indirect=True)
def test_metadata(observatory: str, create_image):
    path = create_image(camera=3)

    data = Extraction(observatory).process(str(path))

    assert data.image == str(path)
    assert data.path == path
    assert data.camera == "gfa3"
    assert data.exposure_no == 12
    assert data.mjd == MJD
    assert data.observatory == observatory
    assert data.field_id == 1234
    assert (data.field_ra, data.field_dec, data.field_pa) == (120.0, 30.0, 0.0)
    assert data.algorithm == config["extraction"]["method"]
    assert data.focus_offset == config["cameras"]["focus_offset"]["gfa3"]
    assert data.gain == 1.0
    assert data.exptime == EXPTIME
    assert data.ccd_temperature == -10.0

    # The time is the middle of the exposure.
    assert data.obstime.scale == "tai"
    assert data.obstime.iso == "2026-01-15 08:00:07.500"

    assert set(data.regions["mjd"]) == {MJD}
    assert set(data.regions["exposure"]) == {12}
    assert set(data.regions["camera"]) == {3}


@METHODS
def test_output_files(create_image, method: str):
    path = create_image()

    data = Extraction("APO", method=method).process(path, plot=True)

    root = path.parent / "extraction"
    table = polars.read_csv(root / "gimg-gfa1n-0012.csv")
    assert len(table) == data.nregions
    assert table["x"].to_numpy() == pytest.approx(data.regions["x"].to_numpy())

    plots = {pp.name for pp in root.glob("*.pdf")}
    if method == "marginal":
        assert plots == {"gimg-gfa1n-0012-marginal.pdf"}
    else:
        assert plots == {
            "gimg-gfa1n-0012-background.pdf",
            "gimg-gfa1n-0012-centroids.pdf",
        }


def test_csv_index(create_image):
    """The first column of the CSV file is the order in which stars are detected."""

    path = create_image()
    order = {}
    for method in ["marginal", "sextractor"]:
        data = Extraction("APO", method=method).process(path)
        assert "regions_id" not in data.regions.columns

        table = polars.read_csv(path.parent / "extraction" / "gimg-gfa1n-0012.csv")
        assert table.columns[0] == ("" if method == "marginal" else "regions_id")
        assert table.columns[1:] == data.regions.columns
        order[method] = table[:, 0].to_list()

    # SExtractor detects the stars from bottom to top. They are sorted by flux.
    assert order["sextractor"] == numpy.argsort(numpy.argsort(Y))[::-1].tolist()
    assert order["marginal"] == order["sextractor"]


def test_output_dir_absolute(create_image, tmp_path: pathlib.Path):
    output_dir = tmp_path / "output"

    Extraction("APO", output_dir=str(output_dir)).process(create_image())

    assert (output_dir / "gimg-gfa1n-0012.csv").exists()


@METHODS
def test_no_stars(create_image, method: str):
    data = Extraction("APO", method=method).process(create_image(x=[], y=[], peak=[]))

    assert data.nregions == data.nvalid == 0
    assert data.fwhm_median == -999.0
    assert {"x1", "fwhm_valid"} <= set(data.regions.columns)


def test_extract_marginal_fails(create_image, mocker):
    mocker.patch.object(
        cherno.extraction,
        "extract_marginal",
        side_effect=ValueError("bad image"),
    )

    with pytest.warns(UserWarning, match="extract_marginal failed .*bad image"):
        data = Extraction("APO").process(create_image())

    assert data.nregions == 0
    assert data.fwhm_median == -999.0


def test_marginal_fit_not_valid(create_image, mocker):
    """Detections for which one of the axes could not be fit are not valid."""

    extract_marginal = cherno.extraction.extract_marginal

    def extract_marginal_invalid(*args, **kwargs):
        regions = extract_marginal(*args, **kwargs)
        regions["yfitvalid"] = [0, 1, 1, 1, 1]
        return regions

    mocker.patch.object(
        cherno.extraction,
        "extract_marginal",
        new=extract_marginal_invalid,
    )

    data = Extraction("APO").process(create_image())

    assert data.nregions == 5
    assert data.nvalid == 4
    assert data.regions["valid"].to_list() == [0, 1, 1, 1, 1]
    assert data.regions["fwhm_valid"][0] == 0


def test_max_detections(create_image):
    extraction = Extraction("APO", marginal_params={"max_detections": 3})
    data = extraction.process(create_image())

    # Keeps the brightest detections.
    assert data.nregions == 3
    assert sorted(data.regions["x"]) == pytest.approx(sorted(X[-3:]), abs=0.05)


def test_border_detections(create_image):
    """Stars close to the border of the image are not used."""

    data = Extraction("APO").process(create_image(x=[25, 1000], y=[1000, 1000]))

    assert data.nregions == 1


def test_min_npix(create_image):
    extraction = Extraction("APO", method="sextractor")
    extraction.params["sextractor"]["min_npix"] = 1000

    data = extraction.process(create_image())

    assert data.nregions == len(X)
    assert data.nvalid == 0
    assert data.fwhm_median == -999.0


def test_calibrations(create_image, tmp_path: pathlib.Path):
    """The bias, dark, and flat are applied to the image."""

    path = create_image(noise=0.1, GAIN=2.0)

    bias, dark, flat = numpy.random.default_rng(5).uniform(size=(3, 2048, 2048))
    bias = 1000 * bias
    dark = 100 * dark
    flat = 0.8 + 0.4 * flat

    # Create a raw image for which the calibrated image is the original one.
    header = fits.getheader(path, 1)
    raw = fits.getdata(path, 1) * flat + dark / 2.0 * EXPTIME + bias
    raw_path = tmp_path / "raw" / str(MJD) / path.name
    write_image(raw_path, raw, header)

    for name, data in [("bias", bias), ("dark", dark), ("flat", flat)]:
        calib_path = tmp_path / f"{name}_test.fits"
        fits.PrimaryHDU(data).writeto(calib_path)
        config["calib"]["gfa1"][name] = str(calib_path)

    calibrated = apply_calibs(
        raw,
        *(config["calib"]["gfa1"][name] for name in ["bias", "dark", "flat"]),
        gain=2.0,
        exptime=EXPTIME,
    )
    numpy.testing.assert_allclose(calibrated, fits.getdata(path, 1), rtol=1e-4)

    data = Extraction("APO").process(raw_path)
    assert data.nvalid == len(X)
    assert sorted(data.regions["x"]) == pytest.approx(sorted(X), abs=0.05)


def test_invalid_method():
    with pytest.raises(ValueError, match="Invalid star finder"):
        Extraction("APO", method="daophot")


def test_params_do_not_modify_config():
    extraction = Extraction("APO", output_dir="x", marginal_params={"minarea": 1000})

    assert extraction.params["output_dir"] == "x"
    assert extraction.params["marginal"]["minarea"] == 1000
    assert config["extraction"]["output_dir"] != "x"
    assert config["extraction"]["marginal"]["minarea"] != 1000


def get_regions(**kwargs):
    """Creates a data frame with regions for testing the rejection."""

    fwhm = numpy.array([1.50, 1.51, 1.49, 1.52, 1.48, 1.50, 1.51, 1.49, 1.50, 5.0])
    regions = polars.DataFrame({"fwhm": fwhm}).with_columns(
        a=polars.lit(3.3),
        b=polars.lit(3.0),
        cpeak=polars.lit(10000.0),
        valid=polars.lit(1, polars.Int64),
        fwhm_valid=polars.lit(1, polars.Int64),
    )
    for key, value in kwargs.items():
        regions[0, key] = value

    return regions


@pytest.mark.parametrize(
    "values",
    [
        {"cpeak": 65000.0},  # Saturated
        {"b": 1.0},  # Very elongated
        {"b": 3.3},  # Perfectly round. Probably a cosmic ray or hot pixel.
        {"valid": 0},
    ],
)
def test_reject_sigclip(values: dict):
    regions = Extraction("APO").reject(get_regions(**values))

    # The first one is invalid because of the shape and the last one is an outlier.
    assert regions["fwhm_valid"].to_list() == [0] + [1] * 8 + [0]


def test_reject_nreject():
    extraction = Extraction("APO", rejection_method="nreject", nreject=[1, 2])
    regions = extraction.reject(get_regions())

    valid = regions.filter(polars.col("fwhm_valid") == 1)
    assert len(valid) == 7
    assert valid["fwhm"].min() == 1.49
    assert valid["fwhm"].max() == 1.51


def test_reject_nreject_few_regions():
    """The number of regions rejected is reduced until there are some left."""

    extraction = Extraction("APO", rejection_method="nreject", nreject=4)
    regions = extraction.reject(get_regions()[0:5])

    assert regions["fwhm_valid"].sum() == 1


@pytest.mark.parametrize("n_regions", [1, 2])
def test_reject_nreject_all_rejected(n_regions: int):
    """Does not loop forever if there are not enough regions to reject any."""

    extraction = Extraction("APO", rejection_method="nreject", nreject=[2, 3])
    regions = extraction.reject(get_regions()[0:n_regions])

    assert regions["fwhm_valid"].to_list() == [1] * n_regions


def test_reject_invalid_method():
    with pytest.raises(ValueError, match="Invalid rejection method"):
        Extraction("APO", rejection_method="bad").reject(get_regions())


def test_calculate_fwhm_from_ellipse():
    regions = polars.DataFrame({"a": [3.0], "b": [3.0]})
    result = calculate_fwhm_from_ellipse(regions, pixel_scale=0.2)

    assert result["fwhm"][0] == pytest.approx(0.2 * 3 / FWHM_TO_SIGMA)
    assert "fwhm" not in regions.columns


def test_multiprocess(mocker):
    """`.multiprocess` uses the multiprocessing context for the platform."""

    pool = mocker.patch.object(cherno.extraction, "get_mp_context").return_value.Pool
    pool.return_value.__enter__.return_value.map = lambda func, images: images

    assert Extraction("APO").multiprocess(["a", "b"], n_cpus=2) == ["a", "b"]
    assert pool.call_args.args == (2,)

    # The processes use the current configuration.
    assert pool.call_args.kwargs["initializer"] is set_worker_config
    assert pickle.loads(*pool.call_args.kwargs["initargs"]) == cherno.config
