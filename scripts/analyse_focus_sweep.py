#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-12-28
# @Filename: analyse_focus_sweep.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Measures the defocus blur (k) and the GFA focus offsets from an M2 focus sweep.

The sweep is a sequence of exposures of the same field, with focus corrections disabled,
in which M2 is moved to several positions around the best focus. The positions should be
in mixed order; otherwise a change in the seeing cannot be separated from the defocus.

For exposure i and camera c the model is

    FWHM^2 = s^2(t_i) + n_i + e_c + k^2 (S (M_i - M_0) + d_c)^2

where s^2(t) is a polynomial (the seeing), n_i is the random change of the seeing in
each exposure, which is common to all the cameras, e_c is the additional blur of each
camera, S is the focus sensitivity, M is the position of M2, and d_c is the focus offset
of the camera. The model is linear after expanding the square, and is solved with
generalised least squares. The uncertainties come from bootstrapping the exposures.

The best focus is the average of the cameras that are coplanar with the focal plane
(``--focus-cameras``). GFAs 2 and 5 are not used for this because their filters place
them above and below the focal plane. The LCO ``focus_curve`` script also ignores
them. Their offsets are still measured since cherno uses them to determine the focus.

The sweep only measures the offsets relative to each other. The reported offsets keep
the mean of the current ones (``--offsets``) for the coplanar cameras, and with it the
current zero point.

Examples
--------

    python scripts/analyse_focus_sweep.py LCO 61048:333-382

    python scripts/analyse_focus_sweep.py APO 61410:20-41 61412:15-36 \
        --root /data/gcam --output-dir ./sweep

"""

from __future__ import annotations

import pathlib
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import click
import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402
import polars  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.time import Time  # noqa: E402


N_CAMERAS = 6

# Magnification of each telescope, 1 + m^2.
FOCUS_SENSITIVITY = {"APO": 5.94, "LCO": 7.25}

# Values used at the telescopes in December 2026.
CURRENT_OFFSETS = {
    "APO": [-395.0, -155.0, -428.0, -341.0, 0.0, 566.0],
    "LCO": [64.0, 337.0, -325.0, -90.0, -567.0, 180.0],
}
# Cameras used to define the best focus.
FOCUS_CAMERAS = {"APO": [1, 3, 4, 6], "LCO": [1, 3, 4, 6]}

CURRENT_K = {"APO": 0.0026, "LCO": 0.0012}

COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


@dataclass
class Sweep:
    """Measurements of a sweep. ``fwhm2`` has shape (exposures, cameras)."""

    name: str
    exposure: numpy.ndarray
    time: numpy.ndarray  # Minutes since the first exposure.
    m2: numpy.ndarray
    rotator: numpy.ndarray
    fwhm2: numpy.ndarray


@dataclass
class SweepFit:
    """Results of the fit of a sweep."""

    k: float
    offsets: numpy.ndarray  # Relative to the mean of the focus cameras.
    blur: numpy.ndarray  # Additional FWHM^2, relative to the focus cameras.
    best_m2: float  # M2 position at which the focus cameras are, on average, in focus.
    baseline: numpy.ndarray  # FWHM^2 without defocus, for each exposure.
    model: numpy.ndarray
    used: numpy.ndarray
    sigma_camera: float
    sigma_seeing: float


def parse_sweep(value: str) -> tuple[int, int, int]:
    """Parses a sweep with format ``MJD:FIRST-LAST``."""

    match = re.fullmatch(r"(\d{5}):(\d+)-(\d+)", value)
    if match is None or int(match[2]) >= int(match[3]):
        raise click.BadParameter(f"{value!r} does not have the format MJD:FIRST-LAST.")

    return int(match[1]), int(match[2]), int(match[3])


def read_camera(path: pathlib.Path, focus_key: str, min_stars: int):
    """Returns the time, M2 position, rotator angle, and median FWHM^2 of a camera."""

    csv = path.parent / "extraction" / f"{path.stem}.csv"
    if not path.exists() or not csv.exists():
        return None

    header = fits.getheader(path, 1)
    if header.get(focus_key) is None:
        raise click.ClickException(f"{path} does not have the keyword {focus_key}.")

    # Images without detections have empty tables, read as strings.
    stars = polars.read_csv(csv, columns=["fwhm", "fwhm_valid"])
    stars = stars.cast(polars.Float64)
    fwhm = stars.filter(polars.col("fwhm_valid") == 1)["fwhm"].drop_nulls().to_numpy()

    fwhm2 = float(numpy.median(fwhm**2)) if len(fwhm) >= min_stars else numpy.nan

    return (
        Time(header["DATE-OBS"], scale="tai").mjd,
        float(header[focus_key]),
        float(header.get("IPA") or numpy.nan),
        fwhm2,
    )


def read_sweep(
    root: pathlib.Path,
    observatory: str,
    mjd: int,
    first: int,
    last: int,
    focus_key: str = "FOCUS",
    min_stars: int = 2,
) -> Sweep:
    """Reads the images and the extraction tables written by cherno."""

    suffix = "n" if observatory == "APO" else "s"
    exposures = list(range(first, last + 1))
    paths = [
        root / str(mjd) / f"gimg-gfa{camera}{suffix}-{exposure:04d}.fits"
        for exposure in exposures
        for camera in range(1, N_CAMERAS + 1)
    ]

    with ThreadPoolExecutor(8) as executor:
        data = list(
            executor.map(lambda path: read_camera(path, focus_key, min_stars), paths)
        )

    rows = []
    for ii, exposure in enumerate(exposures):
        cameras = data[ii * N_CAMERAS : (ii + 1) * N_CAMERAS]
        valid = [camera for camera in cameras if camera is not None]
        fwhm2 = [numpy.nan if camera is None else camera[3] for camera in cameras]
        if numpy.isfinite(fwhm2).sum() < 4:
            continue
        rows.append((exposure, *valid[0][0:3], fwhm2))

    if len(rows) == 0:
        raise click.ClickException(f"No valid exposures found in {root / str(mjd)}.")

    time = numpy.array([row[1] for row in rows])

    return Sweep(
        name=f"{mjd}:{first}-{last}",
        exposure=numpy.array([row[0] for row in rows]),
        time=(time - time.min()) * 1440,
        m2=numpy.array([row[2] for row in rows]),
        rotator=numpy.array([row[3] for row in rows]),
        fwhm2=numpy.array([row[4] for row in rows]),
    )


def fit_sweep(
    sweep: Sweep,
    sensitivity: float,
    focus_idx: list[int],
    order: int = 2,
) -> SweepFit:
    """Fits the model to a sweep.

    ``focus_idx`` are the indices of the cameras that define the best focus. All the
    cameras are used to measure k.

    The random change of the seeing in each exposure is included in the covariance
    matrix. This way the differences between cameras, which do not depend on the seeing,
    have more weight than the average FWHM of each exposure.

    """

    n_exp = len(sweep.m2)
    m2_ref = sweep.m2.mean()
    defocus = sensitivity * (sweep.m2 - m2_ref)

    # Scale the variables so that the matrix is well conditioned.
    scale = numpy.abs(defocus).max() or 1.0
    xx = defocus / scale
    tt = 2 * (sweep.time - sweep.time.min()) / (numpy.ptp(sweep.time) or 1.0) - 1

    # Parameters: quadratic term, constant and slope of each camera, seeing polynomial.
    # The constant of the seeing is included in the ones of the cameras.
    design = numpy.zeros((n_exp, N_CAMERAS, 1 + 2 * N_CAMERAS + order))
    design[:, :, 0] = xx[:, None] ** 2
    for camera in range(N_CAMERAS):
        design[:, camera, 1 + camera] = 1
        design[:, camera, 1 + N_CAMERAS + camera] = xx
    for power in range(1, order + 1):
        design[:, :, 2 * N_CAMERAS + power] = tt[:, None] ** power

    used = numpy.isfinite(sweep.fwhm2)
    var_camera, var_seeing = 0.01, 0.01
    inflate = numpy.ones(used.shape)
    params = numpy.zeros(design.shape[2])

    for n_iter in range(20):
        matrix, values = [], []
        for ii in range(n_exp):
            good = used[ii]
            if good.sum() < 3:
                continue
            cov = var_camera * numpy.diag(inflate[ii, good]) + var_seeing
            whiten = numpy.linalg.inv(numpy.linalg.cholesky(cov))
            matrix.append(whiten @ design[ii, good])
            values.append(whiten @ sweep.fwhm2[ii, good])

        params = numpy.linalg.lstsq(
            numpy.concatenate(matrix), numpy.concatenate(values), rcond=None
        )[0]

        residual = sweep.fwhm2 - design @ params
        common = numpy.nanmedian(residual, axis=1)
        individual = residual - common[:, None]

        # The factor accounts for the median calculated for each exposure.
        dof = N_CAMERAS / (N_CAMERAS - 1)
        mad = 1.4826 * numpy.nanmedian(numpy.abs(individual[used]))
        var_camera = max(dof * mad**2, 1e-8)
        var_common = (1.4826 * numpy.nanmedian(numpy.abs(common))) ** 2
        var_seeing = max(var_common - var_camera / N_CAMERAS, 1e-8)

        # Start by reducing the weight of the outliers, so that they do not affect which
        # measurements are rejected, and finish with a normal fit without them.
        deviation = numpy.abs(individual) / numpy.sqrt(var_camera)
        if n_iter < 12:
            inflate = 1 + (deviation / 2) ** 2
        else:
            inflate = numpy.ones(used.shape)
            used = numpy.isfinite(sweep.fwhm2) & (deviation < 4)

    k2 = params[0] / scale**2
    if k2 <= 0:
        raise ValueError(f"{sweep.name}: the FWHM does not increase with the defocus.")

    constants = params[1 : 1 + N_CAMERAS]
    slopes = params[1 + N_CAMERAS : 1 + 2 * N_CAMERAS] / scale

    # Distance to the focus of each camera when M2 is at m2_ref.
    heights = slopes / (2 * k2)
    blur = constants - k2 * heights**2

    seeing = design[:, 0, 1 + 2 * N_CAMERAS :] @ params[1 + 2 * N_CAMERAS :]

    return SweepFit(
        k=float(numpy.sqrt(k2)),
        offsets=heights - heights[focus_idx].mean(),
        blur=blur - blur[focus_idx].mean(),
        best_m2=float(m2_ref - heights[focus_idx].mean() / sensitivity),
        baseline=blur[focus_idx].mean() + seeing + common,
        model=design @ params + common[:, None],
        used=used,
        sigma_camera=float(numpy.sqrt(var_camera)),
        sigma_seeing=float(numpy.sqrt(var_seeing)),
    )


def bootstrap(
    sweep: Sweep,
    sensitivity: float,
    focus_idx: list[int],
    order: int,
    n_boot: int,
):
    """Repeats the fit resampling the exposures. Returns k and offsets of each one."""

    rng = numpy.random.default_rng(1)
    n_exp = len(sweep.m2)

    results = []
    for _ in range(n_boot):
        idx = numpy.sort(rng.integers(0, n_exp, n_exp))
        if len(numpy.unique(sweep.m2[idx].round())) < 4:
            continue
        sample = Sweep(
            sweep.name,
            sweep.exposure[idx],
            sweep.time[idx],
            sweep.m2[idx],
            sweep.rotator[idx],
            sweep.fwhm2[idx],
        )
        try:
            fit = fit_sweep(sample, sensitivity, focus_idx, order=order)
        except (ValueError, numpy.linalg.LinAlgError):
            continue
        results.append([fit.k, *fit.offsets, fit.best_m2])

    if len(results) < 0.5 * n_boot:
        raise click.ClickException(f"{sweep.name}: the fit is not well constrained.")

    return numpy.array(results)


def measure_focus(fwhm2: numpy.ndarray, k: float, offsets: numpy.ndarray):
    """Measures the focus of each exposure with the fixed-curvature fit.

    Returns the distance to the focus at the focal plane, in microns.

    """

    result = numpy.full(len(fwhm2), numpy.nan)
    for ii, values in enumerate(fwhm2):
        good = numpy.isfinite(values)
        if good.sum() < 3:
            continue
        slope, _ = numpy.polyfit(
            offsets[good], values[good] - (k * offsets[good]) ** 2, 1
        )
        result[ii] = slope / (2 * k**2)

    return result


def response(
    sweep: Sweep,
    fit: SweepFit,
    sensitivity: float,
    k: float,
    offsets: numpy.ndarray,
    blur: numpy.ndarray | float = 0.0,
):
    """Returns the slope, bias, and scatter of the measured focus, in microns of M2.

    ``offsets`` must be relative to the mean of the focus cameras.

    """

    fwhm2 = numpy.where(fit.used, sweep.fwhm2, numpy.nan)
    measured = measure_focus(fwhm2 - blur, k, offsets) / sensitivity
    true = sweep.m2 - fit.best_m2

    good = numpy.isfinite(measured)
    slope, bias = numpy.polyfit(true[good], measured[good], 1)
    scatter = numpy.std(measured[good] - slope * true[good] - bias)

    return measured, float(slope), float(bias), float(scatter)


def get_warnings(sweep: Sweep, fit: SweepFit, sensitivity: float) -> list[str]:
    """Checks if the sweep is good enough to trust the results."""

    messages = []

    positions = numpy.unique(sweep.m2.round(-1))
    if len(positions) < 5:
        messages.append(f"only {len(positions)} different M2 positions (use 7).")

    # Cameras are in focus at these positions.
    vertices = fit.best_m2 - fit.offsets / sensitivity
    outside = (vertices < sweep.m2.min()) | (vertices > sweep.m2.max())
    if outside.any():
        cameras = ", ".join(f"GFA{ii + 1}" for ii in numpy.where(outside)[0])
        messages.append(f"the sweep does not reach the best focus of {cameras}.")

    # Correlation of the defocus with a smooth function of time. If it is high the
    # change in the FWHM may be due to the seeing.
    defocus2 = (sweep.m2 - fit.best_m2) ** 2
    trend = numpy.polyval(numpy.polyfit(sweep.time, defocus2, 2), sweep.time)
    variance = numpy.var(defocus2)
    if variance > 0 and numpy.var(trend) / variance > 0.5:
        messages.append(
            "the defocus changes smoothly with time, so k can be biased by the seeing. "
            "Use M2 positions in mixed order."
        )

    if numpy.ptp(sweep.time) > 45:
        messages.append(f"the sweep took {numpy.ptp(sweep.time):.0f} minutes.")

    rejected = 1 - fit.used.sum() / numpy.isfinite(sweep.fwhm2).sum()
    if rejected > 0.1:
        messages.append(f"{100 * rejected:.0f}% of the measurements were rejected.")

    return messages


def plot_sweep(sweep, fit, sensitivity, offsets, k, path: pathlib.Path):
    """Plots the focus curve of each camera and the focus measured in each exposure."""

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

    m2 = sweep.m2 - fit.best_m2
    grid = numpy.linspace(m2.min(), m2.max(), 200)

    for camera in range(N_CAMERAS):
        # Remove the seeing of each exposure so that only the defocus remains.
        values = sweep.fwhm2[:, camera] - fit.baseline
        curve = (fit.k * (sensitivity * grid + fit.offsets[camera])) ** 2
        style = {"color": COLOURS[camera], "marker": MARKERS[camera]}
        axes[0].plot(m2, values, ls="", ms=5, label=f"GFA{camera + 1}", **style)
        axes[0].plot(grid, curve + fit.blur[camera], color=COLOURS[camera], lw=1.5)

        axes[1].plot(
            m2, sweep.fwhm2[:, camera] - fit.model[:, camera], ls="", ms=5, **style
        )

    axes[0].set_title("Defocus blur of each camera")
    axes[0].set_ylabel("FWHM² − seeing² [arcsec²]")
    axes[0].legend(ncols=2)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_title("Residuals")
    axes[1].set_ylabel("FWHM² − model [arcsec²]")

    for label, values, colour, marker in [
        ("current k and offsets", (k, offsets), "#f47230", "o"),
        ("from this sweep", (fit.k, fit.offsets, fit.blur), "#257de0", "s"),
    ]:
        measured, slope, *_ = response(sweep, fit, sensitivity, *values)
        label = f"{label} (slope {slope:.2f})"
        axes[2].plot(m2, measured, marker, color=colour, mec="w", label=label)

    axes[2].plot(grid, grid, "k--", lw=1, label="perfect")
    axes[2].set_title("Focus measured in each exposure")
    axes[2].set_ylabel("Measured M2 distance [µm]")
    axes[2].legend()

    for ax in axes:
        ax.set_xlabel("M2 distance from best focus [µm]")
        ax.grid(color="0.92")
        ax.set_axisbelow(True)

    fig.suptitle(f"Focus sweep {sweep.name}")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def combine(values: numpy.ndarray, errors: numpy.ndarray):
    """Weighted mean of several sweeps, along the first axis.

    The error is increased if the sweeps do not agree within their uncertainties.

    """

    if len(values) == 1:
        return values[0], errors[0]

    weights = 1 / errors**2
    mean = (weights * values).sum(0) / weights.sum(0)
    chi2 = (weights * (values - mean) ** 2).sum(0) / (len(values) - 1)

    return mean, numpy.sqrt(numpy.maximum(chi2, 1) / weights.sum(0))


@click.command()
@click.argument("OBSERVATORY", type=click.Choice(["APO", "LCO"], case_sensitive=False))
@click.argument("SWEEPS", nargs=-1, required=True)
@click.option(
    "--root",
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    help="Directory with the MJD folders. Defaults to the archive at Utah.",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=pathlib.Path),
    default=".",
    show_default=True,
    help="Where to save the plots.",
)
@click.option(
    "--focus-cameras",
    help="GFAs that define the best focus. Numbers with commas. Defaults to 1,3,4,6.",
)
@click.option("--focus-key", default="FOCUS", show_default=True, help="M2 keyword.")
@click.option("--sensitivity", type=float, help="Focus sensitivity.")
@click.option("--k", type=float, help="Current k, to compare [arcsec/micron].")
@click.option("--offsets", help="Current offsets, to compare. Six numbers with commas.")
@click.option(
    "--seeing-order",
    type=click.IntRange(0, 4),
    default=2,
    show_default=True,
    help="Order of the polynomial for the seeing.",
)
@click.option("--min-stars", type=int, default=2, show_default=True)
@click.option("--n-boot", type=click.IntRange(20), default=200, show_default=True)
def main(
    observatory: str,
    sweeps: tuple[str, ...],
    root: pathlib.Path | None,
    output_dir: pathlib.Path,
    focus_cameras: str | None,
    focus_key: str,
    sensitivity: float | None,
    k: float | None,
    offsets: str | None,
    seeing_order: int,
    min_stars: int,
    n_boot: int,
):
    """Measures k and the GFA focus offsets from focus sweeps.

    SWEEPS are one or more ranges of exposures with format MJD:FIRST-LAST.

    """

    observatory = observatory.upper()
    root = root or pathlib.Path(
        "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/data/gcam",
        observatory.lower(),
    )
    sensitivity = sensitivity or FOCUS_SENSITIVITY[observatory]
    k = k or CURRENT_K[observatory]

    current = numpy.array(CURRENT_OFFSETS[observatory])
    if offsets is not None:
        try:
            current = numpy.array([float(value) for value in offsets.split(",")])
        except ValueError:
            raise click.BadParameter("--offsets must be numbers.")
        if len(current) != N_CAMERAS:
            raise click.BadParameter("--offsets needs six values.")

    cameras = FOCUS_CAMERAS[observatory]
    if focus_cameras is not None:
        try:
            cameras = sorted({int(value) for value in focus_cameras.split(",")})
        except ValueError:
            raise click.BadParameter("--focus-cameras must be numbers.")
        if cameras[0] < 1 or cameras[-1] > N_CAMERAS:
            raise click.BadParameter("--focus-cameras must be between 1 and 6.")
    focus_idx = [camera - 1 for camera in cameras]

    # The mean of the current offsets sets the zero point.
    current_mean = current[focus_idx].mean()
    current = current - current_mean

    ranges = [parse_sweep(value) for value in sweeps]
    output_dir.mkdir(parents=True, exist_ok=True)

    all_values, all_errors = [], []

    for mjd, first, last in ranges:
        sweep = read_sweep(
            root,
            observatory,
            mjd,
            first,
            last,
            focus_key=focus_key,
            min_stars=min_stars,
        )

        # Number of positions needed to fit a parabola with a changing seeing.
        n_positions = len(numpy.unique(sweep.m2.round()))
        if len(sweep.m2) < 8 or n_positions < 4:
            raise click.ClickException(
                f"{sweep.name}: {len(sweep.m2)} valid exposures at {n_positions} M2 "
                "positions. At least 8 exposures and 4 positions are needed."
            )

        try:
            fit = fit_sweep(sweep, sensitivity, focus_idx, order=seeing_order)
        except ValueError as err:
            raise click.ClickException(str(err))

        samples = bootstrap(sweep, sensitivity, focus_idx, seeing_order, n_boot)
        low, high = numpy.percentile(samples, [16, 84], axis=0)
        errors = (high - low) / 2

        all_values.append([fit.k, *fit.offsets])
        all_errors.append(errors[0:-1])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rotator = numpy.nanmedian(sweep.rotator)

        click.secho(f"\nSweep {sweep.name}", bold=True)
        click.echo(
            f"  {len(sweep.m2)} exposures in {numpy.ptp(sweep.time):.0f} minutes, "
            f"M2 from {sweep.m2.min():.0f} to {sweep.m2.max():.0f}, "
            f"rotator {rotator:.0f} deg"
        )
        click.echo(
            f"  FWHM in focus {numpy.sqrt(max(numpy.median(fit.baseline), 0)):.2f} "
            f"arcsec, best M2 {fit.best_m2:.0f} +/- {errors[-1]:.0f}"
        )
        click.echo(f"  Best focus from GFAs {', '.join(map(str, cameras))}")
        click.echo(f"  k = {fit.k:.5f} +/- {errors[0]:.5f} arcsec/micron")
        click.echo("  camera  relative offset    current   extra blur [arcsec^2]")
        for ii in range(N_CAMERAS):
            click.echo(
                f"  gfa{ii + 1}  {fit.offsets[ii]:8.0f} +/- {errors[ii + 1]:<4.0f}"
                f"  {current[ii]:8.0f}   {fit.blur[ii]:8.3f}"
            )

        for label, values in [
            ("current values", (k, current)),
            ("this sweep    ", (fit.k, fit.offsets, fit.blur)),
        ]:
            _, slope, bias, scatter = response(sweep, fit, sensitivity, *values)
            click.echo(
                f"  focus fit with {label}: response {slope:.2f} (ideal 1), "
                f"bias {bias:.0f}, scatter {scatter:.0f} microns of M2"
            )

        for message in get_warnings(sweep, fit, sensitivity):
            click.secho(f"  WARNING: {message}", fg="yellow")

        path = output_dir / f"focus-sweep-{observatory}-{mjd}-{first}-{last}.png"
        plot_sweep(sweep, fit, sensitivity, current, k, path)
        click.echo(f"  Plot: {path}")

    mean, error = combine(numpy.array(all_values), numpy.array(all_errors))

    click.secho(f"\nResult from {len(ranges)} sweep(s)", bold=True)
    if len(ranges) > 1:
        # Differences larger than the errors, and that matter for the focus.
        spread = numpy.ptp(numpy.array(all_values)[:, 1:], axis=0)
        bad = (spread > 100) & (spread > 3 * numpy.max(all_errors, axis=0)[1:])
        if bad.any():
            names = ", ".join(f"GFA{ii + 1}" for ii in numpy.where(bad)[0])
            click.secho(
                f"  WARNING: the sweeps disagree by more than 100 microns for "
                f"{names}. Find out why before using the averaged offsets.",
                fg="yellow",
            )

    click.echo(
        "  Values for the configuration file. The offsets of the GFAs that define"
    )
    click.echo("  the best focus have the same mean as the current ones:")
    click.echo(f"    focus_blur: {mean[0]:.5f}  # +/- {error[0]:.5f}")
    click.echo("    focus_offset:")
    for ii in range(N_CAMERAS):
        click.echo(
            f"      gfa{ii + 1}: {mean[ii + 1] + current_mean:.0f}"
            f"  # +/- {error[ii + 1]:.0f}"
        )


if __name__ == "__main__":
    main()
