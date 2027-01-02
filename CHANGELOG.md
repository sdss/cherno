# Changelog

## Next release

### 💥 Breaking changes

* [#62](https://github.com/sdss/cherno/pull/62): Do not save the calibrated image in the `proc-` files, which reduces their size from about 3.7 to 0.14 MB. The first extension is still there, with the same header but without data, and the tables do not change. Use the new `cherno.guider.get_proc_data` function to recreate the calibrated image from the raw image and the calibrations in the header.


## 1.4.1 - January 1, 2027

### 🚀 New

* [#65](https://github.com/sdss/cherno/pull/65): Add `guider.camera_rejection` to the configuration, which repeats the fit without the cameras that do not agree with the others. It is disabled by default. Each camera is compared with a fit of the other cameras, and rejected if its RMS is greater than `min_rms` and than `max_median_ratio` times the median RMS of the others. It works in the same way with all the guiding algorithms, including the fast solution. It replaces `guider.fit_rms_sigma`, which had no effect when guiding and is now ignored.

### 🔧 Fixed

* [#63](https://github.com/sdss/cherno/pull/63): Changing the guide cameras with `set cameras guide` now has effect in the next exposure. Before, once the guider had converged, it kept using the previous cameras until it needed a new full solution.
* [#64](https://github.com/sdss/cherno/pull/64): Require `coordio` 1.19.2, which does not match several detections to the same Gaia star. Before, the additional matches increased the fit RMS of some cameras and biased the corrections, usually by a few hundredths of an arcsecond.

### ⚙️ Engineering

* [#64](https://github.com/sdss/cherno/pull/64): Remove the workaround for `coordio` failing with pandas 3, which is not needed with `coordio` 1.19.2.


## 1.4.0 - December 30, 2026

### 🚀 New

* [#61](https://github.com/sdss/cherno/pull/61): New focus options:
  * Add `guider.focus_fit_method` to the configuration. With `fixed_curvature` the focus is determined by fitting the square of the median FWHM of each camera with a parabola of known curvature, given by the new `focus_blur` option. This is more robust when the telescope is far from focus. The default, `parabola`, is the same fit as before. The method is written to the header of the `proc-` images as `FOCUSFIT`.
  * Add `focus_zero_point` to the configuration, the M2 position of the best focus at the fibres relative to the best focus of the GFAs, in microns. Focus corrections now move M2 to that position instead of to the best focus of the GFAs. It is -25 microns at LCO and zero (no change) at APO. The reported `delta_focus` is still relative to the GFAs. The zero point is written to the header of the `proc-` images as `FOCUSZP`.
  * Add `scripts/analyse_focus_sweep.py`, which measures `focus_blur` and the relative focus offsets of the GFAs from a focus sweep.

### ✨ Improved

* [#61](https://github.com/sdss/cherno/pull/61): Changes to the focus configuration:
  * Update the default `cameras.focus_offset` values to the ones currently used at APO and LCO. Previously the offsets were outdated at APO and zero at LCO.
  * Fit the focus and apply focus corrections by default at LCO (`guider.fit_focus` and `enabled_axes`).
  * Remove the `cameras.focus_weight` option and the weights in the focus fit, which were never used.

### 🔧 Fixed

* Require `sqlalchemy<2.1`. Newer versions use `psycopg` instead of `psycopg2` by default, which is not installed with `cherno`, and the Gaia queries failed with `No module named 'psycopg'`.

### ⚙️ Engineering

* Fix most of the warnings in the tests. Update astropy to 7.2.4 in the lockfile, which does not issue the `chararray` deprecation warnings with NumPy 2.5.


## 1.4.0b1 - December 27, 2026

### 💥 Breaking changes

* [#48](https://github.com/sdss/cherno/pull/48): Require Python 3.12, NumPy 2, and `sdss-coordio` 1.19.1 or newer. The version pins for CentOS 7 have been removed. The `1.3.x` versions are the last ones that support it.
* [#49](https://github.com/sdss/cherno/pull/49): Use polars instead of pandas. `ExtractionData.regions` is now a polars data frame. The tables in the `proc-` images and the CSV files do not change.

### ✨ Improved

* [#54](https://github.com/sdss/cherno/pull/54): Reduce the integral term of the RA and Dec corrections (`guide_loop.ra.pid.ti` and `guide_loop.dec.pid.ti`) from 0.01 to 0.002 at both sites. The previous value corrected too much.
* [#55](https://github.com/sdss/cherno/pull/55): Set the minimum rotation correction at APO (`guide_loop.rot.min_correction`) to 1 arcsec. Remove the value from the local configuration file, if it is there, to use the new one.
* At APO, `acquire --target-rms` does not apply the last correction, including the focus, once the target RMS has been reached. This saves about 10 seconds. Use `acquire --correct-at-target-rms` or set `guider.correct_at_target_rms` to restore the previous behaviour, which is still the default at LCO.

### 🔧 Fixed

* [#49](https://github.com/sdss/cherno/pull/49): Do not fail with the `sextractor` method if an image does not have detections, and do not loop forever with the `nreject` rejection method if there are only one or two.
* [#56](https://github.com/sdss/cherno/pull/56): Require `sdss-coordio` 1.19.1, which fixes the `x1` and `y1` centroids. The axes were swapped, with errors of up to one pixel in the positions used by astrometry.net and to cross-match with Gaia. The final fit uses `x` and `y`, which were correct. The marginal fits also converge better, which can slightly increase the measured FWHM (about 1% at LCO).

### ⚙️ Engineering

* Run the tests on the `1.4.x` branch.


## 1.3.0b1 - December 24, 2026

### ✨ Improved

* [#39](https://github.com/sdss/cherno/pull/39): Extract the images in a persistent pool of six processes instead of creating a new pool for each image. Add `extraction.timeout` to the configuration (30 seconds by default). If the extraction takes longer, or a process dies, the command fails and the pool is replaced.
* [#40](https://github.com/sdss/cherno/pull/40): Query the Gaia database, and fit the pointing with those sources, in a different process so that a slow or unresponsive database does not block the actor. Add `guider.gaia_timeout` to the configuration (20 seconds by default). Queries for several cameras now run at the same time.
* [#41](https://github.com/sdss/cherno/pull/41): Add `guider.astrometry_net_timeout` to the configuration (90 seconds by default). If `solve-field` takes longer it is killed and the exposure continues without that camera, or using Gaia. It is also killed if the command is cancelled; before it kept running.
* [#42](https://github.com/sdss/cherno/pull/42): Add `guider.tcc_timeout` to the configuration (20 seconds by default, 40 at LCO). It is the maximum time to wait for each correction sent to the telescope. Corrections that time out are not sent again. After `guider.max_tcc_timeouts` consecutive exposures with timeouts (3 by default) the guide loop fails.
* Support Python 3.13 to 3.15. The version pins required by CentOS 7 now only apply to Python 3.12 and older.

### 🔧 Fixed

* [#32](https://github.com/sdss/cherno/issues/32): Do not overwrite the enabled cameras with `set cameras guide` and `set cameras focus`.
* [#33](https://github.com/sdss/cherno/issues/33): Fix `config set --cast bool`, which set any value, including `False`, to `True`, and `--cast list`, which now expects a comma-separated list. Values that are not a valid boolean are rejected.
* [#34](https://github.com/sdss/cherno/issues/34): Do not fail to expose at APO when the status of some or all the FFS petals is unknown.
* [#35](https://github.com/sdss/cherno/issues/35): Do not fail to expose if the directory for the current SJD exists but does not have GFA images.
* [#36](https://github.com/sdss/cherno/issues/36): Accept or reject the Gaia cross-match solution of a camera using the number of detections that match a Gaia star. The error used before was not related to the quality of the match, and rejected good solutions and accepted wrong ones. Add `guider.gaia_matched_distance` (5 pixels), `guider.gaia_min_matched_fraction` (0.3), and `guider.gaia_min_matched_stars` (4) to the configuration. `guider.gaia_cross_correlation_min_error` is not used anymore.
* [#39](https://github.com/sdss/cherno/pull/39): Fix a deadlock that froze the actor during the extraction, usually in the first exposure of a `guide` or `acquire` command, with Python 3.12.8 and newer. The processes are not forked anymore, and the ones used by the previous command are stopped explicitly.
* At LCO, wait after corrections that include a rotation, for at least `guider.rot_min_wait` seconds (12 by default at LCO). The `lcotcc` can report that a rotation is done before the rotator moves, so the next exposure was taken during the rotation and the correction was often applied twice.
* Fix plotting of the SExtractor regions with recent versions of `matplotlib`.
* Fix `get-scale` when sigma-clipping does not return a full mask.
* Do not report `NON_IDLE` as a guider status name in Python 3.10.
* Fix `SolvePointing` failing with `pandas>=3` because `coordio` modifies read-only arrays.

### ⚙️ Engineering

* [#37](https://github.com/sdss/cherno/pull/37): Add a test suite that covers extraction, centroiding, the astrometric solution, guiding (including the closed loop), and the actor commands at both observatories using simulated GFA images and real exposures, and a workflow to run it in Python 3.10 to 3.15.
* Create the GitHub releases of pre-release versions in the release workflow.
* Add `AGENTS.md`.
* Type check with `ty` and set the `ruff` target version to Python 3.10.
* Remove unused dependencies `tables`, `numexpr`, `doc8`, and `coverage`.
* Update `certifi` in the lockfile to 2026.11.20 (CVE-2026-144304).


## 1.2.2 - April 28, 2026

### ✨ Improved

* Add retry when updating camera status or exposing.
* Update `sdss-coordio` dependency to `>=1.18.1`.

### ⚙️ Engineering

* Update workflow versions.


## 1.2.1 - August 05, 2025

### 🔧 Fixed

* Fix assertion check that was crashing the guide loop.


## 1.2.0 - July 29, 2025

### ✨ Improved

* Add `ccd_temperature` to the `ExtractionData` class and report if the CCD temperature is too high.

### 🔧 Fixed

* Pin several versions to avoid dependencies that require NumPy greater than 2.3.0, which requires GCC 9.3 or higher, which is not available in CentOS 7.


## 1.1.1 - February 26, 2025

### 🔧 Fixed

* Import `from simple_pid.pid import PID` which changed in `simple-pid` 2.0.


## 1.1.0 - February 26, 2025

### ✨ Improved

* Report boresight position in `astrometry_fit`.
* Add `--reset/--no-reset` flag to the `offset` command.
* Allow one retry when an exposure times out.

### ⚙️ Engineering

* Use `uv` for dependency management and packaging.
* Format code using `ruff`.
* Pin `numpy<2`.


## 1.0.0 - May 30, 2024

### 🚀 New

* [#19](https://github.com/sdss/cherno/pull/19) Major rewrite of the guide algorithm, now using Conor's `SolvePointing` class.

### 🔧 Fixed

* Fix a case in which the exposure time could increase in an uncontrolled way.


## 0.6.9 - April 18, 2024

### ✨ Improved

* [#18](https://github.com/sdss/cherno/pull/18) Two efficiency improvements:
  * The `wait_time` is only used when a correction has actually applied. Otherwise the next iteration start immediately.
  * Allow to specify a `--dynamic-exposure-time` that combined with `--max-exposure-time` can be used to set an initial short exposure time. If the field fails to solve the exposure time is automatically increased for the following iteration up to `--max-exposure-time`.

### 🏷️ Changed

* Set integral term for RA and Dec at APO to 0.01.


## 0.6.8 - February 27, 2024

### 🔧 Fixed

* Upgraded SQLAlchemy to `^2.0.0`. It seems that Pandas now requires `>=2.0` to run `read_sql` using a connection URI.
* Increased scale factor tolerance and `max_delta_scale_ppm` for LCO to account for the new IMB position and plate scale.
* Fixed docs building.


## 0.6.7 - February 7, 2024

### ✨ Improved

* [#17](https://github.com/sdss/cherno/pull/17) Allow to select what cameras to use for guiding or focusing by invoking `cherno set cameras [guide|focus] gfa2 gfa3 ...` (same as `cherno set cameras` but only affects guiding or focusing).


## 0.6.6 - January 15, 2024

### ✨ Improved

* Added a warning when a non-zero offset is used.
* Updated Pandas to 2.x.
* Bump `coordio` to 1.9.2 to use new `sdss-sep` package.


## 0.6.5 - December 10, 2023

### 🔧 Fixed

* Bump `sdsstools` to 1.5.5 to prevent an issue when pickling the `Guider` object in multiprocessing.

### ⚙️ Engineering

* Upgrade `astropy` to 6.0.0.


## 0.6.4 - December 7, 2023

### ✨ Improved

* Add `GFACOORD` extension to `proc-` frames with the `gfaCoords` table used during guiding.

### ⚙️ Engineering

* Stop supporting Python 3.9. Support for 3.12.
* Lint with `ruff`.
* Updated workflows for testing and releasing.


## 0.6.3 - July 28, 2023

### ✨ Improved

* Add a couple checks to reject fits where either all the cameras have bad fit RMS (controlled by the `guider.max_fit_rms` parameters) or the delta scale value is too large (`guider.max_delta_scale_ppm`).

### 🏷️ Changed

* Changed default rotation offset to -420 arcsec at APO and -365 arcsec at LCO.
* Changed default RA/Dec offsets to zero for APO.


## 0.6.2 - April 28, 2023

### 🔧 Fixed

* Use `sdss-coordio>=1.7.3` to exclude rejected cameras also for (normal) global RMS calculation.


## 0.6.1 - April 27, 2023

### 🔧 Fixed

* Use `sdss-coordio>=1.7.2` to exclude rejected cameras from global fit RMS calculation.
* Addressed a corner case in which if the guider fit was unsuccessful that could lead to an error.


## 0.6.0 - April 25, 2023

### ✨ Improved

* [#14](https://github.com/sdss/cherno/pull/14) Outputs fit RMS and rejects cameras with outlier fit RMS.

### 🏷️ Changed

* Apply RA/Dec corrections at LCO at the same time as rotator corrections.
* Changed rotation tolerance at LCO to 15 arcsec.
* Set the focus offset of all LCO cameras to zero. This prevents bad FWHM measurements when GFA1 (which had nominal focus offset zero) had bad FWHM, for example because of a galaxy, while the other cameras measured consistent FWHMs.

### 🔧 Fixed

* Only use measurements with RMS < 1 arcsec for the RMS and scale history.
* Use `get_sjd()` in `Exposer()` when determining the next sequence number for GFA exposures. This may be behind the `"Guider failed: The keyword filename_bundle was not output."`.
* Ignore corrections when delta is -999.0.


## 0.5.2 - January 15, 2023

### 🔥 Removed

* Removed the DAOPhot method and `photutils` dependency.

### ✨ Improved

* Upgraded the version of `coordio.extraction.extract_marginal()` to `coordio` 1.6.1.
* Limited the maximum number of detections to 50, sorted by flux, to speed up extraction.
* A few changes to source rejection.
* The FWHM returned with `astrometry_fit` now weights the offsets of the cameras so that cameras with large focus offsets count less towards the final value.

### 🏷️ Changed

* Use `--wait 15` by default at LCO when guiding/acquiring.

### 🔧 Fixed

* Fixed a couple references to `_acquisition_obj` that should be `_guider_obj` in `cherno set`.


## 0.5.1 - January 10, 2023

### 🏷️ Changed

* By default, apply one last correction after RMS reached.

### 🔧 Fixed

* Add back sigma-clipping to the median scale calculation.


## 0.5.0 - January 2, 2023

### 🚀 New

* [#10](https://github.com/sdss/cherno/issues/10) (COS-84) Added a `guide` command that replaces the current `acquire`. `acquire` is still there and does basically the same (they share the same code) but by default applies full corrections and is not continuous. `acquire` also accepts a `--target-rms` flag that will stop the acquisition process if that RMS is reached. In the future we may introduce more differences, with `acquire` aiming to quick acquisition, so some features may be disabled.
* [#11](https://github.com/sdss/cherno/issues/11) The marginal distribution extraction now uses the code from `coordio.extraction.extract_marginal()`.
* While the guide/acquire  loop is running, the guider status does not change to `IDLE`. If there is a delay between the loop iterations, the guider status will change to `WAITING`.


## 0.4.0 - December 20, 2022

### ✨ Improved

* Try to reconnect to the database if necessary when cross-matching with Gaia.
* Add `--fit-all-detections` flag for `cherno acquire` (default to `acquisition.fit_all_detections`) to adjust whether all detections or only the centre of each camera are used.
* `cherno get-scale` now calculates the weighted average, giving higher weigth to recent scale measurements.

### 🏷️ Changed

* Use astrometry.net 5200 indices for LCO.
* Use Gaia limit of `G<19` for APO

### 🔧 Fixed

* The cached Gaia query was not being used due to an issue retrieving the field ID.
* Fix typo in `--fit-all-detections`.


## 0.4.0b2 - October 20, 2022

### 🚀 New

* Added a `cherno config` command group that allows to change configuration parameters during runtime.

### ✨ Improved

* Improved how observatory configuration is managed. There is now a `set_observatory()` function that can be imported directory from `cherno` that allows to set the current observatory. On initial import, that function is called with the value of the `$OBSERVATORY` environment variable.


## 0.4.0b1 - October 15, 2022

### 🚀 New

* Added a new acquisition mode that uses cross-match with Gaia sources to generate a WCS solution for a field (see `coordio.guide.cross_match()`). This method first cross-correlates the detected regions with Gaia sources below a certain magnitude range (`acquisition.gaia_phot_g_mean_mag_max`) to determine the initial translation shift. It then uses a KD-tree nearest neighbout to determine the best matches and creates a WCS using Gaia astrometry. There are three different acquisition modes: `hybrid` (the default) that uses astrometry.net first and Gaia for the cameras that failed to solve; `astrometrynet` that uses only astrometry.net (the past behaviour); and `gaia` that uses Gaia cross-matching for all cameras.

### 🔧 Fixed

* The TCC module at APO was not applying negative rotator corrections!


## 0.3.2 - September 15, 2022

### 🚀 New

* `cherno acquire` now accepts a flag `--only-radec`. When passed, the RA and Dec offsets in the guide loop will calculated as a simple average translation between the GFA positions and the astrometric solutions. Rotation and scale are still measured and output as usual but they are not corrected. This approach is also used then the number of cameras solving is equal or below `config.acquisition.auto_radec_min` (set to 2 by default); this can be changed by setting the `--auto-radec-min` flag.

### ✨ Improved

* Allow to use all extracted regions (`config.acquisition.astrometry_net_use_all_regions`).

### 🔧 Fixed

* Calculate FWHM from all cameras with `fwhm_median > 0` instead of using cameras solved.


## 0.3.1 - September 11, 2022

### 🚀 New

* `version` command report the versions of astrometry.net, coordio, and fps_calibrations.
* `status` now reports the index paths for astrometry.net.

### ✨ Improved

* Split astrometry.net configuration for APO and LCO and use index_5200 for APO.


## 0.3.0 - September 11, 2022

### 🚀 New

* [#5](https://github.com/sdss/cherno/issues/5) Merge LCO changes.
* Split configuration between APO and LCO.
* Various changes to account for differences at LCO.
* Add `lcotcc.py` to apply corrections at LCO.
* Move most of the astrometry.net and fitting code to `coordio`.
* Implement full PID loop with `K`, `Ti` and `Td` terms.
* Separate RA/Dec corrections and PID coefficients.
* Added `converge` command.

### ✨ Improved

* Added an option to tweak the odds for astrometry.net to find a solution.
* Added option `--no-block` to `cherno acquire`.


## 0.2.0 - August 31, 2022

### 🚀 New

* [#2](https://github.com/sdss/cherno/issues/2) Output scale median.
* [#3](https://github.com/sdss/cherno/issues/3) Refactor extraction classes, use the DAOphot algorithm for extraction, and guide in focus.
* Allow to disable specific axes.
* Added PID and offset keywords.
* Added absolute offset parameter.
* Report `focus_data` for Boson plotting.

### ✨ Improved

* Allow to define what cameras to use.
* Output `PROCESSING` and `CORRECTING` guider states.
* Allow to reprocess raw images.
* Updated `focus_offset` values for APO.

* 🔧 Fixed

* Divide by `cos(dec)` when applying offset in RA.
* Use correct values for APO and LCO for focus sensitivity.


## 0.1.0 - January 7, 2022

### 🚀 New

* *Initial version.
* *Basic exposure and acquisition functionality using `astrometry.net`.
