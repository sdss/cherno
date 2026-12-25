# AGENTS.md

## Mission

`cherno` is the SDSS-V guider actor. It exposes the GFA (Guide, Focus, and Acquisition) cameras through `fliswarm`, extracts sources from the images, solves the astrometry of each camera with astrometry.net and by cross-matching with Gaia, fits the pointing of the telescope with [coordio](https://github.com/sdss/coordio), and sends corrections in RA, Dec, rotation, and focus to the telescope. It runs at both APO and LCO as a [CLU](https://github.com/sdss/clu) legacy actor that exposes commands and SDSS-style keywords over TCP/IP and talks to other actors through Tron.

`cherno` is an `asyncio` application. It moves the telescope during science operations, so the correctness and safety of the corrections matter more than convenience.

Keep changes small, correct, and consistent with the existing architecture. Prefer the least invasive fix that preserves the behaviour of the actor and the CLI.

## Project structure

- `cherno/__init__.py` — Logger, version, and the global configuration (`config`), which is loaded for the observatory in `$OBSERVATORY`.
- `cherno/__main__.py` — The `cherno` command line interface (`click`), used to start and stop the actor.
- `cherno/guider.py` — The `Guider` class: astrometric solution, fitting, PID loops, corrections, and `proc-` images.
- `cherno/extraction.py` — Source extraction and FWHM measurement (`Extraction`, `ExtractionData`).
- `cherno/dataframes.py` — Conversions between pandas and polars data frames, and to FITS tables. The only module that imports pandas.
- `cherno/astrometry.py` — Runs `solve-field` with a timeout.
- `cherno/tcc.py`, `cherno/lcotcc.py` — Apply the corrections at APO (`tcc` actor) and LCO (`lcotcc` actor).
- `cherno/maskbits.py` — Guider and camera status flags.
- `cherno/utils.py` — Executor helpers and focus fit.
- `cherno/actor/actor.py` — The `ChernoActor` class and `ChernoState`, which stores the state of the guider.
- `cherno/actor/exposer.py` — The exposure loop.
- `cherno/actor/commands/` — Actor commands, one module per command. New modules must be imported in `cherno/actor/__init__.py`.
- `cherno/etc/` — Configuration files for each site (`cherno_APO.yml`, `cherno_LCO.yml`), astrometry.net configuration, and the JSON schema of the actor keywords (`schema.json`).
- `tests/` — `pytest` tests.
  - `tests/simulation.py` — Simulated GFA images with a known pointing, scale, and focus (`SimulatedField`), and a replacement for astrometry.net (`FakeAstrometryNet`).
  - `tests/data/` — Real exposures from APO and LCO, reduced to the tables and headers needed to repeat the fit, and sections of real images. Created with `create_data.py`.
  - `tests/test_real_data.py` — Repeats real exposures and compares the results with the values measured at the telescope.
  - `tests/conftest.py` — Fixtures: `actor` (mocked Tron connection), `command`, `simulate`, `get_guider`, and `observatory`, which can be parametrized to run a test at APO and LCO.
- `docs/sphinx/` — Sphinx documentation.
- `pyproject.toml` — Package configuration, dependencies, and `ruff`, `ty`, and `pytest` settings. Dependencies are managed with `uv` (`uv.lock`).

## Working rules

- Preserve backwards compatibility of the configuration files, the actor commands and keywords, and the files written by `cherno` (for example the headers and extensions of the `proc-gimg` images) unless a task explicitly requires a breaking change. Other actors and tools, such as `jaeger`, `hal`, and `boson`, depend on them.
- New or modified keywords must be added to `cherno/etc/schema.json`. The actor does not output keywords that fail the validation.
- Never change the logic that determines or applies the corrections (signs, units, PID terms, limits, enabled axes, or the criteria for rejecting a fit) without calling it out explicitly.
- Keep the code compatible with both observatories (APO and LCO). Site-specific values belong in the configuration files, not in the code. Changes to one configuration file usually need to be considered for the other.
- The configuration can be modified while the actor is running (`config set`). Read values from `config` when they are needed instead of caching them at import time.
- Do not block the event loop. Run blocking or CPU-heavy work (for example extraction or cross-matching) in an executor.
- Functions that run in a process executor cannot access the actor or its state. Use `cherno.utils.run_in_executor`, which runs them in a persistent pool with the current configuration. Never `fork` the actor, create a pool for each call, or wait for the processes in the event loop: that can freeze the actor (see [#38](https://github.com/sdss/cherno/issues/38)).
- Avoid unrelated refactors or broad cleanup in the same patch.
- Add or update tests for any bug fix or feature change that affects runtime behaviour. Use the simulated images in `tests/simulation.py` and the fixtures in `tests/conftest.py`. Tests must not require Tron, the cameras, the Gaia database, or astrometry.net.
- New and changed code should aim for full test coverage. This is not a blocking requirement, but uncovered lines in a change should be the exception, and the overall coverage should not decrease.
- Tests that affect the corrections must compare with the known truth of the simulation, including the sign, and run at both observatories.
- Known bugs are marked with a strict `xfail` and a reason that includes the issue number. When fixing one, remove the mark. Do not change the expected values of a test to make it pass without calling it out.
- Keep tests fast and independent of each other.
- Match the surrounding style and naming conventions of the file being edited.
- New Python files start with the same header as the existing files, followed by `from __future__ import annotations`.
- Use `cherno.log` for messages from the library. In actor commands, report to the user through the command (`command.info()`, `command.warning()`, `command.fail()`, etc.) and the actor keywords.
- Prefer to update the Sphinx documentation for usage and library changes. Use the `README.md` file for installation instructions and high-level descriptions.

### Python versions and dependencies

- `cherno` supports Python 3.12 to 3.15. Do not use syntax or standard library features that are not available in Python 3.12.
- `cherno` 1.4 and newer do not support CentOS 7 or NumPy 1. The `1.3.x` versions are the last ones that do.
- Use polars for data frames. `coordio` uses pandas: convert its data frames with `cherno.dataframes` as soon as they are received, and convert back just before calling it. Missing values are NaN, not null. Only the mocks of `coordio` and the database in the tests should use pandas.
- `cherno.dataframes` must work with pandas 2 and 3 (Python 3.15 only has wheels for the latter). In particular, with pandas 3 the arrays returned by `.to_numpy()` and `.values` can be read-only.
- Add dependencies with `uv add` (or `uv add --dev`) and keep `uv.lock` in sync. Do not upgrade unrelated packages in the lockfile.

### Git and GitHub workflow

- Do not commit or push anything without explicit permission.
- Unless explicitly asked, commit the changes directly to main, but do not commit and push in one action, since the user may change their mind and want to open a PR with the just committed changes.
- Try to follow the 72/80 rule for commit messages. It's OK to go a bit over 72 (but ideally no more than 80 characters) if necessary for clarity.
- Keep PR titles reasonably short (ideally no more than 60 characters but more if needed for clarity).
- Use the `gh` CLI for all GitHub interactions.
- When asked to work on an issue, assign it to the user, and create a branch prefixed with the type and issue number (for example `fix/42-short-description` or `feat/42-short-description`).
- Reference the issue number in commit messages, and include `Closes #42` (or `Fixes #42`) in the PR description so that GitHub links and closes the issue on merge.

### Maintaining the CHANGELOG.md file

- The second level header is the release version, in the format `## <version> - <release-date>` (for example `## 1.2.2 - April 28, 2026`). Possible subsections, in this order, are:
  - `### 🚀 New` for new features.
  - `### ✨ Improved` for improvements on existing features.
  - `### 🔧 Fixed` for bug fixes.
  - `### 💥 Breaking changes` for breaking changes.
  - `### ⚙️ Engineering` for behind-the-scenes changes that do not affect the user (packaging, linting, build system, etc.)
- Changes to the currently untagged version go under `## Next release`.
- Use `*` for the list items, as in the rest of the file.
- When opening a PR for a change, the change must be preceded by a link to the PR in the format `* [#<PR-number>](https://github.com/sdss/cherno/pull/<PR-number>): <text describing the change>`. Use full links, not bare `#<PR-number>` references. If a change comes from several PRs, link all of them, separated by commas.
- If a PR has multiple changes in the same subsection, list the PR once followed by a nested list with one sub-item per change.
- Keep the entries short, with items with PR numbers on top and ordered by PR.
- Always keep the Markdown files properly formatted and linted. Do not hard-wrap lines.
- Always refer to the product as `cherno`. If not using the code backticks, style as cherno instead of Cherno.

### Tagging

- When asked to tag, always confirm with the user if you do not receive a tag version or a semantic part to update (for example `Tag a new minor version`). The tag name should NOT be prefixed by a `v`. Update the version in `pyproject.toml` (and `uv.lock`), and update `CHANGELOG.md` by converting the `Next release` section to the released format. Commit as `Release <version>`.
- After tagging and pushing, bump the version to the next alpha release using PEP 440 format (e.g., from `1.2.2` bump to `1.2.3a1`) with a commit message `Bump version to <version>`. Do not add the `Next release` header in the `CHANGELOG` until the first change.
- Pushing a tag triggers the release workflow, which creates the GitHub release from `CHANGELOG.md` and publishes the package to PyPI.

## Validation commands

Run the smallest relevant validation for the scope of the change. Typical commands:

- `uv run pytest tests/` (add `-n auto` to run the full suite in parallel)
- `uv run ruff check cherno/ tests/`
- `uv run ruff format --check cherno/ tests/`
- `uv run ty check`

The guider tests need the `coordio` calibrations. Set `$WOKCALIB_DIR` to the colon-separated paths to `apo/wok_calibs/sloanFlatCMM` and `lco/wok_calibs/duPontFlatCMM` in a checkout of [fps_calibrations](https://github.com/sdss/fps_calibrations). Without them those tests are skipped; mention it when that happens.

For changes that affect dependencies or language features, also test the oldest and newest supported versions in a separate environment, for example `UV_PROJECT_ENVIRONMENT=/tmp/cherno-3.12 uv run -p 3.12 pytest tests/`.

If a `ty` diagnostic cannot be fixed, silence it on that line with `# ty: ignore[<rule>]` and a comment explaining why.

## Before finishing

- Verify the relevant checks pass before claiming completion.
- Summarise the verification commands and outcomes in the final response.
- Keep commit messages and PR summaries focused on the behaviour that changed.

## Communication expectations

- Be explicit about assumptions when something is ambiguous.
- Call out risk or edge cases when a fix changes observable behaviour, especially anything that affects the corrections sent to the telescope.
- If a task is blocked by missing context, ask for the required information instead of guessing.
