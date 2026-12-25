<h1 align="center"><img src="src/dolphin2mintpy/resources/logo.png" alt="Dolphin2MintPy logo" width="64" align="middle"> Dolphin2MintPy</h1>

<p align="center">
<a href="https://github.com/bcankara/Dolphin2MintPy/actions/workflows/ci.yml"><img src="https://github.com/bcankara/Dolphin2MintPy/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
<a href="https://doi.org/10.5281/zenodo.24745397"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24745397.svg" alt="DOI"></a>
</p>

Dolphin2MintPy writes MintPy's input files (`ifgramStack.h5` and `geometryRadar.h5` or `geometryGeo.h5`) directly from the unwrapped interferograms of a [Dolphin](https://github.com/isce-framework/dolphin) run, so that [MintPy](https://github.com/insarlab/MintPy) can correct and analyse them as a time series. Dolphin does not store the radar geometry and orbit metadata, so the loader takes them from an ISCE2 topsStack or from OPERA CSLC-S1 products, records the source of every value, and a `validate` command checks the result before MintPy is run.

![Process diagram: Dolphin outputs and side data go into dolphin2mintpy load, which writes the MintPy inputs; validate and MintPy read them](docs/assets/pipeline.svg)

## Installation

Dolphin2MintPy runs on Linux and macOS, the platforms of Dolphin and ISCE2. The dependencies are best installed from conda-forge. Python 3.10 or newer and MintPy 1.6.4 or newer are needed.

```bash
mamba create -n d2m -c conda-forge python=3.11 "mintpy>=1.6.4" rasterio h5py pyyaml pyproj textual rich
mamba activate d2m
git clone https://github.com/bcankara/Dolphin2MintPy.git
cd Dolphin2MintPy
pip install --no-deps -e .
```

In an environment where MintPy already runs, `pip install .` from the clone is enough. The CI workflow runs the test suite on Linux and macOS with Python 3.10 to 3.13.

Computational requirements: `load` reads the Dolphin products block by block. For the one-year Sentinel-1 stacks of the article (31 to 32 dates, 87 to 90 interferograms), its peak memory was 992 to 3,161 MiB, and the interferogram stack file it writes took 2.0 GB (radar geometry) to 7.4 to 8.5 GB (geocoded UTM grids) of disk space.

## Development version

The `main` branch holds the released version 1.0.0, which is the version of the article and of the Zenodo archive. Work on the next version (1.1.0) is on the [`develop`](https://github.com/bcankara/Dolphin2MintPy/tree/develop) branch: bug fixes and new functions that pass the test suite but are not released yet. The section "Unreleased" of its [changelog](https://github.com/bcankara/Dolphin2MintPy/blob/develop/CHANGELOG.md) lists them. To use it, in the environment from Installation:

```bash
git clone -b develop https://github.com/bcankara/Dolphin2MintPy.git
cd Dolphin2MintPy
pip install --no-deps -e .
dolphin2mintpy --version   # 1.1.0.dev0
```

The content of `develop` can change without notice, so use the released version for published results. Pull requests go to `develop`; it is merged into `main` when a version is released.

## Quick test

The example in [examples/demo](examples/demo) builds a small synthetic Dolphin stack with a known velocity. It then runs `load`, `validate` and MintPy and compares the MintPy velocity with the known one. In the environment from Installation, from the repository root:

```bash
bash examples/demo/run_demo.sh
```

It takes about 20 s and ends with `OK: within 0.1 mm/yr`. The working files go to `${TMPDIR:-/tmp}/d2m_demo` (or to a directory given as the first argument), and [examples/demo/expected_validation.json](examples/demo/expected_validation.json) holds the summary of a reference run.

The test suite runs with pytest (about 15 min on a laptop):

```bash
pip install pytest
pytest -q
```

A real example dataset (a Dolphin run over a 400 × 600 crop near Corcoran, California, with its OPERA inputs and expected outputs) is archived at [Zenodo](https://doi.org/10.5281/zenodo.24745397) as `d2m_example_corcoran.tar.gz`; the archive contains its own instructions.

## Screenshots

Run `dolphin2mintpy` with no arguments to open the full-screen interface, which works in any terminal, also over SSH.

<table>
<tr><td align="center" width="50%"><img src="docs/assets/tui_0_start.svg" alt="Start screen" width="420"><br><sub>Start screen</sub></td><td align="center" width="50%"><img src="docs/assets/tui_0_menu.svg" alt="Main menu" width="420"><br><sub>Main menu</sub></td></tr>
<tr><td align="center" width="50%"><img src="docs/assets/tui_1_run.svg" alt="1. Choose the Dolphin run" width="420"><br><sub>1. Choose the Dolphin run</sub></td><td align="center" width="50%"><img src="docs/assets/tui_2_side.svg" alt="2. Side data (ISCE2 or OPERA)" width="420"><br><sub>2. Side data (ISCE2 or OPERA)</sub></td></tr>
<tr><td align="center" width="50%"><img src="docs/assets/tui_3_output.svg" alt="3. Output directory" width="420"><br><sub>3. Output directory</sub></td><td align="center" width="50%"><img src="docs/assets/tui_4_options.svg" alt="4. Options" width="420"><br><sub>4. Options</sub></td></tr>
<tr><td align="center" colspan="2"><img src="docs/assets/tui_5_results.svg" alt="5. Run load and validate, then the next MintPy command" width="420"><br><sub>5. Run <code>load</code> and <code>validate</code>, then the next MintPy command</sub></td></tr>
</table>

The same steps can be scripted:

```bash
dolphin2mintpy init --dolphin-dir ./dolphin --out run.yaml
dolphin2mintpy load run.yaml
dolphin2mintpy validate run.yaml --html report.html   # before MintPy
dolphin2mintpy mintpy-config --mintpy-dir ./mintpy
```

## Documentation, citation and licence

- User guide (inputs, outputs, run file and options): [docs/usage.md](docs/usage.md); validation checks: [docs/validation.md](docs/validation.md); metadata sources: [docs/metadata_sources.md](docs/metadata_sources.md); design: [docs/architecture.md](docs/architecture.md); example: [examples/workflow_example.md](examples/workflow_example.md).
- Reproducing the article: the analysis scripts, run configurations and result tables behind the article are archived with release 1.0.0 at [Zenodo](https://doi.org/10.5281/zenodo.24745397) (`experiments_and_results.zip`).
- Questions and bug reports: [GitHub issues](https://github.com/bcankara/Dolphin2MintPy/issues).
- Cite as in [CITATION.cff](CITATION.cff): Kara, B. C., Dolphin2MintPy, version 1.0.0, https://doi.org/10.5281/zenodo.24745397.
- MIT licence, see [LICENSE](LICENSE).
