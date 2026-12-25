# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 1.1.0

Dataset values, attribute names, tolerances of the existing checks (except the wavelength one below)
and default exit codes are those of 1.0.0.

### Added

- OPERA source: several bursts per date (`--static` takes a directory with one STATIC file per
  burst). Each burst is matched with its own STATIC file, the geometry is merged in the order in
  which Dolphin stitches the bursts, and the line of sight of overlapping bursts is compared.
  The merge was checked with three adjacent bursts of track 137 (T137-292329-IW2, T137-292329-IW3
  and T137-292330-IW2, 6 dates, Dolphin 0.42.8) and with one burst cut into two overlapping parts.
  That is one area and one Dolphin version, so `--allow-untested` is still required. The bursts are
  in `extras.opera.bursts`, `primary_burst` and `burst_overlap` of the manifest.
- `validate --strict` (run file key `strict: true`): exit status 1 also when a check is `WARN`.
- `validate` checks `network.pairs_complete` (pairs that `dolphin_config.yaml` asks for and the stack
  lacks), `meta.manifest_values` (every attribute in both files against the manifest) and
  `geometry.height_range` (-500 to 9000 m).
- `validate` reports, not judged: `unwrap.closure` (share of pixels with a non-zero triplet closure)
  and `env.dolphin_version` (Dolphin version against the tested one).
- The manifest records the solid Earth tide flags of the CSLC files
  (`extras.opera.solid_earth_tides`).

### Fixed

- A Dolphin run with the default Sentinel-1 wavelength (c / 5.405 GHz) was refused with OPERA input:
  it differs by 4.7e-9 m from the rounded value in the CSLC files, and the tolerance was 1e-9 m. It
  is now 1e-8 m, in `load` and in `meta.wavelength`.
- OPERA source: a DEM with voids but no NoData tag was loaded as terrain (heights near -30 000 m).
  `load` now stops with a message. The heights of ISCE2 input are checked too, but negative voids
  are not found there, because ISCE2 `topozero` does not write heights below -500 m.
- `meta.bperp_independent` recomputes every pair, not ten; an error on the other pairs passed.
- `meta.bperp_independent` failed for a correct OPERA stack when the sign of a small Bperp (0.55 m
  in the example) changed between the target and a point 5 km away. The sign jump is now removed at
  the four outer points; the comparison at the target is as strict as before.
- Without a manifest, `REF_*` attributes are a `FAIL`, and the checks that need the manifest are
  `WARN` instead of `N/A`. `geometry.shapes` requires every dataset the loader writes.
- `~` in a path is expanded before the check that protects the input directories, and input paths are
  stored as absolute paths, so that `validate` works from another directory.
- `validate run.yaml` uses the zeroed mode recorded by `load`, not the value in the run file.
- `inputs/` may be a link to another file system. A link into an input directory is refused.
- `init` writes absolute side-data paths.
- ISCE2: relative input paths of Dolphin are looked up from the Dolphin directory first, then from
  the current directory.
- `git_commit` in the manifest is recorded only from the checkout of this package.
- SIGTERM and SIGHUP during `load` remove the staging directory, as Ctrl-C does.
- Files whose names start with a dot (macOS `._*` files) are ignored.

## [1.0.0] - 2026-12-02

### Added

**Loading**
- `dolphin2mintpy load`: writes MintPy's `inputs/ifgramStack.h5` and
  `inputs/geometry{Radar,Geo}.h5` directly from a Dolphin work directory plus ISCE2 topsStack or
  OPERA CSLC-S1 side data, and a `metadata_manifest.json`. Outputs are written to a staging
  directory and moved into place when all files exist.
- Input types: ISCE2 topsStack (radar geometry) and single-burst OPERA CSLC-S1 (geocoded UTM).
  Multi-burst OPERA stacks and cropped radar Dolphin outputs are refused with a message.
- Provenance of every attribute (`source` and `detail` in the manifest); values that use a
  substitute are labelled `fallback` and listed as warnings. Table: `docs/metadata_sources.md`.
- Manifest sections `environment` (versions, git commit, platform) and `acquisition` (relative
  orbit, subswaths, pass direction, platform, dates, `half_window`, strides, network).
- OPERA source: `HEADING` from the orbit velocity at the satellite position, `slantRangeDistance`
  from zero-Doppler range on the orbit, Bperp from the orbits with the ISCE2 sign convention,
  `NCORRLOOKS` from the Dolphin `half_window`, `CENTER_INCIDENCE_ANGLE` from the centre pixel of
  the grid (MintPy's rule).
- OPERA source: the raster dataset is found by its polarisation name (`/data/VV`, `/data/HH`, ...),
  the grid size comes from the coordinate arrays, and the polarisation is recorded in
  `extras.opera.polarisation`.
- OPERA source: `LAT_REF1..4` and `LON_REF1..4` are the UTM corner coordinates in metres, ordered
  as MintPy's `prep_hyp3.py` does for a geocoded product, so that `save_hdfeos5` converts them to
  the footprint of the grid; the corners in degrees are in `extras.opera.corners_latlon`.
- OPERA source: the STATIC file must carry the `burst_id` (case-insensitive) and
  `track_number` of the CSLC stack; a mismatch stops the load and the identity is recorded in
  `extras.opera.static_identity`. Mission and platform are not compared, so a STATIC product of
  one Sentinel-1 unit serves CSLC files of S1A, S1B, S1C and S1D.
- HDF-EOS5: both sources write the attributes `save_hdfeos5` reads (`beam_mode`, `relative_orbit`,
  `beam_swath`, `POLARIZATION`, and for ISCE2 `first_frame`, `last_frame`, `PRF`), so MintPy's
  `save_hdfeos5` runs on a loaded stack. `PLATFORM` is `sen` for Sentinel-1 from both sources and
  `D2M_MISSION` holds the exact missions (for example `S1C,S1D`).
- A CSLC with several polarisation datasets is read through the one named by Dolphin's `subdataset`.
- `--allow-untested` (run file key `allow_untested`): input outside the tested envelope
  (unrecognised polarisation, a platform that is not Sentinel-1, several reference `IW*.xml`
  files) stops the load with a message; with the option it loads and the acceptance is recorded
  in the `D2M_UNTESTED` attribute, the manifest and the log.
- Platform names `S1C` and `S1D` are Sentinel-1 names for the loader and for `meta.platform`.
- OPERA source: the acquisition-time consistency check compares times of day modulo 24 hours, so a
  burst acquired around midnight UTC is one burst.
- Strided sampling position (any stride, `dolphin2mintpy.geometry`): static layers, DEM and slant
  range are read at the position of Dolphin's phase sample, the full-resolution pixel
  `stride//2 + k*stride`. For an even stride this is half a full-resolution pixel from the
  Dolphin pixel label; the offset is recorded in `extras.opera.stride_sampling`. For odd strides
  the offset is zero.
- A DEM with an ISCE `.xml` or ENVI `.hdr` sidecar is compared with its GDAL georeference. An
  ISCE2 `.vrt` renders the pixel-centre coordinate as the pixel corner (half a pixel shift);
  `load` corrects it by default, logs it and records `DEM_GEOREF` and `extras.opera.dem_georef`.
  `--no-dem-georef-fix` / run file key `dem_georef_fix: false` turns the correction off. An ISCE
  `.xml` can be given as `--dem`.
- The OPERA DEM is warped with a rasterio `WarpedVRT` and the heights are stored unchanged;
  `--dem-datum` only records the datum in the manifest.
- ISCE2 source: `STARTING_RANGE` of the centre sample Dolphin decimates to, `NCORRLOOKS` from the
  Dolphin `half_window`, crop offset detected from the SLC VRT files, shape checks between the
  Dolphin output, the Dolphin input and the full-resolution geometry.

**Validation**
- `dolphin2mintpy validate`: pixel-by-pixel comparison of the stack with the Dolphin rasters,
  nodata masks, metadata checks, geometry re-read from the source, `HEADING` against
  `azimuthAngle` with meridian convergence, MintPy's `check_loaded_dataset`. Exit status 1 on FAIL.
- Check statuses: `PASS`, `WARN`, `FAIL`, `INFO` and `N/A`. A check that does not apply to the
  stack (for example the geocoded checks on a radar stack) is `N/A`; it is counted apart in the
  summary (`n_na`), the text, HTML and JSON reports and the interface, and is not a `PASS`.
- `matrix.unwrapPhase` and `matrix.coherence` compare the Dolphin raster after the cast to the
  stack dtype (float32), so a float64 raster passes when the stack holds `float32(source)`;
  a change after the load of any size still fails.
- `meta.bperp_closure` is `N/A` for a network without a closed triplet (single-reference network,
  chain or disjoint pairs); `meta.bperp_independent` still checks the values.
- `meta.unrecorded_attributes`: attributes of `ifgramStack.h5` or the geometry file that the
  loader did not write (manifest fields not exported to MintPy are excluded; dataset attributes
  included). `FAIL` for those MintPy reads (`REF_Y`, `REF_X`, `REF_LAT`,
  `REF_LON`, `REF_DATE` and the keys of `independent_mintpy_keys.py`, built from the MintPy 1.6.4
  source), `WARN` for others, `N/A` without a manifest.
- Checks of metadata that changes MintPy results: `meta.ncorrlooks` (present, finite, above 1,
  equal to the manifest and to the value derived from the Dolphin configuration), `meta.looks`
  (`ALOOKS`, `RLOOKS` equal to the strides), `meta.platform` (present, in MintPy's sensor table,
  a Sentinel-1 name), `geometry.latlon_complete` (radar `latitude`/`longitude` finite and non-zero
  over the whole array), `geo.corner_ref` (`LAT_REF`/`LON_REF` equal the grid corners),
  `geometry.static_identity` (OPERA STATIC burst id and track number against the stack), `info.incidence_mean`
  (mean incidence for reference).
- `meta.center_incidence_angle` compares the attribute with the incidence at the centre pixel of
  the geometry (the pixel `[L//2, W//2]`, mean of the valid pixels when it is invalid).
- `meta.center_line_utc` (`CENTER_LINE_UTC` against the middle of the sensing interval of the
  reference `IW*.xml` burst or of the reference CSLC; 1.2 s for ISCE2, which stores whole seconds,
  0.5 s for OPERA).
- `meta.bperp_independent` recomputes Bperp with `independent_bperp.py` (Lagrange interpolation,
  bisection zero-Doppler time, own baseline formula; no import from `orbit.py`), for OPERA at the
  manifest target (0.02 m) and four scene points; slope 1 +- 0.01 and, for ISCE2, 1 % of the
  largest baseline.
- ISCE2 crop offset: the VRT chain of every Dolphin input is followed to the raster it was cut
  from; an offset that is not proven by the size of that raster (or by an input of full size) stops
  the load and asks for `--src-offset` (`--allow-untested` keeps the traced offset, labelled
  `fallback`).
- Radar `slantRangeDistance`: 1 cm (or one float32 step) against `STARTING_RANGE` and
  `RANGE_PIXEL_SIZE`, and `geometry.source_reread.slantRangeDistance` against the reference XML.
- `independent_source.py`: the sample positions, the corner order, the static offset, the ISCE2
  range geometry and the crop chain that `validate` compares with the stack are read without
  `geometry.py`, `orbit.py` or `sources/`; the OPERA slant range is solved with
  `independent_bperp.py`.
- `geometry.source_offset`: the offset of the Dolphin grid in the source grid (OPERA static grid,
  ISCE2 crop) is found again from the files and compared with the manifest.
- `meta.azimuth_pixel_size` (OPERA): `AZIMUTH_PIXEL_SIZE` against the orbit speed.
- `--src-offset` that differs from an offset the VRT chain proves stops the load.
- `geometry.dem_georef`, `meta.orbit_direction` (against `HEADING` and the recorded pass
  direction), `meta.bperp_independent` (stored `bperp` against the orbits of `reference/IW*.xml`
  and `secondarys/<date>/IW*.xml`, or the CSLC orbits for OPERA) and `meta.slant_range_source`
  (`STARTING_RANGE`, `RANGE_PIXEL_SIZE` against `reference/IW*.xml`).
- Angle differences between the stack and the source (`azimuthAngle`) wrap at 360 degrees.
- The source re-read of a looked ISCE geometry file starts at `int(step/2)`, as MintPy's
  `readfile` does.
- The staging of `inputs/` for MintPy's `check_loaded_dataset` uses a symbolic link, a directory
  junction (Windows, no privilege), hard links or copies, in that order; nothing is written into
  the validated directory.
- `validate(..., progress=callable)` reports the number of pairs checked; `--html REPORT.html`
  writes one self-contained static page (inline CSS, no script) with the summary counts, the
  table of checks and the metadata manifest (field, value, source).

**Interface and commands**
- Full-screen terminal interface (`dolphin2mintpy` without arguments in a terminal, or
  `dolphin2mintpy tui`; `wizard` is an alias), built with Textual. It opens with a start screen
  and a main menu: New load, Load from run.yaml (fills all five steps from the file, including
  `sample_pairs`), Validate an existing output, Show metadata of an output (manifest table),
  About, Quit. New load has five steps: Dolphin run (runs found below the current folder, folder
  tree, summary), side data (checked fields, Browse picker; the DEM field accepts GeoTIFF, VRT,
  ISCE `.dem` and ISCE `.xml`), output, options, and run and check (background run, progress bar,
  live log, coloured results table, next MintPy command, HTML report, `smallbaselineApp.cfg`).
  The layout holds at the SSH default of 80 x 24; terminals under 38 rows get the compact
  layout. A Windows console, which does not set `TERM`, starts the interface; `TERM=dumb`, or an
  unset `TERM` on a POSIX system, prints a hint for `init` and `load`.
- Run file: `dolphin2mintpy init --dolphin-dir DIR [--out run.yaml]` writes a commented YAML file
  pre-filled from `dolphin_config.yaml`; `load run.yaml` and `validate run.yaml` run from it, and
  options on the command line override the file. Examples: `examples/run_opera.yaml`,
  `examples/run_isce2.yaml`.
- `dolphin2mintpy mintpy-config` (writes `smallbaselineApp.cfg` with every `mintpy.load.*` option
  at `auto`), `dolphin2mintpy info`, `python -m dolphin2mintpy`, and the `--debug`, `--overwrite`,
  `--no-overwrite`, `--prefer-zeroed`, `--ignore-zeroed`, `--ncorrlooks`, `--src-offset`,
  `--allow-partial-dem`, `--no-allow-partial-dem` options. Exit status: 0 ok, 1 validate FAIL,
  2 input error, 3 outputs exist, 130 interrupted.
- The non-interactive commands (`init`, `info`, `load`, `validate`, `mintpy-config`) do not import
  `textual` or `rich`.

**Packaging and project files**
- Install: conda-forge is the recommended source; `pip install .` works in an existing MintPy
  environment. Requirements: `mintpy>=1.6.4`, `rasterio>=1.4`, `pyproj`, `h5py`, `numpy`,
  `pyyaml`, `textual>=8.0`, `rich`; Python 3.10 to 3.13.
- Tests on synthetic Dolphin, ISCE2-like and OPERA-like data, including a numeric end-to-end test
  (known LOS velocity recovered by MintPy within 0.1 mm/yr). They run on Linux in the development
  environments. The CI workflow runs them on Ubuntu and macOS with Python 3.10 to 3.13 and
  builds the wheel (`twine check`, clean-environment install, import and resource smoke test).
- `examples/demo/` (synthetic demo; `expected_validation.json` is written from a run by
  `make_demo.py summary`), `docs/architecture.md`, `docs/metadata_sources.md`,
  `docs/usage.md`, `docs/validation.md`, `CITATION.cff`, `CONTRIBUTING.md`, issue templates and a
  pre-commit configuration.
