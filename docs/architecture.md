# Architecture

dolphin2mintpy v1 reads a finished Dolphin run plus the side data of the SLC stack (ISCE2
topsStack or OPERA CSLC-S1) and writes MintPy's own input files, `inputs/ifgramStack.h5` and
`inputs/geometry{Radar,Geo}.h5`, together with `metadata_manifest.json`. MintPy's `load_data`
step then finds the files and uses them unchanged.

![process diagram](assets/pipeline.svg)

## Modules

All modules are in `src/dolphin2mintpy/`.

| Module | Role |
|---|---|
| `cli.py` | Argument parsing for `tui` (alias `wizard`), `init`, `load`, `validate`, `mintpy-config`, `info`; merges a run file with the options; maps exceptions to exit codes. |
| `runconfig.py` | The YAML run file: schema, reading with validation, commented writing, settings for `init`. |
| `detect.py` | Input type and side-data detection from `dolphin_config.yaml`, candidate files, a read-only summary of the Dolphin run, field checks. |
| `tui/` | Full-screen terminal interface (Textual) on top of `detect`, `runconfig`, `load` and `validate`: `app.py` (the five steps, the background run and the menu actions), `start.py` (start screen, main menu, About), `art.py` (the dolphin of the start screen as a pixel map of the logo), `checks.py` (validate an existing output, manifest table), `screens.py` (folder and file picker, confirmation), `widgets.py` (step bar, status note, directory tree with Dolphin or MintPy output tags), `discover.py` (bounded search for Dolphin runs), `model.py` (settings helpers), `theme.py` (colours and style sheet). |
| `report_html.py` | Table models of a validation report and the static HTML report (`validate --html`). |
| `loader.py` | `load()`: checks that the output is separate from every input, finds products, calls a source module, writes the outputs, writes the manifest. |
| `dolphin_io.py` | Read-only access to a Dolphin work directory: product discovery (`find_products`, including the `.zeroed` rules), `dolphin_config.yaml` (`read_dolphin_config`), grid checks, block reads. |
| `sources/isce2.py` | ISCE2 topsStack: metadata from `reference/IW*.xml` through `sources/isce_xml.py` (no `isce` import), decimated radar geometry, Bperp from the baseline files (read with MintPy's `isce_utils`). |
| `sources/opera.py` | OPERA CSLC-S1: metadata from the CSLC and STATIC HDF5 files, geometry from the static layers and a warped DEM, HEADING, slant range and Bperp from the orbits. |
| `sources/dem_georef.py` | Compares the GDAL georeference of a DEM with its ISCE `.xml`/`.hdr` sidecar and returns the corner georeference to warp with when the ISCE2 `.vrt` is shifted by half a pixel. |
| `sources/isce_xml.py` | Native reader of ISCE2 `IW*.xml`: radar metadata, and the orbit and range geometry that `validate` uses for its independent checks. |
| `geometry.py` | Rules shared by the source modules and `validate`, with no import of either: the `HEADING` against `azimuthAngle` residual (meridian convergence), wrapped angle differences, the strided sampling position (`strided_sample_transform`) and the `LAT_REF`/`LON_REF` corner order. Pure numpy. |
| `independent_source.py` | Source-side readings for `validate` only: sample positions of a strided grid, corner order, static-grid offset, ISCE2 range geometry and the VRT crop chain; imports nothing from the loader. |
| `independent_mintpy_keys.py` | Table of the metadata keys MintPy 1.6.4 reads (with `file:line`), built by an AST scan of the MintPy source; used by the `meta.unrecorded_attributes` check of `validate` only. |
| `independent_bperp.py` | Perpendicular baseline for `validate` only: Lagrange interpolation, bisection zero-Doppler time and its own baseline formula; imports nothing from `orbit.py` or the loader. |
| `orbit.py` | Orbit geometry from state vectors: Hermite interpolation, zero-Doppler time, heading, Bperp (ISCE2 sign convention). Pure numpy. |
| `writer.py` | Writes the stack and geometry HDF5 files with MintPy's layout helper; raster values are copied in row blocks, only the nodata mapping is applied. |
| `manifest.py` | `MetaRecorder` (value, source, detail per attribute), environment and acquisition sections, JSON output. |
| `stack_checks.py` | Checks of the stack as a whole, for `validate` only; imports nothing from the loader. |
| `validate.py` | Compares the written stack with the Dolphin rasters and re-reads the geometry from its source; returns a report with PASS, WARN, FAIL, INFO and N/A records (`N/A`: the check does not apply to the stack; counted apart, never a PASS). |
| `config.py` | Writes a `smallbaselineApp.cfg` for the pre-built inputs. |
| `constants.py` | Constants. |
| `resources/` | The logo that the HTML report embeds. |

## Data flow of `load`

1. Output location: `--out` may not lie inside an input directory and may not contain one.
   Existing outputs need `--overwrite` (exit status 3 otherwise).
2. `find_products` lists `*.unw.tif`, `*.unw.conncomp.tif` and `*.int.cor.tif` by `YYYYMMDD_YYYYMMDD`
   and rejects two files with the same date pair. A complete, current `.zeroed` set is chosen
   automatically; any other mix of plain and zeroed files stops with a message naming
   `--prefer-zeroed` and `--ignore-zeroed`.
3. A source module (`build_isce2` or `build_opera`) returns the recorder with all attributes, the
   geometry arrays and the pair Bperp values. Fields that had to use a substitute value carry the
   source `fallback`.
4. `writer` writes the stack (unwrapped phase, coherence, connected components, Bperp, dates) and
   the geometry file. The stack datasets copy the Dolphin raster values. The only mapping is
   nodata: connected-component 65535 becomes 0, NaN in unwrapped phase and coherence becomes 0, float16
   coherence becomes float32. The counts are stored in the manifest.
5. `manifest` adds `environment` and `acquisition` and writes `metadata_manifest.json`. If any step
   fails, the outputs written so far are removed.

## Decisions

- **Direct HDF5 writing.** `load` writes the files `load_data` expects, so MintPy reads them
  unchanged. MintPy's `check_loaded_dataset` is part of `validate`.
- **No change of raster values.** A reader can compare any stack pixel with the Dolphin raster;
  `validate` does exactly that for every pair (or a sample with `--sample-pairs`).
- **Provenance for every attribute.** Each attribute has a source label and a detail text, and
  `fallback` values produce a warning. See [metadata_sources.md](metadata_sources.md).
- **Input directories are never written.** The output must be separate from all inputs.
- **Unsupported input is refused, not approximated.** Radar Dolphin outputs cropped with `bounds`
  stop with an error message. Input that is implemented but not yet tested on enough real data, such
  as OPERA runs over several bursts, needs `--allow-untested`.
- **Several OPERA bursts.** `sources/opera_bursts.py` pairs every burst with its STATIC file and pastes
  the layers in the order Dolphin pastes the interferograms; `independent_bursts.py` does it
  again for `validate`, by coordinates and without importing the loader.

## Exit status

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | `validate` reported at least one FAIL (with `--strict`: or WARN) |
| 2 | user or input error (message only; `--debug` shows the traceback) |
| 3 | outputs exist; use `--overwrite` |

## Tests

`tests/synth.py` writes small deterministic Dolphin, ISCE2-like and OPERA-like inputs. Tests run
rasterio, h5py and MintPy on generated data. `tests/test_e2e.py` runs `load`, `validate` and MintPy's
`load_data`, `reference_point` and `invert_network` steps. `tests/test_e2e_numeric.py` checks a
known LOS velocity through the same chain.
