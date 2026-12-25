# Usage

Details of the run file, the interactive mode and the conventions of `load`. The overview is in the [README](../README.md).

## Run file

`init` writes this file; every key is also an option of `load` or `validate`. Relative paths in the file are relative to the directory of the file.

```yaml
dolphin_dir: /data/site/dolphin
source: opera            # isce2 or opera: where the radar geometry and orbit metadata come from
out: /data/site/mintpy
overwrite: false
zeroed: auto             # auto, prefer or ignore
# ncorrlooks:            (unset: derived)

opera:                   # the section of the chosen source (isce2: isce_dir, meta_file, geom_dir,
  cslc_dir: /data/site/cslc        #                           baseline_dir, src_offset)
  static: /data/site/static/OPERA_L2_CSLC-S1-STATIC_T137-292329-IW2_20140403_S1A_v1.0.h5
  dem: /data/site/dem/dem.tif      # Dolphin does not store the DEM; init cannot detect it
  dem_datum: ellipsoid
  allow_partial_dem: false
  dem_georef_fix: true             # correct the half-pixel shift of an ISCE2 .vrt DEM (see below)

validate:
  # sample_pairs:        (unset: all pairs)
  # strict:              (unset: false)
```

`validate` exits with status 1 when a check is `FAIL`. With `--strict` (run file key `strict: true`) it does so also when a check is `WARN`, for use in scripts and batch jobs; the JSON summary then holds `strict: true`, and the text report says when warnings alone gave the status. `--no-strict` overrides the run file.

`examples/run_opera.yaml` and `examples/run_isce2.yaml` are complete examples.

## Interactive mode

`dolphin2mintpy` with no arguments in a terminal (or `dolphin2mintpy tui`; `wizard` is an alias) opens a full-screen interface built with [Textual](https://textual.textualize.io/). It draws everything in the terminal, so it needs no window and no browser and works over SSH and on a cluster login node. It starts with a start screen (the dolphin of the logo drawn in the terminal, the name, the author and the licence; any key or three seconds go on) and a main menu: 1 New load, 2 Load from run.yaml, 3 Validate an existing output, 4 Show metadata of an output, 5 About, Q Quit. New load is the guided path of five steps; the bar at the top shows them: 1 Run, 2 Side data, 3 Output, 4 Options, 5 Run & check.

- **Menu.** Up and Down and Enter, or the number key, choose. *Load from run.yaml* opens a file picker and fills all five steps from the file, so that you land on step 5 with the summary. *Validate an existing output* asks for a MintPy output folder (it finds the Dolphin folder in `metadata_manifest.json`, or asks for it), runs the checks and shows the table; `h` writes the HTML report. *Show metadata of an output* lists the manifest as a table, fields that use a fallback value first. Esc on step 1 (or the Menu button) goes back to the menu.

- **1 Run.** On the left, a folder box with a Parent button and two tabs. *All folders* is a folder tree in which every folder that holds `dolphin_config.yaml` carries a "Dolphin run" tag; it is the tab you see first and it keeps at least 6 rows even on an 80 x 24 terminal. *Runs found (N)* lists the Dolphin runs in the current folder and up to three levels below it (hidden and very large folders are skipped, and the scan stops after 2 seconds). The line above the box names the folder the tree starts from; the box holds the selected folder (hover it for the full path). Type a path and press Enter to open another folder, or use Parent (Backspace) to go up. On the right, the summary of the selected folder (its name, its full path, input type, strides, grid, pairs, date range), or the message "Not a Dolphin run".
- **2 Side data.** The fields of the input type, pre-filled from the run where possible. Each field has a Browse button (a folder or file picker) and shows a green OK or a red message. When the folder the run read its CSLC or ISCE2 files from does not exist, the message names that path and says so, and points to Browse. The picker marks the folders you can choose ("MintPy output" or "Dolphin run") and fills the screen on a small terminal.
- **3 Output.** The MintPy output directory, with a warning when outputs already exist there; `load` asks before it replaces them.
- **4 Options.** Zeroed products, DEM vertical datum and partial DEM (OPERA), NCORRLOOKS, crop offset (ISCE2).
- **5 Run & check.** The summary of all settings and three actions: Run load + validate, Save run.yaml, or Both. The work runs in the background, the screen stays responsive, a progress bar and a live log show what happens. When it is done the Results tab lists every validation check (PASS green, WARN amber, FAIL red, INFO and N/A grey; a long detail wraps under the check name), and the Next step tab holds the next MintPy command, which `c` copies to the clipboard where the terminal allows it, and the buttons for the HTML report and `smallbaselineApp.cfg`. The big button then reads "Back to menu" instead of offering to run again.

On a terminal under 38 rows (the SSH default is 80 x 24) the buttons are drawn flat and the menu shows a small dolphin, so that every step keeps its folder tree, results rows and buttons in view.

Keys: Tab and Shift+Tab or the arrow keys move, Enter chooses, Esc goes back, Ctrl+N goes on, `q` quits (it asks first while a run is in progress or when a step holds entries that are not saved; a finished load or a saved run file counts as saved), Ctrl-C leaves at once with status 130, F2 switches between the dark and the light theme. The mouse works as well. Without a terminal, `dolphin2mintpy` prints the help and exits with 0. If the terminal cannot run the interface (for example `TERM=dumb`), the command says so and points to `dolphin2mintpy init` and `dolphin2mintpy load run.yaml`, which need no terminal control. "Save run.yaml" writes the file from the same settings and stops; `dolphin2mintpy load run.yaml` runs it later, for example in a batch job.

The images below show the screens of the interface for the OPERA input type.

1. The start screen and the main menu.

![Start screen: the dolphin over its rings, the name, the author, the repository and the licence](assets/tui_0_start.svg)

![Main menu: New load, Load from run.yaml, Validate an existing output, Show metadata of an output, About, Quit](assets/tui_0_menu.svg)

2. Step 1: the Dolphin runs found, the folder tree with the tags, and the summary of the selected run.

![Step 1: list of Dolphin runs found, folder tree with Dolphin run tags, summary of the selected run](assets/tui_1_run.svg)

3. Step 2: the side data of the OPERA input type, each field checked.

![Step 2: CSLC-S1 directory, STATIC file and DEM raster with a green OK on each field](assets/tui_2_side.svg)

4. Step 3: the output directory.

![Step 3: MintPy output directory with a green OK that it can be written](assets/tui_3_output.svg)

5. Step 4: the options.

![Step 4: zeroed products, DEM vertical datum, partial DEM switch and NCORRLOOKS](assets/tui_4_options.svg)

6. Step 5 after the run: summary, progress, validation verdict and the results table (the next MintPy command is on the Next step tab).

![Step 5: summary, progress bar, validation verdict and results table](assets/tui_5_results.svg)

## ISCE2 DEM given as a `.vrt` (OPERA source)

ISCE2 writes a geographic DEM as a raw file with an ISCE `.xml` (the coordinate of the *centre* of the first pixel) and a GDAL `.vrt`; an ENVI `.hdr` written by GDAL carries the pixel *corner* (the `map_info` header that ISCE2 itself writes holds the centre and is ignored). The `.vrt` renderer of ISCE2 (`renderVRT` in the `isceobj` package) puts the centre coordinate into the `GeoTransform` as if it were a corner, so a DEM read through that `.vrt` is shifted by half a pixel (12.5 m east and 15.4 m south for a 1 arc-second DEM at 36 degrees north); GDAL reads what the `.vrt` says, and its ISCE driver reads the `.xml` the same way. When the DEM has an ISCE `.xml` or `.hdr` next to it, `load` compares the two georeferences. If they differ by exactly half a pixel it warps with the corner georeference of the sidecar, logs a message and records `DEM_GEOREF` (`corrected`) and `extras.opera.dem_georef` (sidecar, both transforms, shift in metres) in the manifest. `--no-dem-georef-fix` (run file key `dem_georef_fix: false`) keeps the georeference GDAL reads and records `shifted_not_corrected`. A DEM without a sidecar is never changed, so a GeoTIFF or VRT copied from the shifted `.vrt` keeps the shift and the tool cannot see it: give `--dem` the ISCE `.vrt` or `.xml` with its sidecar files, not a copy. The shift is on both axes together; a half-pixel match on one axis only is `inconclusive`. `validate` reports the condition as `geometry.dem_georef`.

## Conventions

- **Strided pixels.** Dolphin labels output pixel `j` with the centre of the full-resolution block `[j*s, (j+1)*s)` but computes it from the full-resolution sample `j*s + s//2`. The two positions coincide for an odd stride and differ by half a full-resolution pixel for an even one. Geometry layers (static layers, DEM, slant range, ISCE2 geometry) are read at the position of the phase sample for any stride; `X_FIRST`/`Y_FIRST` stay the Dolphin label. For an even stride the sample is therefore half a full-resolution pixel (2.5 m east, 5 m south for a 5 m x 10 m OPERA grid with strides (2, 2)) from the label; `extras.opera.stride_sampling` in the manifest records it.
- **`LAT_REF`/`LON_REF` of a geocoded UTM stack** are UTM corner coordinates in metres, as MintPy's `prep_hyp3.py` writes them when `Y_UNIT` is `meters`; `save_hdfeos5` converts them to the scene footprint. MintPy's `iono_tec.py` reads `LON_REF` as degrees, so that step does not suit a UTM stack. The corners in degrees are in the manifest.
- **`CENTER_INCIDENCE_ANGLE`** is the incidence at the centre pixel of the grid (MintPy's rule) for both input types.
- **OPERA polarisation and STATIC file.** The CSLC dataset is found by its polarisation name (`/data/HH` for an HH product; there is no `/data/VV` then); the STATIC file must carry the same `burst_id` and `track_number` as the CSLC files. Mission, platform, pass and look direction are not part of that identity.
- **Crop offset of an ISCE2 input.** The offset of the Dolphin input inside the full ISCE2 grid is `--src-offset X0 Y0` (source `user`; when the trace below is certain and gives another value, `load` stops), or it is traced: every Dolphin input VRT is followed through all of its crop levels (a VRT with one source whose `SrcRect` has the VRT size and whose `DstRect` starts at (0, 0)) down to the raster it was cut from, and the offsets are added. The traced offset counts as proven (source `derived`) only when that raster has the size of the full-resolution geometry, or when the offset is (0, 0) and the Dolphin input has the full-resolution size. Otherwise (a source size that differs or is unknown, an input that is a plain raster smaller than the geometry, no readable input) `load` stops and asks for `--src-offset`; with `--allow-untested` the traced offset is used, labelled `fallback`, and the finding is written to `D2M_UNTESTED`. The manifest records the source and the proof in `extras.isce2.src_offset_source` and `src_offset_detail`.
- **OPERA runs over several bursts.** Dolphin processes each burst and stitches the interferograms into one grid. Give `--static` a directory with one STATIC file per burst (they are paired by the burst id inside the files) and add `--allow-untested`. The bursts are the ones named in Dolphin's `cslc_file_list`; each needs one CSLC file per date, and all must come from one pass of one track in one UTM zone. The static layers are pasted in burst order, a later burst replacing an earlier one, as in Dolphin; where bursts overlap, the difference of the line-of-sight components is recorded in `extras.opera.burst_overlap`, and a median above 0.0015 stops the load. Orbits, Bperp and `HEADING` come from the burst nearest to the centre of the grid (`extras.opera.primary_burst`), and Bperp is computed at that centre. A burst that does not start on a whole output pixel gives a warning, because Dolphin pastes it at the nearest pixel (up to half a pixel off). This was checked with three adjacent Sentinel-1 bursts (two along the track, two in neighbouring subswaths): the loaded line of sight equals the STATIC layers of each burst, and in the overlaps Dolphin keeps the last burst. The phase of two bursts differs in the overlap, so look at the seams of the stitched interferograms before interpreting small signals there.
- **Tested envelope and `--allow-untested`.** `load` stops with a message that names the finding when the input is outside what has been tested: a polarisation other than VV, VH, HH, HV, a platform that is not Sentinel-1 (S1A, S1B, S1C, S1D), several OPERA bursts in one run, or, for ISCE2, several reference `IW*.xml` files. A burst id that changes between dates remains an error. `--allow-untested` (run file key `allow_untested: true`) lets the load go on; the finding is then written to the HDF5 attribute `D2M_UNTESTED`, to the manifest (`D2M_UNTESTED`, `extras.untested`) and to the log, and `validate` reports it in `manifest.fallbacks` as a WARN.
