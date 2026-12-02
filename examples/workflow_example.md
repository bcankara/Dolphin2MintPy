# Workflow example

Two complete runs of the v1 commands, one per input type. The synthetic demo in
[`demo/`](demo/) runs the OPERA case end to end on a small generated stack.

## Prerequisites

- A finished Dolphin run: `dolphin_config.yaml`, `unwrapped/*.unw.tif`,
  `unwrapped/*.unw.conncomp.tif`, `interferograms/*.int.cor.tif`.
- The side data of the SLC stack Dolphin ran on (see the two cases below).
- An environment with MintPy, rasterio, textual and rich (README, Installation).

The input is always a Dolphin run. `--source isce2` or `opera` only says where the radar geometry
and orbit metadata come from, because Dolphin does not store them.

`dolphin2mintpy` without arguments (in a terminal) asks for everything below with selectable
prompts. `dolphin2mintpy init --dolphin-dir ./dolphin` writes a run file, pre-filled by detection,
that `dolphin2mintpy load run.yaml` and `dolphin2mintpy validate run.yaml` use; see
[run_isce2.yaml](run_isce2.yaml) and [run_opera.yaml](run_opera.yaml). The commands below give
the same settings as options.

Dolphin's input directory and the side data are only read. The output directory must be
separate from all of them.

## Case 1: ISCE2 topsStack, radar geometry

Side data: the topsStack root (`reference/IW*.xml`, `merged/geom_reference/*.rdr.full`,
`merged/baselines` or `baselines`). The ISCE2 Python package is not needed.

```bash
dolphin2mintpy info --dolphin-dir ./dolphin

dolphin2mintpy load \
    --dolphin-dir ./dolphin \
    --source isce2 \
    --isce-dir ./isce_stack \
    --out ./mintpy

dolphin2mintpy validate \
    --dolphin-dir ./dolphin --mintpy-dir ./mintpy --report ./mintpy/validation.json

dolphin2mintpy mintpy-config --mintpy-dir ./mintpy
smallbaselineApp.py ./mintpy/smallbaselineApp.cfg --work-dir ./mintpy
```

Options for this source:

| Option | Default | Use |
|---|---|---|
| `--meta-file` | `reference/IW*.xml` | a different reference XML |
| `--geom-dir` | `merged/geom_reference` | geometry in another place |
| `--baseline-dir` | `merged/baselines`, then `baselines` | baselines in another place |
| `--src-offset x0,y0` | detected from the SLC VRT files | set it if Dolphin's input was cropped and the VRTs are not available |

## Case 2: OPERA CSLC-S1, geocoded UTM, single burst

Side data: the CSLC `.h5` files Dolphin used, the CSLC-S1-STATIC `.h5` file for the burst, and a
DEM raster that covers the burst.

```bash
dolphin2mintpy load \
    --dolphin-dir ./dolphin \
    --source opera \
    --cslc-dir ./cslc \
    --static ./static/OPERA_L2_CSLC-S1-STATIC_T137-292329-IW2_20140403_S1A_v1.0.h5 \
    --dem ./dem/dem.tif --dem-datum ellipsoid \
    --out ./mintpy

dolphin2mintpy validate \
    --dolphin-dir ./dolphin --mintpy-dir ./mintpy --report ./mintpy/validation.json

dolphin2mintpy mintpy-config --mintpy-dir ./mintpy
smallbaselineApp.py ./mintpy/smallbaselineApp.cfg --work-dir ./mintpy
```

`--dem-datum` is recorded in the manifest; heights are used as given. If the DEM leaves more than
5 % of the valid grid without height, `load` stops; `--allow-partial-dem` accepts it. A stack with
more than one burst is refused: load one burst at a time.

## Result of `load`

```
mintpy/
  inputs/ifgramStack.h5
  inputs/geometryRadar.h5        (ISCE2)   or   inputs/geometryGeo.h5   (OPERA)
  metadata_manifest.json
```

`metadata_manifest.json` lists every attribute with its source; see
[../docs/metadata_sources.md](../docs/metadata_sources.md).

## Dolphin products named `.zeroed`

If `unwrapped/` holds `*.zeroed.tif` variants, `load` uses them when the set is complete and not
older than the plain files, and stops with a message when the situation is ambiguous. Choose
explicitly with `--prefer-zeroed` or `--ignore-zeroed` (also accepted by `info`).

## Exit status

`0` success, `1` `validate` found a FAIL, `2` input or usage error, `3` outputs exist (add
`--overwrite`). `--debug` prints the traceback of an error.
