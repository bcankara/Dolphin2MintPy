# Metadata sources

Every attribute `dolphin2mintpy load` writes into `inputs/ifgramStack.h5` and
`inputs/geometry{Radar,Geo}.h5` is recorded in `<out>/metadata_manifest.json` as
`{value, source, detail}`. This page lists the attributes, where each comes from per input type,
what happens when the source is missing, and which MintPy code reads the attribute.

The loader and source modules are the reference.

## Source labels

`source` is one of the values in `manifest.SOURCES` (`src/dolphin2mintpy/manifest.py`):

| Label | Meaning |
|---|---|
| `isce2_xml` | Read from the ISCE2 reference XML (`reference/IW*.xml`) by `sources/isce_xml.py`, which reproduces MintPy's `extract_isce_metadata` without the `isce` package. |
| `opera_cslc` | Read from the OPERA CSLC-S1 HDF5 files. |
| `opera_static` | Computed from the OPERA CSLC-S1-STATIC layers. |
| `orbit` | Computed from orbit state vectors (`src/dolphin2mintpy/orbit.py`). |
| `dolphin_config` | Read from `dolphin_config.yaml` of the Dolphin run. |
| `raster` | Read from the Dolphin output rasters (grid, geotransform). |
| `derived` | Computed from other recorded values; the formula is in the manifest `detail`. |
| `user` | A command line argument. |
| `fallback` | A substitute was used because the real source was missing. The loader prints a warning, and the manifest lists it under `warnings`. |

A key written with `mintpy=False` (for example `src_offset_x0y0`, `DEM_NAN_FRACTION`) is in the
manifest but is not an HDF5 attribute.

## Attributes

The attributes are set in `build_isce2` (`src/dolphin2mintpy/sources/isce2.py`), `build_opera`
(`src/dolphin2mintpy/sources/opera.py`) and `load` (`src/dolphin2mintpy/loader.py`); the
`detail` text of each field in the manifest names the exact input. Tolerances are the constants
`HEADING_TOL_DEG` (`isce2.py`) and `WAVELENGTH_TOL` (`opera.py`). MintPy line numbers refer to
MintPy 1.6.4 (`site-packages/mintpy`).

| Attribute | ISCE2 source | OPERA source | Fallback | Read by MintPy |
|---|---|---|---|---|
| `LENGTH`, `WIDTH` | `raster` (Dolphin unw) | `raster` | none; a mismatch with the geometry raises an error | every reader of the stack |
| `ALOOKS`, `RLOOKS` | `dolphin_config` strides y, x | same | none | `ifgram_inversion.py:524` (number of looks when `NCORRLOOKS` is absent) |
| `WAVELENGTH` | `isce2_xml`; checked against Dolphin `input_options.wavelength` | `opera_cslc` `input_burst_metadata/wavelength`; same check | none; a mismatch raises an error | `ifgram_inversion.py:910` (phase to metres, `-WAVELENGTH / 4 pi`) |
| `HEADING` | `isce2_xml` (ISCE2 `getENUHeading`) | `orbit`: velocity heading of the reference orbit at the scene-centre zero-Doppler time, ENU basis at the satellite position | none | `utils/utils.py:460-463` (mean heading when no azimuth file), `objects/resample.py:323`, `asc_desc2horz_vert.py:207` |
| `ORBIT_DIRECTION` | `isce2_xml` | `opera_cslc` `/identification/orbit_pass_direction` | none | `utils/plot.py:245`, `asc_desc2horz_vert.py:253`, `save_hdfeos5.py:151` |
| `PLATFORM` | `sen` (MintPy's name for Sentinel-1, the value MintPy's own ISCE path writes) | `sen`, derived from `platform_id` | ISCE2 only: `sen`, label `fallback`, when missing | `smallbaselineApp.py` (`Envisat` switches the local-oscillator-drift step on), `sensor.get_unavco_mission_name` (`S1`), `solid_earth_tides.py:78-82` |
| `D2M_MISSION` | `isce2_xml` `spacecraftname` of the reference and secondary XML files, e.g. `S1C,S1D` | `opera_cslc` `platform_id` of every date, e.g. `S1C,S1D` | none | not read by MintPy; records the exact missions |
| `ANTENNA_SIDE` | `isce2_xml`; `-1` (`derived`) when missing | `opera_cslc` `/identification/look_direction` | none | `save_hdfeos5.py:153`, `utils/readfile.py` |
| `CENTER_LINE_UTC` | `isce2_xml` | `opera_cslc`: seconds of day of the mid of `sensing_start`/`sensing_stop`, reference date | none | `tropo_pyaps3.py:59`, `tropo_opera.py:294`, `solid_earth_tides.py:76`, `timeseries2velocity.py:141` |
| `EARTH_RADIUS` | `isce2_xml` | `derived`: MintPy default 6 371 008.8 m | none | `utils/utils0.py:139`, `:197`, `:232` |
| `HEIGHT` | `isce2_xml` | `orbit`: mean orbit radius minus `EARTH_RADIUS` | none | `utils/utils0.py:140`, `:198`, `:233`; `objects/resample.py:324` |
| `RANGE_PIXEL_SIZE` | `derived`: full-resolution pixel size times `RLOOKS` | `derived`: CSLC `range_pixel_spacing` times `RLOOKS`; slant-range value of the radar-coded burst, informational on the geocoded grid | none | `utils/utils0.py:78`, `:138`, `:218`; `objects/resample.py:325` |
| `AZIMUTH_PIXEL_SIZE` | `derived`: full-resolution pixel size times `ALOOKS` | `orbit`: `abs(v) * azimuth_time_interval * EARTH_RADIUS / abs(r) * ALOOKS` at the scene centre | none | `utils/utils0.py:234`; `objects/resample.py:322` |
| `STARTING_RANGE` | `derived`: ISCE first sample plus `(x0 + RLOOKS//2) * full-res pixel size`, the range of the centre sample Dolphin decimates to | `opera_cslc` `starting_range` of the radar-coded burst; no meaning on the geocoded grid | none | `utils/utils0.py:78`, `:137`; `objects/resample.py:326` |
| `NCORRLOOKS` | `derived`: `Nw / ((rangeRes / dr_full) * (azimuthRes / da_full))`, `Nw = (2*hy+1) * (2*hx+1)` from Dolphin `half_window`. Pixel sizes are the slant-range spacing `dr_full` and the azimuth spacing on the orbit, `da_full = Vs * azimuthTimeInterval` (`Vs` = satellite speed at the burst mid time; `mintpy/utils/isce_utils.py:173-177`) | `derived`: `Nw * dx_cslc * abs(dy_cslc) / (rangeRes / sin(inc) * azRes)`. Pixel sizes are the ground spacings of the geocoded CSLC grid (`dx_cslc`, `dy_cslc`), not the on-orbit azimuth spacing; the range resolution is projected to the ground with `sin(inc)` | stride formula (`RLOOKS*ALOOKS` for `Nw`) with label `fallback` when `half_window` is missing; ISCE2 also `fallback` when the resolutions come from MintPy's `SENSOR_DICT`. `--ncorrlooks` overrides with label `user`. | `ifgram_inversion.py:520-527` (weights from coherence); the weight function `coherence2phase_variance` caps `L` at 80 (`simulation/decorrelation.py:295-297`), so a larger `NCORRLOOKS` has no further effect with the default weight function |
| `PROCESSOR` | `derived`: `isce` | `derived`: `isce`, ignored on geocoded files | none | `ifgram_inversion.py:915`, `:922` (unit conversion of offset datasets only), `objects/stackDict.py` |
| `CENTER_INCIDENCE_ANGLE` | `derived`: decimated `incidenceAngle` at `[L//2, W//2]`; mean of the non-zero pixels when that pixel is invalid (the MintPy rule, also used for OPERA) | `opera_static`: `incidenceAngle` at `[L//2, W//2]` of the grid; the mean of the valid pixels when that pixel is invalid | none | `utils/utils0.py:131-132` (returned directly by `incidence_angle`) |
| `LAT_REF1`..`4`, `LON_REF1`..`4` | `derived`: decimated latitude/longitude at the first and last zero-free rows | `derived`: UTM corner coordinates of the grid in metres (northing in `LAT_REF`, easting in `LON_REF`), ordered first line / near range, first line / far range, last line / near range, last line / far range, as MintPy `prep_hyp3.py:85-109` does for a geocoded product with `Y_UNIT = meters`; the corners in degrees are in `extras.opera.corners_latlon` | none | `save_hdfeos5.py:118-131` converts them with `utm2latlon` when `Y_UNIT` is not degrees; `tropo_pyaps3.py:362-368` uses them for a radar-coordinate file only; `iono_tec.py:153` reads `LON_REF1`/`LON_REF2` as degrees, so a geocoded UTM stack gives that step a wrong local solar time |
| `X_FIRST`, `Y_FIRST`, `X_STEP`, `Y_STEP`, `X_UNIT`, `Y_UNIT` | not written (radar geometry) | `raster`: Dolphin unw geotransform; units `derived` | none | geocoded-file readers (`utils/readfile.py`, `subset.py`) |
| `EPSG`, `UTM_ZONE` | not written | `opera_cslc` `/data/projection`; zone `derived` from the EPSG | none | `objects/coord.py:73` |
| `relative_orbit` | `isce2_xml` `trackNumber` | `opera_cslc` `/identification/track_number` | none | `save_hdfeos5.py` (required) |
| `beam_mode` | `isce2_xml`: `IW` (TOPS) | `derived`: `IW` (OPERA CSLC-S1 is Interferometric Wide) | none | `save_hdfeos5.py` (required) |
| `beam_swath` | `isce2_xml` swath number | `opera_cslc`: swath digit of `burst_id` | none | `save_hdfeos5.py` |
| `first_frame`, `last_frame` | `isce2_xml`: frame numbers from the ascending node time | not written (OPERA has no frame number; `save_hdfeos5` uses 0) | none | `save_hdfeos5.py` (optional) |
| `POLARIZATION` | `isce2_xml` | `opera_cslc` `/data` polarisation dataset | none | `save_hdfeos5.py` (optional) |
| `PRF` | `isce2_xml` | not written (not in the CSLC; `save_hdfeos5` uses 0) | none | `save_hdfeos5.py` (optional) |
| `DEM_VERTICAL_DATUM` | not written | `user` (`--dem-datum`); the DEM is warped as is, heights are not converted | none | not read |
| `DEM_GEOREF` | not written | `derived` or `user`: `no_sidecar`, `consistent`, `corrected` (ISCE2 `.vrt` half-pixel shift found and corrected), `shifted_not_corrected` (found, `--no-dem-georef-fix`), `inconclusive`; detail in `extras.opera.dem_georef` | none | not read |
| `STATIC_IDENTITY` | not written | `fallback` only when the STATIC file lacks `burst_id` or `track_number` under `/identification`; the fields it carries are compared with the CSLC stack (burst id case-insensitive) and a mismatch stops the load. Mission, platform, pass and look direction are recorded but not compared. The identity is in `extras.opera.static_identity` | see left | not read |
| `SLANT_RANGE_METHOD` | not written | `orbit`, or `fallback` (`spherical`) when no orbit exists; every CSLC carries an orbit, so the fallback is reachable only by calling the function directly | see left | not read |
| `D2M_UNTESTED` | written only with `--allow-untested` when the input is outside the tested envelope (unrecognised polarisation, platform that is not Sentinel-1, several reference `IW*.xml`): the findings, source `user`; also `extras.untested` | same | none | not read |
| `D2M_VERSION`, `D2M_SOURCE`, `DOLPHIN_STRIDES`, `DOLPHIN_VERSION`, `DOLPHIN_WORK_DIR` | `load` in `loader.py` | same | `DOLPHIN_VERSION` is omitted when neither the config nor the log has it | not read |

## Geometry datasets

| Dataset | ISCE2 | OPERA |
|---|---|---|
| `height` | `hgt.rdr.full`, centre-sample decimation | DEM warped to the Dolphin grid with a rasterio `WarpedVRT` (bilinear, exact transformer; NaN stays NaN; no vertical datum shift) |
| `latitude`, `longitude` | `lat.rdr.full`, `lon.rdr.full` | not written (geocoded file) |
| `incidenceAngle`, `azimuthAngle` | `los.rdr.full` bands 1 and 2 | from `los_east`, `los_north` of the STATIC file |
| `slantRangeDistance` | MintPy `utils.range_distance` | zero-Doppler range on the reference orbit at nodes every 32 Dolphin pixels, bilinear in between, per-pixel DEM height applied exactly |
| `shadowMask` | `shadowMask.rdr.full` | `layover_shadow_mask` codes 1, 2, 3 |

## DEM vertical datum (OPERA)

`load` stores the DEM heights unchanged. The warp onto the Dolphin grid (rasterio `WarpedVRT`) never applies a vertical shift, whatever vertical datum or compound CRS the DEM file declares. `--dem-datum` (`ellipsoid`, `geoid` or `unknown`) is only recorded in the manifest as `DEM_VERTICAL_DATUM`; for `geoid`, `load` logs an information message that the Bperp and slant-range targets use the heights as they are.

Other warpers (for example `gdal.Warp` on a VRT with a compound CRS when PROJ has the geoid grid) can apply a geoid shift without a message. The rasterio warp used here does not shift: the heights are the values stored in the DEM. If the DEM heights are orthometric and the ellipsoidal heights are needed, convert the DEM before `load`.

## Solid Earth tides (OPERA)

The OPERA CSLC-S1 files state whether the product applied a solid Earth tide correction in slant range and in azimuth (`metadata/processing_information/parameters/`, `los_solid_earth_tides_applied` and `azimuth_solid_earth_tides_applied`; `load` counts both in `extras.opera.solid_earth_tides`), and the solid Earth tide step of MintPy 1.6.4 (`mintpy.solidEarthTides`, default `no`; `solid_earth_tides.py`) subtracts a PySolid tide from the time series without reading them, so check the flags before switching that step on.

## DEM georeference (OPERA)

A DEM that has an ISCE `.xml` (pixel-centre `startingvalue`) or GDAL-written ENVI `.hdr` (`map info`, pixel corner) next to it (the `map_info` header of ISCE2 itself holds the centre and is ignored) is compared with its GDAL georeference by `sources/dem_georef.py`. ISCE2's `.vrt` renderer stores the centre coordinate as the corner, which shifts every pixel by half a pixel on both axes. A GeoTIFF or VRT copied from that `.vrt` keeps the shift and has no sidecar, so it is not detected; a half-pixel match on one axis only is `inconclusive`. When the origin of the raster differs from the sidecar corner by 0.5 pixel (tolerance 0.02) on an axis, `load` warps with the sidecar corner and the pixel size GDAL reads (the `.hdr` corner when there is one, else the `.xml` value minus half a pixel); any other difference is `inconclusive` and is not corrected. `extras.opera.dem_georef` holds the status, the sidecar files, the GDAL and corrected transforms, the pixel offsets and the shift in metres. `validate` repeats the detection (`geometry.dem_georef`) and applies the same correction when re-warping the DEM if the manifest says it was applied.

## Strided sampling position (OPERA)

Dolphin writes a strided raster with the corner of its input grid and a pixel size of `stride * spacing`, so the label of output pixel `j` is the centre of the full-resolution block `[j*s, (j+1)*s)`. The phase itself is the full-resolution sample `j*s + s//2`. The two agree for an odd stride; for an even stride the sample lies half a full-resolution pixel after the label.

Every geometry layer is read at the position of the phase sample, for any stride: the static layers at the pixel `s//2 + j*s` (`slice_static`), the DEM by bilinear interpolation at the centre of that pixel (`warp_dem(..., strides=(sy, sx))`), the slant range evaluated at the centre of that pixel (`slant_range_grid(..., strides=(sy, sx))`). `X_FIRST` and `Y_FIRST` stay the Dolphin label, so for an even stride the sample is `spacing / 2` away from the position the label implies: 2.5 m east and 5 m south for the 5 m x 10 m OPERA grid with strides (2, 2). The manifest records the offset in `extras.opera.stride_sampling`. For an odd stride the offset is zero and the arrays are the same bytes as a block-centre read would give. The ISCE2 source reads the same sample (`readfile` multilook starts at `int(step/2)`). `validate` re-reads with the same rule (`dolphin2mintpy.geometry`).

## Polarisation and static identity (OPERA)

The CSLC raster is named after its polarisation (`/data/VV`, `/data/HH`, ...); the loader finds the dataset by name and compares it with `input_burst_metadata/polarization` and with the Dolphin `input_options.subdataset`. The grid size comes from `/data/x_coordinates` and `/data/y_coordinates`. The polarisation is recorded in `extras.opera.polarisation`. A CSLC that holds several polarisation datasets is read through the one the Dolphin `subdataset` names (`extras.opera.polarisation.selected_by`); without a matching `subdataset` the load stops. The `subdataset` check runs before any other reading of the side data. The STATIC file is checked against the CSLC stack: `burst_id` and `track_number` under `/identification` must be equal, otherwise the load stops (the mission or platform is not compared: one STATIC product serves the CSLC files of every Sentinel-1 unit) (`extras.opera.static_identity`). `validate` reads the STATIC file again (`geometry.static_identity`).

## Several bursts (OPERA)

| Item | Value for a run over several bursts |
|---|---|
| orbits, `HEADING`, `PLATFORM`, wavelength, spacings | burst nearest to the grid centre (`extras.opera.primary_burst`) |
| `CENTER_LINE_UTC` | middle of the time from the first `sensing_start` to the last `sensing_stop` of the reference date |
| `STARTING_RANGE` | smallest value of the bursts |
| `beam_swath` | the swath digits joined, for example `12` for IW1 and IW2 (as MintPy's `prep_hyp3.py`) |
| incidence, azimuth, shadow mask | STATIC layers of all bursts, pasted in burst order |

`extras.opera.bursts` lists the CSLC files, the STATIC file, its identity and its offset for each burst.

## Perpendicular baseline

| Input | Source |
|---|---|
| ISCE2 | topsStack baseline files read with MintPy's `read_baseline_timeseries`; pair value is `mean(secondary) - mean(reference)`. A missing date is an error, never a zero. |
| OPERA | orbit state vectors of each CSLC: Hermite interpolation, zero-Doppler time by Newton iteration, ISCE2 topsStack sign convention (`orbit.py`). The target is the burst centre `input_burst_metadata/center` at the DEM height there; 0 m with a `BPERP_TARGET_HEIGHT` `fallback` entry when the DEM has no height there. For a run over several bursts the target is the centre of the stitched grid. |

## Other manifest sections

| Section | Content | Written by |
|---|---|---|
| `warnings` | one line per `fallback` field | `MetaRecorder` |
| `extras.environment` | python, numpy, h5py, rasterio, gdal (the library bundled with rasterio), mintpy, pyyaml, dolphin2mintpy versions, git commit or `unknown`, platform | `manifest.collect_environment` |
| `extras.acquisition` | relative orbit, subswaths, pass direction, platform, reference date, dates, pair count, `half_window`, `strides`, `network_type`, `max_bandwidth`; facts that cannot be found are `null` | `manifest.build_acquisition` plus the source modules |
| `extras.loader` | source, input and output paths, `zeroed_mode`, `zeroed_pairs`, `allow_partial_dem`, `dem_georef_fix` | `loader.py` |
| `extras.nodata_counters` | pixels mapped per pair and dataset | `writer.py` |
| `extras.bperp_timeseries` | Bperp per date (OPERA: also the target) | source modules |
| `extras.isce2`, `extras.opera` | source-specific diagnostics (offsets, input shapes, DEM NaN share, heading comparison, input file paths used by `validate`; ISCE2: `isce_dir` and `meta_file`, OPERA: `dem_georef`, `polarisation`, `static_identity`, `stride_sampling`, `corners_latlon`) | source modules |
