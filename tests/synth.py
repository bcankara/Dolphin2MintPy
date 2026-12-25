"""Deterministic synthetic Dolphin / ISCE2 / OPERA data for real (non-mocked) tests.

Everything is written into a caller-supplied directory (use ``tmp_path``) and is small
(< 1 MB per case). The generator returns dataclasses that carry the *truth* arrays and
constants so that tests can build exact oracles.

Layout written by :func:`make_dolphin_dir` (``<root>/dolphin``)::

    dolphin_config.yaml, dolphin.log
    unwrapped/<ref>_<sec>.unw.tif            float32, nodata 0
    unwrapped/<ref>_<sec>.unw.conncomp.tif   uint16, nodata 65535 (also 0 and labels 1..3)
    interferograms/<ref>_<sec>.int.cor.tif   float16 (float32 if GDAL < 3.11), nodata 0
    interferograms/temporal_coherence_average_<d0>_<dN>.tif, ps_mask_looked.tif

``kind="radar"``: no CRS, geotransform ``(0, sx, 0, 0, 0, sy)``, ``cslc_file_list`` of ISCE2
``*.slc.full.vrt``. ``kind="geo"``: EPSG 32610, geotransform from the OPERA CSLC grid,
``cslc_file_list`` of OPERA ``.h5`` files.

Grid conventions (identical to the real runs): the "full" grid ``full_shape=(L, W)`` is the
ISCE2 geometry grid / OPERA CSLC grid. Dolphin's input is the full grid minus ``src_offset``
``(x0, y0)`` and the Dolphin output shape is ``(Lin // sy, Win // sx)``.
"""

from __future__ import annotations

import datetime as dt
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WAVELENGTH = 0.05546576
EARTH_RADIUS = 6371008.8

# OPERA-like grid (ascending San Joaquin burst numbers)
CSLC_X0_CENTER = 724442.5
CSLC_Y0_CENTER = 4022515.0
CSLC_DX = 5.0
CSLC_DY = -10.0
EPSG_UTM10N = 32610

#: Perpendicular baseline offsets (m) per date index, relative to nothing (first = 0).
BASE_OFFSETS = (0.0, 38.8, -12.5, 71.2, 25.0, -40.0, 9.5, 55.5)

ORBIT_SPEED = 7500.0  # m/s
ZERO_DOPPLER_T = 55.0  # s after the orbit reference epoch
SENSING_HALF_SPAN = 1.5  # s
EPOCH_TIME_OF_DAY = (1, 58, 0)  # hh, mm, ss  -> mid time 01:58:55


def _gdal():
    from osgeo import gdal

    gdal.UseExceptions()
    return gdal


# ======================================================================================
# helpers
# ======================================================================================
def decimate(arr, sy, sx, out_shape=None, offset=(0, 0)):
    """Dolphin / MintPy centre decimation ``arr[y0+sy//2::sy, x0+sx//2::sx][:L, :W]``."""
    x0, y0 = offset
    out = np.asarray(arr)[y0 + sy // 2 :: sy, x0 + sx // 2 :: sx]
    if out_shape is not None:
        out = out[: out_shape[0], : out_shape[1]]
    return out


def llh_to_ecef(lat_deg, lon_deg, h=0.0):
    """WGS84 geodetic -> ECEF (m)."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.array(
        [
            (n + h) * np.cos(lat) * np.cos(lon),
            (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1 - e2) + h) * np.sin(lat),
        ]
    )


def enu_basis(lat_deg, lon_deg):
    """East, north, up unit vectors (ECEF components) at a geodetic location."""
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    e = np.array([-np.sin(lon), np.cos(lon), 0.0])
    n = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    u = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return e, n, u


def utm_to_lonlat(x, y, epsg=EPSG_UTM10N):
    from pyproj import Transformer

    t = Transformer.from_crs(epsg, 4326, always_xy=True)
    lon, lat = t.transform(x, y)
    return float(lon), float(lat)


def make_dates(n_dates, start="20240108", step_days=12):
    d0 = dt.datetime.strptime(start, "%Y%m%d")
    return [(d0 + dt.timedelta(days=step_days * k)).strftime("%Y%m%d") for k in range(n_dates)]


def make_pairs(dates, bandwidth=2):
    """Nearest-``bandwidth`` network as ``YYYYMMDD_YYYYMMDD`` strings (ref < sec)."""
    out = []
    for i in range(len(dates)):
        for j in range(i + 1, min(i + 1 + bandwidth, len(dates))):
            out.append(f"{dates[i]}_{dates[j]}")
    return out


# ======================================================================================
# analytic geometry fields on the full grid (index-unique so decimation errors show up)
# ======================================================================================
def geometry_fields_radar(shape):
    """ISCE2-like radar-geometry truth on the full grid ``shape = (L, W)``."""
    length, width = shape
    ii, jj = np.mgrid[0:length, 0:width]
    hgt = (100.0 * ii + jj).astype(np.float64)  # unique per pixel, within terrain heights
    lat = (36.5 - 1.0e-3 * ii + 1.0e-4 * jj).astype(np.float64)
    lon = (-120.0 + 1.0e-3 * jj + 5.0e-5 * ii).astype(np.float64)
    inc = (33.0 + 0.10 * jj + 0.01 * ii).astype(np.float32)  # los band 1
    az = (-260.0 + 0.01 * ii + 0.0005 * jj).astype(np.float32)  # los band 2 (!= band 1)
    shadow = (((ii // 7) + (jj // 11)) % 5 == 0).astype(np.uint8)
    return {
        "hgt": hgt,
        "lat": lat,
        "lon": lon,
        "inc": inc,
        "az": az,
        "shadowMask": shadow,
    }


def _cslc_angles(shape):
    """Incidence / azimuth (deg, MintPy convention) over the OPERA CSLC grid."""
    length, width = shape
    ii, jj = np.mgrid[0:length, 0:width]
    inc = 36.5 + 0.06 * jj + 0.004 * ii
    az = 100.0 + 0.002 * jj + 0.01 * ii
    return inc, az


# ======================================================================================
# Dolphin outputs
# ======================================================================================
@dataclass
class SynthDolphin:
    kind: str
    root: Path
    work_dir: Path
    strides: tuple  # (sy, sx)
    full_shape: tuple  # (L, W) ISCE2 geometry grid / OPERA CSLC grid
    src_offset: tuple  # (x0, y0) of Dolphin input inside the full grid
    in_shape: tuple  # Dolphin input (L, W)
    out_shape: tuple  # Dolphin output (L, W)
    geotransform: tuple
    epsg: int | None
    wavelength: float
    dates: list
    date12: list
    cslc_files: list
    unw: dict = field(default_factory=dict)  # as written (float32), nodata 0
    coh: dict = field(default_factory=dict)  # float16 truth promoted to float32
    cc_raw: dict = field(default_factory=dict)  # as written (uint16, nodata 65535)
    cc_expected: dict = field(default_factory=dict)  # int16, 65535 -> 0
    nodata: dict = field(default_factory=dict)  # bool mask of nodata per pair
    coh_dtype: str = "float16"
    offsets: dict = field(default_factory=dict)  # date -> perpendicular offset (m)
    pol: str = "VV"

    @property
    def bperp_pairs(self):
        """Truth Bperp per pair (sec - ref offset, shared by ISCE2 baselines and orbits)."""
        return np.array(
            [self.offsets[p.split("_")[1]] - self.offsets[p.split("_")[0]] for p in self.date12]
        )


_DTYPE_BY_GDT = {
    "GDT_Byte": "uint8",
    "GDT_UInt16": "uint16",
    "GDT_Int16": "int16",
    "GDT_Float16": "float16",
    "GDT_Float32": "float32",
    "GDT_Float64": "float64",
}


def _write_tif(path, arr, gt, epsg, nodata, gdal_dtype_name):
    """Write a single-band GeoTIFF with rasterio; ``epsg=None`` -> no CRS (radar).

    ``gdal_dtype_name`` keeps the GDAL spelling (``GDT_Float32``) used by the callers.
    ``GDT_Float16`` is written with the GDAL Python bindings (rasterio 1.4 cannot write it)
    and needs :func:`_float16_available`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if gdal_dtype_name == "GDT_Float16":
        _write_tif_float16(path, arr, gt, epsg, nodata)
        return
    import rasterio
    from rasterio.transform import Affine

    length, width = arr.shape
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        width=width,
        height=length,
        count=1,
        dtype=_DTYPE_BY_GDT[gdal_dtype_name],
        crs=None if epsg is None else f"EPSG:{int(epsg)}",
        transform=Affine.from_gdal(*gt),
        nodata=None if nodata is None else float(nodata),
    ) as dst:
        dst.write(arr.astype(_DTYPE_BY_GDT[gdal_dtype_name]), 1)


def _write_tif_float16(path, arr, gt, epsg, nodata):
    gdal = _gdal()
    length, width = arr.shape
    ds = gdal.GetDriverByName("GTiff").Create(str(path), width, length, 1, gdal.GDT_Float16)
    ds.SetGeoTransform(list(gt))
    if epsg is not None:
        from osgeo import osr

        srs = osr.SpatialReference()
        srs.ImportFromEPSG(int(epsg))
        ds.SetProjection(srs.ExportToWkt())
    band = ds.GetRasterBand(1)
    if nodata is not None:
        band.SetNoDataValue(float(nodata))
    band.WriteArray(arr)
    band.FlushCache()
    ds = None


def _float16_available():
    """True if a Float16 GeoTIFF can be written (needs GDAL Python bindings with GDT_Float16)."""
    try:
        return hasattr(_gdal(), "GDT_Float16")
    except ImportError:
        return False


def make_dolphin_dir(
    root,
    kind="radar",
    *,
    n_dates=5,
    strides=None,
    full_shape=(60, 90),
    src_offset=(0, 0),
    seed=0,
    bandwidth=2,
    epsg=EPSG_UTM10N,
    pol="VV",
) -> SynthDolphin:
    """Write a Dolphin work directory (see module docstring).

    Parameters
    ----------
    kind : {"radar", "geo"}
    strides : (sy, sx), default (3, 9) for radar and (3, 3) for geo
    full_shape : (L, W) of the ISCE2 geometry grid / OPERA CSLC grid (default 60 x 90)
    src_offset : (x0, y0) of Dolphin's input inside the full grid
    """
    root = Path(root)
    if kind not in ("radar", "geo"):
        raise ValueError(kind)
    sy, sx = strides if strides is not None else ((3, 9) if kind == "radar" else (3, 3))
    x0, y0 = src_offset
    lfull, wfull = full_shape
    lin, win = lfull - y0, wfull - x0
    lout, wout = lin // sy, win // sx
    work = root / "dolphin"
    work.mkdir(parents=True, exist_ok=True)

    dates = make_dates(n_dates)
    pairs = make_pairs(dates, bandwidth)
    offsets = {d: float(BASE_OFFSETS[k % len(BASE_OFFSETS)]) for k, d in enumerate(dates)}

    if kind == "radar":
        gt = (0.0, float(sx), 0.0, 0.0, 0.0, float(sy))
        use_epsg = None
        cslc = [
            str(root / "isce_stack" / "merged" / "SLC" / d / f"{d}.slc.full.vrt") for d in dates
        ]
        subdataset = None
    else:
        gt = (
            CSLC_X0_CENTER - CSLC_DX / 2 + x0 * CSLC_DX,
            CSLC_DX * sx,
            0.0,
            CSLC_Y0_CENTER - CSLC_DY / 2 + y0 * CSLC_DY,
            0.0,
            CSLC_DY * sy,
        )
        use_epsg = int(epsg)
        cslc = [str(root / "cslc" / _cslc_name(d, pol)) for d in dates]
        subdataset = f"/data/{pol}"

    rng = np.random.default_rng(seed)
    ii, jj = np.mgrid[0:lout, 0:wout]
    phi = {}
    for k, d in enumerate(dates):
        phi[d] = k * (0.6 * np.sin(ii / 3.0) + 0.4 * jj / max(wout, 1) + 0.2) + rng.normal(
            0, 0.05, (lout, wout)
        )

    f16 = _float16_available()
    syn = SynthDolphin(
        kind=kind,
        root=root,
        work_dir=work,
        strides=(sy, sx),
        full_shape=(lfull, wfull),
        src_offset=(x0, y0),
        in_shape=(lin, win),
        out_shape=(lout, wout),
        geotransform=gt,
        epsg=use_epsg,
        wavelength=WAVELENGTH,
        dates=dates,
        date12=pairs,
        cslc_files=[Path(c) for c in cslc],
        coh_dtype="float16" if f16 else "float32",
        offsets=offsets,
        pol=pol,
    )

    base_nodata = np.zeros((lout, wout), dtype=bool)
    base_nodata[:, 0] = True  # footprint edge column
    base_nodata[-1, :] = True  # footprint edge row
    for p, pair in enumerate(pairs):
        ref, sec = pair.split("_")
        nd = base_nodata.copy()
        r0 = 3 + (p % 3)
        nd[r0 : r0 + 2, 2 : 2 + 2] = True  # pair-dependent hole
        # unwrapped phase
        unw = (phi[sec] - phi[ref] + 0.001).astype(np.float32)
        unw[nd] = 0.0
        # coherence (float16 truth)
        coh = rng.uniform(0.05, 0.99, (lout, wout))
        coh16 = coh.astype(np.float16)
        coh16[nd] = 0
        coh32 = coh16.astype(np.float32)
        # connected components: labels 1..3, scattered valid zeros, 65535 outside footprint
        cc = np.ones((lout, wout), dtype=np.uint16)
        cc[:, wout // 2 :] = 2
        cc[lout // 2 : lout // 2 + 3, wout // 2 : wout // 2 + 3] = 3
        cc[(ii + jj) % 11 == 5] = 0  # valid pixels without component
        cc[nd] = 65535
        cc_exp = cc.astype(np.int16)
        cc_exp[nd] = 0
        cc_exp[cc == 0] = 0

        _write_tif(work / "unwrapped" / f"{pair}.unw.tif", unw, gt, use_epsg, 0.0, "GDT_Float32")
        _write_tif(
            work / "unwrapped" / f"{pair}.unw.conncomp.tif", cc, gt, use_epsg, 65535, "GDT_UInt16"
        )
        if f16:
            _write_tif(
                work / "interferograms" / f"{pair}.int.cor.tif",
                coh16,
                gt,
                use_epsg,
                0.0,
                "GDT_Float16",
            )
        else:
            _write_tif(
                work / "interferograms" / f"{pair}.int.cor.tif",
                coh32,
                gt,
                use_epsg,
                0.0,
                "GDT_Float32",
            )
        syn.unw[pair] = unw
        syn.coh[pair] = coh32
        syn.cc_raw[pair] = cc
        syn.cc_expected[pair] = cc_exp
        syn.nodata[pair] = nd

    # optional products
    tc = np.where(base_nodata, 0.0, 0.8).astype(np.float32)
    _write_tif(
        work / "interferograms" / f"temporal_coherence_average_{dates[0]}_{dates[-1]}.tif",
        tc,
        gt,
        use_epsg,
        0.0,
        "GDT_Float32",
    )
    ps = np.where(base_nodata, 255, (ii % 2)).astype(np.uint8)
    _write_tif(work / "interferograms" / "ps_mask_looked.tif", ps, gt, use_epsg, 255, "GDT_Byte")

    # config + log
    import yaml

    cfg = {
        "input_options": {"subdataset": subdataset, "wavelength": WAVELENGTH},
        "output_options": {
            "strides": {"y": sy, "x": sx},
            "bounds": None,
            "bounds_epsg": 4326,
        },
        "phase_linking": {"half_window": {"y": 5, "x": 14 if kind == "radar" else 11}},
        "work_directory": str(work),
        "log_file": str(work / "dolphin.log"),
        "cslc_file_list": cslc,
    }
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (work / "dolphin.log").write_text(
        '{"message": "Config file dolphin version: 0.42.8", "level": "INFO"}\n'
        '{"message": "Current running dolphin version: 0.42.8", "level": "INFO"}\n'
    )
    return syn


def _cslc_name(date, pol="VV"):
    return f"OPERA_L2_CSLC-S1_T137-292329-IW2_{date}T015935Z_20240101T000000Z_S1A_{pol}_v1.1.h5"


# ======================================================================================
# ISCE2-like inputs
# ======================================================================================
@dataclass
class SynthIsce2:
    isce_dir: Path
    geom_dir: Path
    baseline_dir: Path
    geom_shape: tuple
    truth: dict  # name -> full-grid array (hgt, lat, lon, inc, az, shadowMask)
    bperp_by_date: dict  # date -> Bperp vs the reference (first) date
    ref_date: str
    mean_swath_offsets: tuple


def _write_isce_binary(path, arr_list, gdal_dtype_name):
    """Write an ISCE-format raw file (+ .xml, + .vrt) with rasterio's ISCE driver (BIL)."""
    import warnings

    import rasterio
    import rasterio.shutil

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    length, width = arr_list[0].shape
    dtype = _DTYPE_BY_GDT[gdal_dtype_name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(
            str(path), "w", driver="ISCE", width=width, height=length, count=len(arr_list),
            dtype=dtype, SCHEME="BIL",
        ) as dst:  # fmt: skip
            for b, a in enumerate(arr_list, start=1):
                dst.write(a.astype(dtype), b)
        # a plain GDAL VRT next to the raw file (as ISCE does)
        rasterio.shutil.copy(str(path), str(path) + ".vrt", driver="VRT")


def write_slc_vrt(path, size_xy, src_offset=None, full_xy=None):
    """Write an ISCE2-style ``*.slc.full.vrt``.

    ``src_offset=None``: topsStack burst-mosaic VRT (two sources, SrcRect != VRT size, never an
    offset). ``src_offset=(x0, y0)``: a cropped VRT with a single SimpleSource where
    ``SrcRect`` size equals the VRT size, ``DstRect`` offset is (0, 0) and SrcRect offset is
    ``src_offset``. ``full_xy=(W, L)``: size of the source raster, written as
    ``SourceProperties`` of the crop source (as ``gdal_translate`` does).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, l_ = size_xy
    src = path.name.replace(".vrt", "")

    def source(sx0, sy0, sw, sh, dx0, dy0, dw, dh, name):
        return (
            "    <SimpleSource>\n"
            f'      <SourceFilename relativeToVRT="1">{name}</SourceFilename>\n'
            "      <SourceBand>1</SourceBand>\n"
            f'      <SrcRect xOff="{sx0}" yOff="{sy0}" xSize="{sw}" ySize="{sh}" />\n'
            f'      <DstRect xOff="{dx0}" yOff="{dy0}" xSize="{dw}" ySize="{dh}" />\n'
            "    </SimpleSource>\n"
        )

    if src_offset is None:
        h1 = l_ // 2
        body = source(3, 1, w - 6, h1 - 1, 3, 1, w - 6, h1 - 1, "burst_01.slc.vrt")
        body += source(3, 2, w - 6, l_ - h1 - 2, 3, h1, w - 6, l_ - h1 - 2, "burst_02.slc.vrt")
    else:
        x0, y0 = src_offset
        body = source(x0, y0, w, l_, 0, 0, w, l_, src)
        if full_xy is not None:
            props = (
                f'      <SourceProperties RasterXSize="{full_xy[0]}" RasterYSize="{full_xy[1]}" '
                f'DataType="CFloat32" BlockXSize="{full_xy[0]}" BlockYSize="1" />\n'
            )
            body = body.replace("      <SrcRect", props + "      <SrcRect", 1)
    path.write_text(
        f'<VRTDataset rasterXSize="{w}" rasterYSize="{l_}">\n'
        '  <VRTRasterBand dataType="CFloat32" band="1">\n'
        "    <NoDataValue>0</NoDataValue>\n" + body + "  </VRTRasterBand>\n</VRTDataset>\n"
    )


def make_isce2_inputs(root, syn: SynthDolphin) -> SynthIsce2:
    """Write ``isce_stack/{merged/geom_reference, baselines, merged/SLC}`` for ``syn``.

    Geometry files are ``{hgt,lat,lon,los,shadowMask}.rdr.full`` (+ ``.xml`` + ``.vrt``):
    hgt/lat/lon float64, ``los`` float32 with 2 bands (band 1 incidence, band 2 azimuth, they
    differ everywhere), shadowMask uint8. Baselines are
    ``baselines/<ref>_<sec>/<ref>_<sec>.txt`` with two swaths (IW2 = b + 1.5, IW3 = b - 1.5)
    so that the mean over swaths equals ``syn.offsets[sec] - syn.offsets[ref]``.
    """
    root = Path(root)
    if syn.kind != "radar":
        raise ValueError("ISCE2 inputs belong to the radar case")
    isce = root / "isce_stack"
    geom = isce / "merged" / "geom_reference"
    fields = geometry_fields_radar(syn.full_shape)
    _write_isce_binary(geom / "hgt.rdr.full", [fields["hgt"]], "GDT_Float64")
    _write_isce_binary(geom / "lat.rdr.full", [fields["lat"]], "GDT_Float64")
    _write_isce_binary(geom / "lon.rdr.full", [fields["lon"]], "GDT_Float64")
    _write_isce_binary(geom / "los.rdr.full", [fields["inc"], fields["az"]], "GDT_Float32")
    _write_isce_binary(geom / "shadowMask.rdr.full", [fields["shadowMask"]], "GDT_Byte")

    ref = syn.dates[0]
    bl_dir = isce / "baselines"
    bperp_by_date = {ref: 0.0}
    for d in syn.dates[1:]:
        b = syn.offsets[d] - syn.offsets[ref]
        bperp_by_date[d] = b
        pdir = bl_dir / f"{ref}_{d}"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{ref}_{d}.txt").write_text(
            f"swath: IW2\nBperp (average): {b + 1.5!r}\nBpar (average): -55.0\n"
            f"swath: IW3\nBperp (average): {b - 1.5!r}\nBpar (average): -54.0\n"
        )

    # SLC VRTs: crop VRT if an offset is requested, else burst-mosaic VRT
    lin, win = syn.in_shape
    for d, p in zip(syn.dates, syn.cslc_files):
        crop = syn.src_offset if tuple(syn.src_offset) != (0, 0) else None
        write_slc_vrt(
            p, (win, lin), src_offset=crop, full_xy=(syn.full_shape[1], syn.full_shape[0])
        )

    return SynthIsce2(
        isce_dir=isce,
        geom_dir=geom,
        baseline_dir=bl_dir,
        geom_shape=syn.full_shape,
        truth=fields,
        bperp_by_date=bperp_by_date,
        ref_date=ref,
        mean_swath_offsets=(1.5, -1.5),
    )


def _iw_xml_text(start_range, range_pixel_size, pass_direction, times, pos, vel, sensing=None):
    """Minimal ISCE2 TOPS product XML: one burst with range properties and an orbit."""
    nl = chr(10)

    def prop(name, value, pad):
        head = f'{pad}<property name="{name}">'
        return f"{head}{nl}{pad}  <value>{value}</value>{nl}{pad}</property>{nl}"

    vectors = "".join(
        f'              <component name="statevector{k + 1}">{nl}'
        + prop("position", repr([float(v) for v in pos[k]]), " " * 16)
        + prop("time", times[k], " " * 16)
        + prop("velocity", repr([float(v) for v in vel[k]]), " " * 16)
        + f"              </component>{nl}"
        for k in range(len(times))
    )
    lines = [
        "<productmanager_name>",
        '  <component name="instance">',
        '    <component name="bursts">',
        '      <component name="burst1">',
    ]
    body = (
        prop("startingrange", repr(float(start_range)), " " * 8)
        + prop("rangepixelsize", repr(float(range_pixel_size)), " " * 8)
        + prop("passdirection", pass_direction, " " * 8)
    )
    if sensing is not None:
        body += prop("sensingstart", sensing[0], " " * 8) + prop("sensingstop", sensing[1], " " * 8)
    orbit_open = ['        <component name="orbit">', '          <component name="state_vectors">']
    tail = [
        "          </component>",
        "        </component>",
        "      </component>",
        "    </component>",
        "  </component>",
        "</productmanager_name>",
    ]
    return nl.join(lines) + nl + body + nl.join(orbit_open) + nl + vectors + nl.join(tail) + nl


def write_isce_iw_xmls(isce_dir, syn: SynthDolphin, truth, start_range, range_pixel_size):
    """``reference/IW2.xml`` and ``secondarys/<date>/IW2.xml`` for the synthetic radar case.

    Orbits come from :func:`_orbit_for` at the scene centre (lat/lon/height of the geometry
    sample behind the middle output pixel), so the Bperp recomputed from them equals
    ``syn.offsets[sec] - syn.offsets[ref]`` exactly. ``start_range`` and ``range_pixel_size`` are
    the full-resolution ``startingrange`` and ``rangepixelsize`` written into every XML (the stack
    then has ``STARTING_RANGE = start_range + (x0 + sx // 2) * range_pixel_size``).

    Returns ``(reference_xml, target)``.
    """
    isce_dir = Path(isce_dir)
    lout, wout = syn.out_shape
    sy, sx = syn.strides
    x0, y0 = syn.src_offset
    yy = y0 + sy // 2 + (lout // 2) * sy
    xx = x0 + sx // 2 + (wout // 2) * sx
    lat, lon, hgt = (float(truth[k][yy, xx]) for k in ("lat", "lon", "hgt"))
    orbits, _perp, _heading = _orbit_for(
        llh_to_ecef(lat, lon, hgt), lat, lon, syn.offsets, syn.dates
    )
    epoch = EPOCH_TIME_OF_DAY[0] * 3600 + EPOCH_TIME_OF_DAY[1] * 60 + EPOCH_TIME_OF_DAY[2]
    ref_xml = None
    for d in syn.dates:
        t, pos, vel = orbits[d]
        times = [_utc_str(d, epoch + float(tk)) for tk in t]
        sensing = (
            _utc_str(d, epoch + ZERO_DOPPLER_T - SENSING_HALF_SPAN),
            _utc_str(d, epoch + ZERO_DOPPLER_T + SENSING_HALF_SPAN),
        )
        text = _iw_xml_text(start_range, range_pixel_size, "ASCENDING", times, pos, vel, sensing)
        path = (
            isce_dir / "reference" / "IW2.xml"
            if d == syn.dates[0]
            else isce_dir / "secondarys" / d / "IW2.xml"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if d == syn.dates[0]:
            ref_xml = path
    return ref_xml, (lat, lon, hgt)


# ======================================================================================
# OPERA-like CSLC / static HDF5
# ======================================================================================
@dataclass
class SynthOpera:
    cslc_dir: Path
    cslc_files: list
    static_file: Path
    full_shape: tuple
    epsg: int
    x_coords: np.ndarray  # pixel centres
    y_coords: np.ndarray
    inc_truth: np.ndarray  # degrees, full CSLC grid (0 where invalid)
    az_truth: np.ndarray  # degrees, (-180, 180] via arctan2(-e, n); 0 where invalid
    valid: np.ndarray  # bool full grid
    mask_raw: np.ndarray  # int8 layover_shadow_mask as written
    shadow_expected: np.ndarray  # bool: mask in {1,2,3}
    los_east: np.ndarray
    los_north: np.ndarray
    scene_xyz: np.ndarray  # ECEF of the grid-centre target (h = 0)
    scene_lat: float
    scene_lon: float
    perp_dir: np.ndarray  # unit vector of the cross-track offset (see module docs)
    bperp_by_date: dict  # date -> Bperp vs first date (ISCE2 sign: along perp_dir)
    center_line_utc: float
    wavelength: float
    range_pixel_spacing: float = 2.329562114715323
    starting_range: float = 849_700.0  # just below the synthetic near slant range (~849.78 km)
    azimuth_time_interval: float = 0.0020555563
    orbit_speed: float = ORBIT_SPEED
    heading_expected: float = 0.0  # deg, from orbit velocity at the scene centre


def _utc_str(date, seconds):
    d0 = dt.datetime.strptime(date, "%Y%m%d")
    return (d0 + dt.timedelta(seconds=float(seconds))).strftime("%Y-%m-%d %H:%M:%S.%f")


def _orbit_for(scene_xyz, lat, lon, offsets_by_date, dates):
    """Circular orbit through a point at slant range ~850 km, zero-Doppler at ZERO_DOPPLER_T.

    Date k is displaced by ``offset_k`` along ``perp_dir = normalize((P0 - X) x v_hat)``,
    which is perpendicular to both the line of sight and the velocity, so
    ``Bperp(ref, sec) = offset_sec - offset_ref`` and ``Bpar = 0`` exactly.
    """
    e, n, u = enu_basis(lat, lon)
    inc, az = np.deg2rad(39.0), np.deg2rad(100.0)
    los_hat = -np.sin(inc) * np.sin(az) * e + np.sin(inc) * np.cos(az) * n + np.cos(inc) * u
    p0 = scene_xyz + 850e3 * los_hat
    r = float(np.linalg.norm(p0))
    v_hat = np.cross(p0, p0 - scene_xyz)
    v_hat /= np.linalg.norm(v_hat)
    if np.dot(v_hat, n) < 0:  # ascending: flying north
        v_hat = -v_hat
    perp = np.cross(p0 - scene_xyz, v_hat)
    perp /= np.linalg.norm(perp)
    w = ORBIT_SPEED / r
    t = 10.0 * np.arange(12)
    out = {}
    for d in dates:
        ang = w * (t - ZERO_DOPPLER_T)
        pos = (
            p0[None, :] * np.cos(ang)[:, None]
            + (r * v_hat)[None, :] * np.sin(ang)[:, None]
            + offsets_by_date[d] * perp[None, :]
        )
        vel = w * (
            -p0[None, :] * np.sin(ang)[:, None] + (r * v_hat)[None, :] * np.cos(ang)[:, None]
        )
        out[d] = (t, pos, vel)
    # heading: velocity azimuth from north (clockwise) at scene centre
    vh = v_hat
    heading = float(np.rad2deg(np.arctan2(np.dot(vh, e), np.dot(vh, n))))
    return out, perp, heading


def make_opera_inputs(root, syn: SynthDolphin) -> SynthOpera:
    """Write ``<root>/cslc/*.h5`` (one per date) and ``<root>/static/*.h5`` for a geo case.

    HDF5 paths follow the OPERA CSLC-S1 and CSLC-S1-STATIC product layout. ``/data/<pol>`` is small
    complex64
    on the full CSLC grid. Static layers carry NaN / 127 for columns ``j < 2`` and a few
    layover/shadow codes {1, 2, 3}. Orbits have 12 state vectors 10 s apart.
    """
    import h5py

    root = Path(root)
    if syn.kind != "geo":
        raise ValueError("OPERA inputs belong to the geo case")
    lfull, wfull = syn.full_shape
    xs = CSLC_X0_CENTER + CSLC_DX * np.arange(wfull)
    ys = CSLC_Y0_CENTER + CSLC_DY * np.arange(lfull)
    cx = xs[wfull // 2]
    cy = ys[lfull // 2]
    lon, lat = utm_to_lonlat(cx, cy, syn.epsg)
    xyz = llh_to_ecef(lat, lon, 0.0)
    orbits, perp, heading = _orbit_for(xyz, lat, lon, syn.offsets, syn.dates)

    mid_sec = EPOCH_TIME_OF_DAY[0] * 3600 + EPOCH_TIME_OF_DAY[1] * 60 + EPOCH_TIME_OF_DAY[2]
    mid_sec += ZERO_DOPPLER_T
    cdir = root / "cslc"
    cdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    files = []
    for k, d in enumerate(syn.dates):
        fn = cdir / _cslc_name(d, syn.pol)
        t, pos, vel = orbits[d]
        epoch_sec = mid_sec - ZERO_DOPPLER_T
        vv = (rng.normal(size=(lfull, wfull)) + 1j * rng.normal(size=(lfull, wfull))).astype(
            np.complex64
        )
        with h5py.File(fn, "w") as f:
            f.attrs["title"] = "OPERA_L2_CSLC-S1 Product"
            f.attrs["Conventions"] = "CF-1.8"
            f[f"data/{syn.pol}"] = vv
            f["data/projection"] = np.int32(syn.epsg)
            f["data/projection"].attrs["epsg_code"] = np.int32(syn.epsg)
            f["data/x_coordinates"] = xs
            f["data/y_coordinates"] = ys
            f["data/x_spacing"] = np.float64(CSLC_DX)
            f["data/y_spacing"] = np.float64(CSLC_DY)
            ib = "metadata/processing_information/input_burst_metadata/"
            f[ib + "wavelength"] = np.float64(WAVELENGTH)
            f[ib + "radar_center_frequency"] = np.float64(5405000454.33)
            f[ib + "range_pixel_spacing"] = np.float64(2.329562114715323)
            f[ib + "starting_range"] = np.float64(849_700.0)
            f[ib + "azimuth_time_interval"] = np.float64(0.0020555563)
            f[ib + "prf_raw_data"] = np.float64(1451.627)
            f[ib + "platform_id"] = np.bytes_("S1A")
            f[ib + "polarization"] = np.bytes_(syn.pol)
            f[ib + "shape"] = np.array([1512, 26547], dtype=np.int64)
            f[ib + "center"] = np.array([lon, lat])
            f[ib + "sensing_start"] = np.bytes_(
                _utc_str(d, epoch_sec + ZERO_DOPPLER_T - SENSING_HALF_SPAN)
            )
            f[ib + "sensing_stop"] = np.bytes_(
                _utc_str(d, epoch_sec + ZERO_DOPPLER_T + SENSING_HALF_SPAN)
            )
            f["identification/orbit_pass_direction"] = np.bytes_("Ascending")
            f["identification/track_number"] = np.int32(137)
            f["identification/absolute_orbit_number"] = np.int32(52009 + 175 * k)
            f["identification/burst_id"] = np.bytes_("t137_292329_iw2")
            f["identification/look_direction"] = np.bytes_("Right")
            f["identification/is_geocoded"] = np.bytes_("True")
            f["identification/mission_id"] = np.bytes_("S1A")
            f["identification/zero_doppler_start_time"] = np.bytes_(
                _utc_str(d, epoch_sec + ZERO_DOPPLER_T - SENSING_HALF_SPAN)
            )
            f["identification/zero_doppler_end_time"] = np.bytes_(
                _utc_str(d, epoch_sec + ZERO_DOPPLER_T + SENSING_HALF_SPAN)
            )
            f["metadata/orbit/time"] = t
            for ax, name in enumerate("xyz"):
                f[f"metadata/orbit/position_{name}"] = pos[:, ax]
                f[f"metadata/orbit/velocity_{name}"] = vel[:, ax]
            f["metadata/orbit/reference_epoch"] = np.bytes_(_utc_str(d, epoch_sec))
            f["metadata/orbit/orbit_direction"] = np.bytes_("Ascending")
        files.append(fn)

    # static layers on the CSLC grid
    inc_deg, az_deg = _cslc_angles(syn.full_shape)
    inc_r, az_r = np.deg2rad(inc_deg), np.deg2rad(az_deg)
    east = (-np.sin(inc_r) * np.sin(az_r)).astype(np.float32)
    north = (np.sin(inc_r) * np.cos(az_r)).astype(np.float32)
    jj = np.mgrid[0:lfull, 0:wfull][1]
    ii = np.mgrid[0:lfull, 0:wfull][0]
    invalid = jj < 2
    east_w = east.copy()
    north_w = north.copy()
    east_w[invalid] = np.nan
    north_w[invalid] = np.nan
    mask = np.zeros((lfull, wfull), dtype=np.int8)
    mask[10:13, 20:24] = 2  # layover
    mask[30:32, 40:50] = 1  # shadow
    mask[40, 60] = 3  # both
    mask[invalid] = 127
    local_inc = (inc_deg + 2.0).astype(np.float32)
    local_inc[invalid] = np.nan

    # truth from the float32 values actually written (what a reader sees)
    e64 = east.astype(np.float64)
    n64 = north.astype(np.float64)
    up = np.sqrt(np.clip(1.0 - e64**2 - n64**2, 0.0, None))
    inc_truth = np.rad2deg(np.arccos(up))
    az_truth = np.rad2deg(np.arctan2(-e64, n64))
    inc_truth[invalid] = 0.0
    az_truth[invalid] = 0.0

    sdir = root / "static"
    sdir.mkdir(parents=True, exist_ok=True)
    static = sdir / "OPERA_L2_CSLC-S1-STATIC_T137-292329-IW2_20140403_S1A_v1.0.h5"
    with h5py.File(static, "w") as f:
        f["identification/burst_id"] = np.bytes_("t137_292329_iw2")
        f["identification/track_number"] = np.int64(137)
        f["identification/look_direction"] = np.bytes_("Right")
        f["identification/orbit_pass_direction"] = np.bytes_("Ascending")
        f["identification/mission_id"] = np.bytes_("S1A")
        f["data/los_east"] = east_w
        f["data/los_north"] = north_w
        f["data/local_incidence_angle"] = local_inc
        f["data/layover_shadow_mask"] = mask
        f["data/projection"] = np.int32(syn.epsg)
        f["data/x_coordinates"] = xs
        f["data/y_coordinates"] = ys
        f["data/x_spacing"] = np.float64(CSLC_DX)
        f["data/y_spacing"] = np.float64(CSLC_DY)
    del ii

    bper = {d: syn.offsets[d] - syn.offsets[syn.dates[0]] for d in syn.dates}
    return SynthOpera(
        cslc_dir=cdir,
        cslc_files=files,
        static_file=static,
        full_shape=syn.full_shape,
        epsg=syn.epsg,
        x_coords=xs,
        y_coords=ys,
        inc_truth=inc_truth,
        az_truth=az_truth,
        valid=~invalid,
        mask_raw=mask,
        shadow_expected=np.isin(mask, (1, 2, 3)),
        los_east=east_w,
        los_north=north_w,
        scene_xyz=xyz,
        scene_lat=lat,
        scene_lon=lon,
        perp_dir=perp,
        bperp_by_date=bper,
        center_line_utc=float(mid_sec),
        wavelength=WAVELENGTH,
        heading_expected=heading,
    )


def split_into_bursts(root, syn: SynthDolphin, opera: SynthOpera, rows=((0, 36), (27, 60))):
    """Cut the burst of :func:`make_opera_inputs` into overlapping bursts of one pass.

    Burst ``k`` holds the CSLC rows ``rows[k]`` under its own burst id (IW2 bursts 292329, 292330,
    ...) and starts 2.76 s after the one before. The orbits stay the same, so a load of the cut
    files must give the geometry of the uncut burst. ``cslc_file_list`` of the Dolphin config is
    rewritten. Returns ``(cslc_dir, static_dir, [burst ids])``.
    """
    import h5py
    import yaml

    root = Path(root)
    cdir, sdir = root / "cslc_bursts", root / "static_bursts"
    cdir.mkdir(parents=True)
    sdir.mkdir(parents=True)
    ib = "metadata/processing_information/input_burst_metadata/"
    ids, listed = [], []
    for k, (r0, r1) in enumerate(rows):
        number = 292329 + k
        burst = f"t137_{number}_iw2"
        ids.append(burst)
        for src, out in [
            *((f, cdir) for f in opera.cslc_files),
            (opera.static_file, sdir),
        ]:
            dst = out / src.name.replace("292329", str(number))
            shutil.copy(src, dst)
            with h5py.File(dst, "r+") as f:
                for name in list(f["data"]):
                    ds = f["data"][name]
                    if ds.ndim == 2 or name == "y_coordinates":
                        cut = ds[r0:r1]
                        del f["data"][name]
                        f["data"][name] = cut
                del f["identification/burst_id"]
                f["identification/burst_id"] = np.bytes_(burst)
                if out is cdir:
                    listed.append(str(dst))
                    for key in ("sensing_start", "sensing_stop"):
                        t = dt.datetime.strptime(f[ib + key][()].decode(), "%Y-%m-%d %H:%M:%S.%f")
                        del f[ib + key]
                        f[ib + key] = np.bytes_(
                            (t + dt.timedelta(seconds=2.76 * k)).strftime("%Y-%m-%d %H:%M:%S.%f")
                        )
    cfg_file = syn.work_dir / "dolphin_config.yaml"
    cfg = yaml.safe_load(cfg_file.read_text())
    cfg["cslc_file_list"] = listed
    cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cdir, sdir, ids


def write_dem(path, opera: SynthOpera, margin_deg=0.01, res_deg=0.0005):
    """Write a WGS84 (EPSG:4326) DEM GeoTIFF whose height is a plane in lon/lat.

    ``height(lon, lat) = 100 + 5000 (lat - lat0) + 3000 (lon - lon0)``; bilinear resampling
    reproduces a plane exactly, so tests can compute the expected warped DEM analytically.
    Returns ``(path, height_fn)``.
    """
    from pyproj import Transformer

    t = Transformer.from_crs(opera.epsg, 4326, always_xy=True)
    xs = [opera.x_coords[0], opera.x_coords[-1]]
    ys = [opera.y_coords[0], opera.y_coords[-1]]
    lons, lats = t.transform([xs[0], xs[0], xs[1], xs[1]], [ys[0], ys[1], ys[0], ys[1]])
    lon_min, lon_max = min(lons) - margin_deg, max(lons) + margin_deg
    lat_min, lat_max = min(lats) - margin_deg, max(lats) + margin_deg
    lat0, lon0 = opera.scene_lat, opera.scene_lon

    def height_fn(lon, lat):
        return 100.0 + 5000.0 * (np.asarray(lat) - lat0) + 3000.0 * (np.asarray(lon) - lon0)

    width = int(np.ceil((lon_max - lon_min) / res_deg))
    length = int(np.ceil((lat_max - lat_min) / res_deg))
    lon_c = lon_min + res_deg * (np.arange(width) + 0.5)
    lat_c = lat_max - res_deg * (np.arange(length) + 0.5)
    lg, ltg = np.meshgrid(lon_c, lat_c)
    dem = height_fn(lg, ltg).astype(np.float32)
    gt = (lon_min, res_deg, 0.0, lat_max, 0.0, -res_deg)
    _write_tif(path, dem, gt, 4326, -32768.0, "GDT_Float32")
    return Path(path), height_fn


def write_isce_dem(
    root,
    opera: SynthOpera,
    *,
    name="dem.wgs84",
    margin_deg=0.01,
    res_deg=0.0005,
    centre_bug=True,
    with_xml=True,
    with_hdr=True,
):
    """ISCE2-style geographic DEM in ``root``: raw float32 + ``.xml`` + ``.hdr`` + ``.vrt``.

    Same plane as :func:`write_dem` (so bilinear warps are exact), written at pixel centres. The
    ``.xml`` holds the pixel-centre ``startingvalue`` (ISCE), the ``.hdr`` the pixel corner, and
    the ``.vrt`` puts ``startingvalue`` into its GeoTransform unchanged when ``centre_bug`` (the
    ISCE2 ``renderVRT`` behaviour), else the corner. Returns a dict with the paths, the true corner
    and ``height_fn``.
    """
    from pyproj import Transformer

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    t = Transformer.from_crs(opera.epsg, 4326, always_xy=True)
    xs = [opera.x_coords[0], opera.x_coords[-1]]
    ys = [opera.y_coords[0], opera.y_coords[-1]]
    lons, lats = t.transform([xs[0], xs[0], xs[1], xs[1]], [ys[0], ys[1], ys[0], ys[1]])
    lon_min, lat_max = min(lons) - margin_deg, max(lats) + margin_deg
    width = int(np.ceil((max(lons) + margin_deg - lon_min) / res_deg))
    length = int(np.ceil((lat_max - (min(lats) - margin_deg)) / res_deg))
    lat0, lon0 = opera.scene_lat, opera.scene_lon

    def height_fn(lon, lat):
        return 100.0 + 5000.0 * (np.asarray(lat) - lat0) + 3000.0 * (np.asarray(lon) - lon0)

    lon_c = lon_min + res_deg * (np.arange(width) + 0.5)
    lat_c = lat_max - res_deg * (np.arange(length) + 0.5)
    arr = height_fn(*np.meshgrid(lon_c, lat_c)).astype("<f4")
    raw = root / name
    arr.tofile(raw)
    x_centre, y_centre = lon_min + res_deg / 2, lat_max - res_deg / 2
    out = {
        "raw": raw,
        "vrt": Path(f"{raw}.vrt"),
        "xml": Path(f"{raw}.xml"),
        "hdr": raw.with_suffix(".hdr"),
        "lon_min": lon_min,
        "lat_max": lat_max,
        "res": res_deg,
        "shape": (length, width),
        "height_fn": height_fn,
    }
    gx, gy = (x_centre, y_centre) if centre_bug else (lon_min, lat_max)
    out["vrt"].write_text(
        "\n".join(
            [
                f'<VRTDataset rasterXSize="{width}" rasterYSize="{length}">',
                "    <SRS>EPSG:4326</SRS>",
                f"    <GeoTransform>{gx!r}, {res_deg!r}, 0.0, {gy!r}, 0.0, {-res_deg!r}"
                "</GeoTransform>",
                '    <VRTRasterBand dataType="Float32" band="1" subClass="VRTRawRasterBand">',
                f'        <SourceFilename relativeToVRT="1">{raw.name}</SourceFilename>',
                "        <ByteOrder>LSB</ByteOrder>",
                "        <ImageOffset>0</ImageOffset>",
                "        <PixelOffset>4</PixelOffset>",
                f"        <LineOffset>{4 * width}</LineOffset>",
                "    </VRTRasterBand>",
                "</VRTDataset>",
                "",
            ]
        )
    )
    # GDAL writes this next to ENVI rasters; it must not be mistaken for an ISCE XML
    Path(f"{raw}.aux.xml").write_text(
        f'<PAMDataset>\n  <Metadata domain="ENVI">\n    <MDI key="samples">{width}</MDI>\n'
        "  </Metadata>\n</PAMDataset>\n"
    )
    if with_xml:

        def coord(label, start, delta, size):
            return "\n".join(
                [
                    f'    <component name="{label}">',
                    f'        <property name="delta"><value>{delta!r}</value></property>',
                    f'        <property name="size"><value>{size}</value></property>',
                    f'        <property name="startingvalue"><value>{start!r}</value></property>',
                    "    </component>",
                    "",
                ]
            )

        out["xml"].write_text(
            "<imageFile>\n"
            + coord("coordinate1", x_centre, res_deg, width)
            + coord("coordinate2", y_centre, -res_deg, length)
            + f'    <property name="width"><value>{width}</value></property>\n'
            + f'    <property name="length"><value>{length}</value></property>\n'
            + "</imageFile>\n"
        )
    if with_hdr:
        out["hdr"].write_text(
            "\n".join(
                [
                    "ENVI",
                    f"samples = {width}",
                    f"lines   = {length}",
                    "bands   = 1",
                    "header offset = 0",
                    "file type = ENVI Standard",
                    "data type = 4",
                    "interleave = bsq",
                    "byte order = 0",
                    f"map info = {{Geographic Lat/Lon, 1, 1, {lon_min!r}, {lat_max!r}, "
                    f"{res_deg!r}, {res_deg!r},WGS-84}}",
                    "",
                ]
            )
        )
    return out


# ======================================================================================
# convenience builders
# ======================================================================================
def build_radar_case(root, **kw):
    """Dolphin radar stack (3, 9) + ISCE2 geometry/baselines. Returns ``(dolphin, isce2)``."""
    syn = make_dolphin_dir(root, "radar", **kw)
    return syn, make_isce2_inputs(root, syn)


def build_geo_case(root, **kw):
    """Dolphin geocoded UTM stack (3, 3) + OPERA CSLC/static. Returns ``(dolphin, opera)``."""
    syn = make_dolphin_dir(root, "geo", **kw)
    return syn, make_opera_inputs(root, syn)
