"""OPERA CSLC-S1 source: geocoded (UTM) metadata, geometry and orbit-based Bperp.

* metadata from the CSLC HDF5 files (``/metadata/processing_information/input_burst_metadata``,
  ``/identification``, ``/data``) and the Dolphin raster grid;
* geometry from the static layers (``los_east``/``los_north`` -> incidence/azimuth,
  ``layover_shadow_mask`` -> ``shadowMask``), sliced onto the Dolphin grid, plus a DEM warped
  with a rasterio ``WarpedVRT``;
* HEADING, ``slantRangeDistance`` and Bperp from the state vectors in ``/metadata/orbit``
  (:mod:`dolphin2mintpy.orbit`).

Every geometry layer is read at the position of Dolphin's phase sample, for any stride (see
:mod:`dolphin2mintpy.geometry`). A run over several bursts, which Dolphin stitches into one grid,
needs one STATIC file per burst; their layers are combined on the Dolphin grid by
:mod:`dolphin2mintpy.sources.opera_bursts`. h5py and rasterio are imported lazily.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from pathlib import Path

import numpy as np

from dolphin2mintpy.constants import EARTH_RADIUS
from dolphin2mintpy.dolphin_io import Products, find_products, grid_info, read_dolphin_config
from dolphin2mintpy.geometry import (
    check_height_range,
    corner_refs,
    is_sentinel1,
    sample_shift,
    strided_sample_transform,
)
from dolphin2mintpy.manifest import MetaRecorder, gate_untested
from dolphin2mintpy.orbit import (
    Orbit,
    bperp_timeseries,
    ecef_to_llh,
    enu_basis,
    heading_from_velocity,
    llh_to_ecef,
)
from dolphin2mintpy.sources.dem_georef import detect_dem_georef
from dolphin2mintpy.sources.opera_bursts import (
    burst_label,
    check_between_bursts,
    group_by_burst,
    match_static_files,
    mosaic_static,
    primary_burst,
    static_files,
)

logger = logging.getLogger(__name__)

__all__ = [
    "angles_from_los",
    "build_opera",
    "sample_dem_height",
    "shadow_mask_from_layover",
    "slant_range_grid",
    "slice_static",
    "static_offset",
    "utm_zone_from_epsg",
    "warp_dem",
]

_IB = "/metadata/processing_information/input_burst_metadata/"
_CSLC_NAME_RE = re.compile(r"^OPERA_L2_CSLC-S1_(.*?)_(\d{8})T\d{6}Z_")
_TIME_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f")
#: Polarisations an OPERA CSLC-S1 raster dataset under ``/data`` can be named after.
POLARISATIONS = ("VV", "VH", "HH", "HV")
SECONDS_PER_DAY = 86400.0

#: Maximum spread of the sensing mid time-of-day across dates (s) before the stack is
#: considered to mix bursts/tracks.
MAX_SENSING_SPREAD_S = 30.0
#: Spacing (Dolphin pixels) of the coarse grid on which the orbit slant range is evaluated.
SLANT_GRID_STEP = 32
#: Share of NaN DEM heights among valid geometry pixels above which loading stops.
DEM_NAN_ERROR_FRACTION = 0.05
BURST_CHANGE_MSG = (
    "every date of a burst must come from the same burst id (one CSLC file per burst and date)"
)
#: ``WAVELENGTH`` of the CSLC vs Dolphin config tolerance (m). Dolphin fills c / 5.405 GHz, the
#: CSLC holds it rounded to 8 decimals; 1e-8 m is 2e-7 relative, no effect on displacement.
WAVELENGTH_TOL = 1e-8
#: layover_shadow_mask codes: 1 shadow, 2 layover, 3 both -> bad (MintPy shadowMask = True).
SHADOW_CODES = (1, 2, 3)
MASK_NODATA = 127

DEM_DATUMS = ("ellipsoid", "geoid", "unknown")


# ======================================================================================
# small pure helpers (unit-tested on their own)
# ======================================================================================
def utm_zone_from_epsg(epsg: int) -> str:
    """``326xx -> 'xxN'``, ``327xx -> 'xxS'``; other codes raise ``ValueError``."""
    epsg = int(epsg)
    if 32601 <= epsg <= 32660:
        return f"{epsg - 32600}N"
    if 32701 <= epsg <= 32760:
        return f"{epsg - 32700}S"
    raise ValueError(
        f"EPSG:{epsg} is not a WGS84 UTM zone (326xx/327xx); only UTM CSLC products are supported"
    )


def angles_from_los(los_east, los_north, mask=None):
    """MintPy incidence and azimuth angles (degrees) from the ENU LOS unit vector.

    ``up = sqrt(1 - e^2 - n^2)``, ``incidence = deg(arccos(up))``,
    ``azimuth = deg(arctan2(-e, n))`` (ascending right-looking gives about +100).

    Invalid pixels (NaN, ``e == 0 and n == 0``, or ``mask == 127``) are set to 0 in both
    outputs.

    Returns
    -------
    inc, az, valid : float32, float32, bool arrays
    """
    e = np.asarray(los_east, dtype=np.float64)
    n = np.asarray(los_north, dtype=np.float64)
    valid = np.isfinite(e) & np.isfinite(n) & ~((e == 0) & (n == 0))
    if mask is not None:
        valid &= np.asarray(mask) != MASK_NODATA
    e0 = np.where(valid, e, 0.0)
    n0 = np.where(valid, n, 0.0)
    up = np.sqrt(np.clip(1.0 - e0**2 - n0**2, 0.0, None))
    inc = np.where(valid, np.rad2deg(np.arccos(up)), 0.0)
    az = np.where(valid, np.rad2deg(np.arctan2(-e0, n0)), 0.0)
    return inc.astype(np.float32), az.astype(np.float32), valid


def shadow_mask_from_layover(mask) -> np.ndarray:
    """MintPy ``shadowMask`` (True = bad): ``layover_shadow_mask`` in {1, 2, 3}.

    0 (no layover/shadow) and 127 (nodata) map to False. This is the opposite polarity of
    Dolphin's ``layover_shadow_mask_files`` (1 = good).
    """
    return np.isin(np.asarray(mask), SHADOW_CODES)


def static_offset(static_x, static_y, geotransform, strides, *, tol=1e-6, allow_outside=False):
    """Offset ``(ox, oy)`` in static-grid pixels of the Dolphin grid origin, plus the strides.

    Parameters
    ----------
    static_x, static_y : 1D arrays
        Pixel-centre coordinates of the static (= CSLC) grid.
    geotransform : sequence of 6 floats
        Dolphin raster geotransform (upper-left pixel corner).
    strides : (sy, sx)
        Dolphin strides from its config; checked against the geotransform.
    allow_outside : bool
        Accept a Dolphin grid that starts before the static grid (negative offset), as a burst
        inside a stitched grid does.

    Raises
    ------
    ValueError
        If the Dolphin pixel size is not ``stride * static spacing``, the origin is not on a
        static pixel corner, or lies outside the static grid (unless ``allow_outside``).
    """
    sy, sx = (int(s) for s in strides)
    dx = float(static_x[1] - static_x[0])
    dy = float(static_y[1] - static_y[0])
    gt = [float(v) for v in geotransform]
    if gt[2] != 0 or gt[4] != 0:
        raise ValueError(f"rotated geotransform not supported: {tuple(gt)}")
    if not (
        np.isclose(gt[1], sx * dx, rtol=0, atol=1e-6)
        and np.isclose(gt[5], sy * dy, rtol=0, atol=1e-6)
    ):
        raise ValueError(
            f"Dolphin pixel size ({gt[1]}, {gt[5]}) != strides {(sx, sy)} x static spacing "
            f"({dx}, {dy}); strides/grid mismatch"
        )
    x_corner = float(static_x[0]) - dx / 2.0
    y_corner = float(static_y[0]) - dy / 2.0
    fx = (gt[0] - x_corner) / dx
    fy = (gt[3] - y_corner) / dy
    ox, oy = int(round(fx)), int(round(fy))
    if abs(fx - ox) > tol or abs(fy - oy) > tol:
        raise ValueError(
            f"Dolphin grid origin is not on a static pixel corner (offset {fx:.4f}, {fy:.4f} px)"
        )
    if not allow_outside and (ox < 0 or oy < 0):
        raise ValueError(f"Dolphin grid starts outside the static grid (offset {ox}, {oy})")
    return ox, oy


def slice_static(dataset, offset, strides, out_shape):
    """Read at the phase sample ``ds[oy + sy//2 :: sy, ox + sx//2 :: sx][:L, :W]``.

    ``dataset`` may be an h5py dataset or an ndarray. This is the sampling position all the
    geometry layers share for any stride, see :mod:`dolphin2mintpy.geometry`. Raises
    ``ValueError`` if the grid does not fit inside the static layer.
    """
    ox, oy = offset
    sy, sx = (int(s) for s in strides)
    length, width = out_shape
    r0, c0 = oy + sy // 2, ox + sx // 2
    r1, c1 = r0 + sy * (length - 1) + 1, c0 + sx * (width - 1) + 1
    if r1 > dataset.shape[0] or c1 > dataset.shape[1]:
        raise ValueError(
            f"Dolphin grid {out_shape} with strides {(sy, sx)} and offset {offset} does not fit "
            f"in the static layer {tuple(dataset.shape)}"
        )
    return np.asarray(dataset[r0:r1:sy, c0:c1:sx])


#: Maximum error, in source pixels, of GDAL's approximate coordinate transformer when the DEM
#: is warped. GDAL's default is 0.125 pixel, which shifts interpolated heights by up to a few
#: metres in steep terrain (measured on two real 30 m DEMs); this value makes the transformer
#: exact to within float32 rounding. ``0`` is rejected by rasterio's ``WarpedVRT``.
DEM_WARP_TOLERANCE_PX = 1e-6


def warp_dem(dem_file, geotransform, shape, epsg, georef=None, strides=(1, 1)) -> np.ndarray:
    """Warp a DEM onto the Dolphin grid (bilinear, NaN where not covered).

    ``geotransform`` is the Dolphin one (corner origin, pixel size ``stride * spacing``) and
    ``strides`` the Dolphin strides ``(sy, sx)``: the DEM is sampled at the centre of the
    full-resolution pixel ``(i*sy + sy//2, j*sx + sx//2)``, the same position
    :func:`slice_static` reads (identical to the block centre for odd strides, half a
    full-resolution pixel further for even ones, see :mod:`dolphin2mintpy.geometry`). Pass
    ``(1, 1)`` with an explicit pixel-centre grid.

    A rasterio ``WarpedVRT`` onto that grid in ``EPSG:epsg`` with
    bilinear resampling, destination NoData NaN, float32 output and the transformer tolerance
    :data:`DEM_WARP_TOLERANCE_PX`. Source NoData is honoured when the DEM declares one. Heights
    are not modified: a vertical datum declared by the DEM is ignored, because the rasterio
    warper never applies vertical shifts.

    ``georef`` is the :class:`~dolphin2mintpy.sources.dem_georef.DemGeoref` of the DEM. When its
    correction is applied, the corner georeference taken from the ISCE sidecar replaces the
    geotransform GDAL reads from the ``.vrt`` (see :mod:`dolphin2mintpy.sources.dem_georef`). An
    ISCE ``.xml`` given as ``dem_file`` is read through the data file next to it.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.vrt import WarpedVRT

    from dolphin2mintpy.sources.dem_georef import resolve_raster

    length, width = shape
    x0, dx, _, y0, _, dy = strided_sample_transform(geotransform, strides)
    src_kw = {}
    if georef is not None and georef.src_affine() is not None:
        src_kw["src_transform"] = georef.src_affine()
    try:
        with rasterio.open(str(resolve_raster(dem_file))) as src:
            with WarpedVRT(
                src,
                **src_kw,
                crs=f"EPSG:{int(epsg)}",
                transform=Affine(dx, 0.0, x0, 0.0, dy, y0),
                width=int(width),
                height=int(length),
                resampling=Resampling.bilinear,
                nodata=float("nan"),
                dtype="float32",
                tolerance=DEM_WARP_TOLERANCE_PX,
            ) as vrt:
                return vrt.read(1).astype(np.float32, copy=False)
    except rasterio.errors.RasterioIOError as e:
        raise OSError(f"Cannot open DEM: {dem_file}: {e}") from e


def sample_dem_height(dem_file, lon, lat, epsg, georef=None) -> float:
    """DEM height (bilinear) at a geographic point; NaN where the DEM does not cover it.

    Uses :func:`warp_dem` on a 3 x 3 grid of 1 m pixels in the UTM CRS ``epsg`` whose centre
    pixel is centred on the point.
    """
    from pyproj import Transformer

    x, y = Transformer.from_crs(4326, int(epsg), always_xy=True).transform(lon, lat)
    patch = warp_dem(dem_file, (x - 1.5, 1.0, 0.0, y + 1.5, 0.0, -1.0), (3, 3), epsg, georef=georef)
    return float(patch[1, 1])


def _node_indices(n: int, step: int) -> np.ndarray:
    idx = np.arange(0, n, step)
    return idx if idx[-1] == n - 1 else np.append(idx, n - 1)


def _bilinear_upsample(coarse, ridx, cidx, shape) -> np.ndarray:
    """Bilinear interpolation of ``coarse`` (nodes at rows ``ridx``, columns ``cidx``)."""

    def weights(idx, n):
        pos = np.arange(n, dtype=float)
        if idx.size == 1:
            z = np.zeros(n, dtype=int)
            return z, z, np.zeros(n)
        i0 = np.clip(np.searchsorted(idx, pos, side="right") - 1, 0, idx.size - 2)
        w = (pos - idx[i0]) / (idx[i0 + 1] - idx[i0])
        return i0, i0 + 1, w

    r0, r1, wr = weights(ridx, shape[0])
    c0, c1, wc = weights(cidx, shape[1])
    wr, wc = wr[:, None], wc[None, :]
    return (1 - wr) * ((1 - wc) * coarse[r0][:, c0] + wc * coarse[r0][:, c1]) + wr * (
        (1 - wc) * coarse[r1][:, c0] + wc * coarse[r1][:, c1]
    )


def slant_range_grid(
    orbit,
    geotransform,
    shape,
    epsg,
    height,
    valid,
    *,
    step: int = SLANT_GRID_STEP,
    attrs=None,
    inc=None,
    strides=(1, 1),
):
    """Slant range (m) from the orbit to every pixel, on a coarse grid + bilinear.

    ``geotransform`` and ``strides`` are the Dolphin ones; a pixel is evaluated at the centre of
    its phase sample, as in :func:`warp_dem` and :func:`slice_static`.

    At every ``step``-th pixel (and the last row/column) the pixel centre is taken from UTM to
    geodetic and to ECEF on the ellipsoid, and the range ``R0`` to the satellite at the
    zero-Doppler time on ``orbit`` and the cosine ``c`` of the angle between the line of sight
    and the local vertical are computed. Both are interpolated bilinearly to the full grid.
    The pixel's DEM height ``h`` then enters exactly,
    ``R = sqrt(R0^2 - 2 h R0 c + h^2)`` (target moved ``h`` along the ellipsoid normal; the
    range is stationary in time at zero Doppler, so the time shift with ``h`` is negligible).
    Interpolating the height-lifted range itself would miss terrain relief (tens of metres
    over 32 pixels in the Sierra foothills). Where the DEM height is NaN, ``h = 0`` is used: the
    slant range there is the ellipsoid range, neither 0 nor NaN. Invalid pixels are 0.
    Zero-Doppler solutions outside the orbit span raise ``ValueError``.

    If ``orbit`` is None the spherical MintPy formula is used instead (needs ``attrs`` and
    ``inc``); the second return value is ``"fallback"``, otherwise ``"orbit"``.

    Returns
    -------
    slant : float32 ``(LENGTH, WIDTH)`` array
    method : {'orbit', 'fallback'}
    """
    valid = np.asarray(valid, dtype=bool)
    if orbit is None:
        from mintpy.utils import utils0 as ut

        if attrs is None or inc is None:
            raise ValueError("spherical slant-range fallback needs attrs and inc")
        sl = np.asarray(ut.incidence_angle2slant_range_distance(attrs, inc), dtype=np.float32)
        return np.where(valid, sl, np.float32(0)), "fallback"

    from pyproj import Transformer

    length, width = shape
    x0, dx, _, y0, _, dy = strided_sample_transform(geotransform, strides)
    ridx, cidx = _node_indices(length, step), _node_indices(width, step)
    xs = x0 + dx * (cidx + 0.5)
    ys = y0 + dy * (ridx + 0.5)
    xg, yg = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(int(epsg), 4326, always_xy=True).transform(xg, yg)
    xyz = llh_to_ecef(lat, lon, 0.0)
    r0 = np.empty(xyz.shape[:2])
    cos_l = np.empty(xyz.shape[:2])
    t_prev = None
    for i in range(xyz.shape[0]):
        for j in range(xyz.shape[1]):
            t = orbit.zero_doppler_time(xyz[i, j], t0=t_prev)
            t_prev = t
            d = orbit.state(t)[0] - xyz[i, j]
            r0[i, j] = np.linalg.norm(d)
            up = enu_basis(lat[i, j], lon[i, j])[2]
            cos_l[i, j] = (d @ up) / r0[i, j]
    shape_full = (length, width)
    r0_full = _bilinear_upsample(r0, ridx, cidx, shape_full)
    c_full = _bilinear_upsample(cos_l, ridx, cidx, shape_full)
    h = np.asarray(height, dtype=float)
    h = np.where(np.isfinite(h), h, 0.0)
    full = np.sqrt(np.clip(r0_full**2 - 2.0 * h * r0_full * c_full + h**2, 0.0, None))
    return np.where(valid, full, 0.0).astype(np.float32), "orbit"


# ======================================================================================
# CSLC reading
# ======================================================================================
def _txt(value) -> str:
    """Decode an HDF5 scalar string / bytes / 1-element array to ``str``."""
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0] if value.size else ""
    if isinstance(value, bytes | np.bytes_):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _parse_time(text: str) -> dt.datetime:
    text = text.strip()
    for fmt in _TIME_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return dt.datetime.fromisoformat(text.rstrip("Z"))
    except ValueError as exc:
        raise ValueError(f"Cannot parse time string {text!r}") from exc


def _resolve_cslc_files(cslc_dir, dates, cfg_list) -> dict[str, dict[str, Path]]:
    """``{burst: {date: CSLC file}}``: exactly one ``.h5`` in ``cslc_dir`` per burst and date.

    ``burst`` is the burst part of the file name (``t137_292329_iw2``). Dolphin's
    ``cslc_file_list`` decides which bursts belong to the run when it names files found here, so
    a directory may hold more bursts than Dolphin processed.
    """
    cslc_dir = Path(cslc_dir)
    if not cslc_dir.is_dir():
        raise FileNotFoundError(f"CSLC directory not found: {cslc_dir}")
    cfg_names = {Path(c).name for c in cfg_list}
    found = group_by_burst(
        (p, m.group(1), m.group(2))
        for p in sorted(cslc_dir.glob("*.h5"))
        if not p.name.startswith(".") and (m := _CSLC_NAME_RE.match(p.name))
    )
    wanted = set(dates)
    listed = {
        b: by_date
        for b, by_date in found.items()
        if any(p.name in cfg_names for d, ps in by_date.items() if d in wanted for p in ps)
    }
    # without a usable file list, every burst with a file on a date of the run counts
    bursts = listed or {b: by_date for b, by_date in found.items() if wanted & set(by_date)}
    if not bursts:
        raise FileNotFoundError(
            f"No CSLC file for {len(dates)} date(s) in {cslc_dir}: {list(dates)}"
        )
    out: dict[str, dict[str, Path]] = {}
    for burst, by_date in sorted(bursts.items()):
        missing = [d for d in dates if d not in by_date]
        if missing:
            which = f" of burst {burst}" if len(bursts) > 1 else ""
            raise FileNotFoundError(
                f"No CSLC file{which} for {len(missing)} date(s) in {cslc_dir}: {missing}"
            )
        out[burst] = {}
        for d in dates:
            cands = by_date[d]
            if len(cands) > 1:
                named = [p for p in cands if p.name in cfg_names]
                if len(named) != 1:
                    raise ValueError(
                        f"{len(cands)} CSLC files for {d} in {cslc_dir} and Dolphin's "
                        f"cslc_file_list does not single one out: {[p.name for p in cands]}"
                    )
                cands = named
            out[burst][d] = cands[0]
    return out


def _polarisation(f, path, subdataset=None) -> dict:
    """Polarisation of a CSLC: the raster dataset under ``/data`` and the metadata value.

    The dataset is named after the polarisation (``/data/VV`` for a VV product, ``/data/HH`` for
    HH). ``input_burst_metadata/polarization`` says the same; the two must agree. When a file
    holds several polarisation datasets, the one named by Dolphin's ``subdataset`` is used;
    without a matching ``subdataset`` the choice is ambiguous and raises. No array is read.
    """
    found = [k for k in f["/data"] if k in POLARISATIONS]
    available = list(found)
    meta = None
    if "polarization" in f[_IB]:
        meta = _txt(f[_IB + "polarization"][()]).strip().upper() or None
    if len(found) > 1:
        wanted = Path(str(subdataset)).name if subdataset else None
        if wanted not in found:
            raise ValueError(
                f"{path.name}: several polarisation datasets under /data: {found}; Dolphin's "
                f"subdataset {subdataset!r} does not select one of them"
            )
        found = [wanted]
    if not found:
        return {
            "dataset": None,
            "metadata": meta,
            "polarisation": meta or "unknown",
            "recognised": meta in POLARISATIONS,
            "available": available,
        }
    if meta is not None and meta != found[0]:
        raise ValueError(
            f"{path.name}: /data/{found[0]} but input_burst_metadata/polarization = {meta!r}"
        )
    return {
        "dataset": found[0],
        "metadata": meta,
        "polarisation": found[0],
        "recognised": True,
        "available": available,
    }


def _read_cslc(path: Path, subdataset=None) -> dict:
    """Scalars, grid description and orbit of one CSLC (the data array is not read)."""
    import h5py

    with h5py.File(path, "r") as f:
        ib = f[_IB]
        xs = f["/data/x_coordinates"]
        ys = f["/data/y_coordinates"]
        pol = _polarisation(f, path, subdataset)
        if pol["dataset"] is not None:
            raster = tuple(int(v) for v in f[f"/data/{pol['dataset']}"].shape)
            if raster != (ys.shape[0], xs.shape[0]):
                raise ValueError(
                    f"{path.name}: /data/{pol['dataset']} is {raster} but the coordinates give "
                    f"{(ys.shape[0], xs.shape[0])}"
                )
        start = _parse_time(_txt(ib["sensing_start"][()]))
        stop = _parse_time(_txt(ib["sensing_stop"][()]))
        epoch = _parse_time(_txt(f["/metadata/orbit/reference_epoch"][()]))
        orb = f["/metadata/orbit"]
        t = np.asarray(orb["time"][()], dtype=float)
        pos = np.stack([orb[f"position_{c}"][()] for c in "xyz"], axis=1)
        vel = np.stack([orb[f"velocity_{c}"][()] for c in "xyz"], axis=1)
        return {
            "path": path,
            "wavelength": float(ib["wavelength"][()]),
            "range_pixel_spacing": float(ib["range_pixel_spacing"][()]),
            "starting_range": float(ib["starting_range"][()]),
            "center_lonlat": tuple(float(v) for v in np.asarray(ib["center"][()]).reshape(-1)[:2]),
            "azimuth_time_interval": float(ib["azimuth_time_interval"][()]),
            "platform": _txt(ib["platform_id"][()]).strip(),
            "sensing_start": start,
            "sensing_stop": stop,
            "pass_direction": _txt(f["/identification/orbit_pass_direction"][()]).strip().upper(),
            "track": int(f["/identification/track_number"][()]),
            "burst_id": _txt(f["/identification/burst_id"][()]).strip().lower(),
            "look_direction": _txt(f["/identification/look_direction"][()]).strip().lower(),
            "epsg": int(f["/data/projection"][()]),
            "x_spacing": float(f["/data/x_spacing"][()]),
            "y_spacing": float(f["/data/y_spacing"][()]),
            "x_first": float(xs[0]),
            "x_last": float(xs[-1]),
            "y_first": float(ys[0]),
            "y_last": float(ys[-1]),
            "shape": (int(ys.shape[0]), int(xs.shape[0])),
            "polarisation": pol["polarisation"],
            "polarisation_dataset": pol["dataset"],
            "polarisation_recognised": pol["recognised"],
            "polarisation_available": pol["available"],
            "orbit": Orbit(t, pos, vel),
            "orbit_epoch": epoch,
        }


def _solid_earth_tides(files) -> dict | None:
    """The solid Earth tide flags the CSLC products record; None unless every file has both."""
    import h5py

    group = "/metadata/processing_information/parameters/"
    keys = [f"{d}_solid_earth_tides_applied" for d in ("los", "azimuth")]
    count = dict.fromkeys(keys, 0)
    for path in files:
        with h5py.File(path, "r") as f:
            if not all(group + k in f for k in keys):
                return None
            for k in keys:
                count[k] += bool(f[group + k][()])
    los, az, n = count[keys[0]], count[keys[1]], len(files)
    return {
        "n_files": n,
        **{f"{k}_files": v for k, v in count.items()},
        "note": (
            f"{los} of {n} CSLC files record {keys[0]} = True and {az} record {keys[1]} = True. "
            "The solid Earth tide step of MintPy 1.6.4 (mintpy.solidEarthTides, default no) "
            "subtracts a PySolid tide from the time series and does not read these flags."
        ),
    }


def _tod_seconds(d: dt.datetime) -> float:
    return d.hour * 3600 + d.minute * 60 + d.second + d.microsecond * 1e-6


def _circular_diff(a: float, b: float) -> float:
    """``a - b`` of two times of day (s) wrapped to [-43200, 43200): midnight does not split."""
    return (a - b + SECONDS_PER_DAY / 2) % SECONDS_PER_DAY - SECONDS_PER_DAY / 2


def _check_consistency(infos: dict[str, dict], rec: MetaRecorder) -> dict:
    """Per-date checks: same burst/track/polarisation/grid, plausible sensing times.

    Returns summary figures for the manifest.
    """
    dates = sorted(infos)
    ref = infos[dates[0]]
    for key, what in (
        ("burst_id", "burst"),
        ("track", "track number"),
        ("pass_direction", "pass direction"),
        ("epsg", "EPSG"),
        ("shape", "grid shape"),
        ("look_direction", "look direction"),
        ("polarisation", "polarisation"),
    ):
        for d in dates[1:]:
            if infos[d][key] != ref[key]:
                extra = f"; {BURST_CHANGE_MSG}" if key == "burst_id" else ""
                raise ValueError(
                    f"{what} differs between dates: {dates[0]} has {ref[key]!r}, "
                    f"{d} has {infos[d][key]!r}{extra}"
                )
    for d in dates[1:]:
        for key in ("x_spacing", "y_spacing", "x_first", "x_last", "y_first", "y_last"):
            if not np.isclose(infos[d][key], ref[key], rtol=0, atol=1e-6):
                raise ValueError(f"CSLC grid ({key}) of {d} differs from {dates[0]}")
        if not np.isclose(infos[d]["wavelength"], ref["wavelength"], rtol=0, atol=WAVELENGTH_TOL):
            raise ValueError(f"wavelength of {d} differs from {dates[0]}")

    mids = {}
    for d in dates:
        info = infos[d]
        if info["sensing_start"].strftime("%Y%m%d") != d:
            raise ValueError(
                f"sensing_start {info['sensing_start']} of {info['path'].name} is not on {d}"
            )
        if not info["sensing_stop"] > info["sensing_start"]:
            raise ValueError(f"sensing_stop <= sensing_start in {info['path'].name}")
        mids[d] = _tod_seconds(
            info["sensing_start"] + (info["sensing_stop"] - info["sensing_start"]) / 2
        )
    spread = max(abs(_circular_diff(mids[d], mids[dates[0]])) for d in dates)
    if spread > MAX_SENSING_SPREAD_S:
        raise ValueError(
            f"sensing mid time-of-day spreads {spread:.1f} s across dates (> "
            f"{MAX_SENSING_SPREAD_S:.0f} s): the files do not look like one burst"
        )
    platforms = sorted({infos[d]["platform"] for d in dates})
    return {
        "sensing_mid_spread_s": float(spread),
        "platforms": platforms,
        "n_dates": len(dates),
    }


def read_static_identity(static_file) -> dict:
    """Identity fields of an OPERA CSLC-S1-STATIC file (``/identification``).

    Returns ``burst_id`` (lower case), ``track_number``, ``look_direction`` (lower case) and
    ``pass_direction`` (upper case); a field the file does not carry is ``None``.
    """
    import h5py

    def get(f, name):
        key = f"/identification/{name}"
        return f[key][()] if key in f else None

    with h5py.File(static_file, "r") as f:
        burst, track = get(f, "burst_id"), get(f, "track_number")
        look, orbit = get(f, "look_direction"), get(f, "orbit_pass_direction")
    return {
        "burst_id": None if burst is None else _txt(burst).strip().lower(),
        "track_number": None if track is None else int(track),
        "look_direction": None if look is None else _txt(look).strip().lower(),
        "pass_direction": None if orbit is None else _txt(orbit).strip().upper(),
    }


def check_static_identity(identity: dict, ref: dict, static_file) -> list[str]:
    """Compare a static file's identity with the CSLC stack; return the fields it cannot confirm.

    Only ``burst_id`` (already lower case on both sides) and ``track_number`` are compared. The
    mission or platform is never compared: a STATIC product is made once per burst and serves
    CSLC files of any Sentinel-1 unit (a 2018 S1B static layer next to S1C or S1D CSLC files).
    Raises ``ValueError`` when a compared field is present and differs from the CSLC value: a
    static layer of another burst or track describes another geometry. The returned list names
    the compared fields the static file does not carry (they could not be checked).
    """
    pairs = (
        ("burst_id", "burst", ref["burst_id"]),
        ("track_number", "track number", ref["track"]),
    )
    unconfirmed = []
    for key, what, expected in pairs:
        got = identity.get(key)
        if got is None:
            unconfirmed.append(key)
        elif got != expected:
            raise ValueError(
                f"static layer {Path(static_file).name} is for {what} {got!r}, but the CSLC "
                f"stack has {expected!r}; use the static layers of the same burst"
            )
    return unconfirmed


def _read_static(static_file, ref, gt, strides, out_shape, *, partial):
    """Static layers of one burst on the Dolphin grid, after checking identity and grid.

    ``ref`` is the CSLC description of the burst at the reference date. With ``partial`` the
    burst may cover only a part of the Dolphin grid: the result is then a
    :class:`~dolphin2mintpy.sources.opera_bursts.Patch`. Otherwise it is the tuple ``(los_east,
    los_north, layover_shadow_mask)`` of full Dolphin shape. The second value holds ``file``,
    ``identity``, ``unconfirmed`` and ``offset`` (``(ox, oy)``, negative where the Dolphin grid
    starts before the burst).
    """
    import h5py

    from dolphin2mintpy.sources.opera_bursts import read_patch

    identity = read_static_identity(static_file)
    unconfirmed = check_static_identity(identity, ref, static_file)
    with h5py.File(static_file, "r") as f:
        sx_c = np.asarray(f["/data/x_coordinates"][()], dtype=float)
        sy_c = np.asarray(f["/data/y_coordinates"][()], dtype=float)
        s_epsg = int(f["/data/projection"][()])
        if s_epsg != ref["epsg"]:
            raise ValueError(f"static EPSG {s_epsg} != CSLC EPSG {ref['epsg']}")
        if (sy_c.size, sx_c.size) != ref["shape"]:
            raise ValueError(f"static grid {(sy_c.size, sx_c.size)} != CSLC grid {ref['shape']}")
        if not (
            np.isclose(sx_c[0], ref["x_first"], rtol=0, atol=1e-6)
            and np.isclose(sx_c[-1], ref["x_last"], rtol=0, atol=1e-6)
            and np.isclose(sy_c[0], ref["y_first"], rtol=0, atol=1e-6)
            and np.isclose(sy_c[-1], ref["y_last"], rtol=0, atol=1e-6)
        ):
            raise ValueError("static layer coordinates differ from the CSLC grid")
        if not (
            np.allclose(np.diff(sx_c), ref["x_spacing"], rtol=0, atol=1e-6)
            and np.allclose(np.diff(sy_c), ref["y_spacing"], rtol=0, atol=1e-6)
        ):
            raise ValueError("static layer coordinates are not uniformly spaced like the CSLC grid")
        offset = static_offset(sx_c, sy_c, gt, strides, allow_outside=partial)
        sets = [f["/data/los_east"], f["/data/los_north"], f["/data/layover_shadow_mask"]]
        if partial:
            data = read_patch(sets, offset, strides, out_shape)
            if data is None:
                raise ValueError(
                    f"burst {ref['burst_id']} ({Path(static_file).name}) does not overlap the "
                    "Dolphin grid"
                )
        else:
            data = tuple(slice_static(ds, offset, strides, out_shape) for ds in sets)
    info = {
        "file": str(static_file),
        "identity": identity,
        "unconfirmed": unconfirmed,
        "offset": offset,
    }
    return data, info


# ======================================================================================
# main entry
# ======================================================================================
def build_opera(
    dolphin,
    cslc_dir,
    static_file,
    dem_file,
    dem_datum: str = "unknown",
    rec: MetaRecorder | None = None,
    *,
    ncorrlooks: float | None = None,
    allow_partial_dem: bool = False,
    dem_georef_fix: bool = True,
    allow_untested: bool = False,
):
    """MintPy metadata, geometry and pair Bperp for a Dolphin run on OPERA CSLC-S1 input.

    Parameters
    ----------
    dolphin : str, Path or Products
        Dolphin work directory (or its :class:`~dolphin2mintpy.dolphin_io.Products`).
    cslc_dir : str or Path
        Directory with one OPERA CSLC-S1 ``.h5`` per burst and Dolphin date.
    static_file : str or Path
        OPERA CSLC-S1-STATIC ``.h5`` of the burst, or a directory with one STATIC file for every
        burst of the run.
    dem_file : str or Path
        DEM (any raster or VRT rasterio can open); warped to the Dolphin grid for ``height``.
    dem_datum : {'ellipsoid', 'geoid', 'unknown'}
        Vertical datum of the DEM, recorded in the manifest. Heights are never shifted.
    rec : MetaRecorder, optional
        Recorder to fill; a new one is created if omitted.
    ncorrlooks : float, optional
        Overrides the computed ``NCORRLOOKS`` (source ``user``).
    allow_partial_dem : bool
        By default a DEM that leaves more than 5 % of the valid geometry pixels without height
        stops the load; True downgrades this to the ``fallback`` warning.
    dem_georef_fix : bool
        Correct the half-pixel shift of an ISCE2 ``.vrt`` DEM when the ISCE ``.xml``/``.hdr``
        sidecar shows it (default True; False uses the georeference GDAL reads). The finding is
        recorded in the manifest either way (``DEM_GEOREF``, ``extras.opera.dem_georef``).

    allow_untested : bool
        Input outside the tested envelope (a polarisation other than VV, VH, HH, HV, or a
        platform that is not Sentinel-1) stops the load unless this is True; the acceptance is
        then recorded in ``D2M_UNTESTED``.

    Returns
    -------
    rec : MetaRecorder
    geom : dict
        ``height``, ``incidenceAngle``, ``azimuthAngle``, ``slantRangeDistance`` (float32) and
        ``shadowMask`` (bool), all ``(LENGTH, WIDTH)``.
    bperp : np.ndarray
        float64 perpendicular baseline per ``products.date12``: ``b[sec] - b[ref]`` with ``b``
        the orbit Bperp series relative to the first date.
    """
    from mintpy.objects import sensor
    from mintpy.utils import utils0 as ut

    if dem_datum not in DEM_DATUMS:
        raise ValueError(f"dem_datum must be one of {DEM_DATUMS}, got {dem_datum!r}")
    if dem_file is None:
        raise ValueError("an OPERA run needs a DEM (--dem): height cannot be derived otherwise")
    rec = MetaRecorder() if rec is None else rec

    products = dolphin if isinstance(dolphin, Products) else find_products(dolphin)
    cfg = read_dolphin_config(products.work_dir)
    grid = grid_info(products.unw[0])
    if not grid.is_geocoded or grid.epsg is None:
        raise ValueError("Dolphin rasters carry no CRS; OPERA input requires geocoded products")
    sy, sx = cfg["strides"]
    length, width = grid.length, grid.width
    gt = grid.geotransform
    dates = products.dates

    # ------------------------------------------------------------------ CSLC files
    burst_files = _resolve_cslc_files(cslc_dir, dates, cfg["cslc_file_list"])
    cfg_sub = cfg.get("subdataset")
    ref_date = dates[0]
    burst_infos, burst_summary = {}, {}
    for by_date in burst_files.values():
        per_date = {d: _read_cslc(by_date[d], cfg_sub) for d in dates}
        burst = per_date[ref_date]["burst_id"]
        burst_summary[burst] = _check_consistency(per_date, rec)
        burst_infos[burst] = per_date
    multi = len(burst_infos) > 1
    if multi:
        check_between_bursts(burst_infos, ref_date, MAX_SENSING_SPREAD_S, WAVELENGTH_TOL)
    # single-valued metadata, orbits and Bperp come from the burst nearest to the scene centre
    primary = primary_burst(burst_infos, ref_date, gt, (length, width), grid.epsg)
    infos = burst_infos[primary]
    files = {d: infos[d]["path"] for d in dates}
    ref = infos[ref_date]
    summary = burst_summary[primary]
    if multi:
        summary = {
            **summary,
            "sensing_mid_spread_s": max(v["sensing_mid_spread_s"] for v in burst_summary.values()),
            "platforms": sorted({p for v in burst_summary.values() for p in v["platforms"]}),
        }
    pol_dataset = ref["polarisation_dataset"]
    if cfg_sub and pol_dataset is not None and Path(str(cfg_sub)).name != pol_dataset:
        raise ValueError(
            f"Dolphin processed {cfg_sub} but the CSLC polarisation dataset is /data/{pol_dataset}"
        )
    findings = []
    if not ref["polarisation_recognised"]:
        findings.append(
            f"polarisation {ref['polarisation']!r} is not one of {', '.join(POLARISATIONS)}"
        )
    odd = sorted({infos[d]["platform"] for d in dates if not is_sentinel1(infos[d]["platform"])})
    if odd:
        findings.append(f"platform {', '.join(odd)} is not Sentinel-1")
    if multi:
        findings.append(
            f"{len(burst_infos)} bursts stitched into one grid ({', '.join(sorted(burst_infos))})"
        )
    gate_untested(rec, findings, allow_untested)
    if ref["epsg"] != grid.epsg:
        raise ValueError(f"CSLC EPSG {ref['epsg']} != Dolphin raster EPSG {grid.epsg}")
    zone = utm_zone_from_epsg(ref["epsg"])
    if ref["look_direction"] not in ("right", "left"):
        raise ValueError(f"unknown look_direction {ref['look_direction']!r}")
    look = ref["look_direction"]
    m = re.search(r"iw(\d)$", ref["burst_id"])
    swath = m.group(1) if m else None
    sw_key = f"IW{swath}" if swath else None
    swaths = [swath] if swath else []
    if multi:
        swaths = sorted({b[-1] for b in burst_infos if re.search(r"iw\d$", b)})

    # ------------------------------------------------------------------ static layers
    statics = match_static_files(static_files(static_file), burst_infos, ref_date)
    layers, burst_static = {}, {}
    for burst, path in statics.items():
        layers[burst], burst_static[burst] = _read_static(
            path, burst_infos[burst][ref_date], gt, (sy, sx), (length, width), partial=multi
        )
    static_file = statics[primary]
    static_identity = burst_static[primary]["identity"]
    unconfirmed = sorted({k for v in burst_static.values() for k in v["unconfirmed"]})
    offset = burst_static[primary]["offset"]
    if multi:
        (east, north, lmask), burst_overlap = mosaic_static(layers, (length, width))
        for burst, info in burst_static.items():
            shift = [int(o) % s for o, s in zip(info["offset"], (sx, sy))]
            if any(shift):
                logger.warning(
                    "burst %s starts %s full-resolution pixels off the Dolphin grid; Dolphin "
                    "pasted its phase at the nearest output pixel, up to half a pixel off",
                    burst,
                    tuple(shift),
                )
    else:
        east, north, lmask = layers[primary]

    inc, az, valid = angles_from_los(east, north, lmask)
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError("no valid static-layer pixel inside the Dolphin grid")
    shadow = shadow_mask_from_layover(lmask)

    # ------------------------------------------------------------------ DEM
    dem_georef = detect_dem_georef(dem_file, enabled=dem_georef_fix)
    height = warp_dem(dem_file, gt, (length, width), grid.epsg, georef=dem_georef, strides=(sy, sx))
    nan_h = np.isnan(height)
    if nan_h.all():
        raise ValueError(f"DEM {dem_file} does not cover the Dolphin grid (all NaN after warp)")
    check_height_range(
        height,
        f"DEM {dem_file}",
        "Declare the void value, e.g. 'gdal_edit.py -a_nodata -32768 <dem>', and load again.",
    )
    n_nan = int(nan_h.sum())
    n_nan_valid = int((nan_h & valid).sum())
    dem_nan_fraction = n_nan_valid / n_valid
    if n_nan_valid:
        if dem_nan_fraction > DEM_NAN_ERROR_FRACTION and not allow_partial_dem:
            raise ValueError(
                f"DEM {dem_file} leaves {n_nan_valid} of {n_valid} valid geometry pixels "
                f"({100 * dem_nan_fraction:.1f} %) without height; the limit is "
                f"{100 * DEM_NAN_ERROR_FRACTION:.0f} %. Use a DEM that covers the scene, or "
                "pass --allow-partial-dem (allow_partial_dem=True) to accept it"
            )
        rec.set(
            "DEM_NAN_FRACTION",
            dem_nan_fraction,
            "fallback",
            f"{n_nan_valid} of {n_valid} valid geometry pixels have no DEM height (NaN); "
            "height stays NaN there; slantRangeDistance at those pixels is computed with h = 0 m "
            "(ellipsoid) and the scene-centre/Bperp targets use 0 m where their height is NaN",
            mintpy=False,
        )

    # ------------------------------------------------------------------ geometry of the scene
    x_first, y_first, x_step, y_step = gt[0], gt[3], gt[1], gt[5]
    cx = x_first + x_step * width / 2.0
    cy = y_first + y_step * length / 2.0
    zone_meta = {"UTM_ZONE": zone}
    lat_c, lon_c = (float(v) for v in ut.utm2latlon(zone_meta, cx, cy))
    h_c = float(height[length // 2, width // 2])
    if not np.isfinite(h_c):
        h_c = 0.0
        rec_h_note = "scene-centre DEM height is NaN: 0 m used for the scene-centre target"
        logger.warning(rec_h_note)
    else:
        rec_h_note = "scene-centre DEM height"
    centre_xyz = llh_to_ecef(lat_c, lon_c, h_c)

    orbits = {d: infos[d]["orbit"] for d in dates}
    # scene-centre zero-Doppler state of the reference date; raises outside the orbit span
    try:
        t_zd, p_ref, v_ref = orbits[ref_date].state_at_zero_doppler(centre_xyz)
    except ValueError as exc:
        raise ValueError(f"reference date {ref_date}: scene centre: {exc}") from exc
    epoch_ref = ref["orbit_epoch"]
    # sensing interval of the reference date over every burst (one burst: its own interval)
    ref_starts = [v[ref_date]["sensing_start"] for v in burst_infos.values()]
    ref_stops = [v[ref_date]["sensing_stop"] for v in burst_infos.values()]
    mid_ref = min(ref_starts) + (max(ref_stops) - min(ref_starts)) / 2
    zd_utc = epoch_ref + dt.timedelta(seconds=t_zd)
    zd_offset = (zd_utc - mid_ref).total_seconds()
    if abs(zd_offset) > 5.0:
        logger.warning(
            "zero-Doppler time of the scene centre is %.2f s from the CSLC sensing mid time",
            zd_offset,
        )
    center_line_utc = _tod_seconds(mid_ref)

    r_orbit = orbits[ref_date].mean_radius()
    height_sat = r_orbit - EARTH_RADIUS
    speed = float(np.linalg.norm(v_ref))
    r_scene = float(np.linalg.norm(p_ref))
    azimuth_pixel = speed * ref["azimuth_time_interval"] * EARTH_RADIUS / r_scene
    # MintPy ISCE convention: velocity heading at the satellite position
    sat_lat, sat_lon, sat_h = ecef_to_llh(p_ref)
    heading = heading_from_velocity(v_ref, sat_lat, sat_lon)

    # ------------------------------------------------------------------ metadata
    csrc = "opera_cslc"
    rec.set(
        "PROCESSOR", "isce", "derived", "COMPASS/ISCE3 product; MintPy geocoded path ignores it"
    )
    rec.set("WAVELENGTH", ref["wavelength"], csrc, _IB + "wavelength")
    cfg_wl = cfg["wavelength"]
    if cfg_wl is not None and abs(cfg_wl - ref["wavelength"]) > WAVELENGTH_TOL:
        raise ValueError(
            f"WAVELENGTH mismatch: CSLC {ref['wavelength']!r} vs Dolphin config {cfg_wl!r}"
        )
    rec.set("ORBIT_DIRECTION", ref["pass_direction"], csrc, "/identification/orbit_pass_direction")
    if is_sentinel1(ref["platform"]):
        rec.set(
            "PLATFORM",
            "sen",
            "derived",
            f"MintPy sensor name for Sentinel-1; platform_id of the reference date is "
            f"{ref['platform']!r}, the exact missions are in D2M_MISSION",
        )
    else:
        rec.set("PLATFORM", ref["platform"], csrc, _IB + "platform_id (reference date)")
    rec.set(
        "D2M_MISSION",
        ",".join(summary["platforms"]),
        csrc,
        _IB + "platform_id of every date",
    )
    if ref["polarisation_recognised"]:
        rec.set("POLARIZATION", ref["polarisation"], csrc, "/data polarisation dataset name")
    rec.set(
        "ANTENNA_SIDE",
        "-1" if look == "right" else "1",
        csrc,
        f"/identification/look_direction = {look}",
    )
    rec.set("relative_orbit", ref["track"], csrc, "/identification/track_number")
    if swaths:
        rec.set(
            "beam_mode",
            "IW",
            "derived",
            f"OPERA CSLC-S1 products are Interferometric Wide; {burst_label(burst_infos)}; "
            "read by save_hdfeos5",
        )
        rec.set(
            "beam_swath",
            "".join(swaths),
            csrc,
            f"digit of /identification/burst_id suffix ({burst_label(burst_infos, bare=True)}); "
            "MintPy stores the swath number (save_hdfeos5.py int(beam_swath))",
        )
    rec.set(
        "CENTER_LINE_UTC",
        center_line_utc,
        csrc,
        f"seconds of day of the mid of sensing_start/stop, reference date {ref_date}"
        + (f", first start to last stop of {len(burst_infos)} bursts" if multi else ""),
    )
    rec.set("X_FIRST", x_first, "raster", "Dolphin unw geotransform, upper-left pixel corner")
    rec.set("Y_FIRST", y_first, "raster", "Dolphin unw geotransform, upper-left pixel corner")
    rec.set("X_STEP", x_step, "raster", "Dolphin unw geotransform")
    rec.set("Y_STEP", y_step, "raster", "Dolphin unw geotransform (negative)")
    rec.set("X_UNIT", "meters", "derived", "UTM grid")
    rec.set("Y_UNIT", "meters", "derived", "UTM grid")
    rec.set("EPSG", ref["epsg"], csrc, "/data/projection (equals the Dolphin raster EPSG)")
    rec.set("UTM_ZONE", zone, "derived", f"from EPSG {ref['epsg']}")
    rec.set("LENGTH", length, "raster", "Dolphin unw raster")
    rec.set("WIDTH", width, "raster", "Dolphin unw raster")
    rec.set("ALOOKS", int(sy), "dolphin_config", "output_options.strides.y")
    rec.set("RLOOKS", int(sx), "dolphin_config", "output_options.strides.x")
    rec.set(
        "RANGE_PIXEL_SIZE",
        ref["range_pixel_spacing"] * sx,
        "derived",
        "range_pixel_spacing * RLOOKS; slant range of the radar-coded burst, informational",
    )
    rec.set(
        "AZIMUTH_PIXEL_SIZE",
        azimuth_pixel * sy,
        "orbit",
        "|v| * azimuth_time_interval * EARTH_RADIUS / |r| * ALOOKS at the scene centre",
    )
    rec.set(
        "STARTING_RANGE",
        min(v[ref_date]["starting_range"] for v in burst_infos.values()),
        csrc,
        _IB + "starting_range: first sample of the radar-coded burst, no meaning on the "
        "geocoded grid" + (" (smallest of the bursts)" if multi else ""),
    )
    rec.set("HEIGHT", height_sat, "orbit", f"mean orbit radius {r_orbit:.1f} m - EARTH_RADIUS")
    rec.set("EARTH_RADIUS", EARTH_RADIUS, "derived", "MintPy default (mintpy.constants)")

    # incidence / heading
    centre_val = float(inc[length // 2, width // 2]) if valid[length // 2, width // 2] else None
    if centre_val is not None:
        center_inc = centre_val
        inc_detail = "incidenceAngle at [L//2, W//2] of the grid (los_east/los_north); MintPy rule"
    else:
        center_inc = float(inc[valid].mean())
        inc_detail = (
            f"centre pixel invalid; mean incidenceAngle over {n_valid} valid pixels "
            "(los_east/los_north)"
        )
    rec.set("CENTER_INCIDENCE_ANGLE", center_inc, "opera_static", inc_detail)
    rec.set(
        "HEADING",
        heading,
        "orbit",
        f"velocity heading (ENU, clockwise from north) at the satellite position (lat "
        f"{sat_lat:.4f}, lon {sat_lon:.4f}) at the scene-centre zero-Doppler time of "
        f"{ref_date} (t = {t_zd:.3f} s after the orbit epoch); MintPy ISCE convention "
        "(isce_utils.py getENUHeading)",
    )
    az_rad = np.deg2rad(az[valid].astype(np.float64))
    az_mean = float(np.rad2deg(np.arctan2(np.sin(az_rad).mean(), np.cos(az_rad).mean())))
    heading_az = float(ut.azimuth2heading_angle(az_mean, look_direction=look))
    heading_info = {
        "heading_orbit": heading,
        "satellite_lat": sat_lat,
        "satellite_lon": sat_lon,
        "satellite_height_m": sat_h,
        "zero_doppler_t_s": float(t_zd),
        "heading_from_mean_azimuth": heading_az,
        "note": "informational; azimuth-derived heading differs by the meridian convergence "
        "between ground track and target (checked in validate)",
    }

    # NCORRLOOKS
    if ncorrlooks is not None:
        rec.set("NCORRLOOKS", float(ncorrlooks), "user", "--ncorrlooks override")
    else:
        sen = sensor.SENSOR_DICT["sen"]
        if sw_key in sen:
            rg_res, az_res = sen[sw_key]["range_resolution"], sen[sw_key]["azimuth_resolution"]
            res_src, res_note = "derived", f"SENSOR_DICT['sen']['{sw_key}']"
        else:
            rg_res, az_res = sen["IW2"]["range_resolution"], sen["IW2"]["azimuth_resolution"]
            res_src, res_note = "fallback", "swath not recognised; SENSOR_DICT['sen']['IW2']"
        rg_ground = rg_res / np.sin(np.deg2rad(center_inc))
        hw = cfg["half_window"]
        if hw is not None:
            nw = (2 * int(hw[0]) + 1) * (2 * int(hw[1]) + 1)
            pix_area = abs(ref["x_spacing"]) * abs(ref["y_spacing"])
            nc = nw * pix_area / (rg_ground * az_res)
            nc_src = res_src
            nc_detail = (
                f"Nw * dx_cslc * |dy_cslc| / (rangeRes/sin(inc) * azRes), Nw = (2*{hw[0]}+1) * "
                f"(2*{hw[1]}+1) = {nw} from Dolphin phase_linking.half_window (y, x), CSLC "
                f"spacing {abs(ref['x_spacing'])} x {abs(ref['y_spacing'])} m, {res_note} "
                f"rg {rg_res} m, az {az_res} m; upper bound before SHP selection "
                "(MintPy truncates L at 80)"
            )
        else:
            nc = (abs(x_step) * abs(y_step)) / (rg_ground * az_res)
            nc_src = "fallback"
            nc_detail = (
                "Dolphin half_window not in the config: stride formula |X_STEP*Y_STEP| / "
                f"(rangeRes/sin(inc) * azRes), {res_note}, rg {rg_res} m, az {az_res} m"
            )
        rec.set("NCORRLOOKS", float(nc), nc_src, nc_detail)

    # LAT_REF/LON_REF: UTM corner coordinates in metres, as MintPy does for a geocoded product
    # (prep_hyp3.py); save_hdfeos5 converts them with utm2latlon because Y_UNIT is not degrees
    lat_ref, lon_ref = corner_refs(
        x_first, y_first, x_step, y_step, length, width, ref["pass_direction"], look
    )
    ref_note = (
        "UTM northing (m) of the grid corner 1 first line/near range, 2 first line/far range, "
        "3 last line/near range, 4 last line/far range (MintPy prep_hyp3.py convention for "
        "Y_UNIT = meters; save_hdfeos5 converts with utm2latlon)"
    )
    for i, (northing, easting) in enumerate(zip(lat_ref, lon_ref), start=1):
        rec.set(f"LAT_REF{i}", float(northing), "derived", ref_note)
        rec.set(f"LON_REF{i}", float(easting), "derived", ref_note.replace("northing", "easting"))
    corners_latlon = {}
    for i, (northing, easting) in enumerate(zip(lat_ref, lon_ref), start=1):
        lat, lon = ut.utm2latlon(zone_meta, easting, northing)
        corners_latlon[str(i)] = {"lat": float(lat), "lon": float(lon)}

    # ------------------------------------------------------------------ slant range
    attrs = {k: str(v) for k, v in rec.as_mintpy_attrs().items()}
    slant, slant_method = slant_range_grid(
        orbits[ref_date],
        gt,
        (length, width),
        grid.epsg,
        height,
        valid,
        attrs=attrs,
        inc=inc,
        strides=(sy, sx),
    )
    if slant_method == "fallback":
        rec.set(
            "SLANT_RANGE_METHOD",
            "spherical",
            "fallback",
            "no orbit: MintPy spherical incidence_angle2slant_range_distance",
            mintpy=False,
        )
    else:
        rec.set(
            "SLANT_RANGE_METHOD",
            "orbit",
            "orbit",
            f"zero-Doppler range on the {orbits[ref_date].time.size}-vector orbit of {ref_date}: "
            f"R0 and LOS-vertical cosine every {SLANT_GRID_STEP} Dolphin pixels, bilinear in "
            "between, per-pixel DEM height applied exactly (h = 0 m where the DEM is NaN)",
            mintpy=False,
        )

    geom = {
        "height": height,
        "incidenceAngle": inc,
        "azimuthAngle": az,
        "slantRangeDistance": slant.astype(np.float32),
        "shadowMask": shadow,
    }

    # ------------------------------------------------------------------ Bperp
    if multi:
        lat_b, lon_b, target_name = lat_c, lon_c, "centre of the stitched grid"
    else:
        lon_b, lat_b = ref["center_lonlat"]
        target_name = "input_burst_metadata/center"
    h_b = sample_dem_height(dem_file, lon_b, lat_b, grid.epsg, georef=dem_georef)
    if np.isfinite(h_b):
        bperp_note = f"DEM height at {target_name}"
    else:
        h_b = 0.0
        bperp_note = f"DEM has no height at the {'scene' if multi else 'burst'} centre: 0 m used"
        rec.set(
            "BPERP_TARGET_HEIGHT",
            0.0,
            "fallback",
            f"DEM has no height at {target_name}",
            mintpy=False,
        )
    bperp_target = llh_to_ecef(lat_b, lon_b, h_b)
    series = bperp_timeseries(orbits, bperp_target, ref_date=ref_date)
    bperp = np.array(
        [series[p.split("_")[1]] - series[p.split("_")[0]] for p in products.date12], dtype=float
    )

    # ------------------------------------------------------------------ manifest extras
    if dem_georef.status == "half_pixel":
        georef_value = "corrected" if dem_georef.applied else "shifted_not_corrected"
        georef_src = "derived" if dem_georef.applied else "user"
    else:
        georef_value, georef_src = dem_georef.status, "derived"
    rec.set("DEM_GEOREF", georef_value, georef_src, dem_georef.message, mintpy=False)
    rec.set(
        "DEM_VERTICAL_DATUM",
        dem_datum,
        "user",
        "height is the DEM warped as is; no datum conversion",
        mintpy=False,
    )
    rec.extras["bperp_timeseries"] = {
        "reference_date": ref_date,
        "values_m": {d: float(v) for d, v in series.items()},
        "method": "orbit Hermite cubic, zero-Doppler Newton, ISCE2 topsStack sign",
        "target": {
            "lat": lat_b,
            "lon": lon_b,
            "height_m": h_b,
            "note": f"{bperp_note} ({target_name})",
        },
    }
    rec.extras["acquisition"] = {
        "source": "opera",
        "relative_orbit": ref["track"],
        "subswaths": [f"IW{s}" for s in swaths],
        "pass_direction": ref["pass_direction"],
        "platform": summary["platforms"],
        "reference_date": ref_date,
        "dates": list(dates),
        "half_window": list(cfg["half_window"]) if cfg["half_window"] is not None else None,
        "strides": [int(sy), int(sx)],
    }
    if unconfirmed:
        rec.set(
            "STATIC_IDENTITY",
            "unconfirmed",
            "fallback",
            f"{', '.join(v.name for v in statics.values())} "
            f"carries no /identification/{', '.join(unconfirmed)}; "
            "that part of the static layer's identity could not be compared with the CSLC stack",
            mintpy=False,
        )
    shifts = (sample_shift(sy), sample_shift(sx))
    rec.extras["opera"] = {
        "cslc_files": {d: str(files[d]) for d in dates},
        "polarisation": {
            "polarisation": ref["polarisation"],
            "cslc_dataset": None if pol_dataset is None else f"/data/{pol_dataset}",
            "dolphin_subdataset": cfg_sub,
            "datasets_in_file": ref["polarisation_available"],
            "selected_by": (
                "dolphin_subdataset"
                if len(ref["polarisation_available"]) > 1
                else "only dataset in the file"
            ),
        },
        "static_identity": {**static_identity, "matches_cslc": True, "unconfirmed": unconfirmed},
        "stride_sampling": {
            "rule": "geometry read at the phase sample: full-resolution pixel stride//2 + k*stride",
            "sample_minus_label_px_yx": list(shifts),
            "sample_minus_label_m_east_north": [
                float(shifts[1] * ref["x_spacing"]),
                float(shifts[0] * ref["y_spacing"]),
            ],
        },
        "corners_latlon": corners_latlon,
        "static_file": str(static_file),
        "dem_file": str(dem_file),
        "dem_nan_pixels": n_nan,
        "dem_nan_fraction_of_valid": dem_nan_fraction,
        "allow_partial_dem": bool(allow_partial_dem),
        "dem_georef": dem_georef.to_dict(),
        "slant_range_method": slant_method,
        "slant_range_grid_step": SLANT_GRID_STEP,
        "static_offset_xy": list(offset),
        "strides_yx": [int(sy), int(sx)],
        "valid_pixels": n_valid,
        "burst_id": ref["burst_id"],
        "scene_centre": {"lat": lat_c, "lon": lon_c, "height_m": h_c, "note": rec_h_note},
        "zero_doppler_minus_sensing_mid_s": float(zd_offset),
        "heading": heading_info,
        "consistency": summary,
        "shadowMask_rule": (
            "layover_shadow_mask in {1,2,3} -> True (bad); 0 and 127 -> False. "
            "Opposite polarity of Dolphin layover_shadow_mask_files."
        ),
        "invalid_pixel_rule": "NaN, los_east==0 and los_north==0, or mask==127 -> inc, az, "
        "slantRangeDistance = 0",
    }
    if multi:
        rec.extras["opera"]["primary_burst"] = primary
        rec.extras["opera"]["bursts"] = {
            b: {
                "cslc_files": {d: str(burst_infos[b][d]["path"]) for d in dates},
                "static_file": burst_static[b]["file"],
                "static_offset_xy": list(burst_static[b]["offset"]),
                "static_identity": burst_static[b]["identity"],
            }
            for b in sorted(burst_infos)
        }
        rec.extras["opera"]["burst_overlap"] = burst_overlap
    tides = _solid_earth_tides([by_date[d] for by_date in burst_files.values() for d in dates])
    if tides:
        rec.extras["opera"]["solid_earth_tides"] = tides
    if dem_datum == "geoid":
        logger.info(
            "DEM datum 'geoid': heights are stored unchanged; the Bperp and slant-range targets "
            "use them as ellipsoidal heights (effect on Bperp is far below a metre)"
        )
    return rec, geom, bperp
