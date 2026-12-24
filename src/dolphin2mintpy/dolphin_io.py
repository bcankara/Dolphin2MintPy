"""Dolphin work-directory discovery: config, product lists, grid checks and block reads.

Everything here is read-only with respect to the Dolphin work directory. rasterio is imported
lazily so that the module can be imported without it.
"""

from __future__ import annotations

import logging
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DATE12_RE = re.compile(r"(\d{8})_(\d{8})")
_UTM_NAME_RE = re.compile(r"UTM\s+zone\s+(\d+)\s*([NS])", re.IGNORECASE)
_VERSION_LOG_RE = re.compile(r"dolphin version:\s*([0-9][^\s\"',]*)", re.IGNORECASE)

__all__ = [
    "Grid",
    "Products",
    "check_same_grid",
    "find_products",
    "grid_info",
    "read_block",
    "read_dolphin_config",
]


@dataclass(frozen=True)
class Grid:
    """Raster grid description read with rasterio.

    Attributes
    ----------
    width, length : int
        Number of columns and rows.
    geotransform : tuple of float
        GDAL geotransform ``(x0, dx, 0, y0, 0, dy)`` (upper-left pixel *corner*).
    epsg : int or None
        EPSG code of the CRS, ``None`` for radar-coordinate rasters or if undeterminable.
    nodata : float or None
        Band-1 NoData value.
    dtype : str
        numpy dtype name of band 1 as the file stores it (e.g. ``float32``, ``float16``).
    is_geocoded : bool
        True if the raster carries a (non-empty) CRS.
    """

    width: int
    length: int
    geotransform: tuple
    epsg: int | None
    nodata: float | None
    dtype: str
    is_geocoded: bool


@dataclass
class Products:
    """Dolphin interferogram products found in a work directory.

    ``date12``, ``unw``, ``conncomp`` and ``coh`` are parallel lists sorted by date12.
    """

    work_dir: Path
    date12: list[str]
    unw: list[Path]
    conncomp: list[Path]
    coh: list[Path]
    zeroed: bool = False
    temporal_coherence_average: Path | None = None
    ps_mask: Path | None = None
    extras: dict = field(default_factory=dict)

    @property
    def num_pairs(self) -> int:
        return len(self.date12)

    @property
    def dates(self) -> list[str]:
        """Sorted unique acquisition dates (YYYYMMDD) appearing in ``date12``."""
        return sorted({d for p in self.date12 for d in p.split("_")})


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
def _pair(d, default=None):
    """Convert a ``{y:, x:}`` mapping from the Dolphin YAML to a ``(y, x)`` tuple."""
    if not isinstance(d, dict) or d.get("y") is None or d.get("x") is None:
        return default
    return (int(d["y"]), int(d["x"]))


def _read_dolphin_version(work_dir: Path, cfg: dict) -> str | None:
    """Dolphin version from the YAML (``dolphin_version``) or, failing that, ``dolphin.log``."""
    v = cfg.get("dolphin_version")
    if v:
        return str(v)
    log_file = cfg.get("log_file")
    candidates = [work_dir / "dolphin.log"]
    if log_file:
        candidates.insert(0, Path(str(log_file)))
    for path in candidates:
        try:
            if not path.is_file():
                continue
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = _VERSION_LOG_RE.search(line)
                    if m:
                        return m.group(1)
        except OSError:
            continue
    return None


def _network(net_opts: dict) -> dict:
    """Network description from ``interferogram_network``.

    ``network_type`` is the config value if present (newer Dolphin versions); otherwise it is
    derived from which option is set: ``single-reference`` (``reference_idx``),
    ``max-bandwidth``, ``max-temporal-baseline`` or ``manual-indexes``.
    """
    out = {
        k: net_opts.get(k)
        for k in ("network_type", "max_bandwidth", "max_temporal_baseline", "reference_idx")
    }
    if not out["network_type"]:
        if out["reference_idx"] is not None:
            out["network_type"] = "single-reference"
        elif out["max_bandwidth"] is not None:
            out["network_type"] = "max-bandwidth"
        elif out["max_temporal_baseline"] is not None:
            out["network_type"] = "max-temporal-baseline"
        elif net_opts.get("indexes"):
            out["network_type"] = "manual-indexes"
    return out


def read_dolphin_config(work_dir) -> dict:
    """Read ``dolphin_config.yaml`` from a Dolphin work directory.

    Parameters
    ----------
    work_dir : str or Path
        Dolphin work directory (contains ``dolphin_config.yaml``).

    Returns
    -------
    dict
        Keys: ``strides`` ``(y, x)``, ``wavelength`` (float or None), ``cslc_file_list``
        (list of str), ``subdataset`` (str or None), ``bounds`` (list or None),
        ``bounds_epsg`` (int or None), ``half_window`` ``(y, x)`` or None,
        ``dolphin_version`` (str or None), ``network`` (dict with ``network_type``,
        ``max_bandwidth``, ``max_temporal_baseline``, ``reference_idx``; ``None`` values when
        the config does not set them).
    """
    import yaml

    work_dir = Path(work_dir)
    cfg_path = work_dir / "dolphin_config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"dolphin_config.yaml not found in {work_dir}")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    out_opts = cfg.get("output_options") or {}
    in_opts = cfg.get("input_options") or {}
    pl_opts = cfg.get("phase_linking") or {}
    net_opts = cfg.get("interferogram_network") or {}

    strides = _pair(out_opts.get("strides"), default=(1, 1))

    cslc = cfg.get("cslc_file_list") or []
    if isinstance(cslc, (str, Path)):
        # Dolphin also accepts a text file listing one input per line
        p = Path(cslc)
        if not p.is_absolute():
            p = work_dir / p
        lines = p.read_text().splitlines() if p.is_file() else []
        cslc = [ln.strip() for ln in lines if ln.strip()]
    cslc = [str(c) for c in cslc]

    wavelength = in_opts.get("wavelength")
    bounds = out_opts.get("bounds")
    bounds_epsg = out_opts.get("bounds_epsg")

    return {
        "strides": strides,
        "wavelength": float(wavelength) if wavelength is not None else None,
        "cslc_file_list": cslc,
        "subdataset": in_opts.get("subdataset") or None,
        "bounds": list(bounds) if bounds else None,
        "bounds_epsg": int(bounds_epsg) if bounds_epsg is not None else None,
        "half_window": _pair(pl_opts.get("half_window")),
        "dolphin_version": _read_dolphin_version(work_dir, cfg),
        "network": _network(net_opts),
    }


# --------------------------------------------------------------------------------------
# products
# --------------------------------------------------------------------------------------
def _date12_from_name(path: Path) -> str:
    m = DATE12_RE.match(path.name)
    if m is None:
        raise ValueError(f"Cannot parse date12 (YYYYMMDD_YYYYMMDD) from file name: {path.name}")
    ref, sec = m.groups()
    if not ref < sec:
        raise ValueError(f"date12 must have ref < sec, got {ref}_{sec} in {path.name}")
    return f"{ref}_{sec}"


def _scan(directory: Path, suffix: str) -> dict[str, Path]:
    """Map date12 -> file for ``*<suffix>``; two files with the same date12 are an error."""
    out: dict[str, Path] = {}
    for p in sorted(directory.glob(f"*{suffix}")):
        if p.name.startswith(".") or not p.name.endswith(suffix):  # "._*": macOS
            continue
        key = _date12_from_name(p)
        if key in out:
            raise ValueError(
                f"Two files resolve to date12 {key} in {directory}: {out[key].name} and {p.name}"
            )
        out[key] = p
    return out


ZEROED_MODES = ("auto", "prefer", "ignore")


def _fresh(zeroed: Path | None, plain: Path | None) -> bool:
    """True if the zeroed file is not older than its plain counterpart (or there is none)."""
    if zeroed is None or plain is None:
        return True
    return zeroed.stat().st_mtime_ns >= plain.stat().st_mtime_ns


def _choose_variants(keys, unw_p, unw_z, cc_p, cc_z, coh_p, coh_z, mode):
    """Select one file per product and pair; returns ``(unw, cc, coh, zeroed_pairs, problems)``.

    A pair uses the zeroed variant only as a set: ``unw.zeroed`` and ``conncomp.zeroed`` both
    exist and, if a ``cor.zeroed`` exists, it is taken too. ``problems`` lists pairs whose
    zeroed files are partial or older than the plain ones (``auto`` raises on them).
    """
    unw, cc, coh, zeroed_pairs, problems = {}, {}, {}, [], []
    for k in keys:
        any_z = any(k in d for d in (unw_z, cc_z, coh_z))
        complete = k in unw_z and k in cc_z
        use_z = False
        if mode != "ignore" and any_z:
            if not complete:
                have = [
                    n for n, d in (("unw", unw_z), ("conncomp", cc_z), ("coh", coh_z)) if k in d
                ]
                problems.append(f"{k}: only {'+'.join(have)} zeroed (need unw and conncomp)")
            else:
                stale = [
                    n
                    for n, z, pl in (
                        ("unw", unw_z, unw_p),
                        ("conncomp", cc_z, cc_p),
                        ("coh", coh_z, coh_p),
                    )
                    if not _fresh(z.get(k), pl.get(k))
                ]
                if stale:
                    problems.append(f"{k}: zeroed {'+'.join(stale)} older than the plain file")
                use_z = mode == "prefer" or not stale
        if use_z:
            zeroed_pairs.append(k)
        unw[k] = unw_z[k] if use_z else unw_p.get(k)
        cc[k] = cc_z[k] if use_z else cc_p.get(k)
        coh[k] = coh_z[k] if use_z and k in coh_z else coh_p.get(k)
    return unw, cc, coh, zeroed_pairs, problems


def find_products(work_dir, *, zeroed: str = "auto") -> Products:
    """Discover unwrapped, connected-component and coherence rasters of a Dolphin run.

    * unw: ``unwrapped/*.unw.tif`` or ``*.unw.zeroed.tif``.
    * conncomp: same root + ``.unw.conncomp(.zeroed).tif``.
    * coh: ``interferograms/<date12>.int.cor(.zeroed).tif``.

    Every date12 must have all three products, otherwise ``FileNotFoundError`` lists what is
    missing. Two files that resolve to the same date12 raise ``ValueError``.

    Parameters
    ----------
    zeroed : {"auto", "prefer", "ignore"}
        ``auto``: the ``.zeroed`` set is used only when, for every pair that has zeroed files,
        unw and conncomp (and the coherence, if present) are zeroed together and none is older
        than its plain file; any other situation raises ``ValueError`` asking for an explicit
        choice. ``prefer``: use the zeroed set wherever unw and conncomp both exist zeroed,
        regardless of age. ``ignore``: never use zeroed files.
    """
    if zeroed not in ZEROED_MODES:
        raise ValueError(f"zeroed must be one of {', '.join(ZEROED_MODES)}, got {zeroed!r}")
    work_dir = Path(work_dir)
    unw_dir = work_dir / "unwrapped"
    ifg_dir = work_dir / "interferograms"
    for d in (unw_dir, ifg_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Directory not found: {d}")

    # suffix-exact scans: '.unw.tif' must not match '.unw.zeroed.tif' or conncomp files
    unw_p = _scan(unw_dir, ".unw.tif")
    unw_z = _scan(unw_dir, ".unw.zeroed.tif")
    cc_p = _scan(unw_dir, ".unw.conncomp.tif")
    cc_z = _scan(unw_dir, ".unw.conncomp.zeroed.tif")
    coh_p = _scan(ifg_dir, ".int.cor.tif")
    coh_z = _scan(ifg_dir, ".int.cor.zeroed.tif")

    all_keys = sorted(set(unw_p) | set(unw_z) | set(cc_p) | set(cc_z) | set(coh_p) | set(coh_z))
    if not all_keys:
        raise FileNotFoundError(f"No Dolphin unwrapped/interferogram products found in {work_dir}")

    unw, cc, coh, zeroed_pairs, problems = _choose_variants(
        all_keys, unw_p, unw_z, cc_p, cc_z, coh_p, coh_z, zeroed
    )
    if zeroed == "auto" and zeroed_pairs and len(zeroed_pairs) != len(all_keys):
        zset = set(zeroed_pairs)
        problems += [
            f"{k}: no zeroed set, but other pairs have one" for k in all_keys if k not in zset
        ]
    if problems and zeroed == "auto":
        raise ValueError(
            f"Inconsistent .zeroed products in {work_dir}:\n  "
            + "\n  ".join(problems)
            + "\nChoose explicitly: --prefer-zeroed (use the zeroed set where complete) or "
            "--ignore-zeroed (use the plain files)."
        )
    for p in problems:
        logger.warning("zeroed products: %s", p)
    if zeroed_pairs:
        logger.info("Using .zeroed products for %d of %d pairs", len(zeroed_pairs), len(all_keys))

    missing = []
    for k in all_keys:
        for name, dct in (("unw", unw), ("conncomp", cc), ("coh", coh)):
            if dct[k] is None:
                missing.append(f"{k}: {name}")
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} product file(s) missing in {work_dir}:\n  " + "\n  ".join(missing)
        )

    tcoh = sorted(ifg_dir.glob("temporal_coherence_average_*.tif"))
    ps = ifg_dir / "ps_mask_looked.tif"
    return Products(
        work_dir=work_dir,
        date12=all_keys,
        unw=[unw[k] for k in all_keys],
        conncomp=[cc[k] for k in all_keys],
        coh=[coh[k] for k in all_keys],
        zeroed=bool(zeroed_pairs),
        temporal_coherence_average=tcoh[0] if tcoh else None,
        ps_mask=ps if ps.is_file() else None,
        extras={"zeroed_mode": zeroed, "zeroed_pairs": zeroed_pairs},
    )


# --------------------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------------------
def _epsg_from_name(name: str | None) -> int | None:
    """Derive 326xx/327xx from a CRS name such as ``WGS 84 / UTM zone 10N``."""
    if not name:
        return None
    m = _UTM_NAME_RE.search(name)
    if m is None:
        return None
    zone, hemi = int(m.group(1)), m.group(2).upper()
    if not 1 <= zone <= 60:
        return None
    return (32600 if hemi == "N" else 32700) + zone


def _resolve_epsg(crs) -> int | None:
    """EPSG of a rasterio CRS: its authority code, then the UTM name regex on its WKT.

    ``crs`` is a ``rasterio.crs.CRS`` (or ``None``). Geographic and projected CRSs resolve
    through ``CRS.to_epsg``; a CRS without an authority node falls back to the UTM zone in
    its name.
    """
    if crs is None:
        return None
    try:
        epsg = crs.to_epsg()
    except Exception:  # noqa: BLE001 - PROJ may fail to identify a custom CRS
        epsg = None
    if epsg:
        return int(epsg)
    try:
        return _epsg_from_name(crs.to_wkt())
    except Exception:  # noqa: BLE001
        return None


@contextmanager
def _open_raster(path):
    """Open a raster read-only with rasterio; yields ``(dataset, is_float16)``.

    rasterio releases before 1.5 cannot map GDAL's ``Float16`` type (opening such a file
    raises ``KeyError: 15``), and Dolphin writes coherence and CRLB rasters in that type.
    For those files the raster is opened through GDAL's ``vrt://`` connection string with
    ``ot=Float32``, which converts losslessly on read; ``is_float16`` is then True.
    """
    import rasterio

    path = str(path)
    half = False
    with warnings.catch_warnings():
        # radar-coordinate rasters carry no geotransform: the identity is intended
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        try:
            src = rasterio.open(path)
        except KeyError as e:
            if e.args != (15,):
                raise
            src = rasterio.open(f"vrt://{Path(path).as_posix()}?ot=Float32")
            half = True
        except rasterio.errors.RasterioIOError as e:
            raise OSError(f"Cannot open raster: {path}: {e}") from e
    try:
        yield src, half
    finally:
        src.close()


def _stored_dtype(src, half):
    """Numpy dtype name of band 1 as stored on disk.

    GDAL older than 3.11 has no Float16 type and presents a half-float GeoTIFF as float32
    with ``NBITS=16``; this reports it as ``float16`` like newer GDAL does.
    """
    name = "float16" if half else str(np.dtype(src.dtypes[0]))
    if name == "float32" and src.tags(1, ns="IMAGE_STRUCTURE").get("NBITS") == "16":
        return "float16"
    return name


def grid_info(path) -> Grid:
    """Read grid properties of a raster with rasterio (band 1 for dtype and nodata)."""
    with _open_raster(path) as (src, half):
        nodata = src.nodatavals[0]
        crs = src.crs
        return Grid(
            width=int(src.width),
            length=int(src.height),
            geotransform=tuple(float(v) for v in src.transform.to_gdal()),
            epsg=_resolve_epsg(crs) if crs else None,
            nodata=None if nodata is None else float(nodata),
            dtype=_stored_dtype(src, half),
            is_geocoded=bool(crs),
        )


def check_same_grid(paths) -> Grid:
    """Require that all rasters share width, length, geotransform and EPSG.

    Returns the common :class:`Grid` (of the first file). Raises ``ValueError`` naming the
    first offending file otherwise.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("check_same_grid: empty path list")
    ref = grid_info(paths[0])
    for p in paths[1:]:
        g = grid_info(p)
        diffs = []
        if (g.width, g.length) != (ref.width, ref.length):
            diffs.append(f"size {(g.width, g.length)} != {(ref.width, ref.length)}")
        if not np.allclose(g.geotransform, ref.geotransform, rtol=0, atol=1e-9):
            diffs.append(f"geotransform {g.geotransform} != {ref.geotransform}")
        if g.epsg != ref.epsg:
            diffs.append(f"EPSG {g.epsg} != {ref.epsg}")
        if g.is_geocoded != ref.is_geocoded:
            diffs.append(f"is_geocoded {g.is_geocoded} != {ref.is_geocoded}")
        if diffs:
            raise ValueError(f"Grid mismatch: {p} vs {paths[0]}: " + "; ".join(diffs))
    return ref


def read_block(path, box) -> np.ndarray:
    """Read band 1 of a raster inside ``box = (x0, y0, x1, y1)`` (pixel indices, end-exclusive).

    ``float16`` rasters are promoted to ``float32`` (lossless). Other dtypes are returned as
    stored. Returns an array of shape ``(y1 - y0, x1 - x0)``.
    """
    from rasterio.windows import Window

    x0, y0, x1, y1 = (int(v) for v in box)
    if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0:
        raise ValueError(f"Invalid box {box}")
    with _open_raster(path) as (src, _half):
        if x1 > src.width or y1 > src.height:
            raise ValueError(f"Box {box} exceeds raster size {(src.width, src.height)}: {path}")
        data = src.read(1, window=Window(x0, y0, x1 - x0, y1 - y0))
    if data.dtype == np.float16:
        data = data.astype(np.float32)
    return data
