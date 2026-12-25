"""ISCE2 topsStack source: radar metadata, decimated geometry and pair-wise Bperp.

Radar metadata is read from ``reference/IW*.xml`` by the native
parser :mod:`dolphin2mintpy.sources.isce_xml` (equivalent to MintPy ``extract_isce_metadata``,
without the ``isce`` package). Other MintPy semantics come from MintPy itself
(``isce_utils.read_baseline_timeseries``, ``readfile.read(..., xstep, ystep)``,
``utils.range_distance``); nothing is written into the input directories.

Grid convention (identical to Dolphin's ``decimate`` and MintPy's ``readfile`` multilook): output
pixel ``(i, j)`` is the full-resolution sample ``(y0 + sy*i + sy//2, x0 + sx*j + sx//2)`` where
``(x0, y0)`` is the offset of Dolphin's input inside the ISCE2 full-resolution grid.

No part of this module imports ``isce``; unit tests can bypass the XML with
``build_isce2(..., isce_meta={...})``.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

import numpy as np

from dolphin2mintpy.dolphin_io import Products, find_products, grid_info, read_dolphin_config
from dolphin2mintpy.geometry import check_height_range, is_sentinel1
from dolphin2mintpy.manifest import MetaRecorder, gate_untested
from dolphin2mintpy.sources.isce_xml import read_isce_xml_metadata, read_spacecraft_name

logger = logging.getLogger(__name__)

__all__ = ["build_isce2", "detect_src_offset", "read_isce_metadata", "trace_src_offset"]

#: geometry dataset name (also the readfile.read datasetName) -> ISCE file base name
GEOMETRY_FILES = {
    "height": "hgt",
    "latitude": "lat",
    "longitude": "lon",
    "incidenceAngle": "los",
    "azimuthAngle": "los",
    "shadowMask": "shadowMask",
}
_REQUIRED_BASES = ("hgt", "lat", "lon", "los")

#: keys that must be present in the (standardized) ISCE metadata
_REQUIRED_META = (
    "RANGE_PIXEL_SIZE",
    "AZIMUTH_PIXEL_SIZE",
    "STARTING_RANGE",
    "WAVELENGTH",
    "HEADING",
    "ORBIT_DIRECTION",
    "CENTER_LINE_UTC",
    "EARTH_RADIUS",
    "HEIGHT",
)

# Dolphin fills c / 5.405 GHz, the ISCE XML holds it rounded to 8 decimals; 1e-8 m is 2e-7
# relative, no effect on displacement.
WAVELENGTH_TOL = 1e-8
# azimuthAngle is measured at each pixel, HEADING at the scene centre; the heading check below
# subtracts the meridian convergence (same function as ``validate``, meta.heading_vs_azimuth) and
# warns above this residual, the limit where validate stops passing.
HEADING_TOL_DEG = 3.0
HEADING_SAMPLE = 20_000  # valid pixels used for the heading consistency check


# --------------------------------------------------------------------------------------
# metadata from the ISCE2 reference XML (native reader, no ``isce`` package)
# --------------------------------------------------------------------------------------
def read_isce_metadata(meta_file) -> dict:
    """Standardized ISCE2 metadata dict from ``reference/IW*.xml``.

    Parsed with :func:`dolphin2mintpy.sources.isce_xml.read_isce_xml_metadata` (ElementTree and
    numpy only; no ``isce`` import, no geometry scan, no files written). Values are strings; the
    dict holds both the ISCE camel-case keys and the standardized MintPy keys, as MintPy
    ``extract_isce_metadata`` returns them.
    """
    return read_isce_xml_metadata(meta_file)


def _config_output_option(work_dir, key):
    """``output_options.<key>`` of ``dolphin_config.yaml`` (None if unset or unreadable)."""
    import yaml

    try:
        with open(Path(work_dir) / "dolphin_config.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return None
    return (cfg.get("output_options") or {}).get(key)


# --------------------------------------------------------------------------------------
# crop offset
# --------------------------------------------------------------------------------------
_MAX_VRT_DEPTH = 16


class OffsetTrace(NamedTuple):
    """Result of following a Dolphin input through its VRT chain.

    ``offset`` is the sum of the crop offsets of all crop levels, ``grid`` the ``(L, W)`` of the
    raster (or mosaic VRT) the chain ends in, ``None`` when that size is unknown, and ``chain``
    the visited files as resolved paths, the input first.
    """

    offset: tuple[int, int]
    grid: tuple[int, int] | None
    chain: tuple[str, ...]


def _crop_level(root):
    """``(source element, (x0, y0))`` when the VRT is a crop of one source, else ``None``."""
    width, height = int(root.get("rasterXSize")), int(root.get("rasterYSize"))
    band = root.find("VRTRasterBand")
    if band is None:
        return None
    sources = band.findall("SimpleSource") + band.findall("ComplexSource")
    if len(sources) != 1:
        return None
    src = sources[0]
    sr, dr = src.find("SrcRect"), src.find("DstRect")
    if sr is None or dr is None:
        return None

    def num(el, key):
        return int(round(float(el.get(key))))

    if (num(sr, "xSize"), num(sr, "ySize")) != (width, height):
        return None
    if (num(dr, "xOff"), num(dr, "yOff")) != (0, 0):
        return None
    if (num(dr, "xSize"), num(dr, "ySize")) != (width, height):
        return None
    return src, (num(sr, "xOff"), num(sr, "yOff"))


def trace_src_offset(vrt_path, _seen: tuple[str, ...] = ()) -> OffsetTrace:
    """Follow a Dolphin input through every crop VRT level to the raster it was cut from.

    A crop VRT has exactly one ``SimpleSource`` whose ``SrcRect`` size equals the VRT raster
    size and whose ``DstRect`` offset is ``(0, 0)`` (what ``gdal_translate -srcwin`` writes). The
    source is opened and followed while it is a crop VRT again; the offsets add up. The chain
    ends at a non-VRT raster, at a VRT that is not a crop (topsStack burst mosaic: several
    sources, ``SrcRect`` smaller than the raster), or at a source file that is not on disk, in
    which case the size comes from its ``SourceProperties`` (``None`` when absent).
    """
    vrt_path = Path(vrt_path)
    key = str(vrt_path.resolve())
    chain = (*_seen, key)
    if key in _seen or len(chain) > _MAX_VRT_DEPTH:
        raise ValueError(f"VRT chain too deep or cyclic at {vrt_path}")
    if vrt_path.suffix.lower() != ".vrt":
        return OffsetTrace((0, 0), _raster_size(vrt_path), chain)
    root = ET.parse(vrt_path).getroot()
    own = (int(root.get("rasterYSize")), int(root.get("rasterXSize")))
    level = _crop_level(root)
    if level is None:
        return OffsetTrace((0, 0), own, chain)
    src, (x0, y0) = level
    name = (src.findtext("SourceFilename") or "").strip()
    target = None
    if name:
        rel = src.find("SourceFilename").get("relativeToVRT") == "1"
        cand = vrt_path.parent / name if rel or not Path(name).is_absolute() else Path(name)
        if cand.is_file() and cand.resolve() != vrt_path.resolve():
            target = cand
    if target is not None:
        sub = trace_src_offset(target, (*_seen, key))
        return OffsetTrace((x0 + sub.offset[0], y0 + sub.offset[1]), sub.grid, sub.chain)
    props = src.find("SourceProperties")
    grid = None
    if props is not None and props.get("RasterXSize") and props.get("RasterYSize"):
        grid = (int(props.get("RasterYSize")), int(props.get("RasterXSize")))
    return OffsetTrace((x0, y0), grid, chain)


def detect_src_offset(vrt_path) -> tuple[int, int]:
    """Offset ``(x0, y0)`` of a crop VRT chain inside its full raster; ``(0, 0)`` otherwise."""
    return trace_src_offset(vrt_path).offset


def _resolve_input(path: str, roots: list[Path]) -> Path | None:
    """First existing candidate of ``path`` (relative to ``roots``, then to the current dir)."""
    p = Path(path)
    cands = [p] if p.is_absolute() else [*(r / p for r in roots), p]
    for c in cands:
        if c.exists():
            return c
    return None


def _auto_src_offset(cslc_files, roots):
    """Offset traced from every Dolphin input VRT; all must agree.

    Returns ``(offset, detail, source, grids)``; ``source`` is ``derived``, or ``fallback`` when
    no input could be opened or parsed and ``(0, 0)`` is only assumed. ``grids`` lists the
    ``(L, W)`` of the raster each input chain ends in (``None`` where unknown). Whether the
    offset is proven is decided by :func:`_offset_proof` once the full grid is known.
    """
    found: dict[tuple[int, int], int] = {}
    grids: list = []
    missing = unreadable = 0
    for f in cslc_files:
        p = _resolve_input(f, roots)
        if p is None:
            missing += 1
            continue
        try:
            tr = trace_src_offset(p)
        except (ET.ParseError, OSError, TypeError, ValueError) as exc:
            unreadable += 1
            logger.warning("ISCE2 offset detection: cannot read %s (%s)", p, exc)
            continue
        found[tr.offset] = found.get(tr.offset, 0) + 1
        grids.append(tr.grid)
    if len(found) > 1:
        raise ValueError(
            f"Dolphin input VRTs disagree on the crop offset: {found}; pass src_offset explicitly"
        )
    detail = f"traced through the VRT chain of {sum(found.values())} input file(s)"
    if missing:
        detail += f"; {missing} input file(s) not found"
        logger.warning("ISCE2 offset detection: %d Dolphin input file(s) not found", missing)
    if unreadable:
        detail += f"; {unreadable} input file(s) unreadable"
    if not found:
        return (
            (0, 0),
            f"no Dolphin input VRT could be opened ({missing} not found, {unreadable} unreadable);"
            " offset assumed (0, 0)",
            "fallback",
            [],
        )
    return next(iter(found)), detail, "derived", grids


def _offset_proof(offset, grids, in_shape, full_lw) -> str | None:
    """Why the traced ``offset`` is certain, or ``None`` when it is not.

    Proof 1: every input chain ends in a raster that has the full-resolution grid. Proof 2: the
    offset is ``(0, 0)`` and the Dolphin input has the full-resolution size (no room to crop).
    """
    full_lw = tuple(full_lw)
    if grids and all(g is not None and tuple(g) == full_lw for g in grids):
        return f"every input chain ends in a raster of the full-resolution grid {full_lw} (L, W)"
    if tuple(offset) == (0, 0) and in_shape is not None and tuple(in_shape) == full_lw:
        return f"Dolphin input size {tuple(in_shape)} equals the full-resolution grid {full_lw}"
    return None


def _raster_size(path: Path) -> tuple[int, int] | None:
    """``(length, width)`` of a raster/VRT, or ``None`` when it cannot be read."""
    try:
        if path.suffix.lower() == ".vrt":
            root = ET.parse(path).getroot()
            return int(root.get("rasterYSize")), int(root.get("rasterXSize"))
        import rasterio

        with rasterio.open(str(path)) as ds:
            return ds.height, ds.width
    except (ET.ParseError, OSError, TypeError, ValueError):
        return None  # rasterio.errors.RasterioIOError is an OSError


def _dolphin_input_shape(work_dir: Path, cslc_files, roots) -> tuple[tuple[int, int], str] | None:
    """Dolphin input ``(L, W)``: work-dir ``slc_stack.vrt``, else the first readable input."""
    for c in (work_dir / "phase_linking" / "slc_stack.vrt", work_dir / "slc_stack.vrt"):
        if c.is_file() and (shape := _raster_size(c)) is not None:
            return shape, str(c)
    for f in cslc_files:
        p = _resolve_input(f, roots)
        if p is not None and (shape := _raster_size(p)) is not None:
            return shape, str(p)
    return None


# --------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------
def _looks_from_full_xml(geom_dir: Path, ext: str = ".rdr") -> tuple[int, int]:
    """ISCE multilook numbers ``(ALOOKS, RLOOKS)`` = full / looked size via ``hgt.rdr.full.xml``."""
    from mintpy.utils import readfile

    looked = geom_dir / f"hgt{ext}"
    for xml_path in (f"{looked}.full.xml", f"{looked}.full.vrt"):
        if Path(xml_path).is_file():
            full = (
                readfile.read_isce_xml(xml_path)
                if xml_path.endswith(".xml")
                else readfile.read_gdal_vrt(xml_path)
            )
            mli = readfile.read_attribute(str(looked))
            ratio_y = int(full["LENGTH"]) / int(mli["LENGTH"])
            ratio_x = int(full["WIDTH"]) / int(mli["WIDTH"])
            ly, lx = round(ratio_y), round(ratio_x)
            if ly < 1 or lx < 1 or abs(ratio_y - ly) > 0.05 * ly or abs(ratio_x - lx) > 0.05 * lx:
                raise ValueError(
                    f"Cannot derive integer ISCE looks from {xml_path}: {ratio_y}, {ratio_x}"
                )
            return ly, lx
    raise FileNotFoundError(
        f"{looked}: the looked geometry needs the full-resolution file {looked}.full.xml/.vrt "
        "to derive the ISCE looks; provide merged/geom_reference/*.rdr.full instead"
    )


def _select_geometry(geom_dir: Path) -> tuple[str, dict[str, Path]]:
    """Choose ``.rdr.full`` (preferred) or ``.rdr``; returns ``(ext, {base: path})``."""
    for ext in (".rdr.full", ".rdr"):
        files = {b: geom_dir / f"{b}{ext}" for b in (*_REQUIRED_BASES, "shadowMask")}
        if all(files[b].is_file() for b in _REQUIRED_BASES):
            files = {b: p for b, p in files.items() if p.is_file()}
            return ext, files
    present = sorted(p.name for p in geom_dir.glob("*.rdr*")) if geom_dir.is_dir() else []
    raise FileNotFoundError(
        f"No complete ISCE2 geometry ({', '.join(_REQUIRED_BASES)}) as .rdr.full or .rdr in "
        f"{geom_dir}; found: {present}"
    )


def _read_geometry(geom_dir: Path, out_shape, strides, offset, in_shape=None) -> tuple[dict, dict]:
    """Decimated geometry arrays and an info dict for the manifest."""
    from mintpy.utils import readfile

    length, width = out_shape
    sy, sx = strides
    x0, y0 = offset
    ext, files = _select_geometry(geom_dir)

    if ext == ".rdr.full":
        ly = lx = 1
        xstep, ystep = sx, sy
        box = (x0, y0, x0 + width * sx, y0 + length * sy)
    else:
        ly, lx = _looks_from_full_xml(geom_dir)
        if sy % ly or sx % lx or y0 % ly or x0 % lx:
            raise ValueError(
                f"Dolphin strides {(sy, sx)} / offset {(x0, y0)} are not multiples of the ISCE "
                f"looks {(ly, lx)}; the looked .rdr geometry cannot be aligned. Use .rdr.full."
            )
        ystep, xstep = sy // ly, sx // lx
        if ystep % 2 == 0 or xstep % 2 == 0:
            raise ValueError(
                f"Looked .rdr geometry would be decimated by an even step {(ystep, xstep)} "
                f"(strides {(sy, sx)} / ISCE looks {(ly, lx)}): the centre sample shifts. "
                "Provide merged/geom_reference/*.rdr.full instead."
            )
        box = (x0 // lx, y0 // ly, x0 // lx + width * xstep, y0 // ly + length * ystep)
        if (ystep, xstep) != (1, 1):
            logger.warning(
                "Looked .rdr geometry decimated again by %s: values are not the full-resolution "
                "centre samples Dolphin uses (use .rdr.full)",
                (ystep, xstep),
            )
        logger.warning(
            "Using looked .rdr geometry (ISCE looks %s) because .rdr.full is absent", (ly, lx)
        )

    attr = readfile.read_attribute(str(files["hgt"]))
    full_shape = (int(attr["LENGTH"]), int(attr["WIDTH"]))
    if box[2] > full_shape[1] or box[3] > full_shape[0]:
        raise ValueError(
            f"Dolphin grid {out_shape} x strides {(sy, sx)} at offset {(x0, y0)} needs geometry "
            f"box {box}, but {files['hgt'].name} is only {full_shape} (L, W)"
        )

    full_lw = (full_shape[0] * ly, full_shape[1] * lx)
    if in_shape is not None and (x0 + in_shape[1] > full_lw[1] or y0 + in_shape[0] > full_lw[0]):
        raise ValueError(
            f"Dolphin input {tuple(in_shape)} (L, W) at offset {(x0, y0)} does not fit the "
            f"full-resolution geometry {full_lw} ({files['hgt'].name})"
        )

    geom = {}
    shadow_values = None
    for ds, base in GEOMETRY_FILES.items():
        if base not in files:
            logger.warning("ISCE2 geometry file %s%s not found: '%s' is not written", base, ext, ds)
            continue
        data = readfile.read(
            str(files[base]), datasetName=ds, box=box, xstep=xstep, ystep=ystep, print_msg=False
        )[0]
        if data.shape != (length, width):
            raise ValueError(f"geometry '{ds}' has shape {data.shape}, expected {(length, width)}")
        if ds == "shadowMask":
            vals, counts = np.unique(data, return_counts=True)
            shadow_values = {int(v): int(c) for v, c in zip(vals, counts)}
            data = data != 0  # MintPy rule: any non-zero ISCE flag (1 shadow, 2 layover, 3 both)
        geom[ds] = data
    check_height_range(
        geom["height"],
        str(files["hgt"]),
        "Declare the void value in the DEM ('gdal_edit.py -a_nodata -32768 <dem>'), fill the "
        "voids and rerun the ISCE2 geometry step: ISCE2 reads voids as terrain.",
    )

    info = {
        "extension": ext,
        "files": {b: str(p) for b, p in files.items()},
        "isce_looks_yx": [ly, lx],
        "box_x0y0x1y1": list(box),
        "xstep_ystep": [xstep, ystep],
        "geometry_full_shape_LW": list(full_shape),
        "geometry_full_res_shape_LW": list(full_lw),
        "shadowMask_raw_value_counts": shadow_values,
        "zero_fraction": {k: float(np.mean(v == 0)) for k, v in geom.items() if k != "shadowMask"},
    }
    return geom, info


def _nonzero_row_range(data: np.ndarray, buffer: int = 2) -> tuple[int, int]:
    """First/last row without zeros, plus/minus ``buffer`` (MintPy ``get_nonzero_row_number``)."""
    n = data.shape[0]
    buffer = min(buffer, (n - 1) // 2)
    if np.all(data):
        return buffer, n - 1 - buffer
    row_idx = np.where(np.sum(data != 0.0, axis=1) == data.shape[1])[0]
    if row_idx.size == 0:
        raise ValueError("every row of the decimated lat/lon geometry contains zeros")
    return int(row_idx[0]) + buffer, int(row_idx[-1]) - buffer


# --------------------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------------------
def _bperp_pairs(baseline_dir: Path, date12: list[str]) -> tuple[np.ndarray, dict, str]:
    """Pair Bperp ``mean(bl[sec]) - mean(bl[ref])`` ; error on a missing date."""
    from mintpy.utils import isce_utils

    bl = isce_utils.read_baseline_timeseries(str(baseline_dir), processor="tops")
    if not bl:
        raise FileNotFoundError(
            f"No ISCE2 baseline files (baselines/*/*.txt) found in {baseline_dir}"
        )
    dates = sorted({d for p in date12 for d in p.split("_")})
    missing = [d for d in dates if d not in bl]
    if missing:
        raise ValueError(
            f"Dolphin date(s) {missing} not found in ISCE2 baselines {baseline_dir} "
            f"(available: {sorted(bl)[:3]}...{sorted(bl)[-1:]}); refusing to write zero Bperp"
        )
    mean = {d: float(np.mean(bl[d])) for d in bl}
    bperp = np.array(
        [mean[p.split("_")[1]] - mean[p.split("_")[0]] for p in date12], dtype=np.float64
    )
    ref = [d for d, v in bl.items() if v[0] == 0 and v[1] == 0]
    return bperp, {d: mean[d] for d in dates}, (ref[0] if ref else "")


# --------------------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------------------
def _require(meta: dict, keys) -> None:
    missing = [k for k in keys if k not in meta]
    if missing:
        raise ValueError(f"ISCE2 metadata lacks required keys: {missing}")


def _missions(meta, meta_file, dates, isce_dir) -> list[str]:
    """Sorted distinct spacecraft names (``S1C``, ``S1D``) of the reference and secondary XMLs."""
    names = set()
    if meta.get("spacecraftName"):
        names.add(str(meta["spacecraftName"]).upper())
    if meta_file is not None:
        for d in dates:
            xml = Path(isce_dir) / "secondarys" / d / Path(str(meta_file)).name
            if xml.is_file():
                name = read_spacecraft_name(xml)
                if name:
                    names.add(name)
    return sorted(names)


def build_isce2(
    dolphin,
    isce_dir,
    meta_file=None,
    geom_dir=None,
    baseline_dir=None,
    src_offset=None,
    rec=None,
    *,
    ncorrlooks=None,
    isce_meta=None,
    allow_untested=False,
):
    """Radar metadata, decimated geometry and pair Bperp for a Dolphin run on ISCE2 input.

    Parameters
    ----------
    dolphin : str, Path or Products
        Dolphin work directory (or its :class:`~dolphin2mintpy.dolphin_io.Products`).
    isce_dir : str or Path
        topsStack root.
    meta_file : str or Path, optional
        Default: first ``reference/IW*.xml`` below ``isce_dir``.
    geom_dir : str or Path, optional
        Default ``merged/geom_reference``.
    baseline_dir : str or Path, optional
        Default ``merged/baselines``, else ``baselines``.
    src_offset : (x0, y0), optional
        Offset of Dolphin's input in the full-resolution grid. Default: auto-detected from the
        input VRTs.
    rec : MetaRecorder, optional
        Recorder to fill (a new one by default).
    ncorrlooks : float, optional
        Override of the computed ``NCORRLOOKS`` (source ``user``).
    isce_meta : dict, optional
        Pre-extracted standardized ISCE metadata; skips :func:`read_isce_metadata`. Used by
        tests.
    allow_untested : bool
        A platform that is not Sentinel-1, or several reference ``IW*.xml`` files (of which only
        the first is read), stop the load unless this is True; the acceptance is then recorded
        in ``D2M_UNTESTED``.

    Returns
    -------
    rec : MetaRecorder
    geom : dict of str -> np.ndarray
        ``height, latitude, longitude, incidenceAngle, azimuthAngle, slantRangeDistance`` and
        ``shadowMask`` (bool), each ``(LENGTH, WIDTH)``.
    bperp : np.ndarray
        Float64, one value per ``products.date12`` entry.
    """
    from mintpy.utils import utils as ut

    if rec is None or isinstance(rec, type):
        rec = MetaRecorder()
    isce_dir = Path(isce_dir)
    products = dolphin if isinstance(dolphin, Products) else find_products(dolphin)
    cfg = read_dolphin_config(products.work_dir)
    sy, sx = cfg["strides"]
    for key in ("bounds", "bounds_wkt"):
        val = cfg.get(key) or _config_output_option(products.work_dir, key)
        if val:
            raise ValueError(
                f"Dolphin output cropped with output_options.{key} is not supported for radar "
                f"(ISCE2) input: {key}={val}"
            )

    grid = grid_info(products.unw[0])
    if grid.is_geocoded:
        raise ValueError(f"{products.unw[0].name} is geocoded; the isce2 source needs radar output")
    if (grid.geotransform[1], grid.geotransform[5]) != (float(sx), float(sy)):
        raise ValueError(
            f"Dolphin raster geotransform {grid.geotransform} does not match config strides "
            f"{(sy, sx)}"
        )
    length, width = grid.length, grid.width

    # ---- crop offset
    roots = [products.work_dir, products.work_dir.parent, isce_dir.parent]
    off_grids: list = []
    if src_offset is not None:
        x0, y0 = (int(v) for v in src_offset)
        off_source, off_detail = "user", "src_offset argument"
    else:
        (x0, y0), off_detail, off_source, off_grids = _auto_src_offset(cfg["cslc_file_list"], roots)
    if x0 < 0 or y0 < 0:
        raise ValueError(f"negative src_offset {(x0, y0)}")
    rec.set("src_offset_x0y0", [x0, y0], off_source, off_detail, mintpy=False)
    checks = {
        "src_offset_x0y0": [x0, y0],
        "src_offset_source": off_source,
        "src_offset_detail": off_detail,
    }

    # ---- Dolphin input size vs output size
    in_info = _dolphin_input_shape(products.work_dir, cfg["cslc_file_list"], roots)
    in_shape = None
    if in_info is None:
        logger.warning("ISCE2: Dolphin input size unknown; input/geometry consistency not checked")
        checks["dolphin_input_shape_LW"] = None
    else:
        in_shape, in_src = in_info
        checks["dolphin_input_shape_LW"] = list(in_shape)
        checks["dolphin_input_shape_source"] = in_src
        expect = (in_shape[0] // sy, in_shape[1] // sx)
        if (length, width) != expect:
            raise ValueError(
                f"Dolphin output shape {(length, width)} != input {in_shape} // strides "
                f"{(sy, sx)} = {expect} (from {in_src})"
            )

    # ---- ISCE metadata
    ref_candidates, meta_given_none = [], False
    if isce_meta is None:
        if meta_file is None:
            meta_given_none = True
            cands = sorted((isce_dir / "reference").glob("IW*.xml"))
            ref_candidates = cands
            if not cands:
                raise FileNotFoundError(f"No reference/IW*.xml found under {isce_dir}")
            meta_file = cands[0]
        meta_file = Path(meta_file)
        meta = read_isce_metadata(meta_file)
        meta_src_detail = f"isce_xml.read_isce_xml_metadata({meta_file})"
    else:
        meta = dict(isce_meta)
        meta_src_detail = "injected metadata dict"
    _require(meta, _REQUIRED_META)
    findings = []
    platform = meta.get("PLATFORM")
    if platform is not None and not is_sentinel1(platform):
        findings.append(f"platform {platform!r} is not Sentinel-1")
    if meta_given_none and len(ref_candidates) > 1:
        names = ", ".join(c.stem for c in ref_candidates)
        findings.append(
            f"{len(ref_candidates)} reference IW*.xml files ({names}); only the first is read"
        )
    gate_untested(rec, findings, allow_untested)
    dr_full, da_full = float(meta["RANGE_PIXEL_SIZE"]), float(meta["AZIMUTH_PIXEL_SIZE"])
    if not (dr_full > 0 and da_full > 0):
        raise ValueError(
            f"non-positive full-resolution pixel size: range {dr_full}, azimuth {da_full}"
        )

    # ---- grid, looks, pixel sizes
    rec.set("LENGTH", length, "raster", f"Dolphin {products.unw[0].name}")
    rec.set("WIDTH", width, "raster", f"Dolphin {products.unw[0].name}")
    rec.set("ALOOKS", int(sy), "dolphin_config", "output_options.strides.y")
    rec.set("RLOOKS", int(sx), "dolphin_config", "output_options.strides.x")
    rec.set("RANGE_PIXEL_SIZE", dr_full * sx, "derived", f"full-res {dr_full!r} m x RLOOKS {sx}")
    rec.set("AZIMUTH_PIXEL_SIZE", da_full * sy, "derived", f"full-res {da_full!r} m x ALOOKS {sy}")
    rec.set("full_range_pixel_size", dr_full, "isce2_xml", meta_src_detail, mintpy=False)
    rec.set("full_azimuth_pixel_size", da_full, "isce2_xml", meta_src_detail, mintpy=False)
    sr0 = float(meta["STARTING_RANGE"])
    rec.set(
        "STARTING_RANGE",
        sr0 + (x0 + sx // 2) * dr_full,
        "derived",
        f"{sr0!r} (ISCE first sample) + (x0 {x0} + RLOOKS//2 {sx // 2}) x {dr_full!r}: range of "
        "the centre sample Dolphin uses; differs from the MintPy topsStack first-sample rule",
    )

    # ---- NCORRLOOKS
    rg_res, az_res = meta.get("rangeResolution"), meta.get("azimuthResolution")
    res_ok, res_note = True, ""
    if rg_res is None or az_res is None:
        from mintpy.objects.sensor import SENSOR_DICT

        iw = (
            Path(str(meta_file)).stem
            if meta_file and Path(str(meta_file)).stem.startswith("IW")
            else "IW2"
        )
        rg_res = SENSOR_DICT["sen"][iw]["range_resolution"]
        az_res = SENSOR_DICT["sen"][iw]["azimuth_resolution"]
        res_ok, res_note = False, f"; resolutions from SENSOR_DICT['sen']['{iw}']"
    hw = cfg.get("half_window")
    if hw is not None:
        hy, hx = int(hw[0]), int(hw[1])
        nw = (2 * hy + 1) * (2 * hx + 1)
        n_src = "derived" if res_ok else "fallback"
        n_detail = (
            f"Nw / ((rangeRes/dr_full) * (azimuthRes/da_full)), Nw = (2*{hy}+1)*(2*{hx}+1) = {nw} "
            f"(Dolphin half_window y,x = {hy},{hx}); upper bound before SHP selection, "
            "MintPy caps L at 80"
        )
    else:
        nw = sx * sy
        n_src = "fallback"
        n_detail = "half_window missing in Dolphin config; stride formula RLOOKS*ALOOKS / (...)"
    if ncorrlooks is not None:
        rec.set("NCORRLOOKS", float(ncorrlooks), "user", "ncorrlooks argument")
    else:
        ncorr = nw / ((float(rg_res) / dr_full) * (float(az_res) / da_full))
        rec.set("NCORRLOOKS", ncorr, n_src, f"{n_detail}; res {rg_res} x {az_res} m{res_note}")

    # ---- constants and values taken from the ISCE metadata
    rec.set("PROCESSOR", "isce", "derived", "MintPy radar-coordinate processor name")
    if "PLATFORM" in meta:
        rec.set("PLATFORM", meta["PLATFORM"], "isce2_xml", meta_src_detail)
    else:
        rec.set("PLATFORM", "sen", "fallback", "PLATFORM missing in ISCE metadata")
    missions = _missions(meta, meta_file, products.dates, isce_dir)
    if missions:
        rec.set(
            "D2M_MISSION",
            ",".join(missions),
            "isce2_xml",
            "spacecraftname of the reference and secondary product XML files "
            "(PLATFORM carries the MintPy sensor name for all of them)",
        )
    for key in (
        "beam_mode",
        "beam_swath",
        "relative_orbit",
        "first_frame",
        "last_frame",
        "POLARIZATION",
        "PRF",
    ):
        if key in meta:
            rec.set(key, meta[key], "isce2_xml", f"{meta_src_detail}; read by save_hdfeos5")
    if "ANTENNA_SIDE" in meta:
        rec.set("ANTENNA_SIDE", meta["ANTENNA_SIDE"], "isce2_xml", meta_src_detail)
    else:
        rec.set("ANTENNA_SIDE", "-1", "derived", "MintPy default: right-looking")
    rec.set("HEADING", float(meta["HEADING"]), "isce2_xml", meta_src_detail)
    rec.set(
        "ORBIT_DIRECTION",
        str(meta["ORBIT_DIRECTION"]).upper(),
        "isce2_xml",
        meta_src_detail,
    )
    rec.set("CENTER_LINE_UTC", float(meta["CENTER_LINE_UTC"]), "isce2_xml", meta_src_detail)
    rec.set("WAVELENGTH", float(meta["WAVELENGTH"]), "isce2_xml", meta_src_detail)
    rec.set("EARTH_RADIUS", float(meta["EARTH_RADIUS"]), "isce2_xml", meta_src_detail)
    rec.set("HEIGHT", float(meta["HEIGHT"]), "isce2_xml", meta_src_detail)

    wl_cfg = cfg.get("wavelength")
    if wl_cfg is None:
        logger.warning("Dolphin config has no wavelength; WAVELENGTH not cross-checked")
    elif abs(float(meta["WAVELENGTH"]) - wl_cfg) > WAVELENGTH_TOL:
        raise ValueError(
            f"WAVELENGTH mismatch: ISCE2 {float(meta['WAVELENGTH'])!r} vs Dolphin config {wl_cfg!r}"
        )

    # ---- geometry
    geom_dir = Path(geom_dir) if geom_dir else isce_dir / "merged" / "geom_reference"
    geom, ginfo = _read_geometry(geom_dir, (length, width), (sy, sx), (x0, y0), in_shape)
    checks["geometry"] = ginfo
    if off_source == "user":
        full_lw = tuple(ginfo["geometry_full_res_shape_LW"])
        try:
            t_off, _t_detail, t_source, t_grids = _auto_src_offset(cfg["cslc_file_list"], roots)
        except ValueError:  # the inputs disagree: there is no single traced offset to compare
            t_off, t_source, t_grids = None, "fallback", []
        t_proof = (
            _offset_proof(t_off, t_grids, in_shape, full_lw) if t_source == "derived" else None
        )
        if t_proof is not None:
            if tuple(t_off) != (x0, y0):
                raise ValueError(
                    f"--src-offset {(x0, y0)} differs from the offset {tuple(t_off)} traced "
                    f"through the Dolphin input VRTs (certain: {t_proof}). Use the traced "
                    "offset, or omit --src-offset."
                )
            off_detail = (
                f"src_offset argument; equals the offset traced through the Dolphin input VRTs "
                f"(certain: {t_proof})"
            )
            rec.set("src_offset_x0y0", [x0, y0], off_source, off_detail, mintpy=False)
            checks["src_offset_detail"] = off_detail
    if off_source != "user":
        full_lw = tuple(ginfo["geometry_full_res_shape_LW"])
        proof = _offset_proof((x0, y0), off_grids, in_shape, full_lw)
        if proof is not None:
            off_source = "derived"
            off_detail = f"{off_detail}; proven: {proof}"
        else:
            known = sorted({tuple(g) for g in off_grids if g is not None})
            why = (
                f"the input chain ends in a raster of size {known} (L, W)"
                if known
                else "the size of the raster the input was cut from is unknown"
            )
            finding = (
                f"the crop offset {(x0, y0)} of the Dolphin input is not proven: {why}, the "
                f"Dolphin input is {tuple(in_shape) if in_shape else 'of unknown size'} and the "
                f"full-resolution geometry is {full_lw} (L, W)"
            )
            if not allow_untested:
                raise ValueError(
                    f"{finding}. Pass the offset explicitly (--src-offset X0 Y0), or "
                    "--allow-untested to load with the traced offset."
                )
            gate_untested(rec, [finding], True)
            off_source = "fallback"
            off_detail = f"{off_detail}; not proven (--allow-untested): {finding}"
        rec.set("src_offset_x0y0", [x0, y0], off_source, off_detail, mintpy=False)
        checks["src_offset_source"] = off_source
        checks["src_offset_detail"] = off_detail

    inc, az = geom["incidenceAngle"], geom["azimuthAngle"]
    if np.array_equal(inc, az):
        raise ValueError("azimuthAngle equals incidenceAngle: los band 2 was not read")

    detail = "decimated lat/lon, first/last zero-free row +-2 (MintPy extract_geometry_metadata)"
    for prefix, arr in (("LAT", geom["latitude"]), ("LON", geom["longitude"])):
        ra, rb = _nonzero_row_range(arr)
        rec.set(f"{prefix}_REF1", float(arr[ra, 0]), "derived", detail)
        rec.set(f"{prefix}_REF2", float(arr[ra, -1]), "derived", detail)
        rec.set(f"{prefix}_REF3", float(arr[rb, 0]), "derived", detail)
        rec.set(f"{prefix}_REF4", float(arr[rb, -1]), "derived", detail)

    inc_nz = np.where(inc == 0, np.nan, inc.astype(np.float64))
    center = inc_nz[length // 2, width // 2]
    cdetail = "decimated incidenceAngle at [L//2, W//2] (MintPy rule)"
    if np.isnan(center):
        center = float(np.nanmean(inc_nz))
        cdetail = "centre pixel invalid; nanmean of decimated incidenceAngle"
    rec.set("CENTER_INCIDENCE_ANGLE", float(center), "derived", cdetail)

    geom["slantRangeDistance"] = ut.range_distance(
        rec.as_mintpy_attrs(), dimension=2, print_msg=False
    )
    if geom["slantRangeDistance"].shape != (length, width):
        raise ValueError(f"slantRangeDistance shape {geom['slantRangeDistance'].shape}")

    # heading vs azimuthAngle consistency (warning only)
    # same convergence-aware rule as validate's meta.heading_vs_azimuth (dolphin2mintpy.geometry)
    from dolphin2mintpy.geometry import SAT_HEIGHT_DEFAULT, heading_residual

    ok = (inc != 0) & (az != 0) & np.isfinite(inc) & np.isfinite(az)
    if ok.any():
        rows, cols = np.nonzero(ok)
        if rows.size > HEADING_SAMPLE:
            pick = np.random.default_rng(0).choice(rows.size, HEADING_SAMPLE, replace=False)
            rows, cols = rows[pick], cols[pick]
        az_s = az[rows, cols].astype(np.float64)
        rad = np.deg2rad(az_s)
        mean_az = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))
        look = "left" if str(rec.get("ANTENNA_SIDE", "-1")).strip() == "1" else "right"
        res = heading_residual(
            mean_az,
            inc[rows, cols],
            az_s,
            geom["latitude"][rows, cols],
            geom["longitude"][rows, cols],
            float(meta["HEADING"]),
            look,
            float(meta["EARTH_RADIUS"]),
            float(meta["HEIGHT"]) if meta.get("HEIGHT") else SAT_HEIGHT_DEFAULT,
        )
        checks["heading_from_azimuth_deg"] = res["heading_from_mean_azimuth"]
        checks["heading_meridian_convergence_deg"] = res["meridian_convergence_deg"]
        checks["heading_residual_deg"] = res["abs_diff_deg"]
        if res["abs_diff_deg"] > HEADING_TOL_DEG:
            logger.warning(
                "HEADING %.3f deg vs value implied by mean azimuthAngle (%.3f) plus meridian "
                "convergence (%.3f): differ by %.2f deg",
                float(meta["HEADING"]),
                res["heading_from_mean_azimuth"],
                res["meridian_convergence_deg"],
                res["abs_diff_deg"],
            )

    # ---- Bperp
    baseline_dir = Path(baseline_dir) if baseline_dir else None
    if baseline_dir is None:
        for cand in (isce_dir / "merged" / "baselines", isce_dir / "baselines"):
            # merged/baselines can exist with per-date sub-directories but no pair *.txt files
            if cand.is_dir() and any(not p.name.startswith(".") for p in cand.glob("*/*.txt")):
                baseline_dir = cand
                break
        if baseline_dir is None:
            raise FileNotFoundError(f"No baselines/*/*.txt pair files under {isce_dir}")
    bperp, bperp_by_date, bl_ref = _bperp_pairs(baseline_dir, products.date12)
    checks["baseline_dir"] = str(baseline_dir)
    checks["isce_dir"] = str(isce_dir)
    checks["meta_file"] = str(meta_file) if isce_meta is None else None
    checks["baseline_reference_date"] = bl_ref
    rec.extras["bperp_timeseries"] = bperp_by_date
    rec.extras["isce2"] = checks

    # ---- acquisition info for the manifest
    ref_dir = Path(meta_file).parent if meta_file else isce_dir / "reference"
    swaths = sorted(
        {m.group(1) for p in ref_dir.glob("IW*.xml") if (m := re.match(r"(IW\d+)", p.name))}
    )
    rec.extras["acquisition"] = {
        "relative_orbit": meta.get("trackNumber"),
        "subswaths": swaths,
        "platform": missions or meta.get("PLATFORM"),
        "pass_direction": str(meta.get("passDirection") or meta["ORBIT_DIRECTION"]).upper(),
        "source": meta_src_detail,
    }
    return rec, geom, bperp
