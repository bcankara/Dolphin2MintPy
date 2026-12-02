"""Source-side readings for ``validate``, written without the loader modules.

``validate`` compares what the loader stored with what the source files say. The helpers here
read the source files themselves, so an error in the loader's own copy of the same rule
(``geometry.py``, ``orbit.py``, ``sources/``) cannot pass the comparison. Only numpy, h5py,
rasterio and the standard library are used; nothing is imported from the loader.

* :func:`read_range_geometry` gives ``startingrange`` and ``rangepixelsize`` of an ISCE2
  ``IW*.xml``.
* :func:`trace_crop_chain` follows a Dolphin input VRT through every crop level to the raster it
  was cut from, giving the crop offset and the size of that raster.
* :func:`sample_centre` gives the position of a strided Dolphin pixel on the full-resolution
  grid; :func:`dolphin_origin_for_samples` the corner of a grid whose pixel centres are those
  positions.
* :func:`static_grid_offset` gives the offset of the Dolphin grid inside the OPERA static grid
  from the coordinate vectors of the static file and the Dolphin corner.
* :func:`expected_corners` gives the ``LAT_REF1..4`` / ``LON_REF1..4`` of a geocoded grid.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

__all__ = [
    "CropTrace",
    "dolphin_origin_for_samples",
    "expected_corners",
    "read_range_geometry",
    "sample_centre",
    "static_grid_offset",
    "trace_crop_chain",
]

MAX_CHAIN = 16


# --------------------------------------------------------------------------------------
# ISCE2 XML
# --------------------------------------------------------------------------------------
def _prop(comp, name):
    for p in comp.findall("property"):
        if p.get("name") == name:
            return p.findtext("value")
    return None


def read_range_geometry(xml_file) -> tuple[float, float]:
    """``(startingrange, rangepixelsize)`` of ``burst1`` of an ISCE2 TOPS product XML (m)."""
    root = ET.parse(str(xml_file)).getroot()
    for comp in root.iter("component"):
        if comp.get("name") != "burst1":
            continue
        start, size = _prop(comp, "startingrange"), _prop(comp, "rangepixelsize")
        if start is None or size is None:
            break
        return float(start), float(size)
    raise ValueError(f"{xml_file}: burst1 has no startingrange/rangepixelsize")


# --------------------------------------------------------------------------------------
# VRT crop chain
# --------------------------------------------------------------------------------------
class CropTrace:
    """Result of :func:`trace_crop_chain`.

    ``offset`` ``(x0, y0)`` is summed over the crop levels, ``grid`` ``(L, W)`` is the size of
    the raster the chain ends in (``None`` if unknown) and ``size`` ``(L, W)`` the size of the
    file the chain starts at (``None`` if unknown).
    """

    def __init__(self, offset, grid, size=None):
        self.offset = (int(offset[0]), int(offset[1]))
        self.grid = None if grid is None else (int(grid[0]), int(grid[1]))
        self.size = None if size is None else (int(size[0]), int(size[1]))


def _as_int(el, key) -> int:
    return int(round(float(el.get(key))))


def _crop_source(root):
    """``(source element, (x0, y0))`` if the VRT cuts one window out of one source."""
    w, h = _as_int(root, "rasterXSize"), _as_int(root, "rasterYSize")
    band = root.find("VRTRasterBand")
    if band is None:
        return None
    sources = [*band.findall("SimpleSource"), *band.findall("ComplexSource")]
    if len(sources) != 1:
        return None
    src = sources[0]
    sr, dr = src.find("SrcRect"), src.find("DstRect")
    if sr is None or dr is None:
        return None
    if (_as_int(sr, "xSize"), _as_int(sr, "ySize")) != (w, h):
        return None
    if (_as_int(dr, "xOff"), _as_int(dr, "yOff")) != (0, 0):
        return None
    if (_as_int(dr, "xSize"), _as_int(dr, "ySize")) != (w, h):
        return None
    return src, (_as_int(sr, "xOff"), _as_int(sr, "yOff"))


def trace_crop_chain(path) -> CropTrace:
    """Crop offset and source-raster size of a Dolphin input, following every VRT level.

    A level counts as a crop when it has one source whose source window has the size of the VRT
    and whose destination window starts at ``(0, 0)`` and has the same size. The offsets of the
    levels add up. The chain ends at a plain raster, at a VRT that is not a crop (a burst
    mosaic) or at a source file that does not exist, whose size is then taken from its
    ``SourceProperties`` (``None`` if absent). ``ValueError`` on a loop or more than
    :data:`MAX_CHAIN` levels.
    """
    x0 = y0 = 0
    seen: set[str] = set()
    cur = Path(path)
    size = None
    for level_no in range(MAX_CHAIN):
        key = str(cur.resolve())
        if key in seen:
            raise ValueError(f"VRT chain loops at {cur}")
        seen.add(key)
        if cur.suffix.lower() != ".vrt":
            plain = _plain_size(cur)
            return CropTrace((x0, y0), plain, plain if level_no == 0 else size)
        root = ET.parse(cur).getroot()
        own = (_as_int(root, "rasterYSize"), _as_int(root, "rasterXSize"))
        if level_no == 0:
            size = own
        level = _crop_source(root)
        if level is None:
            return CropTrace((x0, y0), own, size)
        src, (dx, dy) = level
        x0, y0 = x0 + dx, y0 + dy
        el = src.find("SourceFilename")
        name = (el.text or "").strip() if el is not None else ""
        nxt = None
        if name:
            cand = cur.parent / name if not Path(name).is_absolute() else Path(name)
            if cand.is_file() and cand.resolve() != cur.resolve():
                nxt = cand
        if nxt is None:
            props = src.find("SourceProperties")
            grid = None
            if props is not None and props.get("RasterXSize") and props.get("RasterYSize"):
                grid = (_as_int(props, "RasterYSize"), _as_int(props, "RasterXSize"))
            return CropTrace((x0, y0), grid, size)
        cur = nxt
    raise ValueError(f"VRT chain of {path} is deeper than {MAX_CHAIN} levels")


def _plain_size(path: Path):
    import rasterio

    try:
        with rasterio.open(str(path)) as ds:
            return ds.height, ds.width
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------------------
# strided sampling
# --------------------------------------------------------------------------------------
def sample_centre(first: float, step: float, stride: int, index):
    """Coordinate of the full-resolution sample behind output pixel ``index``.

    ``first`` is the corner of the strided grid, ``step`` its pixel size (``stride`` times the
    full-resolution spacing). Output pixel ``j`` is built from the full-resolution pixel
    ``j * stride + stride // 2``, whose centre lies ``(j * stride + stride // 2 + 0.5)`` full
    pixels from the corner.
    """
    s = int(stride)
    return first + (np.asarray(index) * s + s // 2 + 0.5) * (step / s)


def dolphin_origin_for_samples(first: float, step: float, stride: int) -> float:
    """Corner of a grid with pixel size ``step`` whose pixel centres are :func:`sample_centre`."""
    return float(sample_centre(first, step, stride, 0)) - step / 2.0


# --------------------------------------------------------------------------------------
# OPERA static grid
# --------------------------------------------------------------------------------------
def static_grid_offset(static_file, x_first: float, y_first: float, tol: float = 1e-6):
    """``(ox, oy)``: pixels of the static grid between its corner and the Dolphin corner.

    Read from ``/data/x_coordinates`` and ``/data/y_coordinates`` (pixel centres) of the static
    file; ``ValueError`` if the Dolphin corner is not on a pixel corner of that grid.
    """
    import h5py

    with h5py.File(static_file, "r") as f:
        x = np.asarray(f["/data/x_coordinates"][:2], dtype=np.float64)
        y = np.asarray(f["/data/y_coordinates"][:2], dtype=np.float64)
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    fx = (float(x_first) - (float(x[0]) - dx / 2.0)) / dx
    fy = (float(y_first) - (float(y[0]) - dy / 2.0)) / dy
    ox, oy = int(round(fx)), int(round(fy))
    if abs(fx - ox) > tol or abs(fy - oy) > tol:
        raise ValueError(f"the Dolphin corner is {fx:.4f}, {fy:.4f} static pixels from the origin")
    return ox, oy


# --------------------------------------------------------------------------------------
# corners
# --------------------------------------------------------------------------------------
def expected_corners(x_first, y_first, x_step, y_step, length, width, ascending, right_looking):
    """``(LAT_REF, LON_REF)`` of a geocoded grid, corners 1..4, in the units of the grid.

    Corner 1 is the first radar line at near range, 2 the first line at far range, 3 the last
    line at near range, 4 the last line at far range. A right-looking ascending pass has its
    first line in the south and its near range in the west; descending reverses both; a
    left-looking sensor reverses the range side.
    """
    xs = (float(x_first), float(x_first) + float(x_step) * int(width))
    ys = (float(y_first), float(y_first) + float(y_step) * int(length))
    west, east = min(xs), max(xs)
    south, north = min(ys), max(ys)
    first_line = south if ascending else north
    last_line = north if ascending else south
    near_is_west = bool(ascending) == bool(right_looking)
    near = west if near_is_west else east
    far = east if near_is_west else west
    return [first_line, first_line, last_line, last_line], [near, far, near, far]
