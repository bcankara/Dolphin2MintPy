"""Georeference of a DEM that carries an ISCE image sidecar (``.xml`` and/or ``.hdr``).

ISCE2 describes a geocoded image in ``<name>.xml``: ``coordinate1`` (x) and ``coordinate2`` (y)
with ``startingvalue`` and ``delta``. ``startingvalue`` is the coordinate of the *centre* of the
first pixel. An ENVI header written by GDAL (``map info``, reference pixel (1, 1)) holds the
upper-left *corner* of that pixel, which is ``startingvalue - delta / 2`` on each axis; it is
used as the reference when present. The ENVI header written by ISCE2 itself
(``renderEnviHDR``) uses the key ``map_info`` (underscore) with the centre coordinate; the
``map info`` pattern below (blank, not underscore) does not match that key, so such a header is
deliberately ignored and the ``.xml`` is used (``tests/test_dem_georef.py``). The GDAL ``.vrt``
that ISCE2 renders (``isceobj/Image/Image.py``, ``renderVRT``) puts ``startingvalue`` into the
``GeoTransform`` unchanged, i.e. it uses a pixel centre as a corner: every pixel of the
``.vrt`` is shifted by half a pixel (about 12.5 m east and 15.4 m south for a 1 arc-second
DEM at 36 degrees north).
GDAL reads what the ``.vrt`` says; its ISCE driver, which reads ``startingvalue`` of an
``.xml``, makes the same centre-as-corner reading, so a raw file without a GDAL-written ``.hdr``
is shifted too. A copy of such a ``.vrt`` (``gdal_translate`` to a GeoTIFF) carries the shift
and has no sidecar, so it cannot be detected.

:func:`detect_dem_georef` compares the GDAL geotransform of the DEM with the sidecar and, when
the two differ by exactly half a pixel on both axes in the way described above, returns the
corner georeference that the warp has to use instead. A half-pixel difference on one axis only
is reported as inconclusive: the ISCE2 ``.vrt`` shift moves both axes. Nothing is written next
to the DEM.
"""

from __future__ import annotations

import logging
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "DemGeoref",
    "detect_dem_georef",
    "find_sidecars",
    "read_envi_hdr_grid",
    "read_isce_xml_grid",
    "resolve_raster",
]

#: Tolerance, in pixels, when an origin offset is classified as 0 or one half pixel.
HALF_PIXEL_TOL = 0.02
#: Relative tolerance on the pixel size when the sidecar and GDAL are compared.
DELTA_RTOL = 1e-6
#: Sidecar and GDAL corner that agree within this many pixels count as the same georeference.
SAME_TOL = 1e-3

STATUS_NO_SIDECAR = "no_sidecar"
STATUS_CONSISTENT = "consistent"
STATUS_HALF_PIXEL = "half_pixel"
STATUS_INCONCLUSIVE = "inconclusive"
STATUS_UNREADABLE = "unreadable"


@dataclass
class DemGeoref:
    """Outcome of comparing a DEM's GDAL georeference with its ISCE sidecar.

    ``gdal_transform`` and ``corrected_transform`` are GDAL-order tuples
    ``(x0, dx, 0, y0, 0, dy)``. ``corrected_transform`` is set only for ``half_pixel``;
    ``applied`` says whether the warp uses it (``half_pixel`` and the correction enabled).
    ``shift_m`` is the displacement ``(east, north)`` in metres from the GDAL georeference to the
    corrected one (``None`` when it cannot be expressed in metres).
    """

    dem_file: str
    status: str
    enabled: bool = True
    applied: bool = False
    raster: str | None = None
    sidecar: str | None = None
    sidecar_kind: str | None = None
    gdal_transform: tuple | None = None
    reference_transform: tuple | None = None
    corrected_transform: tuple | None = None
    axis_offsets_px: tuple | None = None
    shift: tuple | None = None
    shift_m: tuple | None = None
    message: str = ""

    def src_affine(self):
        """``rasterio`` ``Affine`` of the corrected georeference, or ``None`` if not applied."""
        if not self.applied or self.corrected_transform is None:
            return None
        from rasterio.transform import Affine

        x0, dx, _, y0, _, dy = self.corrected_transform
        return Affine(dx, 0.0, x0, 0.0, dy, y0)

    def to_dict(self) -> dict:
        """JSON-ready record for the metadata manifest."""
        return {
            "status": self.status,
            "enabled": bool(self.enabled),
            "applied": bool(self.applied),
            "raster": self.raster,
            "sidecar": self.sidecar,
            "sidecar_kind": self.sidecar_kind,
            "gdal_transform": list(self.gdal_transform) if self.gdal_transform else None,
            "reference_transform": (
                list(self.reference_transform) if self.reference_transform else None
            ),
            "corrected_transform": (
                list(self.corrected_transform) if self.corrected_transform else None
            ),
            "axis_offsets_px": list(self.axis_offsets_px) if self.axis_offsets_px else None,
            "shift_m_east_north": list(self.shift_m) if self.shift_m else None,
            "message": self.message,
        }


# --------------------------------------------------------------------------------------
# locating the raster and its sidecars
# --------------------------------------------------------------------------------------
def _is_aux_xml(p: Path) -> bool:
    return p.name.lower().endswith(".aux.xml")


def resolve_raster(dem_file) -> Path:
    """The raster file GDAL is asked to open for ``dem_file``.

    An ISCE ``.xml`` is not a GDAL dataset: the data file next to it is used (the raw file when
    GDAL can georeference it through an ENVI ``.hdr``, else its ``.vrt``). Any other path is
    returned unchanged.
    """
    p = Path(dem_file)
    if p.suffix.lower() != ".xml" or _is_aux_xml(p):
        return p
    base = p.with_suffix("")
    cands = [c for c in (base, Path(f"{base}.vrt")) if c.is_file()]
    if not cands:
        raise FileNotFoundError(
            f"{p} is an ISCE image XML but neither {base.name} nor {base.name}.vrt exists "
            "next to it"
        )
    import rasterio

    for cand in cands:
        try:
            with rasterio.open(str(cand)) as src:
                if src.crs is not None:
                    return cand
        except rasterio.errors.RasterioIOError:
            continue
    return cands[-1]


def find_sidecars(raster) -> tuple[Path | None, Path | None]:
    """``(isce_xml, envi_hdr)`` next to ``raster`` (``None`` where absent).

    For ``dem.wgs84.vrt`` the data file is ``dem.wgs84``; the XML is ``dem.wgs84.xml`` and the
    header ``dem.wgs84.hdr`` or ``dem.hdr`` (the name GDAL's ENVI driver also tries). Only an XML
    whose root is an ISCE ``imageFile`` with the two coordinates counts (so GDAL ``.aux.xml``
    files and unrelated XML are ignored).
    """
    raster = Path(raster)
    bases = [raster]
    if raster.suffix.lower() == ".vrt":
        bases.append(raster.with_suffix(""))
    xml_cands, hdr_cands = [], []
    for base in bases:
        xml_cands.append(Path(f"{base}.xml"))
        hdr_cands.append(Path(f"{base}.hdr"))
        if base.suffix:
            xml_cands.append(base.with_suffix(".xml"))
            hdr_cands.append(base.with_suffix(".hdr"))
    xml = next((c for c in xml_cands if c.is_file() and read_isce_xml_grid(c) is not None), None)
    hdr = next((c for c in hdr_cands if c.is_file() and read_envi_hdr_grid(c) is not None), None)
    return xml, hdr


# --------------------------------------------------------------------------------------
# sidecar parsers
# --------------------------------------------------------------------------------------
def _prop_float(comp: ET.Element, name: str) -> float | None:
    for p in comp.findall("property"):
        if p.get("name") == name:
            v = p.find("value")
            if v is not None and v.text is not None:
                try:
                    return float(v.text.strip())
                except ValueError:
                    return None
    return None


def read_isce_xml_grid(xml_file) -> dict | None:
    """Grid of an ISCE ``imageFile`` XML, or ``None`` if it is not one.

    Returns ``{"x_centre", "dx", "nx", "y_centre", "dy", "ny"}``: ``coordinate1`` is x (width),
    ``coordinate2`` is y (length); ``*_centre`` is ``startingvalue`` (centre of the first pixel).
    """
    try:
        root = ET.parse(str(xml_file)).getroot()
    except (ET.ParseError, OSError):
        return None
    if root.tag != "imageFile":
        return None
    comps = {c.get("name"): c for c in root.findall("component")}
    out = {}
    for key, name in (("x", "coordinate1"), ("y", "coordinate2")):
        c = comps.get(name)
        if c is None:
            return None
        start, delta, size = (
            _prop_float(c, "startingvalue"),
            _prop_float(c, "delta"),
            _prop_float(c, "size"),
        )
        if start is None or delta is None or size is None or delta == 0.0:
            return None
        out[f"{key}_centre"], out[f"d{key}"], out[f"n{key}"] = start, delta, int(size)
    return out


_MAP_INFO = re.compile(r"map\s+info\s*=\s*\{([^}]*)\}", re.IGNORECASE | re.DOTALL)


def _hdr_int(text: str, key: str) -> int | None:
    m = re.search(rf"^\s*{key}\s*=\s*(\d+)", text, re.IGNORECASE | re.MULTILINE)
    return int(m.group(1)) if m else None


def read_envi_hdr_grid(hdr_file) -> dict | None:
    """Corner georeference of an ENVI header (``map info`` with a numeric reference pixel).

    Returns ``{"x0", "dx", "y0", "dy", "nx", "ny"}``: ``(x0, y0)`` is the upper-left corner of
    the first pixel (ENVI reference pixel (1, 1) is a corner), ``dy`` is negative (north up).
    ``None`` when the header has no usable ``map info``.
    """
    try:
        text = Path(hdr_file).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = _MAP_INFO.search(text)
    if m is None:
        return None
    parts = [s.strip() for s in m.group(1).split(",")]
    try:
        ref_x, ref_y = float(parts[1]), float(parts[2])
        east, north = float(parts[3]), float(parts[4])
        dx, dy = float(parts[5]), float(parts[6])
    except (IndexError, ValueError):
        return None
    if dx == 0.0 or dy == 0.0:
        return None
    return {
        "x0": east - (ref_x - 1.0) * dx,
        "dx": dx,
        "y0": north + (ref_y - 1.0) * dy,
        "dy": -abs(dy),
        "nx": _hdr_int(text, "samples"),
        "ny": _hdr_int(text, "lines"),
    }


# --------------------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------------------
def _metres(crs, gt, shape, shift) -> tuple[float, float] | None:
    """``(east, north)`` metres for a ``(sx, sy)`` shift in the CRS units."""
    try:
        if crs is None:
            return None
        if not crs.is_geographic:
            factor = float(crs.linear_units_factor[1])
            return shift[0] * factor, shift[1] * factor
        lat = math.radians(gt[3] + gt[5] * shape[0] / 2.0)
        m_lat = 111132.92 - 559.82 * math.cos(2 * lat) + 1.175 * math.cos(4 * lat)
        m_lon = 111412.84 * math.cos(lat) - 93.5 * math.cos(3 * lat)
        return shift[0] * m_lon, shift[1] * m_lat
    except (AttributeError, TypeError, ValueError, IndexError):
        return None


def _classify(offset_px: float) -> str:
    if abs(offset_px) <= HALF_PIXEL_TOL:
        return "corner"
    if abs(offset_px - 0.5) <= HALF_PIXEL_TOL:
        return "centre"
    return "other"


def detect_dem_georef(dem_file, enabled: bool = True) -> DemGeoref:
    """Compare the GDAL georeference of ``dem_file`` with its ISCE sidecar.

    Per axis, with ``off = (GDAL origin - sidecar corner) / pixel size``: ``off`` of 0 means GDAL
    holds the corner; ``off`` of 0.5 means GDAL holds the pixel centre as the origin (the
    ``renderVRT`` condition). The result is ``half_pixel`` when both axes are in the second
    state (one axis in each state, or an axis that is neither, is ``inconclusive``); the
    corrected transform then keeps GDAL's pixel size and takes the sidecar corner on both axes.
    ``enabled=False`` still reports the condition but sets ``applied=False``.

    Statuses: ``no_sidecar``, ``consistent``, ``half_pixel``, ``inconclusive`` (sidecar and GDAL
    differ in a way that is not half a pixel, or sizes disagree), ``unreadable``.
    """
    dem_file = str(dem_file)
    res = DemGeoref(dem_file=dem_file, status=STATUS_UNREADABLE, enabled=bool(enabled))
    try:
        raster = resolve_raster(dem_file)
    except FileNotFoundError as exc:
        res.message = str(exc)
        return res
    res.raster = str(raster)
    import rasterio

    try:
        with rasterio.open(str(raster)) as src:
            gt = tuple(float(v) for v in src.transform.to_gdal())
            crs, shape = src.crs, (src.height, src.width)
            georef = src.crs is not None
    except rasterio.errors.RasterioIOError as exc:
        res.message = f"cannot open {raster.name}: {exc}"
        return res
    res.gdal_transform = gt
    xml, hdr = find_sidecars(raster)
    if xml is None and hdr is None:
        res.status = STATUS_NO_SIDECAR
        res.message = "no ISCE .xml or ENVI .hdr sidecar next to the DEM; georeference as read"
        return res

    refs = []  # (kind, path, x0, y0, dx, dy, nx, ny) with a corner origin
    if xml is not None:
        g = read_isce_xml_grid(xml)
        refs.append(
            (
                "isce_xml",
                xml,
                g["x_centre"] - g["dx"] / 2.0,
                g["y_centre"] - g["dy"] / 2.0,
                g["dx"],
                g["dy"],
                g["nx"],
                g["ny"],
            )
        )
    if hdr is not None:
        h = read_envi_hdr_grid(hdr)
        refs.append(("envi_hdr", hdr, h["x0"], h["y0"], h["dx"], h["dy"], h["nx"], h["ny"]))
    res.sidecar = ", ".join(str(r[1]) for r in refs)
    res.sidecar_kind = "+".join(r[0] for r in refs)

    def inconclusive(why: str) -> DemGeoref:
        res.status = STATUS_INCONCLUSIVE
        res.message = f"{why}; the DEM georeference is used as GDAL reads it"
        logger.warning("DEM %s: %s", Path(dem_file).name, res.message)
        return res

    if not georef:
        return inconclusive(f"{raster.name} has no GDAL georeference to compare with its sidecar")
    for kind, path, _x0, _y0, _dx, _dy, nx, ny in refs:
        if (nx is not None and nx != shape[1]) or (ny is not None and ny != shape[0]):
            return inconclusive(
                f"sidecar {path.name} describes {nx} x {ny} pixels, the raster is "
                f"{shape[1]} x {shape[0]}"
            )
    if len(refs) == 2:
        a, b = refs
        if (
            abs(a[2] - b[2]) > SAME_TOL * abs(a[4])
            or abs(a[3] - b[3]) > SAME_TOL * abs(a[5])
            or abs(a[4] - b[4]) > DELTA_RTOL * abs(a[4])
            or abs(a[5] - b[5]) > DELTA_RTOL * abs(a[5])
        ):
            return inconclusive(
                f"{a[1].name} and {b[1].name} describe different georeferences "
                f"({a[2]!r}, {a[3]!r} vs {b[2]!r}, {b[3]!r})"
            )
    # the ENVI header is the corner the ISCE data file is written with; use it when present
    ref = refs[-1]
    _kind, _path, rx0, ry0, rdx, rdy, _nx, _ny = ref
    res.reference_transform = (rx0, rdx, 0.0, ry0, 0.0, rdy)
    gx0, gdx, _, gy0, _, gdy = gt
    if abs(gdx - rdx) > DELTA_RTOL * abs(rdx) or abs(gdy - rdy) > DELTA_RTOL * abs(rdy):
        return inconclusive(
            f"pixel size differs between {raster.name} ({gdx!r}, {gdy!r}) and the sidecar "
            f"({rdx!r}, {rdy!r})"
        )
    off = ((gx0 - rx0) / rdx, (gy0 - ry0) / rdy)
    res.axis_offsets_px = off
    classes = [_classify(o) for o in off]
    if "other" in classes:
        return inconclusive(
            f"the origin of {raster.name} differs from the sidecar corner by "
            f"({off[0]:+.4f}, {off[1]:+.4f}) pixels, which is neither 0 nor half a pixel"
        )
    if all(c == "corner" for c in classes):
        res.status = STATUS_CONSISTENT
        res.message = f"GDAL georeference of {raster.name} equals the sidecar pixel corner"
        return res
    if classes != ["centre", "centre"]:
        # ISCE2 renderVRT moves both axes together; a one-axis match has another cause
        return inconclusive(
            f"the origin of {raster.name} is half a pixel from the sidecar corner on one axis "
            f"only ({off[0]:+.4f}, {off[1]:+.4f} pixels); the ISCE2 .vrt shift moves both axes"
        )
    new_x0, new_y0 = rx0, ry0
    res.corrected_transform = (new_x0, gdx, 0.0, new_y0, 0.0, gdy)
    res.shift = (new_x0 - gx0, new_y0 - gy0)
    res.shift_m = _metres(crs, gt, shape, res.shift)
    res.status = STATUS_HALF_PIXEL
    res.applied = bool(enabled)
    where = (
        f"{res.shift_m[0]:+.2f} m east and {res.shift_m[1]:+.2f} m north"
        if res.shift_m
        else f"{res.shift[0]:+.6g} and {res.shift[1]:+.6g} CRS units in x and y"
    )
    res.message = (
        f"{raster.name} holds the ISCE pixel-centre coordinate as its pixel corner (ISCE2 "
        f"renderVRT); the sidecar {Path(res.sidecar.split(', ')[-1]).name} places the true "
        f"corner {where} from the .vrt origin. "
        + (
            "The georeference is corrected by half a pixel before warping."
            if enabled
            else "The correction is disabled: the shifted georeference is used."
        )
    )
    logger.warning("DEM %s: %s", Path(dem_file).name, res.message)
    return res
