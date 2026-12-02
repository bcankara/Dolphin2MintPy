"""Native reader for ISCE2 topsStack reference product XML (``reference/IW*.xml``).

Replaces ``mintpy.utils.isce_utils.extract_isce_metadata`` (which needs the ``isce`` package)
for the TOPS case, using only :mod:`xml.etree`, numpy and :mod:`dolphin2mintpy.orbit`.

The XML is ISCE's own serialization of a ``TOPSSwathSLCProduct``: ``<component>`` elements
with ``<property name=... ><value>...</value></property>`` children. Property names are the
lower-cased ISCE attribute names (``startingrange``, ``radarwavelength``, ...). Layout used
here (verified on real Sentinel-1 IW2 and IW3 products)::

    instance
      property spacecraftname, mission, ascendingnodetime
      component bursts
        component burst1 .. burstN
          property startingrange, radarwavelength, rangepixelsize, azimuthtimeinterval,
                   passdirection, sensingstart, sensingstop, burststartutc, burststoputc, ...
          component orbit / component state_vectors / component statevector<k>
            property time, position, velocity

The computation mirrors MintPy ``isce_utils.extract_tops_metadata`` (``mintpy/utils/
isce_utils.py``, function ``extract_tops_metadata``): burst 0 supplies the direct properties,
the last burst the stop time, the Hermite orbit state at ``sensingMid`` the speed, heading,
height and Earth radius. The ISCE2 formulas are reproduced in :mod:`dolphin2mintpy.orbit`
(``hermite4_state``, ``ecef_to_llh_vermeille``, ``radius_of_curvature``).
"""

from __future__ import annotations

import ast
import datetime as dt
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

from dolphin2mintpy.geometry import SENTINEL1_NAMES
from dolphin2mintpy.orbit import (
    ecef_to_llh_vermeille,
    enu_basis,
    hermite4_state,
    radius_of_curvature,
)

__all__ = [
    "IsceXmlError",
    "nominal_resolution",
    "read_isce_xml_metadata",
    "read_isce_xml_orbit",
    "read_range_geometry",
    "read_spacecraft_name",
]

_BURST_RE = re.compile(r"^burst(\d+)$")
_SV_RE = re.compile(r"^statevector(\d+)$")

#: MintPy ``sensor.SENSOR_NAME_VARIATION['sen']`` plus Sentinel-1C and 1D
_SENTINEL_NAMES = SENTINEL1_NAMES


#: Nominal Sentinel-1 IW resolutions (m), MintPy ``objects/sensor.py`` ``SENSOR_DICT['sen']``.
#: MintPy ``extract_tops_metadata`` takes ``rangeResolution`` and ``azimuthResolution`` from this
#: table, keyed by the file name (``IW1`` to ``IW3``; ``IW2`` when the name does not start with IW).
_IW_RESOLUTION = {
    "IW1": {"range": 2.7, "azimuth": 22.5},
    "IW2": {"range": 3.1, "azimuth": 22.7},
    "IW3": {"range": 3.5, "azimuth": 22.6},
}


class IsceXmlError(ValueError):
    """The file is not a usable ISCE2 TOPS product XML."""


def _props(comp: ET.Element) -> dict[str, str]:
    """``{property name: value text}`` of the direct ``<property>`` children of ``comp``."""
    out = {}
    for p in comp.findall("property"):
        v = p.find("value")
        if v is not None and v.text is not None:
            out[p.get("name", "")] = v.text.strip()
    return out


def _comp(parent: ET.Element, name: str) -> ET.Element | None:
    for c in parent.findall("component"):
        if c.get("name") == name:
            return c
    return None


def _need(props: dict[str, str], key: str, where: str) -> str:
    if key not in props:
        raise IsceXmlError(f"ISCE2 XML: property '{key}' not found in {where}")
    return props[key]


def _time(text: str) -> dt.datetime:
    """``YYYY-MM-DD HH:MM:SS[.ffffff]`` (ISCE's datetime serialization)."""
    try:
        return dt.datetime.fromisoformat(text.strip())
    except ValueError as exc:
        raise IsceXmlError(f"ISCE2 XML: cannot parse time {text!r}") from exc


def _vec3(text: str, what: str) -> list[float]:
    try:
        v = [float(x) for x in ast.literal_eval(text)]
    except (ValueError, SyntaxError, TypeError) as exc:
        raise IsceXmlError(f"ISCE2 XML: cannot parse {what} {text!r}") from exc
    if len(v) != 3:
        raise IsceXmlError(f"ISCE2 XML: {what} needs 3 components, got {text!r}")
    return v


def _bursts(root: ET.Element) -> list[ET.Element]:
    inst = _comp(root, "instance")
    bursts = _comp(inst, "bursts") if inst is not None else None
    if bursts is None:
        raise IsceXmlError("ISCE2 XML: no instance/bursts component (not a TOPS product XML)")
    found = []
    for c in bursts.findall("component"):
        m = _BURST_RE.match(c.get("name", ""))
        if m:
            found.append((int(m.group(1)), c))
    if not found:
        raise IsceXmlError("ISCE2 XML: no burst<N> components")
    return [c for _, c in sorted(found, key=lambda t: t[0])]


def _orbit(burst: ET.Element) -> tuple[list[dt.datetime], np.ndarray, np.ndarray]:
    orb = _comp(burst, "orbit")
    svs = _comp(orb, "state_vectors") if orb is not None else None
    if svs is None:
        raise IsceXmlError("ISCE2 XML: burst has no orbit/state_vectors component")
    rows = []
    for c in svs.findall("component"):
        if not _SV_RE.match(c.get("name", "")):
            continue
        p = _props(c)
        where = f"state vector {c.get('name')}"
        rows.append(
            (
                _time(_need(p, "time", where)),
                _vec3(_need(p, "position", where), "position"),
                _vec3(_need(p, "velocity", where), "velocity"),
            )
        )
    if len(rows) < 4:
        raise IsceXmlError(f"ISCE2 XML: {len(rows)} state vectors, Hermite needs at least 4")
    rows.sort(key=lambda r: r[0])  # ISCE's Orbit.addStateVector keeps them time-ordered
    return [r[0] for r in rows], np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def _select4(times: list[dt.datetime], t: dt.datetime) -> slice:
    """Index range of the four state vectors ISCE feeds to its Hermite routine.

    ISCE2 ``Orbit.selectStateVectors`` (``isceobj/Orbit/Orbit.py:688``): ``i`` is the first
    index with ``time > t``; take ``[i-2, i+2)``, falling back to ``(1, 3)`` then ``(3, 1)``
    before/after when the window leaves the table.
    """
    if not (times[0] <= t <= times[-1]):
        raise IsceXmlError(
            f"ISCE2 XML: sensingMid {t} lies outside the orbit span [{times[0]}, {times[-1]}]"
        )
    i = next((k for k, tk in enumerate(times) if tk > t), len(times))
    for before, after in ((2, 2), (1, 3), (3, 1)):
        if i - before >= 0 and i + after <= len(times):
            return slice(i - before, i + after)
    raise IsceXmlError("ISCE2 XML: cannot select four state vectors around sensingMid")


def _platform(spacecraft: str | None, xml_file: str) -> str | None:
    """MintPy ``standardize_sensor_name`` for Sentinel-1, ``sen`` fallback for ``IW*.xml``."""
    if spacecraft:
        name = spacecraft.replace("-", "").replace("_", "").lower()
        if name in _SENTINEL_NAMES:
            return "sen"
        return name
    if os.path.basename(xml_file).startswith("IW"):
        return "sen"
    return None


def _unit_name(instance_props: dict) -> str | None:
    """Upper-case Sentinel-1 unit (``S1C``) of a product: ``mission``, else ``spacecraftname``."""
    name = instance_props.get("mission") or instance_props.get("spacecraftname")
    return str(name).strip().upper() if name else None


def read_spacecraft_name(xml_file) -> str | None:
    """Upper-case ``spacecraftname`` of an ISCE2 TOPS product XML (``S1C``), ``None`` if absent."""
    try:
        root = ET.parse(str(xml_file)).getroot()
    except (ET.ParseError, OSError) as exc:
        raise IsceXmlError(f"cannot read ISCE2 XML {xml_file}: {exc}") from exc
    inst = _comp(root, "instance")
    return _unit_name(_props(inst) if inst is not None else {})


def nominal_resolution(xml_file) -> tuple[float, float] | None:
    """Nominal ``(range, azimuth)`` resolution (m) of the swath named by ``IW<n>.xml``.

    MintPy's ``extract_tops_metadata`` takes the resolutions from its sensor table, keyed by the
    file name (``IW2`` when the name does not start with ``IW``). ``None`` when the swath is not
    in the table. The XML content is not read.
    """
    base = os.path.basename(str(xml_file))
    iw = os.path.splitext(base)[0] if base.startswith("IW") else "IW2"
    if iw not in _IW_RESOLUTION:
        return None
    return _IW_RESOLUTION[iw]["range"], _IW_RESOLUTION[iw]["azimuth"]


def read_isce_xml_metadata(xml_file) -> dict:
    """Standardized metadata dict from an ISCE2 topsStack ``reference/IW*.xml``.

    Returns the same keys and string values as MintPy ``extract_isce_metadata(xml_file,
    geom_dir=None, rsc_file=None, update_mode=False)[0]`` for the entries this package uses
    (ISCE camel-case keys plus the standardized MintPy names). Differences from MintPy are
    listed in ``tests/test_isce_xml.py``.

    Raises
    ------
    IsceXmlError
        If the file is not a TOPS product XML or a required property is missing.
    """
    xml_file = str(xml_file)
    try:
        root = ET.parse(xml_file).getroot()
    except (ET.ParseError, OSError) as exc:
        raise IsceXmlError(f"cannot read ISCE2 XML {xml_file}: {exc}") from exc

    inst = _comp(root, "instance")
    ip = _props(inst) if inst is not None else {}
    bursts = _bursts(root)
    first, last = bursts[0], bursts[-1]  # MintPy: obj.bursts[0], obj.bursts[-1]
    b = _props(first)
    where = "burst1"

    start_utc = _time(_need(b, "burststartutc", where))
    stop_utc = _time(_need(_props(last), "burststoputc", "last burst"))
    sens_start = _time(_need(b, "sensingstart", where))
    sens_stop = _time(_need(b, "sensingstop", where))
    sensing_mid = sens_start + 0.5 * (sens_stop - sens_start)  # BurstSLC.sensingMid
    az_dt = float(_need(b, "azimuthtimeinterval", where))

    times, pos, vel = _orbit(first)
    t0 = times[0]
    rel = np.array([(t - t0).total_seconds() for t in times])
    sel = _select4(times, sensing_mid)
    peg_pos, peg_vel = hermite4_state(
        rel[sel], pos[sel], vel[sel], (sensing_mid - t0).total_seconds()
    )

    vs = float(np.linalg.norm(peg_vel))
    lat, lon, alt = ecef_to_llh_vermeille(peg_pos)
    east, north, _ = enu_basis(lat, lon)
    # Orbit.getENUHeading (Orbit.py:804-831): arctan2(v.east, v.north) in degrees
    heading = float(np.rad2deg(np.arctan2(peg_vel @ east, peg_vel @ north)))
    earth_radius = radius_of_curvature(lat, heading, 0.0)  # setSCH default pegHgt = 0

    meta: dict = {
        "prf": _need(b, "pulserepetitionfrequency", where),
        "startUTC": str(start_utc),
        "stopUTC": str(stop_utc),
        "radarWavelength": _need(b, "radarwavelength", where),
        "startingRange": _need(b, "startingrange", where),
        "passDirection": _need(b, "passdirection", where),
        "polarization": b.get("polarization"),
        "trackNumber": b.get("tracknumber"),
        "orbitNumber": b.get("orbitnumber"),
    }
    platform = _platform(ip.get("spacecraftname"), xml_file)
    if platform is not None:
        meta["PLATFORM"] = platform
    unit = _unit_name(ip)
    if unit:
        meta["spacecraftName"] = unit
    # MintPy: hour*3600 + minute*60 + second, with the integer ``datetime.second``
    meta["CENTER_LINE_UTC"] = (
        sensing_mid.hour * 3600.0 + sensing_mid.minute * 60.0 + sensing_mid.second
    )
    meta["satelliteSpeed"] = vs
    meta["azimuthPixelSize"] = vs * az_dt
    meta["rangePixelSize"] = _need(b, "rangepixelsize", where)
    meta["HEADING"] = heading
    meta["earthRadius"] = earth_radius
    meta["altitude"] = alt
    meta["beam_mode"] = "IW"
    resolution = nominal_resolution(xml_file)
    if resolution is not None:
        meta["rangeResolution"], meta["azimuthResolution"] = resolution
    meta["swathNumber"] = b.get("swathnumber")
    if "ascendingnodetime" in ip:
        anx = _time(ip["ascendingnodetime"])
        meta["firstFrameNumber"] = int(0.2 * (start_utc - anx).total_seconds())
        meta["lastFrameNumber"] = int(0.2 * (stop_utc - anx).total_seconds())

    meta = {k: str(v) for k, v in meta.items() if v is not None}
    meta["PROCESSOR"] = "isce"
    meta["ANTENNA_SIDE"] = "-1"
    # readfile.standardize_metadata mapping (the subset this package consumes)
    for std, src in (
        ("AZIMUTH_PIXEL_SIZE", "azimuthPixelSize"),
        ("RANGE_PIXEL_SIZE", "rangePixelSize"),
        ("EARTH_RADIUS", "earthRadius"),
        ("HEIGHT", "altitude"),
        ("ORBIT_DIRECTION", "passDirection"),
        ("POLARIZATION", "polarization"),
        ("PRF", "prf"),
        ("STARTING_RANGE", "startingRange"),
        ("WAVELENGTH", "radarWavelength"),
        ("beam_swath", "swathNumber"),
        ("first_frame", "firstFrameNumber"),
        ("last_frame", "lastFrameNumber"),
        ("relative_orbit", "trackNumber"),
    ):
        if src in meta:
            meta[std] = meta[src]
    return meta


def read_isce_xml_orbit(xml_file):
    """Orbit of the first burst of an ISCE2 TOPS product XML (:class:`dolphin2mintpy.orbit.Orbit`).

    The state vectors are ECEF positions and velocities; the time axis of the returned orbit is
    seconds since the first state vector. Used to recompute the perpendicular baseline of a date
    from its own XML (``secondarys/<date>/IW*.xml``) independently of ISCE's
    ``baselines/*.txt``.
    """
    from dolphin2mintpy.orbit import Orbit

    xml_file = str(xml_file)
    try:
        root = ET.parse(xml_file).getroot()
    except (ET.ParseError, OSError) as exc:
        raise IsceXmlError(f"cannot read ISCE2 XML {xml_file}: {exc}") from exc
    times, pos, vel = _orbit(_bursts(root)[0])
    rel = np.array([(t - times[0]).total_seconds() for t in times])
    return Orbit(rel, pos, vel)


def read_range_geometry(xml_file) -> tuple[float, float]:
    """``(startingrange, rangepixelsize)`` of the first burst of an ISCE2 TOPS product XML.

    A minimal read of two properties, independent of :func:`read_isce_xml_metadata`; metres.
    """
    try:
        root = ET.parse(str(xml_file)).getroot()
    except (ET.ParseError, OSError) as exc:
        raise IsceXmlError(f"cannot read ISCE2 XML {xml_file}: {exc}") from exc
    b = _props(_bursts(root)[0])
    try:
        return float(_need(b, "startingrange", "burst1")), float(
            _need(b, "rangepixelsize", "burst1")
        )
    except ValueError as exc:
        raise IsceXmlError(f"ISCE2 XML {xml_file}: {exc}") from exc
