"""Native ISCE2 reference-XML reader: equivalence with MintPy/ISCE2, orbit math and errors.

``tests/data/isce_reference_meta.json`` holds the values MintPy 1.6.4 ``extract_isce_metadata``
(isce2 2.6.5) returned for two real Sentinel-1 products (San Joaquin ascending IW2, descending
IW3). The XML fixtures are trimmed copies (burst properties and orbit only). Differences
between the native reader and ISCE on both products, on which the tolerances below are based:

====================  ==================  ==========================
key                   max abs difference  tolerance used
====================  ==================  ==========================
satelliteSpeed        2.9e-11 m/s         rtol 1e-12
AZIMUTH_PIXEL_SIZE    5.9e-14 m           rtol 1e-12
HEADING               7.7e-13 deg         atol 1e-9
EARTH_RADIUS, HEIGHT  0 (identical text)  rtol 1e-12
all other keys        identical strings   exact
====================  ==================  ==========================
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from dolphin2mintpy.orbit import (
    ecef_to_llh_vermeille,
    hermite4_state,
    llh_to_ecef,
    radius_of_curvature,
)
from dolphin2mintpy.sources import isce2, isce_xml
from dolphin2mintpy.sources.isce_xml import IsceXmlError, read_isce_xml_metadata

DATA = Path(__file__).parent / "data"
REF = json.loads((DATA / "isce_reference_meta.json").read_text(encoding="utf-8"))
CASES = {"sj_asc_IW2": DATA / "sj_asc_IW2.xml", "cf_desc_IW3": DATA / "cf_desc_IW3.xml"}

APPROX = {  # key -> (rtol, atol)
    "satelliteSpeed": (1e-12, 0.0),
    "azimuthPixelSize": (1e-12, 0.0),
    "AZIMUTH_PIXEL_SIZE": (1e-12, 0.0),
    "HEADING": (0.0, 1e-9),
    "earthRadius": (1e-12, 0.0),
    "EARTH_RADIUS": (1e-12, 0.0),
    "altitude": (1e-12, 0.0),
    "HEIGHT": (1e-12, 0.0),
}


def _assert_matches(meta, ref):
    assert set(ref) <= set(meta), sorted(set(ref) - set(meta))
    for key, want in ref.items():
        got = meta[key]
        assert isinstance(got, str), key
        if key in APPROX:
            rtol, atol = APPROX[key]
            np.testing.assert_allclose(float(got), float(want), rtol=rtol, atol=atol, err_msg=key)
        else:
            assert got == want, f"{key}: {got!r} != {want!r}"


@pytest.mark.parametrize("name", sorted(CASES))
def test_equivalent_to_mintpy_isce_utils(name):
    _assert_matches(read_isce_xml_metadata(CASES[name]), REF[name]["meta"])


@pytest.mark.parametrize("name", sorted(CASES))
def test_real_full_xml_matches_reference(name, tmp_path):
    full = Path(REF[name]["full_xml"])
    if not full.exists():
        pytest.skip(f"{full} not available")
    _assert_matches(read_isce_xml_metadata(full), REF[name]["meta"])
    # trimming the fixture must not change anything
    # (same file name: the IW name picks the nominal resolutions)
    trimmed = tmp_path / full.name
    trimmed.write_bytes(CASES[name].read_bytes())
    assert read_isce_xml_metadata(full) == read_isce_xml_metadata(trimmed)


def test_center_line_utc_uses_integer_second():
    """MintPy uses ``datetime.second`` (integer): sensingMid 01:59:35.696 gives 7175.0."""
    assert read_isce_xml_metadata(CASES["sj_asc_IW2"])["CENTER_LINE_UTC"] == "7175.0"


def test_headings_follow_pass_direction():
    asc = read_isce_xml_metadata(CASES["sj_asc_IW2"])
    desc = read_isce_xml_metadata(CASES["cf_desc_IW3"])
    assert -20 < float(asc["HEADING"]) < -5 and asc["ORBIT_DIRECTION"] == "ASCENDING"
    assert -175 < float(desc["HEADING"]) < -160 and desc["ORBIT_DIRECTION"] == "DESCENDING"


def test_isce2_wrapper_delegates_and_isce_is_not_imported():
    sj = CASES["sj_asc_IW2"]
    assert isce2.read_isce_metadata(sj) == read_isce_xml_metadata(sj)
    code = (
        "import sys\n"
        "from dolphin2mintpy.sources import isce2\n"
        f"isce2.read_isce_metadata({str(sj)!r})\n"
        "assert 'isce' not in sys.modules and 'isceobj' not in sys.modules\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


# --------------------------------------------------------------------------- XML helpers
def _tree(name="sj_asc_IW2"):
    return ET.parse(CASES[name])


def _bursts_el(tree):
    inst = tree.getroot().find("component")
    return next(c for c in inst.findall("component") if c.get("name") == "bursts")


def _burst(tree, name="burst1"):
    return next(c for c in _bursts_el(tree) if c.get("name") == name)


def _state_vectors(tree):
    return next(c for c in tree.getroot().iter("component") if c.get("name") == "state_vectors")


def _set(comp, prop, value):
    for p in comp.findall("property"):
        if p.get("name") == prop:
            p.find("value").text = value
            return
    raise KeyError(prop)


# --------------------------------------------------------------------------- selection
def test_first_and_last_burst_follow_numeric_order(tmp_path):
    tree = _tree()
    extra = copy.deepcopy(_burst(tree, "burst2"))
    extra.set("name", "burst10")  # sorts before burst2 as text, after it as a number
    _set(extra, "burststoputc", "2024-01-08 02:00:00.000000")
    _bursts_el(tree).append(extra)
    f = tmp_path / "IW2.xml"
    tree.write(f)
    meta = read_isce_xml_metadata(f)
    assert meta["stopUTC"] == "2024-01-08 02:00:00"
    assert meta["startUTC"] == REF["sj_asc_IW2"]["meta"]["startUTC"]
    assert meta["startingRange"] == REF["sj_asc_IW2"]["meta"]["startingRange"]


def test_state_vectors_are_time_ordered_regardless_of_xml_order(tmp_path):
    tree = _tree()
    svs = _state_vectors(tree)
    items = [c for c in svs if c.tag == "component"]
    for c in items:
        svs.remove(c)
    for c in reversed(items):  # reversed document order
        svs.append(c)
    f = tmp_path / "IW2.xml"
    tree.write(f)
    _assert_matches(read_isce_xml_metadata(f), REF["sj_asc_IW2"]["meta"])


def test_select4_window_and_fallbacks():
    t0 = dt.datetime(2024, 1, 1)
    times = [t0 + dt.timedelta(seconds=10 * i) for i in range(8)]

    def at(s):
        return t0 + dt.timedelta(seconds=s)

    assert isce_xml._select4(times, at(35)) == slice(2, 6)  # i=4: two before, two after
    assert isce_xml._select4(times, at(25)) == slice(1, 5)  # i=3
    assert isce_xml._select4(times, at(15)) == slice(0, 4)  # i=2
    assert isce_xml._select4(times, at(5)) == slice(0, 4)  # i=1: falls back to (1, 3)
    assert isce_xml._select4(times, at(65)) == slice(4, 8)  # i=7: falls back to (3, 1)
    with pytest.raises(IsceXmlError, match="outside the orbit span"):
        isce_xml._select4(times, at(80))


def test_platform_fallback_and_name_variants(tmp_path):
    tree = _tree()
    inst = tree.getroot().find("component")
    sc = next(p for p in inst.findall("property") if p.get("name") == "spacecraftname")
    inst.remove(sc)
    f = tmp_path / "IW2.xml"
    tree.write(f)
    assert read_isce_xml_metadata(f)["PLATFORM"] == "sen"  # IW* file name fallback
    g = tmp_path / "other.xml"
    tree.write(g)
    assert "PLATFORM" not in read_isce_xml_metadata(g)
    inst.append(sc)
    _set(inst, "spacecraftname", "Sentinel-1B")
    tree.write(g)
    assert read_isce_xml_metadata(g)["PLATFORM"] == "sen"


# --------------------------------------------------------------------------- errors
def test_not_a_product_xml(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<a><b/></a>")
    with pytest.raises(IsceXmlError, match="no instance/bursts"):
        read_isce_xml_metadata(bad)
    bad.write_text("not xml at all")
    with pytest.raises(IsceXmlError, match="cannot read"):
        read_isce_xml_metadata(bad)
    with pytest.raises(IsceXmlError, match="cannot read"):
        read_isce_xml_metadata(tmp_path / "missing.xml")


def test_missing_property_and_bad_time(tmp_path):
    f = tmp_path / "IW2.xml"
    tree = _tree()
    b1 = _burst(tree)
    b1.remove(next(p for p in b1.findall("property") if p.get("name") == "startingrange"))
    tree.write(f)
    with pytest.raises(IsceXmlError, match="'startingrange'"):
        read_isce_xml_metadata(f)

    tree = _tree()
    _set(_burst(tree), "sensingstart", "yesterday")
    tree.write(f)
    with pytest.raises(IsceXmlError, match="cannot parse time"):
        read_isce_xml_metadata(f)


def test_too_few_state_vectors_and_bad_vector(tmp_path):
    f = tmp_path / "IW2.xml"
    tree = _tree()
    svs = _state_vectors(tree)
    for c in [c for c in svs if c.tag == "component"][3:]:
        svs.remove(c)
    tree.write(f)
    with pytest.raises(IsceXmlError, match="at least 4"):
        read_isce_xml_metadata(f)

    tree = _tree()
    _set([c for c in _state_vectors(tree) if c.tag == "component"][0], "position", "[1.0, 2.0]")
    tree.write(f)
    with pytest.raises(IsceXmlError, match="3 components"):
        read_isce_xml_metadata(f)


def test_sensing_mid_outside_orbit_raises(tmp_path):
    tree = _tree()
    b1 = _burst(tree)
    _set(b1, "sensingstart", "2024-01-08 05:00:00.000000")
    _set(b1, "sensingstop", "2024-01-08 05:00:03.000000")
    f = tmp_path / "IW2.xml"
    tree.write(f)
    with pytest.raises(IsceXmlError, match="outside the orbit span"):
        read_isce_xml_metadata(f)


# --------------------------------------------------------------------------- orbit helpers
def test_hermite4_reproduces_degree7_polynomials_exactly():
    rng = np.random.default_rng(3)
    coef = rng.normal(size=(8, 3))  # position(t) = sum c_k t^k, k = 0..7
    times = np.array([0.0, 1.0, 2.0, 3.0])

    def pos(t):
        return sum(coef[k] * t**k for k in range(8))

    def vel(t):
        return sum(k * coef[k] * t ** (k - 1) for k in range(1, 8))

    xs = np.array([pos(t) for t in times])
    vs = np.array([vel(t) for t in times])
    for t in (0.0, 1.0, 1.37, 2.0, 2.99):
        p, v = hermite4_state(times, xs, vs, t)
        np.testing.assert_allclose(p, pos(t), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(v, vel(t), rtol=1e-9, atol=1e-9)


def test_hermite4_rejects_wrong_shapes():
    with pytest.raises(ValueError, match="four state vectors"):
        hermite4_state(np.arange(3.0), np.zeros((3, 3)), np.zeros((3, 3)), 1.0)


def test_vermeille_round_trip():
    for lat, lon, h in [(0.0, 10.0, 0.0), (37.2, -121.5, 700e3), (-60.0, 170.0, 705e3)]:
        got = ecef_to_llh_vermeille(llh_to_ecef(lat, lon, h))
        np.testing.assert_allclose(got, (lat, lon, h), atol=1e-5)  # e2 tables differ by 1e-14


def test_radius_of_curvature_limits():
    a, e2 = 6378137.0, 0.0066943799901
    assert radius_of_curvature(0.0, 0.0) == pytest.approx(a * (1 - e2))  # north radius, equator
    assert radius_of_curvature(0.0, 90.0) == pytest.approx(a)  # east radius, equator
    assert radius_of_curvature(0.0, 90.0, 1000.0) == pytest.approx(a + 1000.0)
    r = radius_of_curvature(40.0, 45.0)
    assert radius_of_curvature(40.0, 0.0) < r < radius_of_curvature(40.0, 90.0)


@pytest.mark.parametrize(
    ("name", "rg", "az"), [("sj_asc_IW2", "3.1", "22.7"), ("cf_desc_IW3", "3.5", "22.6")]
)
def test_nominal_resolutions_follow_the_iw_name(name, rg, az, tmp_path):
    """MintPy takes the resolutions from ``SENSOR_DICT`` by the file name (IW2 by default)."""
    meta = read_isce_xml_metadata(CASES[name])
    # the fixture file names do not start with IW: MintPy's default IW2 applies to both
    assert (meta["rangeResolution"], meta["azimuthResolution"]) == ("3.1", "22.7")
    f = tmp_path / ("IW2.xml" if name.startswith("sj") else "IW3.xml")
    f.write_bytes(CASES[name].read_bytes())
    meta = read_isce_xml_metadata(f)
    assert (meta["rangeResolution"], meta["azimuthResolution"]) == (rg, az)


def test_nominal_resolutions_equal_mintpy_sensor_table():
    sensor = pytest.importorskip("mintpy.objects.sensor")
    from dolphin2mintpy.sources.isce_xml import _IW_RESOLUTION

    for iw, want in _IW_RESOLUTION.items():
        ref = sensor.SENSOR_DICT["sen"][iw]
        assert want == {"range": ref["range_resolution"], "azimuth": ref["azimuth_resolution"]}


# --------------------------------------------------------------------------- HDF-EOS5 keys
def test_metadata_carries_the_keys_save_hdfeos5_reads():
    meta = read_isce_xml_metadata(CASES["sj_asc_IW2"])
    for key in (
        "beam_mode",
        "beam_swath",
        "relative_orbit",
        "first_frame",
        "last_frame",
        "POLARIZATION",
        "PRF",
        "ORBIT_DIRECTION",
        "WAVELENGTH",
    ):
        assert key in meta, key
    assert meta["beam_mode"] == "IW" and meta["PLATFORM"] == "sen"


def test_the_unit_is_the_mission_property_or_the_spacecraft_name(tmp_path):
    from dolphin2mintpy.sources.isce_xml import read_spacecraft_name

    tree = _tree()
    inst = tree.getroot().find("component")
    f = tmp_path / "IW2.xml"
    tree.write(f)
    assert read_spacecraft_name(f) == "S1A"  # the mission property
    _set(inst, "mission", "S1d")
    tree.write(f)
    assert read_spacecraft_name(f) == "S1D"
    assert read_isce_xml_metadata(f)["spacecraftName"] == "S1D"
    inst.remove(next(p for p in inst.findall("property") if p.get("name") == "mission"))
    tree.write(f)
    assert read_spacecraft_name(f) == "SENTINEL-1"  # falls back to spacecraftname
