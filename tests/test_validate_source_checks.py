"""validate: ORBIT_DIRECTION, independent Bperp and ISCE2 slant range, with injected faults.

Four faults leave every self-consistency check intact: the sign of ``bperp``, its scale (x0.5),
``ORBIT_DIRECTION`` ascending <-> descending and a radar ``STARTING_RANGE`` / ``RANGE_PIXEL_SIZE``
pair written consistently wrong. Each has its own check, and each fault must FAIL it, on the radar
(ISCE2) and the geocoded (OPERA) synthetic stack.
"""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
from test_validate import _by_name, _corrupt, build_mintpy_dir

from dolphin2mintpy import validate as val


@pytest.fixture(scope="module", params=["radar", "geo"])
def case(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    syn, work = build_mintpy_dir(root, request.param)
    return request.param, syn, work


ORBIT = "meta.orbit_direction"
BPERP = "meta.bperp_independent"
SLANT = "meta.slant_range_source"


def run(case_in, tmp_path, edit=None, manifest=None):
    kind, syn, work = _corrupt(case_in, tmp_path)
    if edit is not None:
        edit(kind, work)
    if manifest is not None:
        mp = work / "metadata_manifest.json"
        man = json.loads(mp.read_text())
        manifest(kind, man)
        mp.write_text(json.dumps(man))
    return kind, _by_name(val.validate(syn.work_dir, work))


def stack_edit(fn):
    def edit(kind, work):
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            fn(f)

    return edit


# --------------------------------------------------------------------------- orbit direction
def test_clean_stack_passes_the_new_checks(case, tmp_path):
    kind, checks = run(case, tmp_path)
    for name in (ORBIT, BPERP):
        assert checks[name]["status"] == "PASS", checks[name]
    assert (checks[SLANT]["status"] != "N/A") == (kind == "radar")
    if kind == "radar":
        assert checks[SLANT]["status"] == "PASS", checks[SLANT]
    m = checks[ORBIT]["measured"]
    assert m["direction_implied_by_heading"] == "ASCENDING" and m["source_pass_direction"]


def test_orbit_direction_flipped_fails(case, tmp_path):
    """ORBIT_DIRECTION ASC -> DESC fails the direction check."""
    _, checks = run(
        case, tmp_path, stack_edit(lambda f: f.attrs.update(ORBIT_DIRECTION="DESCENDING"))
    )
    c = checks[ORBIT]
    assert c["status"] == "FAIL" and "implies ASCENDING" in c["detail"]
    assert "the source recorded ASCENDING" in c["detail"]


def test_heading_of_the_other_pass_fails_even_if_the_attribute_agrees(case, tmp_path):
    """HEADING and ORBIT_DIRECTION both flipped: the manifest's pass direction still disagrees."""

    def edit(f):
        f.attrs["ORBIT_DIRECTION"] = "DESCENDING"
        f.attrs["HEADING"] = str(-166.0)

    _, checks = run(case, tmp_path, stack_edit(edit))
    c = checks[ORBIT]
    assert c["status"] == "FAIL" and c["detail"] == "the source recorded ASCENDING in the manifest"
    assert c["measured"]["direction_implied_by_heading"] == "DESCENDING"


@pytest.mark.parametrize(
    ("heading", "word", "status"),
    [
        (-12.0, "ASCENDING", "PASS"),
        (12.0, "ASCENDING", "PASS"),
        (-168.0, "DESCENDING", "PASS"),
        (168.0, "DESCENDING", "PASS"),
        (-168.0, "ASCENDING", "FAIL"),
        (-12.0, "DESCENDING", "FAIL"),
        (-100.0, "DESCENDING", "WARN"),  # 80 degrees from the north-south axis
        (85.0, "ASCENDING", "WARN"),
    ],
)
def test_orbit_direction_rule(case, tmp_path, heading, word, status):
    """|HEADING| < 90 is ascending (velocity heads north), > 90 descending; > 45 off-axis WARNs."""

    def edit(f):
        f.attrs["ORBIT_DIRECTION"] = word
        f.attrs["HEADING"] = str(heading)

    def manifest(kind, man):
        man["extras"]["acquisition"]["pass_direction"] = word

    _, checks = run(case, tmp_path, stack_edit(edit), manifest)
    assert checks[ORBIT]["status"] == status, checks[ORBIT]


def test_orbit_direction_missing_or_unknown(case, tmp_path):
    _, checks = run(case, tmp_path, stack_edit(lambda f: f.attrs.__delitem__("ORBIT_DIRECTION")))
    assert checks[ORBIT]["status"] == "WARN"
    _, checks = run(
        case, tmp_path / "b", stack_edit(lambda f: f.attrs.update(ORBIT_DIRECTION="UP"))
    )
    assert checks[ORBIT]["status"] == "FAIL"


# --------------------------------------------------------------------------- independent Bperp
def set_bperp(fn):
    def edit(f):
        f["bperp"][:] = fn(f["bperp"][:])

    return stack_edit(edit)


def test_bperp_sign_flip_fails(case, tmp_path):
    """Closure holds for -b, so only a recomputation sees it."""
    _, checks = run(case, tmp_path, set_bperp(lambda b: -b))
    c = checks[BPERP]
    assert c["status"] == "FAIL" and "opposite sign" in c["detail"]
    assert c["measured"]["slope_stored_on_recomputed"] == pytest.approx(-1.0, abs=0.01)
    assert checks["meta.bperp_closure"]["status"] == "PASS"  # closure alone cannot see it


@pytest.mark.parametrize("factor", [0.5, 2.0, 0.9])
def test_bperp_scale_error_fails(case, tmp_path, factor):
    _, checks = run(case, tmp_path, set_bperp(lambda b: b * factor))
    c = checks[BPERP]
    assert c["status"] == "FAIL", c
    assert c["measured"]["slope_stored_on_recomputed"] == pytest.approx(factor, abs=0.01)
    assert checks["meta.bperp_closure"]["status"] == "PASS"


def test_bperp_slope_criterion_alone_catches_a_scale_error(case, tmp_path, monkeypatch):
    monkeypatch.setattr(val, "BPERP_ABS_TOL", 1e9)  # the difference criterion cannot fire
    _, checks = run(case, tmp_path, set_bperp(lambda b: b * 0.9))
    assert checks[BPERP]["status"] == "FAIL" and "scaled by" in checks[BPERP]["detail"]


def test_bperp_difference_criterion_alone_catches_a_scale_error(case, tmp_path, monkeypatch):
    monkeypatch.setattr(val, "BPERP_SLOPE_TOL", 1e9)  # the slope criterion cannot fire
    _, checks = run(case, tmp_path, set_bperp(lambda b: b * 0.9))
    assert checks[BPERP]["status"] == "FAIL"
    monkeypatch.setattr(val, "BPERP_SLOPE_TOL", 0.01)
    kind = case[0]
    _, checks = run(
        case, tmp_path / "ok", set_bperp(lambda b: b * (1.005 if kind == "radar" else 1.0002))
    )
    assert checks[BPERP]["status"] == "PASS"


def test_bperp_small_difference_passes(case, tmp_path):
    """ISCE2: 0.5 % (a point instead of ISCE's burst mean) is inside the tolerance, 3 % is not.

    OPERA is computed at the same point as the independent value, so 1 % is a failure there and
    only millimetre differences pass.
    """
    kind = case[0]
    _, checks = run(case, tmp_path, set_bperp(lambda b: b * 1.005))
    assert checks[BPERP]["status"] == ("PASS" if kind == "radar" else "FAIL")
    _, checks = run(case, tmp_path / "three", set_bperp(lambda b: b * 0.97))
    assert checks[BPERP]["status"] == "FAIL", checks[BPERP]
    _, checks = run(case, tmp_path / "tiny", set_bperp(lambda b: b * 1.0002))
    assert checks[BPERP]["status"] == "PASS"


def test_bperp_tolerances_are_documented_constants():
    assert (val.BPERP_SLOPE_TOL, val.BPERP_ABS_TOL, val.BPERP_REL_TOL) == (0.01, 3.0, 0.05)
    assert (val.BPERP_ISCE2_REL_TOL, val.BPERP_OPERA_ABS_TOL) == (0.01, 0.02)
    assert not hasattr(val, "BPERP_OPERA_REL_TOL")
    assert val.BPERP_SAMPLE_PAIRS == 10


def test_bperp_zero_stack_is_not_a_pass(case, tmp_path):
    _, checks = run(case, tmp_path, set_bperp(lambda b: b * 0.0))
    assert checks[BPERP]["status"] == "FAIL"


def test_bperp_without_orbit_source_warns(case, tmp_path):
    def manifest(kind, man):
        ex = man["extras"]
        if kind == "radar":
            ex["isce2"].pop("isce_dir")
            ex["isce2"].pop("meta_file")
        else:
            ex["opera"]["cslc_files"] = {}

    _, checks = run(case, tmp_path, manifest=manifest)
    assert checks[BPERP]["status"] == "WARN" and "unverified" in checks[BPERP]["detail"]


def test_bperp_missing_secondary_xml_warns(case, tmp_path):
    kind, syn, work = _corrupt(case, tmp_path)
    if kind != "radar":
        pytest.skip("ISCE2 only")
    man = json.loads((work / "metadata_manifest.json").read_text())
    isce_dir = man["extras"]["isce2"]["isce_dir"]
    import shutil
    from pathlib import Path

    shutil.copytree(isce_dir, tmp_path / "stack2")
    for xml in (tmp_path / "stack2" / "secondarys").glob("*/IW2.xml"):
        xml.unlink()
    man["extras"]["isce2"]["isce_dir"] = str(tmp_path / "stack2")
    man["extras"]["isce2"]["meta_file"] = str(Path(tmp_path / "stack2" / "reference" / "IW2.xml"))
    (work / "metadata_manifest.json").write_text(json.dumps(man))
    c = _by_name(val.validate(syn.work_dir, work))[BPERP]
    assert c["status"] == "WARN" and "secondarys" in c["detail"]


# --------------------------------------------------------------------------- ISCE2 slant range
def consistent_range(near_shift=0.0, dr_scale=1.0):
    """STARTING_RANGE / RANGE_PIXEL_SIZE and the slantRange layer all rewritten consistently."""

    def edit(kind, work):
        from mintpy.utils import utils0

        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            near = float(f.attrs["STARTING_RANGE"]) + near_shift
            dr = float(f.attrs["RANGE_PIXEL_SIZE"]) * dr_scale
            f.attrs["STARTING_RANGE"] = str(near)
            f.attrs["RANGE_PIXEL_SIZE"] = str(dr)
        with h5py.File(work / "inputs" / "geometryRadar.h5", "r+") as f:
            f.attrs["STARTING_RANGE"] = str(near)
            f.attrs["RANGE_PIXEL_SIZE"] = str(dr)
            atr = {
                "STARTING_RANGE": near,
                "RANGE_PIXEL_SIZE": dr,
                "LENGTH": f["height"].shape[0],
                "WIDTH": f["height"].shape[1],
            }
            f["slantRangeDistance"][:] = utils0.range_distance(atr, 2, print_msg=False)

    return edit


def test_consistent_wrong_starting_range_fails_only_the_source_check(case, tmp_path):
    """STARTING_RANGE -6290 m written into attribute and dataset passes meta.slant_range only."""
    kind, syn, work = _corrupt(case, tmp_path)
    if kind != "radar":
        pytest.skip("ISCE2 only")
    consistent_range(near_shift=-6290.0)(kind, work)
    checks = _by_name(val.validate(syn.work_dir, work))
    assert (
        checks["meta.slant_range"]["status"] == "PASS"
    )  # the self-consistency check cannot see it
    c = checks[SLANT]
    assert c["status"] == "FAIL"
    assert c["measured"]["diff_STARTING_RANGE_m"] == pytest.approx(6290.0, abs=1e-3)
    assert c["measured"]["diff_RANGE_PIXEL_SIZE_m"] == pytest.approx(0.0, abs=1e-9)


def test_consistent_wrong_range_pixel_size_fails(case, tmp_path):
    """RANGE_PIXEL_SIZE 2.3296 (looks ignored) instead of 2.3296 x RLOOKS, consistently."""
    kind, syn, work = _corrupt(case, tmp_path)
    if kind != "radar":
        pytest.skip("ISCE2 only")
    sx = syn.strides[1]
    consistent_range(dr_scale=1.0 / sx)(kind, work)
    checks = _by_name(val.validate(syn.work_dir, work))
    assert checks["meta.slant_range"]["status"] == "PASS"
    assert checks[SLANT]["status"] == "FAIL"
    assert checks[SLANT]["measured"]["RANGE_PIXEL_SIZE"] == pytest.approx(2.329562, rel=1e-9)


def test_starting_range_must_include_the_stride_centre(case, tmp_path):
    """No stride-centre term: off by RLOOKS // 2 full-resolution pixels.

    The crop offset ``x0`` of the formula is 0 in the synthetic stack and in the real ISCE2
    stack (``crop offset x0 0`` in the validation record), so this test does not exercise it;
    that the term is needed when ``x0`` is not 0 is not tested here.
    """
    kind, syn, work = _corrupt(case, tmp_path)
    if kind != "radar":
        pytest.skip("ISCE2 only")
    sx = syn.strides[1]
    consistent_range(near_shift=-(sx // 2) * 2.329562)(kind, work)
    assert _by_name(val.validate(syn.work_dir, work))[SLANT]["status"] == "FAIL"


def test_attribute_only_error_fails_both_slant_checks(case, tmp_path):
    kind, syn, work = _corrupt(case, tmp_path)
    if kind != "radar":
        pytest.skip("ISCE2 only")
    with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
        f.attrs["STARTING_RANGE"] = str(float(f.attrs["STARTING_RANGE"]) - 6290.0)
    checks = _by_name(val.validate(syn.work_dir, work))
    assert checks["meta.slant_range"]["status"] == "FAIL"
    assert checks[SLANT]["status"] == "FAIL"


def test_slant_source_without_xml_warns(case, tmp_path):
    kind, syn, work = _corrupt(case, tmp_path)
    if kind != "radar":
        pytest.skip("ISCE2 only")
    mp = work / "metadata_manifest.json"
    man = json.loads(mp.read_text())
    man["extras"]["isce2"].pop("meta_file")
    man["extras"]["isce2"]["isce_dir"] = str(tmp_path / "nowhere")
    mp.write_text(json.dumps(man))
    c = _by_name(val.validate(syn.work_dir, work))[SLANT]
    assert c["status"] == "WARN" and "unverified" in c["detail"]


def test_slant_source_is_not_applicable_on_geocoded_stacks(case, tmp_path):
    kind, checks = run(case, tmp_path)
    assert (checks[SLANT]["status"] == "N/A") is (kind == "geo")


def test_xml_properties_are_read_independently_of_the_loader_reader(case, tmp_path):
    from dolphin2mintpy.sources.isce_xml import read_isce_xml_orbit, read_range_geometry

    kind, syn, work = _corrupt(case, tmp_path)
    if kind != "radar":
        pytest.skip("ISCE2 only")
    man = json.loads((work / "metadata_manifest.json").read_text())
    xml = man["extras"]["isce2"]["meta_file"]
    sr0, dr = read_range_geometry(xml)
    x0, sx = syn.src_offset[0], syn.strides[1]
    assert sr0 + (x0 + sx // 2) * dr == pytest.approx(846508.196, abs=1e-6)
    orbit = read_isce_xml_orbit(xml)
    assert orbit.position.shape == (12, 3) and np.all(np.diff(orbit.time) > 0)


# --------------------------------------------------------------------------- slant range layer
REREAD_SLANT = "geometry.source_reread.slantRangeDistance"


def _slant_shift(delta, rows=None):
    def edit(kind, work):
        if kind != "radar":
            return
        with h5py.File(work / "inputs" / "geometryRadar.h5", "r+") as f:
            a = f["slantRangeDistance"][:]
            a[rows if rows is not None else slice(None)] += np.float32(delta)
            f["slantRangeDistance"][:] = a

    return edit


def test_radar_slant_layer_is_compared_with_the_xml(case, tmp_path):
    kind, checks = run(case, tmp_path)
    c = checks[REREAD_SLANT]
    if kind == "radar":
        assert c["status"] == "PASS", c
        assert c["measured"]["max_abs_diff"] <= 0.07  # float32 step at this range
    else:
        assert c["status"] in ("PASS", "WARN", "FAIL")  # the geocoded orbit recompute


@pytest.mark.parametrize("delta", [0.2, -0.2])
def test_radar_slant_layer_error_far_below_a_pixel_fails(case, tmp_path, delta):
    """20 cm on the layer is a tenth of a range pixel (2.33 m x stride): both checks FAIL."""
    kind, checks = run(case, tmp_path, _slant_shift(delta))
    if kind == "radar":
        assert checks["meta.slant_range"]["status"] == "FAIL", checks["meta.slant_range"]
        assert checks[REREAD_SLANT]["status"] == "FAIL", checks[REREAD_SLANT]


def test_radar_slant_layer_error_on_a_single_row_block_fails(case, tmp_path):
    """A consistent shift of the layer only (attributes untouched) is found by the XML re-read."""
    kind, checks = run(case, tmp_path, _slant_shift(0.5, rows=slice(0, 2)))
    if kind == "radar":
        assert checks["meta.slant_range"]["status"] == "FAIL"


def test_radar_slant_tolerance_is_centimetres_not_a_pixel():
    assert val.SLANT_RADAR_TOL_M <= 0.05
    # float32 floor: one step of the stored layer at 900 km
    assert val._slant_range_tol(9.0e5) == pytest.approx(0.0625, abs=1e-9)
    assert val._slant_range_tol(1.0e3) == val.SLANT_RADAR_TOL_M


# --------------------------------------------------------------------------- CENTER_LINE_UTC
CLU = "meta.center_line_utc"


def _clu_edit(delta):
    def edit(f):
        f.attrs["CENTER_LINE_UTC"] = str(float(f.attrs["CENTER_LINE_UTC"]) + delta)

    return stack_edit(edit)


def test_clean_center_line_utc_passes(case, tmp_path):
    _, checks = run(case, tmp_path)
    c = checks[CLU]
    assert c["status"] == "PASS", c
    assert abs(c["measured"]["diff_s"]) <= _clu_tol(case)


def _clu_tol(case):
    return (
        val.CENTER_LINE_UTC_TOL_ISCE2_S if case[0] == "radar" else val.CENTER_LINE_UTC_TOL_OPERA_S
    )


@pytest.mark.parametrize("delta", [3600.0, -3600.0, 12 * 3600.0, 10.0, 2.0, -1.55])
def test_center_line_utc_offset_fails(case, tmp_path, delta):
    """+-1 h, +12 h, +10 s, +2 s and the start of the interval (1.55 s early) all fail."""
    _, checks = run(case, tmp_path, _clu_edit(delta))
    c = checks[CLU]
    assert c["status"] == "FAIL", c
    assert c["measured"]["diff_s"] == pytest.approx(delta, abs=3.0) or abs(delta) >= 43200


def test_center_line_utc_within_tolerance_passes(case, tmp_path):
    _, checks = run(case, tmp_path, _clu_edit(0.4))
    assert checks[CLU]["status"] == "PASS"


def test_center_line_utc_tolerances_are_documented_constants():
    assert (val.CENTER_LINE_UTC_TOL_ISCE2_S, val.CENTER_LINE_UTC_TOL_OPERA_S) == (1.2, 0.5)


def test_center_line_utc_wraps_at_midnight(case, tmp_path):
    """A stored value one day away from the source time of day is the same time of day."""
    _, checks = run(case, tmp_path, _clu_edit(86400.0))
    assert checks[CLU]["status"] == "PASS"


def test_center_line_utc_without_source_warns(case, tmp_path):
    def manifest(kind, man):
        ex = man["extras"]
        ex.pop("opera", None)
        iw = ex.get("isce2") or {}
        iw["meta_file"] = "/nonexistent/IW2.xml"
        iw["isce_dir"] = "/nonexistent"
        ex.get("loader", {}).get("inputs", {}).pop("--meta-file", None)
        for fld in man.get("fields", {}).values():
            if isinstance(fld, dict) and "read_isce_xml_metadata" in str(fld.get("detail", "")):
                fld["detail"] = "x"

    _, checks = run(case, tmp_path, _clu_edit(3600.0), manifest=manifest)
    assert checks[CLU]["status"] == "WARN"
