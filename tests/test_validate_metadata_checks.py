"""validate: metadata checks that change MintPy results, N/A status, centre incidence, links."""

import json
import os
import shutil

import h5py
import numpy as np
import pytest
import synth
from test_validate import build_mintpy_dir

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import report_html  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402


@pytest.fixture(scope="module", params=["radar", "geo"])
def good(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    syn, work = build_mintpy_dir(root, request.param)
    return request.param, syn, work


def _copy(good, tmp_path):
    kind, syn, work = good
    dst = tmp_path / "mintpy"
    shutil.copytree(work, dst)
    return kind, syn, dst


def _by(report):
    return {c["name"]: c for c in report["checks"]}


def _set_attr(work, name, value, geometry=False):
    path = work / "inputs" / ("geometryGeo.h5" if geometry else "ifgramStack.h5")
    with h5py.File(path, "r+") as f:
        if value is None:
            del f.attrs[name]
        else:
            f.attrs[name] = value


def _attr(work, name):
    with h5py.File(work / "inputs" / "ifgramStack.h5") as f:
        v = f.attrs[name]
    return v.decode() if isinstance(v, bytes) else str(v)


# ======================================================================================
# NCORRLOOKS
# ======================================================================================
def test_clean_stack_passes_every_new_check(good):
    kind, syn, work = good
    by = _by(val.validate(syn.work_dir, work))
    for name in ("meta.ncorrlooks", "meta.looks", "meta.platform"):
        assert by[name]["status"] == "PASS", by[name]
    if kind == "radar":
        assert by["geometry.latlon_complete"]["status"] == "PASS"
        assert by["geo.corner_ref"]["status"] == "N/A"
    else:
        assert by["geo.corner_ref"]["status"] == "PASS"
        assert by["geometry.latlon_complete"]["status"] == "N/A"  # radar layers only


def test_ncorrlooks_recomputed_from_the_dolphin_config(good, tmp_path):
    kind, syn, work = _copy(good, tmp_path)
    c = _by(val.validate(syn.work_dir, work))["meta.ncorrlooks"]
    assert c["status"] == "PASS"
    assert c["measured"]["recomputed"] == pytest.approx(c["measured"]["NCORRLOOKS"], rel=1e-6)
    assert "recomputed" in c["detail"]


@pytest.mark.parametrize(
    "change, text",
    [
        ("missing", "missing"),
        ("one", "above 1"),
        ("nan", "above 1"),
        ("times10", "manifest recorded"),
        ("times1_01", "manifest recorded"),
    ],
)
def test_ncorrlooks_faults_fail(good, tmp_path, change, text):
    kind, syn, work = _copy(good, tmp_path)
    value = float(_attr(work, "NCORRLOOKS"))
    new = {
        "missing": None,
        "one": 1.0,
        "nan": float("nan"),
        "times10": value * 10,
        "times1_01": value * 1.01,
    }[change]
    _set_attr(work, "NCORRLOOKS", new)
    c = _by(val.validate(syn.work_dir, work))["meta.ncorrlooks"]
    assert c["status"] == "FAIL" and text in c["detail"], c


def test_ncorrlooks_consistent_with_manifest_but_not_with_the_config_fails(good, tmp_path):
    """A wrong value written into both the stack and the manifest is caught by the derivation."""
    kind, syn, work = _copy(good, tmp_path)
    new = float(_attr(work, "NCORRLOOKS")) * 1.5
    _set_attr(work, "NCORRLOOKS", new)
    mp = work / "metadata_manifest.json"
    man = json.loads(mp.read_text())
    man["fields"]["NCORRLOOKS"]["value"] = new
    mp.write_text(json.dumps(man))
    c = _by(val.validate(syn.work_dir, work))["meta.ncorrlooks"]
    assert c["status"] == "FAIL" and "formula" in c["detail"], c


def test_ncorrlooks_user_override_is_accepted_when_the_manifest_says_so(good, tmp_path):
    kind, syn, work = _copy(good, tmp_path)
    _set_attr(work, "NCORRLOOKS", 6.5)
    mp = work / "metadata_manifest.json"
    man = json.loads(mp.read_text())
    man["fields"]["NCORRLOOKS"].update(value=6.5, source="user")
    mp.write_text(json.dumps(man))
    c = _by(val.validate(syn.work_dir, work))["meta.ncorrlooks"]
    assert c["status"] == "PASS" and "user override" in c["detail"]


def test_ncorrlooks_without_manifest_is_a_warning_when_it_cannot_be_recomputed(good, tmp_path):
    kind, syn, work = _copy(good, tmp_path)
    (work / "metadata_manifest.json").unlink()
    c = _by(val.validate(syn.work_dir, work))["meta.ncorrlooks"]
    if kind == "geo":
        assert c["status"] == "PASS"  # the OPERA formula needs only the stack attributes
    else:
        assert c["status"] == "WARN" and "plausibility" in c["detail"]


def test_ncorrlooks_fallback_formula_without_half_window(tmp_path_factory):
    """No half_window in the Dolphin config: the stride formula the loader uses."""
    root = tmp_path_factory.mktemp("nohw")
    syn, work = build_mintpy_dir(root, "geo")
    cfg = syn.work_dir / "dolphin_config.yaml"
    import yaml

    data = yaml.safe_load(cfg.read_text())
    data["phase_linking"].pop("half_window")
    cfg.write_text(yaml.safe_dump(data))
    c = _by(val.validate(syn.work_dir, work))["meta.ncorrlooks"]
    assert c["status"] == "FAIL"  # the fixture holds the half_window value
    assert "stride formula" in c["detail"]


# ======================================================================================
# ALOOKS / RLOOKS
# ======================================================================================
@pytest.mark.parametrize("which", ["ALOOKS", "RLOOKS"])
@pytest.mark.parametrize("change", ["missing", "one", "wrong"])
def test_looks_must_equal_the_strides(good, tmp_path, which, change):
    kind, syn, work = _copy(good, tmp_path)
    stride = dict(zip(("ALOOKS", "RLOOKS"), syn.strides))[which]
    new = {"missing": None, "one": 1 if stride != 1 else 2, "wrong": stride + 2}[change]
    _set_attr(work, which, new)
    c = _by(val.validate(syn.work_dir, work))["meta.looks"]
    assert c["status"] == "FAIL" and which in c["detail"], c


def test_looks_pass_on_the_clean_stack(good):
    kind, syn, work = good
    c = _by(val.validate(syn.work_dir, work))["meta.looks"]
    assert c["status"] == "PASS"
    assert c["measured"] == {"ALOOKS": syn.strides[0], "RLOOKS": syn.strides[1]}


# ======================================================================================
# PLATFORM
# ======================================================================================
@pytest.mark.parametrize(
    "value, status",
    [
        ("sen", "PASS"),
        ("S1A", "PASS"),
        ("Sentinel-1", "PASS"),
        ("Envisat", "FAIL"),  # known to MintPy, but not Sentinel-1: opens the LOD correction
        ("ERS", "FAIL"),
        ("Nonsense", "FAIL"),
        (None, "FAIL"),
    ],
)
def test_platform_check(good, tmp_path, value, status):
    kind, syn, work = _copy(good, tmp_path)
    _set_attr(work, "PLATFORM", value)
    c = _by(val.validate(syn.work_dir, work))["meta.platform"]
    if value in ("S1A", "Sentinel-1"):
        # the manifest recorded "sen": a changed spelling is reported as a difference
        assert c["status"] == "FAIL" and "manifest recorded" in c["detail"]
    else:
        assert c["status"] == status, c


def test_platform_not_in_sensor_table_message(good, tmp_path):
    kind, syn, work = _copy(good, tmp_path)
    _set_attr(work, "PLATFORM", "Nonsense")
    c = _by(val.validate(syn.work_dir, work))["meta.platform"]
    assert "not in MintPy's sensor table" in c["detail"]


# ======================================================================================
# radar latitude / longitude
# ======================================================================================
def _zero_block(work, name, rows, cols):
    with h5py.File(work / "inputs" / "geometryRadar.h5", "r+") as f:
        f[name][rows, cols] = 0.0


def test_latlon_zero_block_on_phase_is_a_fail(tmp_path, good):
    kind, syn, work = _copy(good, tmp_path)
    if kind != "radar":
        pytest.skip("radar only")
    _zero_block(work, "longitude", slice(4, 8), slice(2, 5))
    c = _by(val.validate(syn.work_dir, work))["geometry.latlon_complete"]
    assert c["status"] == "FAIL"
    assert c["measured"]["bad_pixels"] == 12
    assert c["measured"]["finite_nonzero_fraction"] < 1.0
    assert c["measured"]["bad_pixels_on_valid_phase"] > 0


def test_latlon_nan_is_a_fail_and_the_sample_would_miss_a_small_block(tmp_path, good):
    kind, syn, work = _copy(good, tmp_path)
    if kind != "radar":
        pytest.skip("radar only")
    with h5py.File(work / "inputs" / "geometryRadar.h5", "r+") as f:
        f["latitude"][10, 5] = np.nan
    c = _by(val.validate(syn.work_dir, work))["geometry.latlon_complete"]
    assert c["status"] == "FAIL" and c["measured"]["bad_pixels"] == 1


def test_latlon_zeros_outside_the_phase_footprint_are_a_warning(tmp_path, good):
    kind, syn, work = _copy(good, tmp_path)
    if kind != "radar":
        pytest.skip("radar only")
    # the synthetic footprint edge: first column and last row have no phase in any pair
    _zero_block(work, "latitude", slice(None), slice(0, 1))
    c = _by(val.validate(syn.work_dir, work))["geometry.latlon_complete"]
    assert c["status"] == "WARN" and "outside the phase" in c["detail"]


# ======================================================================================
# corners
# ======================================================================================
def test_corner_ref_in_degrees_fails(good, tmp_path):
    kind, syn, work = _copy(good, tmp_path)
    if kind != "geo":
        pytest.skip("geocoded only")
    for i, (lat, lon) in enumerate([(36.3, -120.5)] * 4, start=1):
        _set_attr(work, f"LAT_REF{i}", lat)
        _set_attr(work, f"LON_REF{i}", lon)
    c = _by(val.validate(syn.work_dir, work))["geo.corner_ref"]
    assert c["status"] == "FAIL" and "grid corner" in c["detail"]


def test_corner_ref_missing_or_swapped_fails(good, tmp_path):
    kind, syn, work = _copy(good, tmp_path)
    if kind != "geo":
        pytest.skip("geocoded only")
    a, b = _attr(work, "LAT_REF1"), _attr(work, "LAT_REF3")
    _set_attr(work, "LAT_REF1", float(b))
    _set_attr(work, "LAT_REF3", float(a))
    assert _by(val.validate(syn.work_dir, work))["geo.corner_ref"]["status"] == "FAIL"
    _set_attr(work, "LAT_REF2", None)
    c = _by(val.validate(syn.work_dir, work))["geo.corner_ref"]
    assert c["status"] == "FAIL" and "missing" in c["detail"]


# ======================================================================================
# N/A status
# ======================================================================================
def test_not_applicable_is_its_own_status(good):
    kind, syn, work = good
    rep = val.validate(syn.work_dir, work)
    s = rep["summary"]
    na = [c for c in rep["checks"] if c["status"] == "N/A"]
    if kind == "radar":  # the geocoded checks do not apply to a radar stack
        assert {c["name"] for c in na} >= {"geo.x_first_y_first", "geo.epsg_utm_zone"}
    assert s["n_na"] == len(na)
    assert s["n_pass"] == sum(c["status"] == "PASS" for c in rep["checks"])
    assert s["n_pass"] + s["n_warn"] + s["n_fail"] + s["n_info"] + s["n_na"] == len(rep["checks"])
    assert all(c["measured"] != "not applicable" for c in rep["checks"])
    assert s["status"] == "PASS" and s["exit_code"] == 0
    assert val._na("geo.x", "radar-coordinate stack")["status"] == val.NA == "N/A"


def test_not_applicable_in_the_text_report_and_json(good, tmp_path):
    kind, syn, work = good
    if kind != "radar":
        pytest.skip("a geocoded stack has no N/A record")
    out = tmp_path / "r.json"
    rep = val.validate(syn.work_dir, work, report_path=out)
    text = val.format_report(rep)
    assert f"N/A {rep['summary']['n_na']})" in text
    assert "[N/A ]" in text and "not applicable:" in text
    saved = json.loads(out.read_text())
    assert saved["summary"]["n_na"] == rep["summary"]["n_na"]
    assert {c["status"] for c in saved["checks"]} >= {"PASS", "N/A"}


def test_not_applicable_in_the_html_report_and_tables(good):
    kind, syn, work = good
    if kind != "radar":
        pytest.skip("a geocoded stack has no N/A record")
    rep = val.validate(syn.work_dir, work)
    n_na = rep["summary"]["n_na"]
    html = report_html.render_html(rep, None, logo=False)
    assert f'<div class="count na"><b>{n_na}</b>N/A</div>' in html
    assert 'class="st NA">N/A<' in html
    assert report_html.report_summary(rep).endswith(f"N/A {n_na}")
    rows = report_html.report_rows(rep)
    statuses = [r[1] for r in rows]
    assert statuses.index("N/A") > statuses.index("PASS")  # N/A sorts after PASS
    assert report_html._ORDER["N/A"] > report_html._ORDER["PASS"]


def test_tui_colours_not_applicable_like_info():
    pytest.importorskip("textual")
    from dolphin2mintpy.tui.widgets import STATUS_COLOUR

    assert STATUS_COLOUR["N/A"] == STATUS_COLOUR["INFO"]


# ======================================================================================
# centre incidence angle
# ======================================================================================
def test_centre_incidence_helper():
    inc = np.full((5, 7), 30.0)
    inc[2, 3] = 41.0
    assert val._centre_incidence(inc) == (41.0, "pixel [2, 3]")
    inc[2, 3] = 0.0
    value, how = val._centre_incidence(inc)
    assert value == pytest.approx(30.0) and "centre pixel invalid" in how
    assert val._centre_incidence(np.zeros((3, 3)))[0] is None


def test_centre_incidence_is_compared_not_the_scene_mean(good, tmp_path):
    """A sloped incidence field: the centre pixel and the mean differ by more than 0.5 degree."""
    kind, syn, work = _copy(good, tmp_path)
    path = work / "inputs" / ("geometryGeo.h5" if kind == "geo" else "geometryRadar.h5")
    with h5py.File(path, "r+") as f:
        inc = f["incidenceAngle"][:]
        length, width = inc.shape
        ramp = 30.0 + 0.0 * inc
        ramp += np.linspace(0, 12, width)[None, :] ** 1.0
        ramp[:, width // 2 :] += 6.0  # centre sits at the step: centre != mean
        f["incidenceAngle"][:] = ramp.astype(inc.dtype)
        centre = float(ramp[length // 2, width // 2])
        mean = float(ramp.mean())
    assert abs(centre - mean) > 0.5
    _set_attr(work, "CENTER_INCIDENCE_ANGLE", centre)
    by = _by(val.validate(syn.work_dir, work))
    assert by["meta.center_incidence_angle"]["status"] == "PASS"
    assert by["meta.center_incidence_angle"]["measured"]["geometry_centre"] == pytest.approx(centre)
    info = by["info.incidence_mean"]
    assert info["status"] == "INFO"
    assert info["measured"]["geometry_mean"] == pytest.approx(mean, abs=1e-4)
    # an attribute equal to the scene mean fails
    _set_attr(work, "CENTER_INCIDENCE_ANGLE", mean)
    assert _by(val.validate(syn.work_dir, work))["meta.center_incidence_angle"]["status"] == "FAIL"


def test_centre_incidence_falls_back_to_the_mean_when_the_centre_is_invalid(good, tmp_path):
    kind, syn, work = _copy(good, tmp_path)
    path = work / "inputs" / ("geometryGeo.h5" if kind == "geo" else "geometryRadar.h5")
    with h5py.File(path, "r+") as f:
        inc = f["incidenceAngle"][:]
        length, width = inc.shape
        f["incidenceAngle"][length // 2, width // 2] = 0.0
        inc[length // 2, width // 2] = 0.0
        valid = np.isfinite(inc) & (inc != 0)
        mean = float(inc[valid].mean())
    _set_attr(work, "CENTER_INCIDENCE_ANGLE", mean)
    c = _by(val.validate(syn.work_dir, work))["meta.center_incidence_angle"]
    assert c["status"] == "PASS" and "invalid" in c["detail"]


# ======================================================================================
# source sample index: MintPy readfile starts at int(step / 2)
# ======================================================================================
class _Ctx:
    attrs: dict = {}


def test_isce_sample_index_adds_the_half_step_for_looked_geometry():
    inp = {
        "geometry_extension": ".rdr",
        "geometry_box_x0y0x1y1": [10, 20, 40, 50],
        "geometry_xstep_ystep": [3, 3],
    }
    rows = cols = np.array([0, 1, 2])
    yy, xx, note = val._isce_sample_index(_Ctx, inp, rows, cols)
    assert yy.tolist() == [21, 24, 27] and xx.tolist() == [11, 14, 17]
    assert "step//2" in note


def test_isce_sample_index_matches_mintpy_readfile(tmp_path):
    from mintpy.utils import readfile

    length, width = 40, 50
    arr = (np.arange(length * width, dtype=np.float32)).reshape(length, width)
    path = tmp_path / "hgt.rdr"
    synth._write_isce_binary(path, [arr], "GDT_Float32")
    box, step = (4, 6, 40, 36), (3, 5)  # x0, y0, x1, y1; (xstep, ystep)
    data = readfile.read(
        str(path), datasetName="height", box=box, xstep=step[0], ystep=step[1], print_msg=False
    )[0]
    inp = {
        "geometry_extension": ".rdr",
        "geometry_box_x0y0x1y1": list(box),
        "geometry_xstep_ystep": list(step),
    }
    rows, cols = np.mgrid[0 : data.shape[0], 0 : data.shape[1]]
    yy, xx, _ = val._isce_sample_index(_Ctx, inp, rows.ravel(), cols.ravel())
    np.testing.assert_array_equal(arr[yy, xx], data.ravel())


def test_isce_sample_index_full_resolution_branch_is_unchanged():
    inp = {
        "geometry_extension": ".rdr.full",
        "strides_yx": [3, 9],
        "src_offset_x0y0": [6, 9],
    }
    rows, cols = np.array([0, 2]), np.array([0, 1])
    yy, xx, _ = val._isce_sample_index(_Ctx, inp, rows, cols)
    assert yy.tolist() == [9 + 1, 9 + 1 + 6] and xx.tolist() == [6 + 4, 6 + 4 + 9]


# ======================================================================================
# azimuth angles wrap at 360 degrees
# ======================================================================================
def test_source_reread_azimuth_uses_the_wrapped_difference(tmp_path):
    root = tmp_path / "geo"
    syn, work = build_mintpy_dir(root, "geo")
    ok = _by(val.validate(syn.work_dir, work))["geometry.source_reread.azimuthAngle"]
    assert ok["status"] == "PASS"
    with h5py.File(work / "inputs" / "geometryGeo.h5", "r+") as f:
        az = f["azimuthAngle"][:].astype(np.float64)
        valid = az != 0
        az[valid] = az[valid] - 360.0  # the same direction written on the other branch
        f["azimuthAngle"][:] = az.astype(np.float32)
    c = _by(val.validate(syn.work_dir, work))["geometry.source_reread.azimuthAngle"]
    assert c["status"] == "PASS", c
    assert c["measured"]["max_abs_diff"] < 1e-3


def test_azimuth_not_equal_incidence_uses_wrapped_difference(good):
    kind, syn, work = good
    c = _by(val.validate(syn.work_dir, work))["geometry.azimuth_ne_incidence"]
    assert c["status"] == "PASS"


# ======================================================================================
# staging inputs/ for MintPy's check_loaded_dataset without symlink rights
# ======================================================================================
def _deny_symlink(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(os, "symlink", refuse)


def test_link_directory_prefers_a_symlink(tmp_path):
    target = tmp_path / "t"
    target.mkdir()
    (target / "a.h5").write_bytes(b"x")
    assert val._link_directory(target, tmp_path / "l") == "symlink"
    assert (tmp_path / "l" / "a.h5").read_bytes() == b"x"
    val._unlink_directory(tmp_path / "l", "symlink")
    assert not (tmp_path / "l").exists() and (target / "a.h5").exists()


def test_link_directory_falls_back_to_hard_links(tmp_path, monkeypatch):
    _deny_symlink(monkeypatch)
    target = tmp_path / "t"
    target.mkdir()
    (target / "a.h5").write_bytes(b"data")
    method = val._link_directory(target, tmp_path / "l")
    assert method == "hardlinks"
    assert os.path.samefile(target / "a.h5", tmp_path / "l" / "a.h5")
    val._unlink_directory(tmp_path / "l", method)
    assert not (tmp_path / "l").exists() and (target / "a.h5").read_bytes() == b"data"


def test_link_directory_never_copies_data(tmp_path, monkeypatch):
    _deny_symlink(monkeypatch)

    def refuse_link(*args, **kwargs):
        raise OSError("cross-device link")

    def refuse_copy(*args, **kwargs):
        raise AssertionError("file data must not be copied")

    monkeypatch.setattr(os, "link", refuse_link)
    monkeypatch.setattr(val.shutil, "copy2", refuse_copy)
    monkeypatch.setattr(val.shutil, "copyfile", refuse_copy)
    target = tmp_path / "t"
    target.mkdir()
    (target / "a.h5").write_bytes(b"data")
    assert val._link_directory(target, tmp_path / "l") is None
    assert not (tmp_path / "l").exists()  # nothing half-built is left behind
    assert (target / "a.h5").read_bytes() == b"data"


def test_check_loaded_dataset_with_a_hard_link_staging(good, tmp_path, monkeypatch):
    kind, syn, work = _copy(good, tmp_path)
    (work / "smallbaselineApp.cfg").unlink()
    before = sorted(p.name for p in work.rglob("*"))
    _deny_symlink(monkeypatch)
    c = _by(val.validate(syn.work_dir, work))["mintpy.check_loaded_dataset"]
    assert c["status"] == "PASS", c
    assert "hardlinks" in c["detail"]
    assert sorted(p.name for p in work.rglob("*")) == before  # nothing written, nothing left


def test_check_loaded_dataset_is_unverified_when_no_link_can_be_made(good, tmp_path, monkeypatch):
    kind, syn, work = _copy(good, tmp_path)
    (work / "smallbaselineApp.cfg").unlink()
    before = sorted(p.name for p in work.rglob("*"))
    _deny_symlink(monkeypatch)
    monkeypatch.setattr(os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError("no")))
    c = _by(val.validate(syn.work_dir, work))["mintpy.check_loaded_dataset"]
    assert c["status"] == "WARN" and "not copied" in c["detail"], c
    assert sorted(p.name for p in work.rglob("*")) == before


def test_check_loaded_dataset_survives_a_cleanup_permission_error(good, tmp_path, monkeypatch):
    kind, syn, work = _copy(good, tmp_path)
    (work / "smallbaselineApp.cfg").unlink()
    real = val.tempfile.TemporaryDirectory.cleanup

    def locked(self):
        raise PermissionError(13, "file in use")

    monkeypatch.setattr(val.tempfile.TemporaryDirectory, "cleanup", locked)
    try:
        c = _by(val.validate(syn.work_dir, work))["mintpy.check_loaded_dataset"]
        assert c["status"] == "PASS", c
    finally:
        monkeypatch.setattr(val.tempfile.TemporaryDirectory, "cleanup", real)


def test_check_loaded_dataset_cleans_the_temporary_directory(good, tmp_path, monkeypatch):
    kind, syn, work = _copy(good, tmp_path)
    (work / "smallbaselineApp.cfg").unlink()
    seen = []
    real = val._link_directory

    def spy(target, link):
        seen.append(link.parent)
        return real(target, link)

    monkeypatch.setattr(val, "_link_directory", spy)
    c = _by(val.validate(syn.work_dir, work))["mintpy.check_loaded_dataset"]
    assert c["status"] == "PASS" and seen and not seen[0].exists()
    assert (work / "inputs" / "ifgramStack.h5").exists()


# ======================================================================================
# stack identity unknown, tolerance, one row per check
# ======================================================================================
def test_static_identity_is_a_warning_when_the_stack_side_is_unknown(good, tmp_path):
    kind, syn, work = _copy(good, tmp_path)
    if kind != "geo":
        pytest.skip("OPERA only")
    c = _by(val.validate(syn.work_dir, work))["geometry.static_identity"]
    assert c["status"] == "PASS"
    _set_attr(work, "relative_orbit", None)
    c = _by(val.validate(syn.work_dir, work))["geometry.static_identity"]
    assert c["status"] == "WARN" and "track_number" in c["detail"] and "not compared" in c["detail"]
    manifest = json.loads((work / "metadata_manifest.json").read_text())
    del manifest["extras"]["opera"]["burst_id"]
    (work / "metadata_manifest.json").write_text(json.dumps(manifest))
    c = _by(val.validate(syn.work_dir, work))["geometry.static_identity"]
    assert c["status"] == "WARN" and "burst_id" in c["detail"]


@pytest.mark.parametrize("delta, status", [(5e-4, "PASS"), (1e-2, "FAIL")])
def test_center_incidence_angle_tolerance_is_a_thousandth_of_a_degree(
    good, tmp_path, delta, status
):
    kind, syn, work = _copy(good, tmp_path)
    _set_attr(work, "CENTER_INCIDENCE_ANGLE", float(_attr(work, "CENTER_INCIDENCE_ANGLE")) + delta)
    c = _by(val.validate(syn.work_dir, work))["meta.center_incidence_angle"]
    assert c["status"] == status, c
    assert val.INCIDENCE_TOL == 1e-3


def test_every_check_has_a_row_for_both_source_types(tmp_path):
    names = {}
    for kind in ("radar", "geo"):
        syn, work = build_mintpy_dir(tmp_path / kind, kind)
        names[kind] = [c["name"] for c in val.validate(syn.work_dir, work)["checks"]]
    assert names["radar"] == names["geo"]


def test_a_check_that_does_not_apply_says_why(good):
    kind, syn, work = good
    by = _by(val.validate(syn.work_dir, work))
    na = [c for c in by.values() if c["status"] == "N/A"]
    assert na and all(c["detail"] for c in na)
