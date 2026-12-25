"""validate: attribute values, baselines of every date, lost manifest, paths, missing layers."""

import json

import h5py
import numpy as np
import pytest
from test_validate import _by_name, _corrupt, build_mintpy_dir

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import validate as val  # noqa: E402


@pytest.fixture(scope="module", params=["radar", "geo"])
def good(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    syn, work = build_mintpy_dir(root, request.param)
    return request.param, syn, work


def _files(kind):
    return "ifgramStack.h5", "geometryGeo.h5" if kind == "geo" else "geometryRadar.h5"


def _set(work, name, key, value):
    with h5py.File(work / "inputs" / name, "r+") as f:
        if value is None:
            del f.attrs[key]
        else:
            f.attrs[key] = value


# --------------------------------------------------------------------------------------
# attribute values against the manifest
# --------------------------------------------------------------------------------------
VALUES = "meta.manifest_values"


def test_clean_stack_has_the_manifest_values(good):
    kind, syn, work = good
    c = _by_name(val.validate(syn.work_dir, work))[VALUES]
    assert c["status"] == "PASS", c


@pytest.mark.parametrize("key", ["D2M_VERSION", "PROCESSOR"])
@pytest.mark.parametrize("which", [0, 1], ids=["stack", "geometry"])
def test_deleted_attribute_fails(good, tmp_path, key, which):
    kind, syn, work = _corrupt(good, tmp_path)
    name = _files(kind)[which]
    _set(work, name, key, None)
    rep = val.validate(syn.work_dir, work)
    c = _by_name(rep)[VALUES]
    assert c["status"] == "FAIL" and key in c["detail"] and val.exit_code(rep) == 1, c


@pytest.mark.parametrize("which", [0, 1], ids=["stack", "geometry"])
def test_changed_attribute_fails(good, tmp_path, which):
    kind, syn, work = _corrupt(good, tmp_path)
    key = "RANGE_PIXEL_SIZE" if kind == "geo" else "STARTING_RANGE"
    name = _files(kind)[which]
    with h5py.File(work / "inputs" / name) as f:
        old = float(f.attrs[key])
    _set(work, name, key, str(old * 1.5))
    c = _by_name(val.validate(syn.work_dir, work))[VALUES]
    assert c["status"] == "FAIL" and key in c["detail"], c


def test_same_number_written_differently_passes(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    for name in _files(kind):
        _set(work, name, "ALOOKS", f"{float(syn.strides[0]):.3f}")
    c = _by_name(val.validate(syn.work_dir, work))[VALUES]
    assert c["status"] == "PASS", c


def test_attributes_written_by_mintpy_do_not_fail_the_values(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    for key, value in (("REF_Y", "5"), ("REF_LAT", "36.0"), ("mintpy.unwrapError.method", "x")):
        _set(work, "ifgramStack.h5", key, value)
    c = _by_name(val.validate(syn.work_dir, work))[VALUES]
    assert c["status"] == "PASS", c


def test_values_without_manifest_warn(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    (work / "metadata_manifest.json").unlink()
    c = _by_name(val.validate(syn.work_dir, work))[VALUES]
    assert c["status"] == "WARN" and "manifest" in c["detail"], c


# --------------------------------------------------------------------------------------
# independent Bperp of every date
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["radar", "geo"])
def test_bperp_error_on_dates_outside_ten_pairs_fails(tmp_path, kind):
    """500 m on the dates that 10 evenly spaced pairs never touch; the closure stays satisfied."""
    syn, work = build_mintpy_dir(tmp_path, kind, n_dates=30)
    c = _by_name(val.validate(syn.work_dir, work))["meta.bperp_independent"]
    assert c["status"] == "PASS", c
    with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
        pairs = [(a.decode(), b.decode()) for a, b in f["date"][:]]
        sample = np.unique(np.linspace(0, len(pairs) - 1, 10).round().astype(int))
        unused = {d for p in pairs for d in p} - {d for i in sample for d in pairs[i]}
        assert unused - {syn.dates[0]}
        bperp = f["bperp"][:]
        bperp += [500.0 * ((s in unused) - (r in unused)) for r, s in pairs]
        f["bperp"][:] = bperp
    checks = _by_name(val.validate(syn.work_dir, work))
    assert checks["meta.bperp_closure"]["status"] == "PASS"
    c = checks["meta.bperp_independent"]
    assert c["status"] == "FAIL" and c["measured"]["n_pairs"] == len(pairs), c


# --------------------------------------------------------------------------------------
# lost manifest
# --------------------------------------------------------------------------------------
UNRECORDED = "meta.unrecorded_attributes"
OPERA_FILE_CHECKS = ("geometry.static_identity", "geometry.dem_georef")


def _lose_manifest(work, how):
    path = work / "metadata_manifest.json"
    if how == "missing":
        path.unlink()
    else:
        path.write_text("{trunc")


@pytest.mark.parametrize("how", ["missing", "truncated"])
def test_reference_point_without_manifest_fails(good, tmp_path, how):
    kind, syn, work = _corrupt(good, tmp_path)
    _lose_manifest(work, how)
    _set(work, "ifgramStack.h5", "REF_Y", "3")
    _set(work, _files(kind)[1], "REF_X", "4")
    rep = val.validate(syn.work_dir, work)
    c = _by_name(rep)[UNRECORDED]
    assert c["status"] == "FAIL" and val.exit_code(rep) == 1, c
    assert "REF_Y" in c["detail"] and "REF_X" in c["detail"]


@pytest.mark.parametrize("how", ["missing", "truncated"])
def test_checks_that_need_the_manifest_warn_without_it(good, tmp_path, how):
    kind, syn, work = _corrupt(good, tmp_path)
    _lose_manifest(work, how)
    checks = _by_name(val.validate(syn.work_dir, work))
    assert checks[UNRECORDED]["status"] == "WARN", checks[UNRECORDED]
    for name in OPERA_FILE_CHECKS:
        assert checks[name]["status"] == ("WARN" if kind == "geo" else "N/A"), checks[name]


def test_manifest_that_records_no_file_is_not_applicable(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    path = work / "metadata_manifest.json"
    man = json.loads(path.read_text())
    man["extras"].pop("opera", None)
    path.write_text(json.dumps(man))
    checks = _by_name(val.validate(syn.work_dir, work))
    for name in OPERA_FILE_CHECKS:
        assert checks[name]["status"] == "N/A", checks[name]
