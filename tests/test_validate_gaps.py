"""validate: attribute values, baselines of every date, lost manifest, paths, missing layers."""

import h5py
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
