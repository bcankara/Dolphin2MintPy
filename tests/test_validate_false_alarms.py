"""``validate``: float64 sources, networks without a closed triplet, unrecorded attributes."""

import json
import shutil
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from test_validate import _by_name, _corrupt, build_mintpy_dir

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import dolphin_io as dio  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy.independent_mintpy_keys import (  # noqa: E402
    MINTPY_CONSUMED_ATTRS,
    MINTPY_VERSION,
    is_consumed,
    scan_consumed_attributes,
)


@pytest.fixture(scope="module", params=["radar", "geo"])
def good(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    syn, work = build_mintpy_dir(root, request.param)
    return request.param, syn, work


# --------------------------------------------------------------------------------------
# float64 Dolphin source against the float32 stack
# --------------------------------------------------------------------------------------
def _float64_sources(dolphin_dir, scale):
    """Rewrite the unwrapped-phase rasters as float64, each value times ``scale``.

    A ``scale`` within half a float32 ulp of 1 leaves ``float32(source)`` equal to the original
    float32 value while the float64 values differ from it.
    """
    import rasterio

    for p in dio.find_products(dolphin_dir).unw:
        with rasterio.open(str(p)) as src:
            arr = src.read(1)
            profile = src.profile
        profile.update(dtype="float64")
        with rasterio.open(str(p), "w", **profile) as ds:
            ds.write(arr.astype(np.float64) * scale, 1)


def _with_float64_source(good, tmp_path, scale=1.0 + 1e-9):
    kind, syn, work = good
    dol = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, dol)
    _float64_sources(dol, scale)
    mint = tmp_path / "mintpy"
    shutil.copytree(work, mint)
    return dol, mint


def test_float64_source_equals_float32_cast(good, tmp_path):
    dol, mint = _with_float64_source(good, tmp_path)
    prod = dio.find_products(dol)
    first = dio.read_block(prod.unw[0], (0, 0, 4, 4))
    assert first.dtype == np.float64
    with h5py.File(mint / "inputs" / "ifgramStack.h5") as f:
        stack0 = f["unwrapPhase"][0, :4, :4]
    assert stack0.dtype == np.float32
    assert np.any(first != stack0.astype(np.float64)), "the float64 source must differ"
    assert np.array_equal(first.astype(np.float32), stack0)
    rep = val.validate(dol, mint)
    c = _by_name(rep)["matrix.unwrapPhase"]
    assert c["status"] == "PASS", c
    assert c["measured"]["max_abs_diff"] == 0.0
    assert c["measured"]["source_dtype"] == ["float64"]
    assert "cast to the stack dtype" in c["detail"]
    assert _by_name(rep)["nodata_mask.unwrapPhase"]["status"] == "PASS"
    assert val.exit_code(rep) == 0, val.format_report(rep)


def test_float32_source_has_no_cast_note(good):
    kind, syn, work = good
    c = _by_name(val.validate(syn.work_dir, work))["matrix.unwrapPhase"]
    assert c["status"] == "PASS" and "source_dtype" not in c["measured"]


@pytest.mark.parametrize("change", ["one_ulp", "tiny", "large"])
def test_float64_source_still_detects_a_change_after_the_load(good, tmp_path, change):
    dol, mint = _with_float64_source(good, tmp_path)
    with h5py.File(mint / "inputs" / "ifgramStack.h5", "r+") as f:
        unw = f["unwrapPhase"]
        plane = unw[1]
        rows, cols = np.nonzero(np.isfinite(plane) & (plane != 0))
        y, x = int(rows[0]), int(cols[0])
        v = plane[y, x]
        if change == "one_ulp":
            unw[1, y, x] = np.nextafter(v, np.float32(np.inf))
        elif change == "tiny":
            unw[1, y, x] = v + np.float32(1e-6)
        else:
            unw[1, y, x] = v + np.float32(1.0)
    rep = val.validate(dol, mint)
    c = _by_name(rep)["matrix.unwrapPhase"]
    assert c["status"] == "FAIL" and c["measured"]["max_abs_diff"] > 0, c
    assert val.exit_code(rep) == 1


def test_float64_source_beyond_half_ulp_is_a_mismatch(good, tmp_path):
    """A source that float32 rounds to another value than the stack holds fails."""
    dol, mint = _with_float64_source(good, tmp_path, scale=1.0 + 1e-6)
    c = _by_name(val.validate(dol, mint))["matrix.unwrapPhase"]
    assert c["status"] == "FAIL", c


# --------------------------------------------------------------------------------------
# closure of Bperp without a closed triplet
# --------------------------------------------------------------------------------------
def _bperp_ctx(pairs, values):
    return SimpleNamespace(
        bperp=np.asarray(values, dtype=np.float64), date_pairs=pairs, m=len(pairs)
    )


def test_star_network_closure_is_not_applicable():
    pairs = [("20240101", d) for d in ("20240113", "20240125", "20240206")]
    c = val._check_bperp(_bperp_ctx(pairs, [10.0, -20.0, 30.0]))
    assert c["status"] == "N/A", c
    assert c["measured"]["n_triplets"] == 0
    assert "no closed triplet" in c["detail"] and "single-reference" in c["detail"]


def test_chain_and_disjoint_pairs_closure_is_not_applicable():
    chain = [("20240101", "20240113"), ("20240113", "20240125"), ("20240125", "20240206")]
    c = val._check_bperp(_bperp_ctx(chain, [1.0, 2.0, 3.0]))
    assert c["status"] == "N/A" and c["measured"]["n_triplets"] == 0, c
    disjoint = [("20240101", "20240113"), ("20240125", "20240206")]
    assert val._check_bperp(_bperp_ctx(disjoint, [1.0, 2.0]))["status"] == "N/A"


def test_single_pair_closure_is_not_applicable():
    c = val._check_bperp(_bperp_ctx([("20240101", "20240113")], [5.0]))
    assert c["status"] == "N/A", c


def test_closed_triplet_still_judged():
    pairs = [("20240101", "20240113"), ("20240113", "20240125"), ("20240101", "20240125")]
    assert val._check_bperp(_bperp_ctx(pairs, [10.0, 5.0, 15.0]))["status"] == "PASS"
    assert val._check_bperp(_bperp_ctx(pairs, [10.0, 5.0, 25.0]))["status"] == "FAIL"
    zero = val._check_bperp(_bperp_ctx(pairs, [0.0, 0.0, 0.0]))
    assert zero["status"] == "WARN" and "zero" in zero["detail"]


def test_missing_bperp_is_still_a_failure():
    assert val._check_bperp(SimpleNamespace(bperp=None, date_pairs=[], m=0))["status"] == "FAIL"


def test_star_network_does_not_change_the_overall_status():
    rec = val._check_bperp(_bperp_ctx([("20240101", "20240113")], [5.0]))
    rep = val._finish({}, [rec], None)
    assert rep["summary"]["status"] == "PASS" and rep["summary"]["n_na"] == 1
    assert rep["summary"]["n_warn"] == 0


# --------------------------------------------------------------------------------------
# attributes the loader did not write
# --------------------------------------------------------------------------------------
def _set_attrs(path, **attrs):
    with h5py.File(path, "r+") as f:
        for k, v in attrs.items():
            f.attrs[k] = v


def _gname(kind):
    return "geometryGeo.h5" if kind == "geo" else "geometryRadar.h5"


def test_loaded_files_have_no_unrecorded_attributes(good):
    kind, syn, work = good
    c = _by_name(val.validate(syn.work_dir, work))["meta.unrecorded_attributes"]
    assert c["status"] == "PASS", c
    assert c["measured"] == {"unrecorded": 0}


@pytest.mark.parametrize(
    "attrs",
    [
        {"REF_Y": "10", "REF_X": "20"},
        {"REF_LAT": "36.1", "REF_LON": "-120.2"},
        {"REF_DATE": "20240101"},
        {"REF_Y": "10", "REF_X": "20", "REF_LAT": "36.1", "REF_LON": "-120.2", "REF_DATE": "x"},
    ],
)
def test_reference_attributes_in_the_stack_fail(good, tmp_path, attrs):
    kind, syn, work = _corrupt(good, tmp_path)
    _set_attrs(work / "inputs" / "ifgramStack.h5", **attrs)
    rep = val.validate(syn.work_dir, work)
    c = _by_name(rep)["meta.unrecorded_attributes"]
    assert c["status"] == "FAIL", c
    assert set(c["measured"]["read_by_mintpy"]) == set(attrs)
    assert set(c["measured"]["attributes"]["ifgramStack.h5"]) == set(attrs)
    for key in attrs:
        assert key in c["detail"]
    assert val.exit_code(rep) == 1


def test_reference_attribute_in_the_geometry_file_fails(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    _set_attrs(work / "inputs" / _gname(kind), REF_Y="3")
    c = _by_name(val.validate(syn.work_dir, work))["meta.unrecorded_attributes"]
    assert c["status"] == "FAIL" and "geometry" in c["measured"]["attributes"], c


@pytest.mark.parametrize("key", ["UNIT", "START_DATE", "SUBSET_XMIN", "NO_DATA_VALUE"])
def test_other_attributes_read_by_mintpy_fail(good, tmp_path, key):
    kind, syn, work = _corrupt(good, tmp_path)
    _set_attrs(work / "inputs" / "ifgramStack.h5", **{key: "1"})
    c = _by_name(val.validate(syn.work_dir, work))["meta.unrecorded_attributes"]
    assert c["status"] == "FAIL" and key in c["measured"]["read_by_mintpy"], c
    assert c["measured"]["read_by_mintpy"][key] == MINTPY_CONSUMED_ATTRS[key]


def test_attribute_not_read_by_mintpy_warns(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    assert not is_consumed("MY_NOTE")
    _set_attrs(work / "inputs" / "ifgramStack.h5", MY_NOTE="hello")
    rep = val.validate(syn.work_dir, work)
    c = _by_name(rep)["meta.unrecorded_attributes"]
    assert c["status"] == "WARN" and c["measured"]["read_by_mintpy"] == {}, c
    assert "MY_NOTE" in c["detail"]
    assert val.exit_code(rep) == 0


def test_mixed_attributes_fail_and_list_both(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    _set_attrs(work / "inputs" / "ifgramStack.h5", REF_X="1", MY_NOTE="hello")
    c = _by_name(val.validate(syn.work_dir, work))["meta.unrecorded_attributes"]
    assert c["status"] == "FAIL"
    assert "REF_X" in c["detail"] and "MY_NOTE" in c["detail"]


def test_attribute_recorded_in_the_manifest_passes(good, tmp_path):
    """An attribute the loader recorded is not an unrecorded one, even for a reference key."""
    kind, syn, work = _corrupt(good, tmp_path)
    _set_attrs(work / "inputs" / "ifgramStack.h5", REF_Y="10")
    p = work / "metadata_manifest.json"
    man = json.loads(p.read_text())
    man["fields"]["REF_Y"] = {"value": "10", "source": "user", "detail": "recorded"}
    p.write_text(json.dumps(man))
    c = _by_name(val.validate(syn.work_dir, work))["meta.unrecorded_attributes"]
    assert c["status"] == "PASS", c


def test_missing_manifest_still_fails_on_reference_attributes(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    (work / "metadata_manifest.json").unlink()
    _set_attrs(work / "inputs" / "ifgramStack.h5", REF_Y="10")
    c = _by_name(val.validate(syn.work_dir, work))["meta.unrecorded_attributes"]
    assert c["status"] == "FAIL" and "manifest" in c["detail"], c


def test_written_attributes_are_the_recorded_ones_plus_the_forced_ones(good):
    """The expected attribute set is derived: manifest fields plus what the writer forces."""
    kind, syn, work = good
    man = json.loads((work / "metadata_manifest.json").read_text())
    for name in ("ifgramStack.h5", _gname(kind)):
        with h5py.File(work / "inputs" / name) as f:
            written = set(f.attrs)
        assert written - set(man["fields"]) == {"FILE_TYPE"}
        assert written - set(man["fields"]) <= val._WRITER_ATTRS


def test_consumed_table_matches_the_installed_mintpy():
    import mintpy

    if mintpy.__version__ != MINTPY_VERSION:
        pytest.skip(f"the table was built from MintPy {MINTPY_VERSION}")
    scanned = scan_consumed_attributes(mintpy.__path__[0])
    assert scanned == MINTPY_CONSUMED_ATTRS
    for key in ("REF_Y", "REF_X", "REF_LAT", "REF_LON", "REF_DATE"):
        assert key in MINTPY_CONSUMED_ATTRS and is_consumed(key)
    for loc in MINTPY_CONSUMED_ATTRS.values():
        assert loc.startswith("mintpy/") and ":" in loc and "legacy" not in loc


# --------------------------------------------------------------------------------------
# float64 source with NaN and nodata pixels, and the coherence raster
# --------------------------------------------------------------------------------------
def _float64_with_holes(good, tmp_path, nodata):
    """float64 unwrapped-phase rasters with one NaN or nodata pixel; the stack holds 0 there."""
    import rasterio

    dol, mint = _with_float64_source(good, tmp_path)
    prod = dio.find_products(dol)
    hole = None
    with h5py.File(mint / "inputs" / "ifgramStack.h5", "r+") as f:
        unw = f["unwrapPhase"]
        plane = unw[0]
        rows, cols = np.nonzero(np.isfinite(plane) & (plane != 0))
        hole = (int(rows[0]), int(cols[0]))
        for i, p in enumerate(prod.unw):
            with rasterio.open(str(p)) as src:
                arr = src.read(1)
                profile = src.profile
            arr[hole] = np.nan if nodata is None else nodata
            if nodata is not None:
                profile.update(nodata=nodata)
            with rasterio.open(str(p), "w", **profile) as ds:
                ds.write(arr, 1)
            unw[i, hole[0], hole[1]] = 0
    return dol, mint, hole


@pytest.mark.parametrize("nodata", [None, -9999.0])
def test_float64_source_with_nan_or_nodata_pixels_passes(good, tmp_path, nodata):
    dol, mint, hole = _float64_with_holes(good, tmp_path, nodata)
    c = _by_name(val.validate(dol, mint))["matrix.unwrapPhase"]
    assert c["status"] == "PASS" and c["measured"]["max_abs_diff"] == 0.0, c


def test_float64_source_nan_pixel_changed_after_the_load_fails(good, tmp_path):
    dol, mint, hole = _float64_with_holes(good, tmp_path, None)
    with h5py.File(mint / "inputs" / "ifgramStack.h5", "r+") as f:
        f["unwrapPhase"][1, hole[0], hole[1]] = np.float32(1.0)
    rep = val.validate(dol, mint)
    assert val.exit_code(rep) == 1, val.format_report(rep)
    assert _by_name(rep)["nodata_mask.unwrapPhase"]["status"] == "FAIL"


def test_float64_coherence_source_equals_float32_cast(good, tmp_path):
    import rasterio

    kind, syn, work = good
    dol = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, dol)
    with h5py.File(work / "inputs" / "ifgramStack.h5") as f:
        coh = f["coherence"][...]
    prod = dio.find_products(dol)
    for i, p in enumerate(prod.coh):
        # The synthetic coherence rasters are not readable by every rasterio build, so the
        # float64 raster is written from the stack values (a float32 value times a factor
        # within half a float32 ulp of 1 stays equal after the cast).
        plane = coh[i].astype(np.float64) * (1.0 + 1e-9)
        with rasterio.open(str(prod.unw[i])) as ref:
            profile = ref.profile
        profile.update(dtype="float64", nodata=None)
        with rasterio.open(str(p), "w", **profile) as ds:
            ds.write(plane, 1)
    mint = tmp_path / "mintpy"
    shutil.copytree(work, mint)
    c = _by_name(val.validate(dol, mint))["matrix.coherence"]
    assert c["status"] == "PASS" and c["measured"]["max_abs_diff"] == 0.0, c
    assert c["measured"]["source_dtype"] == ["float64"]


# --------------------------------------------------------------------------------------
# attributes the loader does not write
# --------------------------------------------------------------------------------------
def _manifest_only_keys_from_sources():
    import ast
    from pathlib import Path

    import dolphin2mintpy

    keys = set()
    for p in Path(dolphin2mintpy.__file__).parent.rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "set"
                and n.args
                and isinstance(n.args[0], ast.Constant)
                and any(
                    k.arg == "mintpy"
                    and isinstance(k.value, ast.Constant)
                    and k.value.value is False
                    for k in n.keywords
                )
            ):
                keys.add(n.args[0].value)
    return keys


def test_manifest_only_keys_match_the_sources():
    assert val._MANIFEST_ONLY_KEYS == _manifest_only_keys_from_sources()


def test_files_hold_no_manifest_only_key(good):
    kind, syn, work = good
    man = json.loads((work / "metadata_manifest.json").read_text())
    for name in ("ifgramStack.h5", _gname(kind)):
        with h5py.File(work / "inputs" / name) as f:
            written = set(f.attrs)
        assert not written & val._MANIFEST_ONLY_KEYS
        expected = (set(man["fields"]) - val._MANIFEST_ONLY_KEYS) | {"FILE_TYPE"}
        assert written == expected


@pytest.mark.parametrize("key", sorted(val._MANIFEST_ONLY_KEYS))
def test_manifest_only_key_added_to_a_file_warns(good, tmp_path, key):
    kind, syn, work = _corrupt(good, tmp_path)
    _set_attrs(work / "inputs" / "ifgramStack.h5", **{key: "1"})
    c = _by_name(val.validate(syn.work_dir, work))["meta.unrecorded_attributes"]
    assert c["status"] in ("WARN", "FAIL") and key in c["detail"], c


def test_dataset_attribute_warns(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
        f["unwrapPhase"].attrs["UNIT"] = "m"
    c = _by_name(val.validate(syn.work_dir, work))["meta.unrecorded_attributes"]
    assert c["status"] == "WARN", c
    assert "unwrapPhase" in c["measured"]["dataset_attributes"]["ifgramStack.h5"]


def test_reference_point_written_after_the_load_fails(good, tmp_path):
    """MintPy's ``reference_point`` writes REF_* into the stack; validate reports it."""
    kind, syn, work = _corrupt(good, tmp_path)
    _set_attrs(
        work / "inputs" / "ifgramStack.h5",
        REF_Y="5",
        REF_X="6",
        REF_LAT="36.0",
        REF_LON="-120.0",
    )
    rep = val.validate(syn.work_dir, work)
    c = _by_name(rep)["meta.unrecorded_attributes"]
    assert c["status"] == "FAIL" and val.exit_code(rep) == 1, c
