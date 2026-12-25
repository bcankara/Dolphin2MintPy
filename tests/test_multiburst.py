"""OPERA runs over several bursts: a cut burst must load like the uncut one."""

import json
import shutil

import h5py
import numpy as np
import pytest

pytest.importorskip("mintpy")
pytest.importorskip("osgeo")

import synth  # noqa: E402

from dolphin2mintpy import cli, loader  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy.sources import opera_bursts as ob  # noqa: E402

LAYERS = ("height", "incidenceAngle", "azimuthAngle", "slantRangeDistance", "shadowMask")


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """One geo case, loaded once uncut and once cut into two overlapping bursts."""
    root = tmp_path_factory.mktemp("mb")
    syn, op = synth.build_geo_case(root, strides=(3, 3))
    dem, _ = synth.write_dem(root / "dem.tif", op)
    one = {"cslc_dir": op.cslc_dir, "static_file": op.static_file, "dem_file": dem}
    loader.load(syn.work_dir, "opera", root / "one", **one)
    cdir, sdir, ids = synth.split_into_bursts(root, syn, op)
    two = {"cslc_dir": cdir, "static_file": sdir, "dem_file": dem}
    loader.load(syn.work_dir, "opera", root / "two", allow_untested=True, **two)
    paths = {"root": root, "dem": dem, "cslc": cdir, "static": sdir}
    return {"syn": syn, "op": op, "ids": ids, **paths}


def _load(case, out, **kw):
    args = {"cslc_dir": case["cslc"], "static_file": case["static"], "dem_file": case["dem"], **kw}
    return loader.load(case["syn"].work_dir, "opera", out, **{"allow_untested": True, **args})


def _read(path):
    with h5py.File(path, "r") as f:
        return {k: f[k][()] for k in f if isinstance(f[k], h5py.Dataset)}, dict(f.attrs)


def _status(report):
    return {c["name"]: c["status"] for c in report["checks"]}


def test_geometry_equals_the_uncut_burst(case):
    one, _ = _read(case["root"] / "one/inputs/geometryGeo.h5")
    two, _ = _read(case["root"] / "two/inputs/geometryGeo.h5")
    assert set(one) == set(two)
    for name in LAYERS:
        np.testing.assert_array_equal(one[name], two[name], err_msg=name)


def test_stack_equals_the_uncut_burst_except_scene_values(case):
    one, a1 = _read(case["root"] / "one/inputs/ifgramStack.h5")
    two, a2 = _read(case["root"] / "two/inputs/ifgramStack.h5")
    for name in ("unwrapPhase", "coherence", "connectComponent", "date", "dropIfgram"):
        np.testing.assert_array_equal(one[name], two[name], err_msg=name)
    np.testing.assert_allclose(one["bperp"], two["bperp"], atol=0.05)
    differ = {k for k in set(a1) | set(a2) if a1.get(k) != a2.get(k)}
    # the sensing interval covers both bursts; everything else describes the same grid
    assert differ <= {"CENTER_LINE_UTC", "FILE_PATH", "D2M_UNTESTED"}
    assert float(a2["CENTER_LINE_UTC"]) - float(a1["CENTER_LINE_UTC"]) == pytest.approx(1.38)


def test_manifest_records_every_burst(case):
    m = json.loads((case["root"] / "two/metadata_manifest.json").read_text())
    op = m["extras"]["opera"]
    assert sorted(op["bursts"]) == case["ids"]
    assert op["primary_burst"] in case["ids"]
    assert [b["static_offset_xy"] for _, b in sorted(op["bursts"].items())] == [[0, 0], [0, -27]]
    assert all(len(b["cslc_files"]) == len(case["syn"].dates) for b in op["bursts"].values())
    assert op["burst_overlap"][case["ids"][1]]["max_abs_los_diff"] == 0.0
    one = json.loads((case["root"] / "one/metadata_manifest.json").read_text())
    assert "bursts" not in one["extras"]["opera"]


def test_validate_passes_and_checks_the_same_things(case):
    one = val.validate(case["syn"].work_dir, case["root"] / "one")
    two = val.validate(case["syn"].work_dir, case["root"] / "two")
    one, two = _status(one), _status(two)
    assert set(one.values()) == {"PASS", "INFO", "N/A"}
    # the only difference is the recorded --allow-untested
    assert {k for k in one if one[k] != two[k]} == {"manifest.fallbacks"}
    assert two["manifest.fallbacks"] == "WARN"


@pytest.mark.parametrize("start", [28, 29])
def test_burst_that_starts_between_output_pixels(case, tmp_path, start):
    """The phase sample is found by position, whatever row the burst starts on."""
    syn2 = shutil.copytree(case["syn"].work_dir, tmp_path / "dolphin")
    syn = type(case["syn"])(**{**case["syn"].__dict__, "work_dir": syn2})
    cdir, sdir, _ = synth.split_into_bursts(tmp_path, syn, case["op"], ((0, 36), (start, 60)))
    two = {"cslc_dir": cdir, "static_file": sdir, "dem_file": case["dem"]}
    loader.load(syn2, "opera", tmp_path / "out", allow_untested=True, **two)
    one, _ = _read(case["root"] / "one/inputs/geometryGeo.h5")
    got, _ = _read(tmp_path / "out/inputs/geometryGeo.h5")
    for name in LAYERS:
        np.testing.assert_array_equal(one[name], got[name], err_msg=name)
    assert val.validate(syn2, tmp_path / "out")["summary"]["n_fail"] == 0


def test_several_bursts_need_an_explicit_yes(case, tmp_path):
    with pytest.raises(ValueError, match="2 bursts stitched into one grid.*--allow-untested"):
        _load(case, tmp_path / "o", allow_untested=False)


def test_missing_static_file_names_the_burst(case, tmp_path):
    only = next(p for p in case["static"].glob("*.h5") if "292329" in p.name)
    with pytest.raises(ValueError, match="no STATIC file for t137_292330_iw2"):
        _load(case, tmp_path / "o", static_file=only)


def test_two_static_files_of_one_burst(case, tmp_path):
    sdir = shutil.copytree(case["static"], tmp_path / "s")
    first = sorted(sdir.glob("*.h5"))[0]
    shutil.copy(first, first.with_name("again_" + first.name))
    with pytest.raises(ValueError, match="several STATIC files"):
        _load(case, tmp_path / "o", static_file=sdir)


def test_missing_cslc_of_one_burst(case, tmp_path):
    cdir = shutil.copytree(case["cslc"], tmp_path / "c")
    next(p for p in sorted(cdir.glob("*.h5")) if "292330" in p.name).unlink()
    with pytest.raises(FileNotFoundError, match="of burst t137_292330_iw2"):
        _load(case, tmp_path / "o", cslc_dir=cdir)


def test_bursts_of_another_run_in_the_same_directory_are_left_out(case, tmp_path):
    cdir = shutil.copytree(case["cslc"], tmp_path / "c")
    for p in sorted(cdir.glob("*292330*.h5")):
        shutil.copy(p, p.with_name(p.name.replace("292330", "292331")))
    _load(case, tmp_path / "o", cslc_dir=cdir)
    m = json.loads((tmp_path / "o/metadata_manifest.json").read_text())
    assert sorted(m["extras"]["opera"]["bursts"]) == case["ids"]


def _edit(path, key, value):
    with h5py.File(path, "r+") as f:
        del f[key]
        f[key] = value


def test_static_layers_that_disagree_in_the_overlap(case, tmp_path):
    sdir = shutil.copytree(case["static"], tmp_path / "s")
    path = next(p for p in sdir.glob("*.h5") if "292330" in p.name)
    with h5py.File(path, "r") as f:
        east = f["data/los_east"][()]
    _edit(path, "data/los_east", east + np.float32(0.01))
    with pytest.raises(ValueError, match="disagree where they overlap"):
        _load(case, tmp_path / "o", static_file=sdir)


def test_bursts_of_different_passes(case, tmp_path):
    cdir = shutil.copytree(case["cslc"], tmp_path / "c")
    base = "metadata/processing_information/input_burst_metadata/"
    for p in cdir.glob("*292330*.h5"):
        for key in ("sensing_start", "sensing_stop"):
            with h5py.File(p, "r") as f:
                old = f[base + key][()].decode()
            _edit(p, base + key, np.bytes_(old.replace(" 01:5", " 02:1")))
    with pytest.raises(ValueError, match="one pass"):
        _load(case, tmp_path / "o", cslc_dir=cdir)


def test_validate_finds_an_error_in_the_second_burst_only(case, tmp_path):
    out = shutil.copytree(case["root"] / "two", tmp_path / "bad")
    with h5py.File(out / "inputs/geometryGeo.h5", "r+") as f:
        inc = f["incidenceAngle"][()]
        inc[14:] += np.where(inc[14:] > 0, 0.05, 0)
        f["incidenceAngle"][...] = inc
    st = _status(val.validate(case["syn"].work_dir, out))
    assert "FAIL" in {v for k, v in st.items() if k.startswith("geometry.source_reread")}


def test_validate_finds_a_wrong_burst_offset_in_the_manifest(case, tmp_path):
    out = shutil.copytree(case["root"] / "two", tmp_path / "bad")
    path = out / "metadata_manifest.json"
    m = json.loads(path.read_text())
    m["extras"]["opera"]["bursts"][case["ids"][1]]["static_offset_xy"] = [0, -26]
    path.write_text(json.dumps(m))
    assert _status(val.validate(case["syn"].work_dir, out))["geometry.source_offset"] == "FAIL"


def test_independent_module_does_not_import_the_loader():
    from pathlib import Path

    import dolphin2mintpy.independent_bursts as ib

    text = Path(ib.__file__).read_text()
    code = text.split('"""', 2)[2]
    assert "sources" not in code and "opera_bursts" not in code


def test_command_line_takes_a_static_directory(case, tmp_path, capsys):
    args = ["load", "--dolphin-dir", case["syn"].work_dir, "--source", "opera", "--allow-untested"]
    args += ["--cslc-dir", case["cslc"], "--static", case["static"], "--dem", case["dem"]]
    args = [str(a) for a in args]
    cli.main([*args, "--out", str(tmp_path / "o")])
    assert (tmp_path / "o/inputs/geometryGeo.h5").is_file()
    # an output inside the STATIC directory is refused like one inside any input directory
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--out", str(case["static"] / "o")])
    assert exc.value.code == 2
    assert "is inside the --static input" in capsys.readouterr().err


def test_covered_range():
    # 60-row source, stride 3, 20 output rows; shifted by 27 rows it starts at output row 9
    assert ob._covered(0, 3, 20, 60) == (0, 20)
    assert ob._covered(-27, 3, 20, 33) == (9, 20)
    assert ob._covered(0, 3, 20, 36) == (0, 12)
    assert ob._covered(-100, 3, 20, 10) == (20, 20)


def test_suggestions_offer_the_static_directory(case, tmp_path):
    from dolphin2mintpy import detect

    root = tmp_path / "in"
    cdir = shutil.copytree(case["cslc"], root / "cslc")
    sdir = shutil.copytree(case["static"], root / "static")
    out = detect.suggest_fields("opera", [str(p) for p in sorted(cdir.glob("*.h5"))])
    assert out == {"cslc_dir": str(cdir), "static": str(sdir)}
    assert detect.check_path("static", str(sdir)).level == detect.OK
    assert detect.check_path("static", str(cdir)).level == detect.ERROR


def test_swath_of_the_primary_burst_is_used_for_the_looks():
    """Bursts of two subswaths: NCORRLOOKS is recomputed with the resolution of the primary one."""

    class Ctx:
        manifest = {
            "extras": {
                "acquisition": {"subswaths": ["IW2", "IW3"]},
                "opera": {"primary_burst": "t137_292329_iw3"},
            }
        }

    assert val._swath_key(Ctx) == "IW3"
    Ctx.manifest = {"extras": {"acquisition": {"subswaths": ["IW1"]}}}
    assert val._swath_key(Ctx) == "IW1"
    Ctx.manifest = {}
    assert val._swath_key(Ctx) == "IW2"


def test_sign_jump_of_a_small_baseline_is_removed_at_the_scene_points():
    # values of three neighbouring OPERA bursts, 5 km south of the target and at the target
    centre = {"20240108": 0.0, "20240120": 37.107, "20240308": 0.549}
    south = {"20240108": 0.0, "20240120": 37.095, "20240308": -0.553}
    assert val._align_sign_jumps(south, centre) == {**south, "20240308": 0.553}
    # a large value of the wrong sign is still seen at the centre, which stays as it is
    wrong = {d: -b for d, b in centre.items()}
    assert val._align_sign_jumps(wrong, wrong) == wrong
