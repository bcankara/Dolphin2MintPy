"""Source detection, side-data suggestions and field checks."""

from __future__ import annotations

import pytest
import synth

pytest.importorskip("rasterio")

from dolphin2mintpy import detect  # noqa: E402
from dolphin2mintpy.dolphin_io import read_dolphin_config  # noqa: E402


@pytest.fixture(scope="module")
def radar(tmp_path_factory):
    root = tmp_path_factory.mktemp("det_radar")
    return synth.build_radar_case(root)


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("det_geo")
    syn, op = synth.build_geo_case(root)
    dem, _ = synth.write_dem(root / "dem.tif", op)
    return syn, op, dem


def test_detect_source_from_real_configs(radar, geo):
    assert detect.detect_source(read_dolphin_config(radar[0].work_dir))[0] == "isce2"
    assert detect.detect_source(read_dolphin_config(geo[0].work_dir))[0] == "opera"


def test_detect_source_edge_cases():
    assert detect.detect_source({"cslc_file_list": []})[0] is None
    assert detect.detect_source({"cslc_file_list": ["a.h5", "b.slc.full.vrt"]})[0] is None
    assert detect.detect_source({"cslc_file_list": ["a.tif"]})[0] is None
    source, reason = detect.detect_source({"cslc_file_list": ["a.h5"], "subdataset": "/data/VV"})
    assert source == "opera" and "/data/VV" in reason
    no_sub = detect.detect_source({"cslc_file_list": ["a.h5"]})[1]
    assert no_sub.endswith("(no subdataset in the config)")


def test_suggestions_isce2(radar):
    syn, isce = radar
    cfg = read_dolphin_config(syn.work_dir)
    sug = detect.suggest_fields("isce2", cfg["cslc_file_list"])
    assert sug["isce_dir"] == str(isce.isce_dir)
    assert sug["geom_dir"] == str(isce.geom_dir)
    assert sug["baseline_dir"] == str(isce.baseline_dir)


def test_suggestions_opera_use_the_run_file_key_names(geo):
    syn, op, _ = geo
    cfg = read_dolphin_config(syn.work_dir)
    sug = detect.suggest_fields("opera", cfg["cslc_file_list"])
    assert sug["cslc_dir"] == str(op.cslc_dir)
    assert sug["static"] == str(op.static_file)
    assert "dem" not in sug  # the DEM cannot be inferred


def test_suggestions_skip_missing_paths(tmp_path):
    files = [str(tmp_path / "gone" / "merged" / "SLC" / "20240108" / "20240108.slc.full.vrt")]
    assert detect.suggest_fields("isce2", files) == {}
    assert detect.suggest_fields("opera", [str(tmp_path / "nope" / "a.h5")]) == {}


def test_isce_defaults_find_reference_xml_only_when_single(tmp_path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "merged" / "geom_reference").mkdir(parents=True)
    (tmp_path / "merged" / "baselines").mkdir()
    (tmp_path / "reference" / "IW2.xml").write_text("<x/>")
    got = detect.isce_defaults(tmp_path)
    assert got == {
        "geom_dir": str(tmp_path / "merged" / "geom_reference"),
        "baseline_dir": str(tmp_path / "merged" / "baselines"),
        "meta_file": str(tmp_path / "reference" / "IW2.xml"),
    }
    (tmp_path / "reference" / "IW3.xml").write_text("<x/>")
    assert "meta_file" not in detect.isce_defaults(tmp_path)  # ambiguous: not guessed
    assert detect.candidates("meta_file", {"isce_dir": str(tmp_path)}) == [
        str(tmp_path / "reference" / "IW2.xml"),
        str(tmp_path / "reference" / "IW3.xml"),
    ]


def test_candidates_for_static_and_dem(geo, tmp_path, monkeypatch):
    syn, op, dem = geo
    ctx = {"cslc_dir": str(op.cslc_dir), "dolphin_dir": str(syn.work_dir)}
    assert detect.candidates("static", ctx) == [str(op.static_file)]
    assert str(dem) in detect.candidates("dem", ctx)  # dem.tif sits in the case root
    assert detect.candidates("static", {}) == []
    monkeypatch.chdir(tmp_path)
    assert detect.candidates("dem", {}) == []
    assert detect.candidates("unknown_field", ctx) == []


def test_preflight_reports_grid_pairs_dates_strides(geo):
    syn = geo[0]
    pre = detect.preflight(syn.work_dir)
    assert pre["ok"] and pre["source"] == "opera"
    rows = dict(pre["rows"])
    assert rows["Strides (y, x)"] == f"{syn.strides[0]}, {syn.strides[1]}"
    assert rows["Grid (L x W)"].startswith(f"{syn.out_shape[0]} x {syn.out_shape[1]}")
    assert rows["Pairs"] == str(len(syn.date12))
    assert rows["Dates"].startswith(f"{len(syn.dates)}, 2024-01-08 to ")


def test_preflight_errors(tmp_path):
    empty = detect.preflight("")
    assert not empty["ok"] and empty["error"] == ""  # empty state is a hint, not an error
    assert empty["hint"] == "Select a Dolphin work directory"
    assert detect.preflight("   ")["error"] == ""
    assert detect.preflight(tmp_path / "missing")["error"] == "Not a directory"
    assert "dolphin_config.yaml" in detect.preflight(tmp_path)["error"]


def test_check_path_rules(radar, geo, tmp_path):
    _, isce = radar
    _, op, dem = geo
    c = detect.check_path
    assert c("isce_dir", "").level == "error"
    assert c("meta_file", "").level == "empty"
    assert c("isce_dir", str(isce.isce_dir)).level == "ok"
    assert c("isce_dir", str(tmp_path / "x")).message == "Directory not found"
    assert c("isce_dir", str(tmp_path)).level == "warn"
    assert c("cslc_dir", str(op.cslc_dir)).level == "ok"
    assert c("cslc_dir", str(tmp_path)).level == "error"
    assert c("static", str(op.static_file)).level in ("ok", "warn")
    assert c("static", str(dem)).message == "Not an HDF5 file"
    assert c("dem", str(dem)).level == "ok"
    assert c("dem", str(op.static_file)).level == "error"
    assert c("src_offset", "3,4").level == "ok"
    assert c("src_offset", "3 4").level == "ok"
    assert c("src_offset", "3;4").level == "error"
    assert c("src_offset", "-1,4").level == "error"
    junk = tmp_path / "n.txt"
    junk.write_text("x")
    assert c("meta_file", str(junk)).level == "error"
    assert c("dem", str(junk)).message == "Not a readable raster"


def test_existing_outputs(tmp_path):
    assert detect.existing_outputs(tmp_path) == []
    (tmp_path / "metadata_manifest.json").write_text("{}")
    assert [p.name for p in detect.existing_outputs(tmp_path)] == ["metadata_manifest.json"]


def test_isce_defaults_prefer_the_baseline_directory_that_has_pair_files(tmp_path):
    """Real topsStack: merged/baselines/<date>/ is empty, the pair files are in baselines/."""
    (tmp_path / "merged" / "baselines" / "20240107").mkdir(parents=True)
    pair = tmp_path / "baselines" / "20240107_20240119"
    pair.mkdir(parents=True)
    (pair / "20240107_20240119.txt").write_text("Bperp (average): 1.0")
    assert detect.isce_defaults(tmp_path)["baseline_dir"] == str(tmp_path / "baselines")
    (tmp_path / "merged" / "baselines" / "20240107" / "20240107.txt").write_text("x")
    assert detect.isce_defaults(tmp_path)["baseline_dir"] == str(tmp_path / "merged" / "baselines")


def test_hidden_files_are_not_offered(tmp_path):
    cslc, baselines = tmp_path / "cslc", tmp_path / "isce" / "baselines"
    cslc.mkdir()
    (cslc / "._a.h5").write_bytes(b"x")
    assert detect.check_path("cslc_dir", str(cslc)).level == "error"
    (cslc / "a.h5").write_bytes(b"x")
    (cslc / "static_layers.h5").write_bytes(b"x")
    (cslc / "._static_layers.h5").write_bytes(b"x")
    sug = detect.suggest_fields("opera", [str(cslc / "a.h5")])
    assert sug["static"] == str(cslc / "static_layers.h5")
    assert detect.candidates("static", {"cslc_dir": str(cslc)}) == [sug["static"]]

    (tmp_path / "dem.tif").write_bytes(b"x")
    (tmp_path / "._dem.tif").write_bytes(b"x")
    found = detect.candidates("dem", {"cslc_dir": str(cslc)})
    assert str(tmp_path / "dem.tif") in found and str(tmp_path / "._dem.tif") not in found

    # a directory that holds only AppleDouble files is not the one with the pair files
    (tmp_path / "isce" / "merged" / "baselines" / "d").mkdir(parents=True)
    (tmp_path / "isce" / "merged" / "baselines" / "d" / "._p.txt").write_bytes(b"x")
    (baselines / "d").mkdir(parents=True)
    (baselines / "d" / "p.txt").write_text("x")
    assert detect.isce_defaults(tmp_path / "isce")["baseline_dir"] == str(baselines)
