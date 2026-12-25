"""Tests of ``loader.load`` on the synthetic radar (ISCE2) and geocoded (OPERA) cases.

Real files, no mocks except one error-path check. ``isce_meta`` stands in for the
``extract_isce_metadata`` call, which needs the ``isce`` package and a real ISCE XML.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import synth
from test_isce2 import DR, SR0, make_meta

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import __version__, loader  # noqa: E402
from dolphin2mintpy.validate import validate  # noqa: E402


@pytest.fixture(scope="module")
def radar(tmp_path_factory):
    root = tmp_path_factory.mktemp("ld_radar")
    syn, iso = synth.build_radar_case(root)
    synth.write_isce_iw_xmls(iso.isce_dir, syn, iso.truth, SR0, DR)  # for validate's source checks
    return {"syn": syn, "iso": iso, "root": root}


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("ld_geo")
    syn, op = synth.build_geo_case(root)
    dem, _ = synth.write_dem(root / "dem.tif", op)
    return {"syn": syn, "op": op, "dem": dem, "root": root}


def load_radar(radar, out, **kw):
    return loader.load(
        radar["syn"].work_dir,
        "isce2",
        out,
        isce_dir=radar["iso"].isce_dir,
        isce_meta=make_meta(),
        **kw,
    )


def load_geo(geo, out, **kw):
    return loader.load(
        geo["syn"].work_dir,
        "opera",
        out,
        cslc_dir=geo["op"].cslc_dir,
        static_file=geo["op"].static_file,
        dem_file=geo["dem"],
        dem_datum="ellipsoid",
        **kw,
    )


def snapshot(*roots):
    """(path, size, mtime_ns) of every file below the roots."""
    out = []
    for r in roots:
        for dp, _, fns in os.walk(r):
            for fn in fns:
                p = os.path.join(dp, fn)
                st = os.stat(p)
                out.append((p, st.st_size, st.st_mtime_ns))
    return sorted(out)


# ----------------------------------------------------------------------------- outputs
@pytest.mark.parametrize("kind", ["radar", "geo"])
def test_load_writes_outputs_and_validates(kind, radar, geo, tmp_path):
    out = tmp_path / "mintpy"
    case = radar if kind == "radar" else geo
    res = load_radar(radar, out) if kind == "radar" else load_geo(geo, out)
    gname = "geometryRadar.h5" if kind == "radar" else "geometryGeo.h5"
    assert res["stack"] == out / "inputs" / "ifgramStack.h5" and res["stack"].is_file()
    assert res["geometry"] == out / "inputs" / gname and res["geometry"].is_file()
    assert res["manifest"] == out / "metadata_manifest.json"
    assert res["num_pairs"] == len(case["syn"].date12)
    assert res["shape"] == case["syn"].out_shape
    assert res["warnings"] == []

    with h5py.File(res["stack"]) as f:
        assert f.attrs["D2M_VERSION"] == __version__
        assert f.attrs["D2M_SOURCE"] == ("isce2" if kind == "radar" else "opera")
        sy, sx = case["syn"].strides
        assert f.attrs["DOLPHIN_STRIDES"] == f"{sy},{sx}"
        assert f.attrs["DOLPHIN_WORK_DIR"] == str(case["syn"].work_dir.resolve())
        assert f.attrs["FILE_TYPE"] == "ifgramStack"
        np.testing.assert_allclose(f["bperp"][:], case["syn"].bperp_pairs, atol=1e-3)
    with h5py.File(res["geometry"]) as f:
        assert f.attrs["D2M_SOURCE"] == ("isce2" if kind == "radar" else "opera")

    report = validate(case["syn"].work_dir, out)
    assert report["summary"]["status"] == "PASS", [
        c for c in report["checks"] if c["status"] != "PASS"
    ]


def test_manifest_content(radar, tmp_path):
    out = tmp_path / "m"
    res = load_radar(radar, out)
    man = json.loads(res["manifest"].read_text())
    assert set(man) == {"fields", "warnings", "extras"}
    for key in ("LENGTH", "WIDTH", "WAVELENGTH", "D2M_VERSION", "D2M_SOURCE", "DOLPHIN_STRIDES"):
        assert key in man["fields"], key
        assert {"value", "source", "detail"} <= set(man["fields"][key])
    assert man["fields"]["D2M_SOURCE"]["source"] == "user"
    assert man["fields"]["DOLPHIN_STRIDES"]["source"] == "dolphin_config"
    ex = man["extras"]
    assert set(ex["bperp_timeseries"]) == set(radar["syn"].dates)
    assert ex["nodata_counters"]["num_pairs"] == len(radar["syn"].date12)
    assert ex["nodata_counters"]["connectComponent"]["source_nodata"] == [65535]
    assert ex["loader"]["source"] == "isce2" and ex["loader"]["geocoded"] is False
    # counters in the manifest equal the returned counters
    assert (
        ex["nodata_counters"]["connectComponent"]["nodata_to_zero"]
        == (res["counters"]["connectComponent"]["nodata_to_zero"])
    )


def test_manifest_geo_records_dem_datum(geo, tmp_path):
    res = load_geo(geo, tmp_path / "m")
    man = json.loads(res["manifest"].read_text())
    assert man["fields"]["DEM_VERTICAL_DATUM"]["value"] == "ellipsoid"
    assert man["fields"]["EPSG"]["value"] == geo["syn"].epsg
    assert man["extras"]["loader"]["geocoded"] is True


def test_ncorrlooks_override_is_recorded(radar, tmp_path):
    res = load_radar(radar, tmp_path / "m", ncorrlooks=7.5)
    man = json.loads(res["manifest"].read_text())
    assert man["fields"]["NCORRLOOKS"]["value"] == 7.5
    assert man["fields"]["NCORRLOOKS"]["source"] == "user"


# ----------------------------------------------------------------------------- safety
def test_refuses_existing_outputs_without_overwrite(radar, tmp_path):
    out = tmp_path / "m"
    res = load_radar(radar, out)
    before = res["stack"].stat().st_mtime_ns
    with pytest.raises(FileExistsError, match="overwrite"):
        load_radar(radar, out)
    assert res["stack"].stat().st_mtime_ns == before  # untouched
    res2 = load_radar(radar, out, overwrite=True)
    assert res2["stack"].is_file()


def test_refuses_when_only_manifest_exists(radar, tmp_path):
    out = tmp_path / "m"
    out.mkdir()
    (out / "metadata_manifest.json").write_text("{}")
    with pytest.raises(FileExistsError):
        load_radar(radar, out)
    assert (out / "metadata_manifest.json").read_text() == "{}"


def test_never_writes_into_inputs(radar, geo, tmp_path):
    roots_r = [radar["root"]]
    roots_g = [geo["root"]]
    before_r, before_g = snapshot(*roots_r), snapshot(*roots_g)
    load_radar(radar, tmp_path / "r")
    load_geo(geo, tmp_path / "g")
    assert snapshot(*roots_r) == before_r
    assert snapshot(*roots_g) == before_g


@pytest.mark.parametrize("sub", ["", "mintpy"])
def test_out_inside_dolphin_dir_rejected(radar, sub):
    out = radar["syn"].work_dir / sub if sub else radar["syn"].work_dir
    text = "is inside the --dolphin-dir input" if sub else "is the --dolphin-dir input directory"
    with pytest.raises(ValueError, match=f"--out .* {text}"):
        load_radar(radar, out)
    assert not (radar["syn"].work_dir / "inputs").exists()
    assert not (radar["syn"].work_dir / "metadata_manifest.json").exists()


def test_out_inside_isce_dir_rejected(radar):
    with pytest.raises(ValueError, match="--out .* is inside the --isce-dir input"):
        load_radar(radar, radar["iso"].isce_dir / "out")


def test_out_inside_cslc_dir_rejected(geo):
    with pytest.raises(ValueError, match="--out .* is inside the --cslc-dir input"):
        load_geo(geo, geo["op"].cslc_dir / "out")


def test_out_containing_an_input_is_rejected(radar, geo):
    # a parent of any input directory (dolphin, isce, cslc, static, dem) is refused
    with pytest.raises(ValueError, match="--out .* contains the --dolphin-dir input"):
        load_radar(radar, radar["root"])
    with pytest.raises(ValueError, match="--out .* contains the --dolphin-dir input"):
        load_geo(geo, geo["root"])


@pytest.mark.parametrize("name", ["geom_dir", "baseline_dir"])
def test_out_inside_or_above_optional_isce_dirs_is_rejected(radar, tmp_path, name):
    sub = tmp_path / "side"
    sub.mkdir()
    with pytest.raises(ValueError, match="is inside the .* input"):
        load_radar(radar, sub / "out", **{name: sub})
    with pytest.raises(ValueError, match="contains the .* input"):
        load_radar(radar, tmp_path, **{name: sub})
    assert not (tmp_path / "inputs").exists()


def test_file_inputs_protect_only_the_file_not_their_directory(geo, tmp_path):
    # README layout: the DEM sits in the project root next to ./mintpy
    static_dir = geo["op"].static_file.parent
    res = load_geo(geo, static_dir / "out")
    assert res["stack"].is_file()
    res = load_geo(geo, geo["dem"].parent / "mintpy2")
    assert res["stack"].is_file()


def test_out_may_not_be_a_file_input_or_contain_one(geo, tmp_path):
    with pytest.raises(ValueError, match=r"--out .*dem\.tif is the --dem input file"):
        load_geo(geo, geo["dem"])
    with pytest.raises(ValueError, match="--out .* contains the --dem input file"):
        loader.load(
            geo["syn"].work_dir, "opera", tmp_path / "x", cslc_dir=geo["op"].cslc_dir,
            static_file=geo["op"].static_file, dem_file=tmp_path / "x" / "dem.tif",
        )  # fmt: skip
    # the static file itself, reached through a symbolic link, is still refused
    link = tmp_path / "link.h5"
    try:
        os.symlink(geo["op"].static_file, link)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links not available")
    with pytest.raises(ValueError, match="--static input file"):
        load_geo(geo, link)


def test_error_names_option_and_absolute_path(radar):
    out = radar["syn"].work_dir / "mintpy"
    with pytest.raises(ValueError) as e:
        load_radar(radar, out)
    msg = str(e.value)
    assert f"--out {out.resolve()} is inside" in msg
    assert f"--dolphin-dir input {radar['syn'].work_dir.resolve()}" in msg


def test_out_through_symlink_into_input_is_rejected(radar, tmp_path):
    link = tmp_path / "lnk"
    try:
        os.symlink(radar["syn"].work_dir, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links not available")
    with pytest.raises(ValueError, match="is inside the --dolphin-dir input"):
        load_radar(radar, link / "mp")


def test_inputs_that_is_a_file_is_a_value_error(radar, tmp_path):
    out = tmp_path / "m"
    out.mkdir()
    (out / "inputs").write_text("not a directory")
    with pytest.raises(ValueError, match="exists and is not a directory") as e:
        load_radar(radar, out)
    assert not isinstance(e.value, FileExistsError)


def test_manifest_records_inputs(geo, tmp_path):
    res = load_geo(geo, tmp_path / "m")
    inputs = json.loads(res["manifest"].read_text())["extras"]["loader"]["inputs"]
    assert set(inputs) == {"--dolphin-dir", "--cslc-dir", "--static", "--dem"}
    assert inputs["--dem"] == str(geo["dem"].resolve())


def test_non_hdf5_static_file_names_file_and_option(geo, tmp_path):
    bad = tmp_path / "static_bad.h5"
    bad.write_text("this is not hdf5")
    with pytest.raises(ValueError, match=r"--static .*static_bad\.h5 is not a readable HDF5"):
        loader.load(
            geo["syn"].work_dir, "opera", tmp_path / "m", cslc_dir=geo["op"].cslc_dir,
            static_file=bad, dem_file=geo["dem"],
        )  # fmt: skip
    with pytest.raises(ValueError, match="--static .*missing.h5 is not a file"):
        loader.load(
            geo["syn"].work_dir, "opera", tmp_path / "m", cslc_dir=geo["op"].cslc_dir,
            static_file=tmp_path / "missing.h5", dem_file=geo["dem"],
        )  # fmt: skip
    assert not (tmp_path / "m" / "inputs").exists()


def test_block_rows_below_one_is_rejected_before_any_work(radar, tmp_path):
    with pytest.raises(ValueError, match="block_rows"):
        load_radar(radar, tmp_path / "m", block_rows=0)
    assert not (tmp_path / "m").exists()


def test_unknown_source_and_missing_args(radar, tmp_path):
    with pytest.raises(ValueError, match="Unknown source"):
        loader.load(radar["syn"].work_dir, "unknown_source", tmp_path / "m")
    with pytest.raises(ValueError, match="isce_dir"):
        loader.load(radar["syn"].work_dir, "isce2", tmp_path / "m")
    with pytest.raises(ValueError, match="static_file, dem_file"):
        loader.load(radar["syn"].work_dir, "opera", tmp_path / "m", cslc_dir=tmp_path)
    assert not (tmp_path / "m").exists()


def test_source_error_leaves_no_outputs(geo, tmp_path):
    out = tmp_path / "m"
    with pytest.raises(ValueError, match="dem_datum"):
        loader.load(
            geo["syn"].work_dir,
            "opera",
            out,
            cslc_dir=geo["op"].cslc_dir,
            static_file=geo["op"].static_file,
            dem_file=geo["dem"],
            dem_datum="msl",
        )
    assert not (out / "inputs").exists()
    assert not (out / "metadata_manifest.json").exists()


def test_writer_failure_removes_partial_outputs(radar, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(loader, "write_geometry", boom)
    out = tmp_path / "m"
    with pytest.raises(RuntimeError, match="disk full"):
        load_radar(radar, out)
    assert not (out / "inputs" / "ifgramStack.h5").exists()
    assert not (out / "metadata_manifest.json").exists()


def _tree_bytes(root):
    out = {}
    for dp, _, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            with open(p, "rb") as f:
                out[os.path.relpath(p, root)] = f.read()
    return out


def test_failed_overwrite_keeps_previous_outputs(radar, tmp_path, monkeypatch):
    out = tmp_path / "m"
    load_radar(radar, out)
    before = _tree_bytes(out)
    assert before

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(loader, "write_geometry", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        load_radar(radar, out, overwrite=True)
    assert _tree_bytes(out) == before  # same files, same bytes, no staging leftovers


def test_failed_commit_restores_previous_outputs(radar, tmp_path, monkeypatch):
    out = tmp_path / "m"
    load_radar(radar, out)
    before = _tree_bytes(out)
    real_replace = os.replace

    def flaky(src, dst):
        if str(dst).endswith("metadata_manifest.json") and "backup" not in str(src):
            raise OSError("cannot replace manifest")
        return real_replace(src, dst)

    monkeypatch.setattr(loader.os, "replace", flaky)
    with pytest.raises(OSError, match="cannot replace manifest"):
        load_radar(radar, out, overwrite=True)
    monkeypatch.undo()
    assert _tree_bytes(out) == before


@pytest.fixture
def other_fs(tmp_path):
    """A directory on another filesystem than ``tmp_path``."""
    shm = "/dev/shm"
    if not os.path.isdir(shm) or os.stat(shm).st_dev == os.stat(tmp_path).st_dev:
        pytest.skip("no second filesystem")
    path = tempfile.mkdtemp(prefix="d2m_test_", dir=shm)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_inputs_linked_to_another_filesystem(radar, tmp_path, other_fs, monkeypatch):
    out = tmp_path / "m"
    out.mkdir()
    os.symlink(other_fs, out / "inputs")
    load_radar(radar, out)
    load_radar(radar, out, overwrite=True, ncorrlooks=7.5)
    names = ["geometryRadar.h5", "ifgramStack.h5"]
    assert sorted(os.listdir(other_fs)) == names
    assert sorted(os.listdir(out)) == ["inputs", "metadata_manifest.json"]

    before = _tree_bytes(other_fs), _tree_bytes(out)
    real_replace = os.replace

    def flaky(src, dst):
        if str(dst).endswith("metadata_manifest.json") and "backup" not in str(src):
            raise OSError("cannot replace manifest")
        return real_replace(src, dst)

    monkeypatch.setattr(loader.os, "replace", flaky)
    with pytest.raises(OSError, match="cannot replace manifest"):
        load_radar(radar, out, overwrite=True)
    monkeypatch.undo()
    assert (_tree_bytes(other_fs), _tree_bytes(out)) == before
    assert sorted(os.listdir(other_fs)) == names
    assert sorted(os.listdir(out)) == ["inputs", "metadata_manifest.json"]


def test_successful_overwrite_replaces_and_leaves_no_staging(radar, tmp_path):
    out = tmp_path / "m"
    load_radar(radar, out)
    load_radar(radar, out, overwrite=True, ncorrlooks=7.5)
    assert sorted(os.listdir(out)) == ["inputs", "metadata_manifest.json"]
    man = json.loads((out / "metadata_manifest.json").read_text())
    assert man["fields"]["NCORRLOOKS"]["source"] == "user"


def test_overwrite_with_other_geometry_type_removes_stale_file(radar, geo, tmp_path):
    out = tmp_path / "m"
    load_radar(radar, out)
    assert (out / "inputs" / "geometryRadar.h5").is_file()
    load_geo(geo, out, overwrite=True)
    assert (out / "inputs" / "geometryGeo.h5").is_file()
    assert not (out / "inputs" / "geometryRadar.h5").exists()


def test_grid_mismatch_with_source_rejected(radar, tmp_path, monkeypatch):
    """Source metadata whose grid differs from the Dolphin rasters must not be written."""
    import dolphin2mintpy.sources.isce2 as isce2

    real = isce2.build_isce2

    def wrong_grid(*a, **k):
        rec, geom, bperp = real(*a, **k)
        rec.set("LENGTH", int(rec.get("LENGTH")) + 1, "derived", "test")
        return rec, geom, bperp

    monkeypatch.setattr(isce2, "build_isce2", wrong_grid)
    with pytest.raises(ValueError, match="differs from the Dolphin rasters"):
        load_radar(radar, tmp_path / "m")
    assert not (tmp_path / "m" / "inputs").exists()


# ----------------------------------------------------------------------------- plumbing
def test_manifest_environment_and_acquisition_radar(radar, tmp_path):
    res = load_radar(radar, tmp_path / "m")
    ex = json.loads(res["manifest"].read_text())["extras"]
    env = ex["environment"]
    for key in ("python", "numpy", "h5py", "rasterio", "gdal", "mintpy", "pyyaml", "platform"):
        assert env[key], key
    assert env["dolphin2mintpy"] == __version__
    assert env["git_commit"] == "unknown" or len(env["git_commit"]) == 40
    assert env["git_dirty"] in (True, False, None)
    assert "isce" not in env  # the ISCE2 library is not used
    acq = ex["acquisition"]
    syn = radar["syn"]
    assert acq["dates"] == syn.dates and acq["num_pairs"] == len(syn.date12)
    assert acq["strides"] == list(syn.strides) and acq["half_window"] == [5, 14]
    assert acq["pass_direction"] in ("ASCENDING", "DESCENDING")
    assert acq["reference_date"] in syn.dates
    assert acq["source"] == "isce2"
    assert "n_pairs" not in acq
    assert {"relative_orbit", "subswaths", "platform", "max_bandwidth", "network_type"} <= set(acq)


def test_manifest_acquisition_geo(geo, tmp_path):
    res = load_geo(geo, tmp_path / "m")
    acq = json.loads(res["manifest"].read_text())["extras"]["acquisition"]
    assert acq["relative_orbit"] is not None and acq["platform"]
    assert acq["pass_direction"] in ("ASCENDING", "DESCENDING")
    assert acq["reference_date"] == geo["syn"].dates[0]
    assert acq["half_window"] == [5, 11] and acq["strides"] == list(geo["syn"].strides)


def test_allow_partial_dem_is_passed_only_when_set(geo, tmp_path, monkeypatch):
    import dolphin2mintpy.sources.opera as opera

    seen = []
    real = opera.build_opera

    def spy(*a, **k):
        seen.append(dict(k))
        k.pop("allow_partial_dem", None)  # the source module may not know the kwarg yet
        return real(*a, **k)

    monkeypatch.setattr(opera, "build_opera", spy)
    load_geo(geo, tmp_path / "a")
    load_geo(geo, tmp_path / "b", allow_partial_dem=True)
    assert "allow_partial_dem" not in seen[0]
    assert seen[1]["allow_partial_dem"] is True
    man = json.loads((tmp_path / "b" / "metadata_manifest.json").read_text())
    assert man["extras"]["loader"]["allow_partial_dem"] is True


def test_zeroed_mode_reaches_find_products_and_manifest(radar, tmp_path):
    syn = radar["syn"]
    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    # a lone zeroed unw file (no conncomp.zeroed) is ambiguous in auto mode
    d12 = syn.date12[0]
    shutil.copy(work / "unwrapped" / f"{d12}.unw.tif", work / "unwrapped" / f"{d12}.unw.zeroed.tif")
    kw = {"isce_dir": radar["iso"].isce_dir, "isce_meta": make_meta()}
    with pytest.raises(ValueError, match="--ignore-zeroed"):
        loader.load(work, "isce2", tmp_path / "m", **kw)
    res = loader.load(work, "isce2", tmp_path / "m", zeroed="ignore", **kw)
    info = json.loads(res["manifest"].read_text())["extras"]["loader"]
    assert info["zeroed_mode"] == "ignore" and info["zeroed_pairs"] == []


def test_manifest_stack_and_geometry_paths_are_absolute(geo, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = load_geo(geo, "rel_out")
    ex = json.loads(res["manifest"].read_text())["extras"]["loader"]
    for key in ("stack", "geometry"):
        assert os.path.isabs(ex[key]) and os.path.isfile(ex[key])
    assert ex["stack"] == str((tmp_path / "rel_out" / "inputs" / "ifgramStack.h5").resolve())


def test_load_prints_no_mintpy_staging_line(geo, tmp_path, capsys):
    load_geo(geo, tmp_path / "m")
    out = capsys.readouterr().out
    assert ".d2m_stage_" not in out and "create HDF5 file" not in out


def test_inputs_link_into_an_input_directory_is_refused(radar, tmp_path):
    target = Path(radar["iso"].isce_dir) / "linked_out"
    target.mkdir()
    out = tmp_path / "m"
    out.mkdir()
    os.symlink(target, out / "inputs")
    try:
        with pytest.raises(ValueError, match="is inside the --isce-dir input"):
            load_radar(radar, out)
        assert os.listdir(target) == []
    finally:
        target.rmdir()
    # the link now points nowhere: said before the conversion, not after it
    with pytest.raises(ValueError, match="does not exist"):
        load_radar(radar, out)
