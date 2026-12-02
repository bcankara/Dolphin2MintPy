"""``validate`` re-derives what the loader could get wrong in its own shared code.

Each test changes one rule in a loader module, loads with it, and runs ``validate`` while the
change is still in place (the change is in a module ``validate`` imports too, so a check that
used the same code would see the same wrong value and pass). The offsets that the loader
records in the manifest are re-derived from the source files.
"""

from __future__ import annotations

import ast
import inspect
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import synth
from test_isce2 import DR, SR0, make_meta

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")
pytest.importorskip("pyproj")

from dolphin2mintpy import geometry as geometry_mod  # noqa: E402
from dolphin2mintpy import loader  # noqa: E402
from dolphin2mintpy import orbit as orbit_mod  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy.sources import isce_xml  # noqa: E402
from dolphin2mintpy.sources import opera as opera_mod  # noqa: E402


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("vi_geo")
    syn, op = synth.build_geo_case(root, strides=(3, 3))
    dem, _ = synth.write_dem(root / "dem.tif", op)
    return {"syn": syn, "op": op, "dem": dem}


@pytest.fixture(scope="module")
def radar(tmp_path_factory):
    root = tmp_path_factory.mktemp("vi_radar")
    syn, iso = synth.build_radar_case(root)
    synth.write_isce_iw_xmls(iso.isce_dir, syn, iso.truth, SR0, DR)
    return {"syn": syn, "iso": iso}


@pytest.fixture(scope="module")
def radar_crop(tmp_path_factory):
    root = tmp_path_factory.mktemp("vi_crop")
    syn, iso = synth.build_radar_case(root, src_offset=(9, 6))
    synth.write_isce_iw_xmls(iso.isce_dir, syn, iso.truth, SR0, DR)
    return {"syn": syn, "iso": iso}


def load_geo(geo, out):
    return loader.load(
        geo["syn"].work_dir,
        "opera",
        out,
        cslc_dir=geo["op"].cslc_dir,
        static_file=geo["op"].static_file,
        dem_file=geo["dem"],
        dem_datum="ellipsoid",
    )


def load_radar(case, out, **kw):
    return loader.load(
        case["syn"].work_dir,
        "isce2",
        out,
        isce_dir=case["iso"].isce_dir,
        isce_meta=make_meta(),
        **kw,
    )


def checks(case, out):
    report = val.validate(case["syn"].work_dir, out)
    return {c["name"]: c for c in report["checks"]}


def patch_everywhere(monkeypatch, name, fn, modules):
    for mod in modules:
        monkeypatch.setattr(mod, name, fn)


# --------------------------------------------------------------------------- clean stacks
def test_clean_opera_stack_passes_the_new_checks(geo, tmp_path):
    load_geo(geo, tmp_path / "m")
    c = checks(geo, tmp_path / "m")
    for name in ("geometry.source_offset", "meta.azimuth_pixel_size", "geo.corner_ref"):
        assert c[name]["status"] == "PASS", c[name]
    assert c["geometry.source_reread.slantRangeDistance"]["status"] == "PASS"


def test_clean_isce2_stack_passes_the_offset_check(radar, tmp_path):
    load_radar(radar, tmp_path / "m")
    c = checks(radar, tmp_path / "m")["geometry.source_offset"]
    assert c["status"] == "PASS", c
    assert c["measured"]["traced_src_offset_x0y0"] == [0, 0]


def test_clean_cropped_isce2_stack_passes_the_offset_check(radar_crop, tmp_path):
    load_radar(radar_crop, tmp_path / "m")
    c = checks(radar_crop, tmp_path / "m")["geometry.source_offset"]
    assert c["status"] == "PASS", c
    assert c["measured"]["traced_src_offset_x0y0"] == [9, 6]
    assert "every chain ends in a raster of the full grid" in c["detail"]


# --------------------------------------------------------------------------- shared-code bugs
def test_stride_sampling_bug_in_the_shared_geometry_module_is_found(geo, tmp_path, monkeypatch):
    """Sampling one full-resolution pixel east of the phase sample, in both modules."""
    real = geometry_mod.strided_sample_transform

    def shifted(gt, strides):
        x0, dx, rx, y0, ry, dy = real(gt, strides)
        return (x0 + dx / strides[1], dx, rx, y0, ry, dy)

    patch_everywhere(monkeypatch, "strided_sample_transform", shifted, (geometry_mod, opera_mod))
    load_geo(geo, tmp_path / "m")
    c = checks(geo, tmp_path / "m")
    assert c["geometry.source_reread.height"]["status"] == "FAIL", c[
        "geometry.source_reread.height"
    ]


def test_corner_order_bug_in_the_shared_geometry_module_is_found(geo, tmp_path, monkeypatch):
    real = geometry_mod.corner_refs

    def swapped(*args, **kw):
        lat, lon = real(*args, **kw)
        return lat, [lon[1], lon[0], lon[3], lon[2]]

    patch_everywhere(monkeypatch, "corner_refs", swapped, (geometry_mod, opera_mod))
    load_geo(geo, tmp_path / "m")
    assert checks(geo, tmp_path / "m")["geo.corner_ref"]["status"] == "FAIL"


def test_orbit_position_bug_in_the_loader_orbit_module_is_found(geo, tmp_path, monkeypatch):
    """The orbit position used for the slant range is 10 m off, in the module validate shared."""
    real = orbit_mod.Orbit.state

    def moved(self, t):
        p, v, a = real(self, t)
        return p + 10.0 * p / np.linalg.norm(p), v, a

    monkeypatch.setattr(orbit_mod.Orbit, "state", moved)
    load_geo(geo, tmp_path / "m")
    c = checks(geo, tmp_path / "m")
    assert c["geometry.source_reread.slantRangeDistance"]["status"] == "FAIL"


def test_validate_does_not_use_the_loader_copies_of_these_rules(geo, radar, tmp_path, monkeypatch):
    """A broken loader helper changes nothing in validate: its own readings are used."""
    load_geo(geo, tmp_path / "g")
    load_radar(radar, tmp_path / "r")

    def boom(*a, **k):
        raise AssertionError("validate called a loader helper")

    for mod, name in (
        (geometry_mod, "strided_sample_transform"),
        (geometry_mod, "corner_refs"),
        (opera_mod, "_read_cslc"),
        (orbit_mod, "llh_to_ecef"),
        (isce_xml, "read_range_geometry"),
    ):
        monkeypatch.setattr(mod, name, boom)
    for case, out in ((geo, tmp_path / "g"), (radar, tmp_path / "r")):
        report = val.validate(case["syn"].work_dir, out)
        assert report["summary"]["n_fail"] == 0, val.format_report(report)
        assert report["summary"]["n_warn"] == 0, val.format_report(report)


def test_validate_source_has_no_import_of_the_shared_loader_rules():
    tree = ast.parse(Path(inspect.getsourcefile(val)).read_text(encoding="utf-8"))
    banned = {
        "strided_sample_transform",
        "corner_refs",
        "sample_shift",
        "_read_cslc",
        "llh_to_ecef",
        "read_range_geometry",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                if module.startswith("dolphin2mintpy.independent_"):
                    continue
                assert alias.name not in banned, (module, alias.name)


# --------------------------------------------------------------------------- offsets
def test_wrong_static_offset_in_the_manifest_is_found_and_does_not_fool_the_reread(geo, tmp_path):
    load_geo(geo, tmp_path / "m")

    mp = tmp_path / "m" / "metadata_manifest.json"
    man = json.loads(mp.read_text())

    def bump(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "static_offset_xy":
                    node[k] = [v[0] + 1, v[1]]
                else:
                    bump(v)
        elif isinstance(node, list):
            for v in node:
                bump(v)

    bump(man)
    mp.write_text(json.dumps(man))
    c = checks(geo, tmp_path / "m")
    assert c["geometry.source_offset"]["status"] == "FAIL", c["geometry.source_offset"]
    # the static layers are read at the offset found in the static file, not at the manifest's
    assert c["geometry.source_reread.incidenceAngle"]["status"] == "PASS"


@pytest.mark.parametrize("wrong", [(0, 6), (0, 0), (9, 0), (10, 6)])
def test_wrong_crop_offset_in_the_manifest_is_found(radar_crop, tmp_path, wrong):
    load_radar(radar_crop, tmp_path / "m")

    mp = tmp_path / "m" / "metadata_manifest.json"
    man = json.loads(mp.read_text())

    def rewrite(node):
        if isinstance(node, dict):
            for k, v in list(node.items()):
                if k == "src_offset_x0y0" and isinstance(v, list) and len(v) == 2:
                    node[k] = list(wrong)
                else:
                    rewrite(v)
        elif isinstance(node, list):
            for v in node:
                rewrite(v)

    rewrite(man)
    mp.write_text(json.dumps(man))
    c = checks(radar_crop, tmp_path / "m")["geometry.source_offset"]
    assert c["status"] == "FAIL", c
    assert "[9, 6]" in json.dumps(c["measured"])


def test_crop_offset_that_the_files_cannot_prove_is_a_warning(radar_crop, tmp_path):
    """The inputs name a raster of another size: the offset is a claim, not a finding."""
    import yaml

    work = tmp_path / "dolphin"
    shutil.copytree(radar_crop["syn"].work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    new = []
    full_l, full_w = radar_crop["syn"].full_shape
    lin, win = radar_crop["syn"].in_shape
    for c in radar_crop["syn"].cslc_files:
        q = tmp_path / "slc" / Path(c).name
        synth.write_slc_vrt(q, (win, lin), src_offset=(9, 6), full_xy=(full_w + 10, full_l + 10))
        new.append(str(q))
    cfg["cslc_file_list"] = new
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    out = tmp_path / "m"
    loader.load(
        radar_crop["syn"].work_dir,
        "isce2",
        out,
        isce_dir=radar_crop["iso"].isce_dir,
        isce_meta=make_meta(),
    )
    report = val.validate(work, out)
    c = next(x for x in report["checks"] if x["name"] == "geometry.source_offset")
    assert c["status"] == "WARN" and "not certain" in c["detail"], c


# --------------------------------------------------------------------------- azimuth pixel size
@pytest.mark.parametrize("factor", [1.1, 0.9, 1.01])
def test_wrong_azimuth_pixel_size_in_an_opera_stack_fails(geo, tmp_path, factor):
    load_geo(geo, tmp_path / "m")
    with h5py.File(tmp_path / "m" / "inputs" / "ifgramStack.h5", "r+") as f:
        f.attrs["AZIMUTH_PIXEL_SIZE"] = str(float(f.attrs["AZIMUTH_PIXEL_SIZE"]) * factor)
    c = checks(geo, tmp_path / "m")["meta.azimuth_pixel_size"]
    assert c["status"] == "FAIL", c


def test_azimuth_pixel_size_is_not_applicable_to_a_radar_stack(radar, tmp_path):
    load_radar(radar, tmp_path / "m")
    assert checks(radar, tmp_path / "m")["meta.azimuth_pixel_size"]["status"] == "N/A"
