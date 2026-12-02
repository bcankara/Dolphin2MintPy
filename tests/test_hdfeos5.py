"""MintPy's ``save_hdfeos5`` runs on the attributes ``load`` writes, for both sources.

The attributes are the ones the loader produced; nothing is added before ``save_hdfeos5`` runs.
Each key it reads has a provenance entry in the manifest. ``PLATFORM`` is MintPy's Sentinel-1
name and ``D2M_MISSION`` holds the exact missions, including a stack that mixes S1C and S1D.
"""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest
import synth
from hdfeos5_support import run_save_hdfeos5
from test_isce2 import DR, SR0, make_meta

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import loader  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy.sources import isce2 as isce2_src  # noqa: E402

#: keys MintPy's save_hdfeos5 reads for the metadata it writes
HDFEOS5_KEYS = ("beam_mode", "relative_orbit", "beam_swath", "POLARIZATION", "PLATFORM")


def _load_opera(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    out = tmp_path / "mintpy"
    loader.load(
        syn.work_dir,
        "opera",
        out,
        cslc_dir=op.cslc_dir,
        static_file=op.static_file,
        dem_file=dem,
        dem_datum="ellipsoid",
    )
    return syn, out


def _add_unit(xml_path, unit):
    tree = ET.parse(xml_path)
    inst = next(c for c in tree.getroot().iter("component") if c.get("name") == "instance")
    for prop in inst.findall("property"):
        if prop.get("name") in ("mission", "spacecraftname"):
            inst.remove(prop)
    prop = ET.SubElement(inst, "property", name="mission")
    ET.SubElement(prop, "value").text = unit
    tree.write(xml_path)


def _load_isce2(tmp_path, units=None):
    syn, iso = synth.build_radar_case(tmp_path / "in")
    ref_xml, _ = synth.write_isce_iw_xmls(iso.isce_dir, syn, iso.truth, SR0, DR)
    over = {}
    if units:
        over["spacecraftName"] = units[0]
        _add_unit(ref_xml, units[0])
        for date, unit in zip(syn.dates[1:], units[1:], strict=False):
            _add_unit(iso.isce_dir / "secondarys" / date / "IW2.xml", unit)
    out = tmp_path / "mintpy"
    loader.load(
        syn.work_dir,
        "isce2",
        out,
        isce_dir=iso.isce_dir,
        meta_file=ref_xml,
        isce_meta=make_meta(**over),
    )
    return syn, out


def _manifest(out):
    return json.loads((out / "metadata_manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("source", ["opera", "isce2"])
def test_save_hdfeos5_runs_on_the_loaded_attributes(source, tmp_path):
    syn, out = (_load_opera if source == "opera" else _load_isce2)(tmp_path)
    with h5py.File(out / "inputs" / "ifgramStack.h5") as f:
        have = set(f.attrs)
    assert set(HDFEOS5_KEYS) <= have
    result = run_save_hdfeos5(out, tmp_path / "he5")
    attrs = result["attrs"]
    assert attrs["mission"] == "S1"
    assert attrs["beam_mode"] == "IW"
    assert attrs["polarization"] == "VV"
    assert attrs["scene_footprint"].startswith("POLYGON((")
    assert result["name"].startswith("S1_IW2_")
    fields = _manifest(out)["fields"]
    for key in HDFEOS5_KEYS:
        assert fields[key]["source"] and fields[key]["detail"], key


def test_isce2_hdfeos5_name_carries_the_track_and_both_frames(tmp_path):
    syn, out = _load_isce2(tmp_path)
    fields = _manifest(out)["fields"]
    result = run_save_hdfeos5(out, tmp_path / "he5")
    track = int(fields["relative_orbit"]["value"])
    assert f"_{track:03d}_" in result["name"]
    assert result["attrs"]["relative_orbit"] == str(track)
    assert fields["first_frame"]["source"] == "isce2_xml"
    assert fields["PRF"]["source"] == "isce2_xml"


def test_opera_records_what_the_cslc_cannot_give(tmp_path):
    syn, out = _load_opera(tmp_path)
    fields = _manifest(out)["fields"]
    assert fields["beam_mode"]["source"] == "derived"
    assert fields["POLARIZATION"]["source"] == "opera_cslc"
    assert "first_frame" not in fields and "PRF" not in fields  # not in the CSLC: not invented


# --------------------------------------------------------------------------- PLATFORM / mission
def test_mixed_missions_of_an_opera_stack(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    for k, path in enumerate(op.cslc_files):
        with h5py.File(path, "r+") as f:
            key = "metadata/processing_information/input_burst_metadata/platform_id"
            del f[key]
            f[key] = np.bytes_("S1C" if k % 2 == 0 else "S1D")
    out = tmp_path / "mintpy"
    loader.load(
        syn.work_dir,
        "opera",
        out,
        cslc_dir=op.cslc_dir,
        static_file=op.static_file,
        dem_file=dem,
        dem_datum="ellipsoid",
    )
    with h5py.File(out / "inputs" / "ifgramStack.h5") as f:
        assert f.attrs["PLATFORM"] == "sen"
        assert f.attrs["D2M_MISSION"] == "S1C,S1D"
    manifest = _manifest(out)
    assert manifest["fields"]["D2M_MISSION"]["value"] == "S1C,S1D"
    assert manifest["extras"]["acquisition"]["platform"] == ["S1C", "S1D"]
    by = {c["name"]: c for c in val.validate(syn.work_dir, out)["checks"]}
    assert by["meta.platform"]["status"] == "PASS", by["meta.platform"]
    assert run_save_hdfeos5(out, tmp_path / "he5")["attrs"]["mission"] == "S1"


def test_mixed_missions_of_an_isce2_stack(tmp_path):
    syn, out = _load_isce2(tmp_path, units=["S1C", "S1D", "S1C", "S1D", "S1D", "S1D", "S1C"])
    with h5py.File(out / "inputs" / "ifgramStack.h5") as f:
        assert f.attrs["PLATFORM"] == "sen"
        assert f.attrs["D2M_MISSION"] == "S1C,S1D"
    manifest = _manifest(out)
    assert manifest["fields"]["D2M_MISSION"]["source"] == "isce2_xml"
    assert manifest["extras"]["acquisition"]["platform"] == ["S1C", "S1D"]
    by = {c["name"]: c for c in val.validate(syn.work_dir, out)["checks"]}
    assert by["meta.platform"]["status"] == "PASS", by["meta.platform"]


def test_isce2_missions_come_from_the_reference_and_secondary_products(tmp_path):
    syn, iso = synth.build_radar_case(tmp_path / "in")
    ref_xml, _ = synth.write_isce_iw_xmls(iso.isce_dir, syn, iso.truth, SR0, DR)
    _add_unit(ref_xml, "S1C")
    _add_unit(iso.isce_dir / "secondarys" / syn.dates[1] / "IW2.xml", "S1D")
    meta = {"spacecraftName": "S1C"}
    got = isce2_src._missions(meta, ref_xml, syn.dates, iso.isce_dir)
    assert got == ["S1C", "S1D"]
    assert isce2_src._missions({}, None, syn.dates, iso.isce_dir) == []


def _platform_report(good_out, syn, tmp_path, **attrs):
    dst = tmp_path / "copy"
    shutil.copytree(good_out, dst)
    with h5py.File(dst / "inputs" / "ifgramStack.h5", "r+") as f:
        for key, value in attrs.items():
            if value is None:
                del f.attrs[key]
            else:
                f.attrs[key] = value
    return {c["name"]: c for c in val.validate(syn.work_dir, dst)["checks"]}["meta.platform"]


def test_validate_checks_the_mission_attribute(tmp_path):
    syn, out = _load_opera(tmp_path)
    assert _platform_report(out, syn, tmp_path)["status"] == "PASS"
    c = _platform_report(out, syn, tmp_path / "a", D2M_MISSION="ENVISAT")
    assert c["status"] == "FAIL" and "not Sentinel-1" in c["detail"]
    c = _platform_report(out, syn, tmp_path / "b", D2M_MISSION="S1D")
    assert c["status"] == "FAIL" and "manifest recorded" in c["detail"]
    c = _platform_report(out, syn, tmp_path / "c", D2M_MISSION=None)
    assert c["status"] == "WARN" and "D2M_MISSION missing" in c["detail"]
    c = _platform_report(out, syn, tmp_path / "d", PLATFORM="Sen")
    assert c["status"] == "FAIL"  # the manifest recorded 'sen'
