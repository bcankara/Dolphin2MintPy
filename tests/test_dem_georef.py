"""ISCE2 ``.vrt`` DEM half-pixel georeference: detection, correction, manifest, validate.

``synth.write_isce_dem`` writes the files ISCE2 writes next to a geographic DEM (raw data,
``.xml`` with the pixel-centre ``startingvalue``, ENVI ``.hdr`` with the pixel corner) and a
``.vrt`` that, like ``isceobj/Image/Image.py renderVRT``, uses ``startingvalue`` as the corner.
The DEM is an exact plane, so a bilinear warp must reproduce the analytic height.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from pyproj import Transformer  # noqa: E402

from dolphin2mintpy import dolphin_io as dio  # noqa: E402
from dolphin2mintpy import loader  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy.sources import dem_georef as dg  # noqa: E402
from dolphin2mintpy.sources import opera  # noqa: E402


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("dem_geo")
    syn, op = synth.build_geo_case(root)
    return {"root": root, "syn": syn, "op": op}


def make_dem(geo, tmp_path, **kw):
    return synth.write_isce_dem(tmp_path / "dem", geo["op"], **kw)


def analytic(geo, dem):
    """Plane height at the centres of the Dolphin grid pixels."""
    syn = geo["syn"]
    gt, (length, width) = syn.geotransform, syn.out_shape
    xx = gt[0] + (np.arange(width) + 0.5) * gt[1]
    yy = gt[3] + (np.arange(length) + 0.5) * gt[5]
    lon, lat = Transformer.from_crs(syn.epsg, 4326, always_xy=True).transform(*np.meshgrid(xx, yy))
    return dem["height_fn"](lon, lat)


def warp(geo, path, georef=None):
    syn = geo["syn"]
    return opera.warp_dem(path, syn.geotransform, syn.out_shape, syn.epsg, georef=georef)


# --------------------------------------------------------------------------- detection
def test_vrt_with_xml_and_hdr_is_corrected_to_the_hdr_corner(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "half_pixel" and g.enabled and g.applied
    assert g.sidecar_kind == "isce_xml+envi_hdr"
    hdr = dg.read_envi_hdr_grid(dem["hdr"])
    assert (hdr["x0"], hdr["y0"]) == (dem["lon_min"], dem["lat_max"])
    # equal to the .hdr corner, bit for bit
    assert g.corrected_transform[0] == hdr["x0"] and g.corrected_transform[3] == hdr["y0"]
    assert g.corrected_transform[1] == dem["res"] and g.corrected_transform[5] == -dem["res"]
    # the .vrt origin was the pixel centre, half a pixel from the corner
    assert g.gdal_transform[0] == pytest.approx(dem["lon_min"] + dem["res"] / 2, abs=1e-12)
    assert g.axis_offsets_px == pytest.approx((0.5, 0.5), abs=1e-6)
    east, north = g.shift_m
    assert east == pytest.approx(-dem["res"] / 2 * 111320 * np.cos(np.deg2rad(36.07)), rel=0.01)
    assert north == pytest.approx(dem["res"] / 2 * 110950, rel=0.01)
    assert g.src_affine().c == hdr["x0"] and g.src_affine().f == hdr["y0"]


def test_xml_alone_gives_the_corner_within_rounding(geo, tmp_path):
    dem = make_dem(geo, tmp_path, with_hdr=False)
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "half_pixel" and g.sidecar_kind == "isce_xml"
    assert g.corrected_transform[0] == pytest.approx(dem["lon_min"], abs=1e-12)
    assert g.corrected_transform[3] == pytest.approx(dem["lat_max"], abs=1e-12)


def test_hdr_alone_is_enough(geo, tmp_path):
    dem = make_dem(geo, tmp_path, with_xml=False)
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "half_pixel" and g.sidecar_kind == "envi_hdr"
    assert g.corrected_transform[0] == dem["lon_min"] and g.corrected_transform[3] == dem["lat_max"]


def test_vrt_written_with_the_corner_is_consistent(geo, tmp_path):
    dem = make_dem(geo, tmp_path, centre_bug=False)
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "consistent" and not g.applied and g.corrected_transform is None
    assert g.src_affine() is None


def test_raw_file_read_through_its_hdr_is_consistent(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    assert dg.detect_dem_georef(dem["raw"]).status == "consistent"


def test_aux_xml_is_not_a_sidecar(geo, tmp_path):
    dem = make_dem(geo, tmp_path, with_xml=False, with_hdr=False)
    assert (tmp_path / "dem" / "dem.wgs84.aux.xml").is_file()
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "no_sidecar" and not g.applied


def test_geotiff_without_sidecar_is_untouched(geo, tmp_path):
    path, _ = synth.write_dem(tmp_path / "dem.tif", geo["op"])
    g = dg.detect_dem_georef(path)
    assert g.status == "no_sidecar" and g.corrected_transform is None and not g.applied


def test_other_offset_is_inconclusive_and_not_corrected(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    text = dem["vrt"].read_text()
    shifted = repr(dem["lon_min"] + 0.3 * dem["res"])
    # move the .vrt origin by 0.3 pixel from the corner: neither 0 nor 0.5
    start = text.index("<GeoTransform>") + len("<GeoTransform>")
    old_x = text[start : text.index(",", start)]
    dem["vrt"].write_text(text.replace(old_x, shifted, 1))
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "inconclusive" and not g.applied
    assert "neither 0 nor half a pixel" in g.message


def test_one_axis_half_pixel_is_inconclusive(geo, tmp_path):
    """renderVRT moves both axes; a half-pixel match on x only has another cause."""
    dem = make_dem(geo, tmp_path)
    text = dem["vrt"].read_text()
    start = text.index("<GeoTransform>") + len("<GeoTransform>")
    parts = [v.strip() for v in text[start : text.index("</GeoTransform>")].split(",")]
    parts[3] = repr(dem["lat_max"])  # y origin at the true corner, x origin still a centre
    dem["vrt"].write_text(text[:start] + ", ".join(parts) + text[text.index("</GeoTransform>") :])
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "inconclusive" and not g.applied and g.corrected_transform is None
    assert "one axis only" in g.message


def test_isce_written_map_info_header_is_ignored_and_the_xml_is_used(geo, tmp_path):
    """ISCE2 renderEnviHDR writes ``map_info`` (underscore) with the centre coordinate."""
    dem = make_dem(geo, tmp_path, with_hdr=False)
    centre_x, centre_y = dem["lon_min"] + dem["res"] / 2, dem["lat_max"] - dem["res"] / 2
    n_lines, n_samples = dem["shape"]
    dem["hdr"].write_text(
        "ENVI\n"
        f"samples = {n_samples}\nlines = {n_lines}\nbands = 1\n"
        f"map_info = {{Geographic Lat/Lon, 1.0, 1.0, {centre_x!r}, {centre_y!r}, "
        f"{dem['res']!r}, {dem['res']!r}, WGS-84}}\n"
    )
    assert dg.read_envi_hdr_grid(dem["hdr"]) is None
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "half_pixel" and g.sidecar_kind == "isce_xml"
    assert g.corrected_transform[0] == pytest.approx(dem["lon_min"], abs=1e-12)


def test_sidecar_of_another_size_is_inconclusive(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    text = dem["xml"].read_text()
    n = dem["shape"][1]
    dem["xml"].write_text(text.replace(f"<value>{n}</value>", f"<value>{n + 1}</value>", 1))
    dem["hdr"].unlink()
    g = dg.detect_dem_georef(dem["vrt"])
    assert g.status == "inconclusive" and "pixels" in g.message


def test_disabled_reports_the_condition_but_does_not_apply(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    g = dg.detect_dem_georef(dem["vrt"], enabled=False)
    assert g.status == "half_pixel" and g.corrected_transform is not None
    assert g.enabled is False and g.applied is False and g.src_affine() is None


def test_missing_dem_is_unreadable(tmp_path):
    g = dg.detect_dem_georef(tmp_path / "nope.vrt")
    assert g.status == "unreadable"


def test_to_dict_is_json_ready(geo, tmp_path):
    g = dg.detect_dem_georef(make_dem(geo, tmp_path)["vrt"])
    rec = json.loads(json.dumps(g.to_dict()))
    assert rec["status"] == "half_pixel" and rec["applied"] is True
    assert len(rec["corrected_transform"]) == 6 and len(rec["shift_m_east_north"]) == 2


# --------------------------------------------------------------------------- warping
def test_corrected_warp_reproduces_the_plane_and_the_raw_file(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    truth = analytic(geo, dem)
    g = dg.detect_dem_georef(dem["vrt"])
    fixed = warp(geo, dem["vrt"], g)
    plain = warp(geo, dem["vrt"])
    raw = warp(geo, dem["raw"])  # GDAL georeferences the raw file through the .hdr
    assert np.nanmax(np.abs(fixed - truth)) < 1e-2
    assert np.array_equal(fixed, raw, equal_nan=True)
    # the shifted georeference is wrong by about the height gradient times half a pixel
    assert np.nanmax(np.abs(plain - truth)) > 0.5


def test_xml_given_as_dem_is_read_through_its_data_file(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    assert dg.resolve_raster(dem["xml"]) == dem["raw"]
    assert np.array_equal(warp(geo, dem["xml"]), warp(geo, dem["raw"]), equal_nan=True)
    assert dg.detect_dem_georef(dem["xml"]).status == "consistent"
    only_vrt = tmp_path / "dem2"
    only_vrt.mkdir()
    for f in ("dem.wgs84", "dem.wgs84.vrt", "dem.wgs84.xml"):
        shutil.copy(tmp_path / "dem" / f, only_vrt / f)
    g = dg.detect_dem_georef(only_vrt / "dem.wgs84.xml")  # the raw file has no georeference
    assert g.raster.endswith(".vrt") and g.status == "half_pixel"


# --------------------------------------------------------------------------- build_opera
def build(geo, dem_path, **kw):
    syn, op = geo["syn"], geo["op"]
    return opera.build_opera(
        dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem_path, "ellipsoid", **kw
    )


def test_build_opera_corrects_and_records(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    rec, geom, _ = build(geo, dem["vrt"])
    valid = np.isfinite(geom["height"])
    truth = analytic(geo, dem)
    assert np.abs(geom["height"][valid] - truth[valid]).max() < 1e-2
    assert rec.get("DEM_GEOREF") == "corrected" and rec.source("DEM_GEOREF") == "derived"
    info = rec.extras["opera"]["dem_georef"]
    assert info["status"] == "half_pixel" and info["applied"] is True
    assert "renderVRT" in info["message"] and info["sidecar"].endswith(".hdr")


def test_build_opera_option_off_keeps_the_gdal_georeference(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    rec, geom, _ = build(geo, dem["vrt"], dem_georef_fix=False)
    truth = analytic(geo, dem)
    valid = np.isfinite(geom["height"])
    assert np.abs(geom["height"][valid] - truth[valid]).max() > 0.5
    assert rec.get("DEM_GEOREF") == "shifted_not_corrected"
    assert rec.source("DEM_GEOREF") == "user"
    info = rec.extras["opera"]["dem_georef"]
    assert info["status"] == "half_pixel" and info["applied"] is False and info["enabled"] is False


def test_build_opera_geotiff_records_no_sidecar(geo, tmp_path):
    path, hfn = synth.write_dem(tmp_path / "dem.tif", geo["op"])
    rec, _, _ = build(geo, path)
    assert rec.get("DEM_GEOREF") == "no_sidecar"
    assert rec.extras["opera"]["dem_georef"]["applied"] is False


def test_bperp_target_height_follows_the_corrected_dem(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    fixed, _, _ = build(geo, dem["vrt"])
    plain, _, _ = build(geo, dem["vrt"], dem_georef_fix=False)
    h_fixed = fixed.extras["bperp_timeseries"]["target"]["height_m"]
    h_plain = plain.extras["bperp_timeseries"]["target"]["height_m"]
    lon, lat = (
        fixed.extras["bperp_timeseries"]["target"]["lon"],
        fixed.extras["bperp_timeseries"]["target"]["lat"],
    )
    assert h_fixed == pytest.approx(float(dem["height_fn"](lon, lat)), abs=1e-2)
    assert abs(h_plain - h_fixed) > 0.1


# --------------------------------------------------------------------------- loader + validate
def load(geo, dem_path, out, **kw):
    syn, op = geo["syn"], geo["op"]
    return loader.load(
        syn.work_dir,
        "opera",
        out,
        cslc_dir=op.cslc_dir,
        static_file=op.static_file,
        dem_file=dem_path,
        dem_datum="ellipsoid",
        **kw,
    )


def by_name(report):
    return {c["name"]: c for c in report["checks"]}


def test_loaded_stack_validates_and_the_manifest_says_corrected(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    out = tmp_path / "mintpy"
    res = load(geo, dem["vrt"], out)
    man = json.loads(res["manifest"].read_text())
    assert man["fields"]["DEM_GEOREF"]["value"] == "corrected"
    assert man["extras"]["opera"]["dem_georef"]["applied"] is True
    assert man["extras"]["loader"]["dem_georef_fix"] is True
    rep = val.validate(geo["syn"].work_dir, out)
    checks = by_name(rep)
    assert checks["geometry.dem_georef"]["status"] == "PASS"
    assert "corrected" in checks["geometry.dem_georef"]["detail"]
    assert checks["geometry.source_reread.height"]["status"] == "PASS"
    assert rep["summary"]["status"] == "PASS", val.format_report(rep)


def test_validate_warns_when_the_shifted_dem_was_used(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    out = tmp_path / "mintpy"
    res = load(geo, dem["vrt"], out, dem_georef_fix=False)
    man = json.loads(res["manifest"].read_text())
    assert man["extras"]["loader"]["dem_georef_fix"] is False
    rep = val.validate(geo["syn"].work_dir, out)
    c = by_name(rep)["geometry.dem_georef"]
    assert c["status"] == "WARN" and "correction was off" in c["detail"]
    assert c["measured"]["manifest_applied"] is False
    # the height layer still equals what the loader's own georeference gives
    assert by_name(rep)["geometry.source_reread.height"]["status"] == "PASS"
    assert val.exit_code(rep) == 0


def test_validate_reread_uses_the_recorded_transform_when_the_sidecar_is_missing(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    out = tmp_path / "mintpy"
    load(geo, dem["vrt"], out)
    dem["xml"].unlink()
    dem["hdr"].unlink()
    rep = val.validate(geo["syn"].work_dir, out)
    assert by_name(rep)["geometry.source_reread.height"]["status"] == "PASS"


def test_validate_reread_flags_a_sidecar_that_disagrees_with_the_manifest(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    out = tmp_path / "mintpy"
    res = load(geo, dem["vrt"], out)
    mp = res["manifest"]
    man = json.loads(mp.read_text())
    t = man["extras"]["opera"]["dem_georef"]["corrected_transform"]
    t[0] += 3 * t[1]  # the record says something else than the sidecar now gives
    mp.write_text(json.dumps(man))
    rep = val.validate(geo["syn"].work_dir, out)
    c = by_name(rep)["geometry.source_reread.height"]
    # the reread cannot be trusted: reported as unverified (WARN), never as a silent PASS
    assert c["status"] == "WARN" and "recorded in the manifest" in json.dumps(c)


def test_validate_warning_names_the_undetectable_copy(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    out = tmp_path / "mintpy"
    load(geo, dem["vrt"], out, dem_georef_fix=False)
    c = by_name(val.validate(geo["syn"].work_dir, out))["geometry.dem_georef"]
    assert "cannot be detected" in c["detail"] and "GeoTIFF or VRT copied" in c["detail"]


def test_validate_warns_on_a_manifest_without_the_record(geo, tmp_path):
    dem = make_dem(geo, tmp_path)
    out = tmp_path / "mintpy"
    res = load(geo, dem["vrt"], out, dem_georef_fix=False)
    mp = res["manifest"]
    man = json.loads(mp.read_text())
    man["extras"]["opera"].pop("dem_georef")
    mp.write_text(json.dumps(man))
    c = by_name(val.validate(geo["syn"].work_dir, out))["geometry.dem_georef"]
    assert c["status"] == "WARN" and "no DEM georeference record" in c["detail"]
    assert c["measured"]["manifest_applied"] is None


def test_validate_passes_a_geotiff_dem_and_marks_radar_not_applicable(geo, tmp_path):
    path, _ = synth.write_dem(tmp_path / "dem.tif", geo["op"])
    out = tmp_path / "mintpy"
    load(geo, path, out)
    c = by_name(val.validate(geo["syn"].work_dir, out))["geometry.dem_georef"]
    assert c["status"] == "PASS" and c["measured"]["status"] == "no_sidecar"
    # a radar stack has no DEM: the check is reported as not applicable
    rsyn, _iso = synth.build_radar_case(tmp_path / "radar")
    assert by_name(_radar_report(tmp_path, rsyn, _iso))["geometry.dem_georef"]["status"] == "N/A"


def _radar_report(tmp_path, rsyn, iso):
    from test_isce2 import make_meta

    out = tmp_path / "mintpy_radar"
    loader.load(rsyn.work_dir, "isce2", out, isce_dir=iso.isce_dir, isce_meta=make_meta())
    return val.validate(rsyn.work_dir, out)
