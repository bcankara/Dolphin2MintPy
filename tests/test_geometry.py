"""Shared geometry rules: stride sampling position, corner order, angle wrap, OPERA identity."""

import datetime as dt
import shutil

import h5py
import numpy as np
import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")
pytest.importorskip("pyproj")

from dolphin2mintpy import dolphin_io as dio  # noqa: E402
from dolphin2mintpy import loader  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy.geometry import (  # noqa: E402
    ang_diff,
    corner_refs,
    sample_shift,
    strided_sample_transform,
)
from dolphin2mintpy.sources import opera  # noqa: E402


# ======================================================================================
# pure helpers
# ======================================================================================
def test_ang_diff_wraps_to_half_open_interval():
    assert ang_diff(179.0, -179.0) == pytest.approx(-2.0)
    assert ang_diff(-179.0, 179.0) == pytest.approx(2.0)
    assert ang_diff(100.0, 100.0) == 0.0
    assert ang_diff(190.0, 10.0) == pytest.approx(-180.0)
    np.testing.assert_allclose(ang_diff(np.array([359.0, 1.0]), np.array([1.0, 359.0])), [-2, 2])


@pytest.mark.parametrize("stride, shift", [(1, 0.0), (2, 0.5), (3, 0.0), (4, 0.5), (5, 0.0)])
def test_sample_shift_is_zero_for_odd_and_half_a_pixel_for_even_strides(stride, shift):
    assert sample_shift(stride) == shift


def test_odd_strides_leave_the_transform_untouched():
    gt = (724440.0, 15.0, 0.0, 4022520.0, 0.0, -30.0)
    assert strided_sample_transform(gt, (3, 3)) == gt
    assert strided_sample_transform(gt, (1, 5)) == gt


def test_even_strides_move_the_origin_by_half_a_full_resolution_pixel():
    gt = (724440.0, 10.0, 0.0, 4022520.0, 0.0, -20.0)  # 5 x 10 m pixels, strides (2, 2)
    x0, dx, _, y0, _, dy = strided_sample_transform(gt, (2, 2))
    assert (dx, dy) == (10.0, -20.0)
    assert x0 == 724440.0 + 2.5 and y0 == 4022520.0 - 5.0
    # (2, 3): only the even axis moves
    gt = (0.0, 15.0, 0.0, 0.0, 0.0, -20.0)
    assert strided_sample_transform(gt, (2, 3)) == (0.0, 15.0, 0.0, -5.0, 0.0, -20.0)


@pytest.mark.parametrize(
    "direction, look, near_is_west, first_is_south",
    [
        ("ASCENDING", "right", True, True),
        ("DESCENDING", "right", False, False),
        ("ASCENDING", "left", False, True),
        ("DESCENDING", "left", True, False),
    ],
)
def test_corner_refs_follow_the_radar_order(direction, look, near_is_west, first_is_south):
    north, south, west, east = 4_000_000.0, 3_990_000.0, 700_000.0, 710_000.0
    lat, lon = corner_refs(west, north, 10.0, -10.0, 1000, 1000, direction, look)
    first, last = (south, north) if first_is_south else (north, south)
    near, far = (west, east) if near_is_west else (east, west)
    assert lat == [first, first, last, last]
    assert lon == [near, far, near, far]


def test_corner_refs_match_prep_hyp3_for_ascending_and_descending():
    """MintPy ``prep_hyp3.py``: ascending 1=(S,W) 2=(S,E) 3=(N,W) 4=(N,E); descending reversed."""
    n, s, w, e = 10.0, 0.0, 100.0, 120.0
    lat, lon = corner_refs(w, n, 2.0, -2.0, 5, 10, "ASCENDING")
    assert (lat, lon) == ([s, s, n, n], [w, e, w, e])
    lat, lon = corner_refs(w, n, 2.0, -2.0, 5, 10, "DESCENDING")
    assert (lat, lon) == ([n, n, s, s], [e, w, e, w])


# ======================================================================================
# one sampling position for static layers, DEM and slant range
# ======================================================================================
def _plane(x, y):
    return 300.0 + 0.30 * (np.asarray(x) - X0) + 0.20 * (np.asarray(y) - Y0)


def _write_utm_dem(path, x0, y0, epsg=32610):
    """5 x 10 m DEM in the grid CRS, 200 x 100 pixels, height a plane in x and y.

    GDAL's bilinear warp widens its kernel when the output pixel is larger than the source
    pixel; a plane is reproduced exactly by that symmetric kernel at any stride.
    """
    import rasterio
    from rasterio.transform import Affine

    ii, jj = np.mgrid[0:100, 0:200]
    xx = x0 - 100 + 5.0 * (jj + 0.5)
    yy = y0 + 100 - 10.0 * (ii + 0.5)
    dem = _plane(xx, yy).astype(np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=200,
        height=100,
        count=1,
        dtype="float32",
        crs=f"EPSG:{epsg}",
        transform=Affine(5.0, 0.0, x0 - 100, 0.0, -10.0, y0 + 100),
        nodata=-9999.0,
    ) as dst:
        dst.write(dem, 1)
    return path


FULL = (60, 90)
X0 = synth.CSLC_X0_CENTER - synth.CSLC_DX / 2
Y0 = synth.CSLC_Y0_CENTER - synth.CSLC_DY / 2


@pytest.fixture(scope="module")
def sampling_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("sampling")
    syn, op = synth.build_geo_case(root)
    dem = _write_utm_dem(root / "dem_utm.tif", X0, Y0)
    orbit = opera._read_cslc(op.cslc_files[0])["orbit"]
    gt_full = (X0, synth.CSLC_DX, 0.0, Y0, 0.0, synth.CSLC_DY)
    dem_full = opera.warp_dem(dem, gt_full, FULL, 32610)
    slant_full, _ = opera.slant_range_grid(
        orbit, gt_full, FULL, 32610, np.zeros(FULL), np.ones(FULL, bool), step=1
    )
    return {
        "root": root,
        "op": op,
        "dem": dem,
        "orbit": orbit,
        "dem_full": dem_full,
        "slant_full": slant_full,
    }


def _strided(stride):
    sy, sx = stride
    lout, wout = FULL[0] // sy, FULL[1] // sx
    gt = (X0, synth.CSLC_DX * sx, 0.0, Y0, 0.0, synth.CSLC_DY * sy)
    return gt, (lout, wout)


@pytest.mark.parametrize("stride", [(1, 1), (3, 3), (3, 9), (2, 2), (2, 4), (4, 2), (2, 3), (5, 2)])
def test_static_dem_and_slant_range_sample_the_same_position(sampling_case, stride):
    """For any stride the three layers read the full-resolution pixel s//2 + k*s."""
    sy, sx = stride
    gt, out = _strided(stride)
    # full-resolution reference, evaluated at every full-resolution pixel centre
    expect = sampling_case["dem_full"][sy // 2 :: sy, sx // 2 :: sx][: out[0], : out[1]]
    got = opera.warp_dem(sampling_case["dem"], gt, out, 32610, strides=stride)
    np.testing.assert_allclose(got, expect, atol=1e-3)

    # slant range: step=1 evaluates every pixel (no interpolation)
    height = np.zeros(out)
    valid = np.ones(out, bool)
    slant, _ = opera.slant_range_grid(
        sampling_case["orbit"], gt, out, 32610, height, valid, step=1, strides=stride
    )
    full = sampling_case["slant_full"]
    np.testing.assert_allclose(
        slant, full[sy // 2 :: sy, sx // 2 :: sx][: out[0], : out[1]], atol=1e-6
    )

    # static layer: the pixel-centre x coordinate of the sample, as slice_static reads it
    xs = X0 + synth.CSLC_DX * (np.arange(FULL[1]) + 0.5)
    ys = Y0 + synth.CSLC_DY * (np.arange(FULL[0]) + 0.5)
    xg, yg = np.meshgrid(xs, ys)
    sx_pos = opera.slice_static(xg, (0, 0), stride, out)
    sy_pos = opera.slice_static(yg, (0, 0), stride, out)
    np.testing.assert_allclose(got, _plane(sx_pos, sy_pos), atol=1e-3)


def test_even_stride_dem_sample_is_not_the_label_position(sampling_case):
    """Without the stride the even-stride DEM is read at the block centre: it must differ."""
    gt, out = _strided((2, 2))
    label = opera.warp_dem(sampling_case["dem"], gt, out, 32610)  # block centre
    sample = opera.warp_dem(sampling_case["dem"], gt, out, 32610, strides=(2, 2))
    assert np.abs(label - sample).max() > 0.05


@pytest.mark.parametrize("stride", [(3, 3), (3, 9), (1, 1), (5, 5)])
def test_odd_stride_outputs_are_byte_identical_to_the_unshifted_call(sampling_case, stride):
    gt, out = _strided(stride)
    a = opera.warp_dem(sampling_case["dem"], gt, out, 32610)
    b = opera.warp_dem(sampling_case["dem"], gt, out, 32610, strides=stride)
    assert a.tobytes() == b.tobytes()
    h = np.full(out, 250.0)
    valid = np.ones(out, bool)
    s1, _ = opera.slant_range_grid(sampling_case["orbit"], gt, out, 32610, h, valid)
    s2, _ = opera.slant_range_grid(sampling_case["orbit"], gt, out, 32610, h, valid, strides=stride)
    assert s1.tobytes() == s2.tobytes()


@pytest.mark.parametrize("strides", [(2, 2), (2, 4)])
def test_even_stride_load_validates_and_records_the_convention(tmp_path, strides):
    syn, op = synth.build_geo_case(tmp_path / "in", strides=strides)
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    out = tmp_path / "mp"
    loader.load(
        syn.work_dir,
        "opera",
        out,
        cslc_dir=op.cslc_dir,
        static_file=op.static_file,
        dem_file=dem,
        dem_datum="ellipsoid",
    )
    import json

    man = json.loads((out / "metadata_manifest.json").read_text())
    sampling = man["extras"]["opera"]["stride_sampling"]
    assert sampling["sample_minus_label_px_yx"] == [
        sample_shift(strides[0]),
        sample_shift(strides[1]),
    ]
    east, north = sampling["sample_minus_label_m_east_north"]
    assert east == pytest.approx(sample_shift(strides[1]) * synth.CSLC_DX)
    assert north == pytest.approx(sample_shift(strides[0]) * synth.CSLC_DY)
    rep = val.validate(syn.work_dir, out)
    reread = {c["name"]: c["status"] for c in rep["checks"] if "source_reread" in c["name"]}
    assert reread and set(reread.values()) <= {"PASS", "N/A"}, val.format_report(rep)
    assert "PASS" in reread.values(), val.format_report(rep)
    assert rep["summary"]["n_fail"] == 0, val.format_report(rep)

    # negative control: a validator that read the block centre would see the difference
    from dolphin2mintpy import independent_source as isrc

    orig = isrc.sample_centre
    try:
        isrc.sample_centre = lambda first, step, stride, index: (
            first + (np.asarray(index) * stride + stride / 2.0) * (step / stride)
        )
        rep2 = val.validate(syn.work_dir, out)
    finally:
        isrc.sample_centre = orig
    by = {c["name"]: c["status"] for c in rep2["checks"]}
    assert by["geometry.source_reread.height"] == "FAIL"


def test_odd_stride_load_records_a_zero_shift(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    rec, _geom, _ = opera.build_opera(
        dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem, "ellipsoid"
    )
    s = rec.extras["opera"]["stride_sampling"]
    assert s["sample_minus_label_px_yx"] == [0.0, 0.0]
    assert s["sample_minus_label_m_east_north"] == [0.0, 0.0]


# ======================================================================================
# polarisation
# ======================================================================================
@pytest.fixture(scope="module")
def hh_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("hh")
    syn, op = synth.build_geo_case(root, pol="HH")
    dem, _ = synth.write_dem(root / "dem.tif", op)
    return syn, op, dem


def test_hh_product_loads_and_records_the_polarisation(hh_case):
    syn, op, dem = hh_case
    with h5py.File(op.cslc_files[0]) as f:
        assert "HH" in f["data"] and "VV" not in f["data"]
    rec, geom, _ = opera.build_opera(
        dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem, "ellipsoid"
    )
    pol = rec.extras["opera"]["polarisation"]
    assert pol == {
        "polarisation": "HH",
        "cslc_dataset": "/data/HH",
        "dolphin_subdataset": "/data/HH",
        "datasets_in_file": ["HH"],
        "selected_by": "only dataset in the file",
    }
    assert geom["height"].shape == syn.out_shape


def test_read_cslc_shape_comes_from_the_coordinates(hh_case):
    _syn, op, _dem = hh_case
    info = opera._read_cslc(op.cslc_files[0])
    assert info["shape"] == (op.y_coords.size, op.x_coords.size)
    assert info["polarisation"] == "HH" and info["polarisation_dataset"] == "HH"


def test_cslc_without_a_raster_dataset_still_gives_the_grid_size(tmp_path, hh_case):
    """The grid size does not need the data array."""
    _syn, op, _dem = hh_case
    copy = tmp_path / op.cslc_files[0].name
    shutil.copy(op.cslc_files[0], copy)
    with h5py.File(copy, "r+") as f:
        del f["data/HH"]
    info = opera._read_cslc(copy)
    assert info["shape"] == (op.y_coords.size, op.x_coords.size)
    assert info["polarisation"] == "HH" and info["polarisation_dataset"] is None


def test_polarisation_dataset_and_metadata_must_agree(tmp_path, hh_case):
    _syn, op, _dem = hh_case
    copy = tmp_path / op.cslc_files[0].name
    shutil.copy(op.cslc_files[0], copy)
    with h5py.File(copy, "r+") as f:
        del f["metadata/processing_information/input_burst_metadata/polarization"]
        f["metadata/processing_information/input_burst_metadata/polarization"] = np.bytes_("VV")
    with pytest.raises(ValueError, match="polarization"):
        opera._read_cslc(copy)


def test_dolphin_subdataset_must_name_the_cslc_dataset(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in", pol="HH")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    cfg = syn.work_dir / "dolphin_config.yaml"
    cfg.write_text(cfg.read_text().replace("/data/HH", "/data/VV"))
    with pytest.raises(ValueError, match="/data/VV"):
        opera.build_opera(
            dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem, "ellipsoid"
        )


def test_polarisation_must_not_change_between_dates(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    other = op.cslc_files[1]
    with h5py.File(other, "r+") as f:
        f["data/HH"] = f["data/VV"][()]
        del f["data/VV"]
        del f["metadata/processing_information/input_burst_metadata/polarization"]
        f["metadata/processing_information/input_burst_metadata/polarization"] = np.bytes_("HH")
    cfg = syn.work_dir / "dolphin_config.yaml"
    with pytest.raises(ValueError, match="polarisation differs"):
        opera.build_opera(
            dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem, "ellipsoid"
        )
    assert cfg.exists()


# ======================================================================================
# acquisition time across midnight UTC
# ======================================================================================
def _info(path, start, stop, **over):
    base = {
        "path": path,
        "burst_id": "t137_292329_iw2",
        "track": 137,
        "pass_direction": "ASCENDING",
        "epsg": 32610,
        "shape": (10, 10),
        "look_direction": "right",
        "polarisation": "VV",
        "x_spacing": 5.0,
        "y_spacing": -10.0,
        "x_first": 0.0,
        "x_last": 45.0,
        "y_first": 0.0,
        "y_last": -90.0,
        "wavelength": 0.0554,
        "sensing_start": start,
        "sensing_stop": stop,
        "platform": "S1A",
    }
    base.update(over)
    return base


class _Path:
    name = "x.h5"


def test_midnight_utc_does_not_split_one_burst():
    """23:59:57 on one date and 00:00:01 on the next acquisition of the same burst."""
    a = _info(
        _Path, dt.datetime(2024, 1, 1, 23, 59, 56), dt.datetime(2024, 1, 1, 23, 59, 58)
    )  # mid 23:59:57
    b = _info(
        _Path, dt.datetime(2024, 1, 13, 23, 59, 59), dt.datetime(2024, 1, 14, 0, 0, 3)
    )  # mid 00:00:01, sensing_start still on the 13th
    out = opera._check_consistency({"20240101": a, "20240113": b}, None)
    assert out["sensing_mid_spread_s"] == pytest.approx(4.0)


def test_a_real_time_of_day_spread_is_still_refused():
    a = _info(_Path, dt.datetime(2024, 1, 1, 1, 0, 0), dt.datetime(2024, 1, 1, 1, 0, 3))
    b = _info(_Path, dt.datetime(2024, 1, 13, 1, 1, 0), dt.datetime(2024, 1, 13, 1, 1, 3))
    with pytest.raises(ValueError, match="spreads"):
        opera._check_consistency({"20240101": a, "20240113": b}, None)


def test_circular_diff_values():
    assert opera._circular_diff(86397.0, 1.0) == pytest.approx(-4.0)
    assert opera._circular_diff(1.0, 86397.0) == pytest.approx(4.0)
    assert opera._circular_diff(100.0, 90.0) == pytest.approx(10.0)


# ======================================================================================
# static layer identity
# ======================================================================================
@pytest.fixture
def op_case(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    return syn, op, dem


def _build(syn, op, dem):
    return opera.build_opera(
        dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem, "ellipsoid"
    )


def test_matching_static_identity_is_recorded(op_case):
    syn, op, dem = op_case
    rec, _g, _b = _build(syn, op, dem)
    ident = rec.extras["opera"]["static_identity"]
    assert ident == {
        "burst_id": "t137_292329_iw2",
        "track_number": 137,
        "look_direction": "right",
        "pass_direction": "ASCENDING",
        "matches_cslc": True,
        "unconfirmed": [],
    }
    assert "STATIC_IDENTITY" not in rec


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("burst_id", np.bytes_("t144_308015_iw2"), "burst"),
        ("track_number", np.int64(144), "track number"),
    ],
)
def test_static_of_another_burst_or_track_is_refused(op_case, field, value, message):
    syn, op, dem = op_case
    with h5py.File(op.static_file, "r+") as f:
        del f[f"identification/{field}"]
        f[f"identification/{field}"] = value
    with pytest.raises(ValueError, match=message):
        _build(syn, op, dem)


def test_static_without_identity_fields_is_a_labelled_fallback(op_case):
    syn, op, dem = op_case
    with h5py.File(op.static_file, "r+") as f:
        del f["identification"]
    rec, _g, _b = _build(syn, op, dem)
    assert rec.source("STATIC_IDENTITY") == "fallback"
    assert any("STATIC_IDENTITY" in w for w in rec.warnings)
    assert set(rec.extras["opera"]["static_identity"]["unconfirmed"]) == {
        "burst_id",
        "track_number",
    }


def test_read_static_identity_of_the_synthetic_file(op_case):
    _syn, op, _dem = op_case
    assert opera.read_static_identity(op.static_file) == {
        "burst_id": "t137_292329_iw2",
        "track_number": 137,
        "look_direction": "right",
        "pass_direction": "ASCENDING",
    }


def test_validate_static_identity_check_passes_and_fails(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    out = tmp_path / "mp"
    loader.load(
        syn.work_dir,
        "opera",
        out,
        cslc_dir=op.cslc_dir,
        static_file=op.static_file,
        dem_file=dem,
        dem_datum="ellipsoid",
    )
    by = {c["name"]: c for c in val.validate(syn.work_dir, out)["checks"]}
    assert by["geometry.static_identity"]["status"] == "PASS"
    # the static file is swapped for one of another burst after the load
    with h5py.File(op.static_file, "r+") as f:
        del f["identification/burst_id"]
        f["identification/burst_id"] = np.bytes_("t144_308015_iw2")
    by = {c["name"]: c for c in val.validate(syn.work_dir, out)["checks"]}
    assert by["geometry.static_identity"]["status"] == "FAIL"
    assert "burst_id" in by["geometry.static_identity"]["detail"]


def test_burst_id_is_compared_case_insensitively(op_case):
    syn, op, dem = op_case
    with h5py.File(op.static_file, "r+") as f:
        del f["identification/burst_id"]
        f["identification/burst_id"] = np.bytes_("T137_292329_IW2")
    rec, _g, _b = _build(syn, op, dem)
    assert rec.extras["opera"]["static_identity"]["burst_id"] == "t137_292329_iw2"


def test_static_of_another_unit_and_year_is_accepted(op_case, tmp_path):
    """STATIC product of S1B (2018) with CSLC files of S1C: mission and platform are not compared.

    Pass and look direction are recorded but are not part of the identity either.
    """
    syn, op, dem = op_case
    _set_platform(op, "S1C")
    with h5py.File(op.static_file, "r+") as f:
        del f["identification/mission_id"]
        f["identification/mission_id"] = np.bytes_("S1B")
        del f["identification/orbit_pass_direction"]
        f["identification/orbit_pass_direction"] = np.bytes_("Descending")
    rec, _g, _b = _build(syn, op, dem)
    assert rec.get("PLATFORM") == "sen" and rec.get("D2M_MISSION") == "S1C"
    assert rec.extras["opera"]["static_identity"]["matches_cslc"] is True
    assert "STATIC_IDENTITY" not in rec and "D2M_UNTESTED" not in rec
    out = tmp_path / "mp"
    loader.load(
        syn.work_dir,
        "opera",
        out,
        cslc_dir=op.cslc_dir,
        static_file=op.static_file,
        dem_file=dem,
        dem_datum="ellipsoid",
    )
    by = {c["name"]: c for c in val.validate(syn.work_dir, out)["checks"]}
    assert by["geometry.static_identity"]["status"] == "PASS"
    assert by["meta.platform"]["status"] == "PASS"
    assert by["meta.platform"]["measured"]["mintpy_sensor"] == "sen"


def _set_platform(op, name):
    for path in op.cslc_files:
        with h5py.File(path, "r+") as f:
            key = "metadata/processing_information/input_burst_metadata/platform_id"
            del f[key]
            f[key] = np.bytes_(name)
            del f["identification/mission_id"]
            f["identification/mission_id"] = np.bytes_(name)


@pytest.mark.parametrize("name", ["S1A", "S1B", "S1C", "S1D", "Sentinel-1C", "sen"])
def test_sentinel1_names_including_c_and_d(name):
    from dolphin2mintpy.geometry import is_sentinel1
    from dolphin2mintpy.sources.isce_xml import _platform

    assert is_sentinel1(name)
    assert _platform(name, "IW2.xml") == "sen"


@pytest.mark.parametrize("name", ["ENVISAT", "SAOCOM-1A", "RS2", "", None])
def test_other_platforms_are_not_sentinel1(name):
    from dolphin2mintpy.geometry import is_sentinel1

    assert not is_sentinel1(name)


@pytest.mark.parametrize("name", ["S1C", "S1D"])
def test_s1c_and_s1d_cslc_load_and_validate(tmp_path, name):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    _set_platform(op, name)
    out = tmp_path / "mp"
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
        assert f.attrs["D2M_MISSION"] == name
        assert "D2M_UNTESTED" not in f.attrs
    by = {c["name"]: c for c in val.validate(syn.work_dir, out)["checks"]}
    assert by["meta.platform"]["status"] == "PASS"


# ======================================================================================
# input outside the tested envelope: refused, or accepted with a record
# ======================================================================================
def _load_kwargs(syn, op, dem, out, **extra):
    return dict(
        dolphin_dir=syn.work_dir,
        source="opera",
        out_dir=out,
        cslc_dir=op.cslc_dir,
        static_file=op.static_file,
        dem_file=dem,
        dem_datum="ellipsoid",
        **extra,
    )


def _untested_platform_case(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    _set_platform(op, "SAOCOM-1A")
    return syn, op, dem


def test_a_platform_outside_the_envelope_is_refused_with_the_option_named(tmp_path):
    syn, op, dem = _untested_platform_case(tmp_path)
    with pytest.raises(ValueError, match="SAOCOM-1A is not Sentinel-1.*--allow-untested"):
        loader.load(**_load_kwargs(syn, op, dem, tmp_path / "mp"))
    assert not (tmp_path / "mp" / "inputs").exists()  # nothing written


def test_allow_untested_loads_and_records_the_acceptance(tmp_path):
    syn, op, dem = _untested_platform_case(tmp_path)
    out = tmp_path / "mp"
    res = loader.load(**_load_kwargs(syn, op, dem, out, allow_untested=True))
    with h5py.File(res["stack"]) as f:
        assert "SAOCOM-1A is not Sentinel-1" in f.attrs["D2M_UNTESTED"]
    with h5py.File(res["geometry"]) as f:
        assert "SAOCOM-1A" in f.attrs["D2M_UNTESTED"]
    import json

    man = json.loads((out / "metadata_manifest.json").read_text())
    assert man["fields"]["D2M_UNTESTED"]["source"] == "user"
    assert man["extras"]["untested"]["accepted_by_user"] is True
    assert man["extras"]["loader"]["allow_untested"] is True
    rep = val.validate(syn.work_dir, out)
    by = {c["name"]: c for c in rep["checks"]}
    assert by["manifest.fallbacks"]["status"] == "WARN"
    assert "untested input accepted" in by["manifest.fallbacks"]["detail"] or any(
        "untested" in str(w) for w in by["manifest.fallbacks"]["measured"]["warnings"]
    )
    assert by["meta.platform"]["status"] == "FAIL"  # the platform itself stays reported


def test_clean_input_never_records_untested(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    res = loader.load(**_load_kwargs(syn, op, dem, tmp_path / "mp", allow_untested=True))
    with h5py.File(res["stack"]) as f:
        assert "D2M_UNTESTED" not in f.attrs
    import json

    man = json.loads((tmp_path / "mp" / "metadata_manifest.json").read_text())
    assert "untested" not in man["extras"]


def test_unrecognised_polarisation_is_refused_unless_allowed(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    for path in op.cslc_files:
        with h5py.File(path, "r+") as f:
            del f["data/VV"]
            key = "metadata/processing_information/input_burst_metadata/polarization"
            del f[key]
            f[key] = np.bytes_("RR")
    cfg = syn.work_dir / "dolphin_config.yaml"
    cfg.write_text(cfg.read_text().replace("/data/VV", "/data/RR"))
    with pytest.raises(ValueError, match="polarisation 'RR'.*--allow-untested"):
        loader.load(**_load_kwargs(syn, op, dem, tmp_path / "mp"))
    res = loader.load(**_load_kwargs(syn, op, dem, tmp_path / "mp2", allow_untested=True))
    with h5py.File(res["stack"]) as f:
        assert "polarisation 'RR'" in f.attrs["D2M_UNTESTED"]


def test_cli_allow_untested_option(tmp_path, capsys):
    from dolphin2mintpy import cli

    syn, op, dem = _untested_platform_case(tmp_path)
    base = [
        "load",
        *("--dolphin-dir", str(syn.work_dir), "--source", "opera"),
        *("--cslc-dir", str(op.cslc_dir), "--static", str(op.static_file)),
        *("--dem", str(dem), "--dem-datum", "ellipsoid"),
    ]
    with pytest.raises(SystemExit) as exc:
        cli.main([*base, "--out", str(tmp_path / "a")])
    assert exc.value.code == 2
    assert "--allow-untested" in capsys.readouterr().err
    try:
        cli.main([*base, "--out", str(tmp_path / "b"), "--allow-untested"])
    except SystemExit as exc:
        assert exc.code in (0, None)
    assert (tmp_path / "b" / "inputs" / "ifgramStack.h5").is_file()


def test_run_file_key_allow_untested(tmp_path):
    from dolphin2mintpy import runconfig

    run = tmp_path / "run.yaml"
    run.write_text("dolphin_dir: d\nsource: opera\nallow_untested: true\n")
    settings = runconfig.read_run_file(run)
    assert settings["allow_untested"] is True
    assert runconfig.load_kwargs({**settings, "out": "o"})["allow_untested"] is True
    assert (
        runconfig.load_kwargs({"out": "o", "dolphin_dir": "d", "source": "opera"})["allow_untested"]
        is False
    )
    run.write_text("allow_untested: maybe\n")
    with pytest.raises(ValueError, match="allow_untested"):
        runconfig.read_run_file(run)


def test_isce2_non_sentinel_platform(tmp_path):
    from test_isce2 import make_meta

    from dolphin2mintpy.sources import isce2

    syn, iso = synth.build_radar_case(tmp_path / "in")
    with pytest.raises(ValueError, match="platform 'env' is not Sentinel-1.*--allow-untested"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta(PLATFORM="env"))
    rec, _geom, _b = isce2.build_isce2(
        syn.work_dir, iso.isce_dir, isce_meta=make_meta(PLATFORM="env"), allow_untested=True
    )
    assert "platform 'env'" in rec.get("D2M_UNTESTED")
    assert rec.extras["untested"]["accepted_by_user"] is True
    # S1C/S1D are Sentinel-1
    rec, _geom, _b = isce2.build_isce2(
        syn.work_dir, iso.isce_dir, isce_meta=make_meta(PLATFORM="sen")
    )
    assert "D2M_UNTESTED" not in rec


# --------------------------------------------------------------------------- several polarisations
def _add_second_polarisation(op, name="HH"):
    for path in op.cslc_files:
        with h5py.File(path, "r+") as f:
            f.copy("data/VV", f"data/{name}")


def test_a_cslc_with_two_polarisations_is_read_through_the_dolphin_subdataset(op_case):
    syn, op, dem = op_case
    _add_second_polarisation(op)
    rec, _g, _b = _build(syn, op, dem)
    pol = rec.extras["opera"]["polarisation"]
    assert pol["polarisation"] == "VV" and pol["cslc_dataset"] == "/data/VV"
    assert pol["datasets_in_file"] == ["HH", "VV"]
    assert pol["selected_by"] == "dolphin_subdataset"
    assert rec.get("POLARIZATION") == "VV"


def test_two_polarisations_without_a_matching_subdataset_are_ambiguous(op_case):
    _syn, op, _dem = op_case
    _add_second_polarisation(op)
    with pytest.raises(ValueError, match="several polarisation datasets"):
        opera._read_cslc(op.cslc_files[0])
    with pytest.raises(ValueError, match="does not select"):
        opera._read_cslc(op.cslc_files[0], "/data/VH")
    assert opera._read_cslc(op.cslc_files[0], "/data/VV")["polarisation_dataset"] == "VV"


def test_the_subdataset_is_compared_before_the_side_data_are_read(op_case, monkeypatch):
    syn, op, dem = op_case
    real = opera.read_dolphin_config

    def other_subdataset(work_dir):
        return {**real(work_dir), "subdataset": "/data/HH"}

    def reached(*args, **kwargs):
        raise AssertionError("the DEM was read before the subdataset check")

    monkeypatch.setattr(opera, "read_dolphin_config", other_subdataset)
    monkeypatch.setattr(opera, "warp_dem", reached)
    with pytest.raises(ValueError, match="Dolphin processed /data/HH"):
        _build(syn, op, dem)
