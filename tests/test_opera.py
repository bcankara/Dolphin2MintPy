"""Real tests for sources/opera.py on the synthetic OPERA fixture (no mocks)."""

import shutil

import h5py
import numpy as np
import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")
pytest.importorskip("pyproj")

from mintpy.utils import utils0 as ut0  # noqa: E402

from dolphin2mintpy import dolphin_io as dio  # noqa: E402
from dolphin2mintpy import writer  # noqa: E402
from dolphin2mintpy.manifest import SOURCES, MetaRecorder  # noqa: E402
from dolphin2mintpy.sources import opera  # noqa: E402


# ======================================================================================
# pure helpers
# ======================================================================================
class TestAngles:
    @pytest.mark.parametrize(
        "inc, az", [(39.0, 100.0), (39.0, -100.0), (25.0, 10.0), (50.0, 170.0)]
    )
    def test_round_trip_known_vectors(self, inc, az):
        i, a = np.deg2rad(inc), np.deg2rad(az)
        e = -np.sin(i) * np.sin(a)  # MintPy ENU convention, utils0.py:810-815
        n = np.sin(i) * np.cos(a)
        got_inc, got_az, valid = opera.angles_from_los(np.array([e]), np.array([n]))
        assert valid[0]
        assert got_inc[0] == pytest.approx(inc, abs=2e-5)
        assert got_az[0] == pytest.approx(az, abs=2e-5)

    def test_ascending_east_negative_gives_plus_100(self):
        # values measured on the ascending San Joaquin stack
        _, az, _ = opera.angles_from_los(np.array([-0.62]), np.array([-0.11]))
        assert az[0] == pytest.approx(100.06, abs=0.05)
        _, az, _ = opera.angles_from_los(np.array([+0.62]), np.array([-0.11]))
        assert az[0] == pytest.approx(-100.06, abs=0.05)

    def test_matches_mintpy_helper_modulo_360(self):
        rng = np.random.default_rng(0)
        e = rng.uniform(-0.7, 0.7, 50)
        n = rng.uniform(-0.7, 0.7, 50)
        _, az, _ = opera.angles_from_los(e, n)
        ref = ut0.calc_azimuth_from_east_north_obs(e, n)
        d = (az - ref + 180.0) % 360.0 - 180.0
        assert np.abs(d).max() < 1e-4

    def test_invalid_pixels_are_zero(self):
        e = np.array([np.nan, 0.0, -0.6, -0.6, -0.6], dtype=np.float32)
        n = np.array([np.nan, 0.0, -0.1, np.nan, -0.1], dtype=np.float32)
        mask = np.array([0, 0, 127, 0, 0], dtype=np.int8)
        inc, az, valid = opera.angles_from_los(e, n, mask)
        assert valid.tolist() == [False, False, False, False, True]
        assert (inc[:4] == 0).all() and (az[:4] == 0).all()
        assert inc[4] > 0 and az[4] > 0

    def test_float32_input_vector_slightly_over_unit_norm(self):
        inc, az, valid = opera.angles_from_los(
            np.array([-0.8], np.float32), np.array([0.7], np.float32)
        )
        assert np.isfinite(inc).all() and valid[0]
        assert inc[0] == pytest.approx(90.0, abs=1e-3)  # up clipped to 0


def test_shadow_mask_mapping():
    mask = np.array([0, 1, 2, 3, 127], dtype=np.int8)
    assert opera.shadow_mask_from_layover(mask).tolist() == [False, True, True, True, False]


def test_utm_zone_from_epsg():
    assert opera.utm_zone_from_epsg(32610) == "10N"
    assert opera.utm_zone_from_epsg(32611) == "11N"
    assert opera.utm_zone_from_epsg(32701) == "1S"
    assert opera.utm_zone_from_epsg(32660) == "60N"
    for bad in (4326, 3031, 32600, 32661):
        with pytest.raises(ValueError, match="UTM"):
            opera.utm_zone_from_epsg(bad)


class TestStaticOffset:
    xs = 724442.5 + 5.0 * np.arange(90)
    ys = 4022515.0 - 10.0 * np.arange(60)

    def test_zero_offset(self):
        gt = (724440.0, 15.0, 0, 4022520.0, 0, -30.0)
        assert opera.static_offset(self.xs, self.ys, gt, (3, 3)) == (0, 0)

    def test_crop_offset(self):
        gt = (724440.0 + 6 * 5.0, 15.0, 0, 4022520.0 - 3 * 10.0, 0, -30.0)
        assert opera.static_offset(self.xs, self.ys, gt, (3, 3)) == (6, 3)

    def test_half_pixel_offset_rejected(self):
        gt = (724442.5, 15.0, 0, 4022520.0, 0, -30.0)
        with pytest.raises(ValueError, match="pixel corner"):
            opera.static_offset(self.xs, self.ys, gt, (3, 3))

    def test_stride_mismatch_rejected(self):
        gt = (724440.0, 15.0, 0, 4022520.0, 0, -30.0)
        with pytest.raises(ValueError, match="strides"):
            opera.static_offset(self.xs, self.ys, gt, (3, 9))

    def test_outside_grid_rejected(self):
        gt = (724430.0, 15.0, 0, 4022520.0, 0, -30.0)
        with pytest.raises(ValueError, match="outside"):
            opera.static_offset(self.xs, self.ys, gt, (3, 3))

    def test_slice_static_matches_numpy_oracle(self):
        arr = np.arange(60 * 90).reshape(60, 90)
        got = opera.slice_static(arr, (6, 3), (3, 3), (19, 28))
        np.testing.assert_array_equal(got, arr[3 + 1 :: 3, 6 + 1 :: 3][:19, :28])
        with pytest.raises(ValueError, match="does not fit"):
            opera.slice_static(arr, (6, 3), (3, 3), (30, 28))


def _circle(op, offset):
    """Closed-form position of the synthetic circular orbit (synth._orbit_for) at time t."""
    e, n, u = synth.enu_basis(op.scene_lat, op.scene_lon)
    inc, az = np.deg2rad(39.0), np.deg2rad(100.0)
    los = -np.sin(inc) * np.sin(az) * e + np.sin(inc) * np.cos(az) * n + np.cos(inc) * u
    p0 = op.scene_xyz + 850e3 * los
    r = float(np.linalg.norm(p0))
    v_hat = np.cross(p0, p0 - op.scene_xyz)
    v_hat /= np.linalg.norm(v_hat)
    if v_hat @ n < 0:
        v_hat = -v_hat
    perp = np.cross(p0 - op.scene_xyz, v_hat)
    perp /= np.linalg.norm(perp)
    w = synth.ORBIT_SPEED / r

    def pos(t):
        ang = w * (t - synth.ZERO_DOPPLER_T)
        return p0 * np.cos(ang) + r * v_hat * np.sin(ang) + offset * perp

    return pos


# ======================================================================================
# build_opera on the synthetic stack
# ======================================================================================
@pytest.fixture(scope="module")
def case(tmp_path_factory):
    root = tmp_path_factory.mktemp("opera_case")
    syn, op = synth.build_geo_case(root)
    dem, hfn = synth.write_dem(root / "dem.tif", op)
    rec, geom, bperp = opera.build_opera(
        dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem, "ellipsoid"
    )
    return {"syn": syn, "op": op, "dem": dem, "hfn": hfn, "rec": rec, "geom": geom, "bperp": bperp}


class TestMetadata:
    def test_identity_fields(self, case):
        rec, syn, op = case["rec"], case["syn"], case["op"]
        assert rec.get("EPSG") == 32610 and rec.source("EPSG") == "opera_cslc"
        assert rec.get("UTM_ZONE") == "10N" and rec.source("UTM_ZONE") == "derived"
        assert rec.get("ORBIT_DIRECTION") == "ASCENDING"
        assert rec.get("PLATFORM") == "sen" and rec.source("PLATFORM") == "derived"
        assert rec.get("D2M_MISSION") == "S1A" and rec.source("D2M_MISSION") == "opera_cslc"
        assert rec.get("beam_mode") == "IW" and rec.get("POLARIZATION") == "VV"
        assert rec.get("ANTENNA_SIDE") == "-1"
        assert rec.get("relative_orbit") == 137
        assert rec.get("beam_swath") == "2"
        assert rec.get("WAVELENGTH") == pytest.approx(syn.wavelength, abs=1e-12)
        assert rec.get("PROCESSOR") == "isce"
        assert rec.get("EARTH_RADIUS") == 6371008.8
        assert rec.get("CENTER_LINE_UTC") == pytest.approx(op.center_line_utc, abs=1e-6)
        assert (rec.get("LENGTH"), rec.get("WIDTH")) == syn.out_shape
        assert (rec.get("ALOOKS"), rec.get("RLOOKS")) == syn.strides
        assert rec.get("X_UNIT") == "meters" and rec.get("Y_UNIT") == "meters"

    def test_corner_rule_geotransform(self, case):
        rec, syn = case["rec"], case["syn"]
        gt = syn.geotransform
        assert (rec.get("X_FIRST"), rec.get("X_STEP")) == (gt[0], gt[1])
        assert (rec.get("Y_FIRST"), rec.get("Y_STEP")) == (gt[3], gt[5])
        assert rec.get("X_FIRST") == synth.CSLC_X0_CENTER - synth.CSLC_DX / 2

    def test_all_sources_valid_and_no_fallback(self, case):
        rec = case["rec"]
        assert {rec.source(k) for k in rec.keys()} <= set(SOURCES)
        assert "fallback" not in {rec.source(k) for k in rec.keys()}
        assert rec.warnings == []

    def test_lat_lon_ref_are_utm_corners_in_metres(self, case):
        """MintPy convention for a UTM grid (prep_hyp3.py): corner coordinates in metres.

        Ascending right-looking pass: corner 1 is first line / near range = south-west,
        2 south-east, 3 north-west, 4 north-east.
        """
        rec, syn = case["rec"], case["syn"]
        gt = syn.geotransform
        lout, wout = syn.out_shape
        north, west = gt[3], gt[0]
        south, east = gt[3] + gt[5] * lout, gt[0] + gt[1] * wout
        assert [rec.get(f"LAT_REF{i}") for i in range(1, 5)] == [south, south, north, north]
        assert [rec.get(f"LON_REF{i}") for i in range(1, 5)] == [west, east, west, east]
        assert rec.get("Y_UNIT") == "meters"

    def test_corners_in_degrees_are_in_the_manifest_extras(self, case):
        from pyproj import Transformer

        rec, syn = case["rec"], case["syn"]
        gt = syn.geotransform
        lout, wout = syn.out_shape
        t = Transformer.from_crs(32610, 4326, always_xy=True)
        corners = rec.extras["opera"]["corners_latlon"]
        lon, lat = t.transform(gt[0], gt[3] + gt[5] * lout)  # corner 1: south-west
        assert corners["1"]["lat"] == pytest.approx(lat, abs=1e-6)
        assert corners["1"]["lon"] == pytest.approx(lon, abs=1e-6)
        lon, lat = t.transform(gt[0] + gt[1] * wout, gt[3])  # corner 4: north-east
        assert corners["4"]["lat"] == pytest.approx(lat, abs=1e-6)
        assert corners["4"]["lon"] == pytest.approx(lon, abs=1e-6)

    def test_save_hdfeos5_footprint_is_the_grid(self, case):
        """save_hdfeos5 converts UTM corners with utm2latlon: the footprint is the grid."""
        from mintpy.save_hdfeos5 import metadata_mintpy2unavco
        from pyproj import Transformer

        rec, syn = case["rec"], case["syn"]
        meta = {k: str(v) for k, v in rec.as_mintpy_attrs().items()}
        meta["beam_mode"] = "IW"
        unavco = metadata_mintpy2unavco(meta, ["20240108", "20240120"], None)
        pts = unavco["scene_footprint"].replace("POLYGON((", "").replace("))", "").split(",")
        lons = [float(p.split()[0]) for p in pts]
        lats = [float(p.split()[1]) for p in pts]
        gt = syn.geotransform
        lout, wout = syn.out_shape
        t = Transformer.from_crs(32610, 4326, always_xy=True)
        x = [gt[0], gt[0] + gt[1] * wout]
        y = [gt[3] + gt[5] * lout, gt[3]]
        lon_ll, lat_ll = t.transform(x[0], y[0])
        lon_ur, lat_ur = t.transform(x[1], y[1])
        assert min(lons) == pytest.approx(min(lon_ll, lon_ur), abs=1e-3)
        assert max(lats) == pytest.approx(max(lat_ll, lat_ur), abs=1e-3)
        assert 35.0 < min(lats) < 37.5  # not the equator

    def test_center_incidence_is_the_centre_pixel(self, case):
        """MintPy rule (isce_utils): the pixel [L//2, W//2], not the mean of the scene."""
        rec, geom, syn = case["rec"], case["geom"], case["syn"]
        lout, wout = syn.out_shape
        inc = geom["incidenceAngle"]
        assert inc[lout // 2, wout // 2] > 0
        assert rec.get("CENTER_INCIDENCE_ANGLE") == pytest.approx(
            float(inc[lout // 2, wout // 2]), abs=1e-9
        )
        assert "[L//2, W//2]" in rec.to_dict()["fields"]["CENTER_INCIDENCE_ANGLE"]["detail"]

    def test_heading_is_velocity_heading_at_satellite_position(self, case):
        """ENU heading of the velocity at the satellite position, not at the target."""
        from pyproj import Transformer

        rec, op = case["rec"], case["op"]
        # analytic construction of synth._orbit_for: satellite 850 km from the scene centre
        e, n, u = synth.enu_basis(op.scene_lat, op.scene_lon)
        inc, az = np.deg2rad(39.0), np.deg2rad(100.0)
        los = -np.sin(inc) * np.sin(az) * e + np.sin(inc) * np.cos(az) * n + np.cos(inc) * u
        p0 = op.scene_xyz + 850e3 * los
        v_hat = np.cross(p0, p0 - op.scene_xyz)
        v_hat /= np.linalg.norm(v_hat)
        if v_hat @ n < 0:
            v_hat = -v_hat
        sat_lon, sat_lat, _ = Transformer.from_crs(4978, 4979, always_xy=True).transform(*p0)
        se, sn, _ = synth.enu_basis(sat_lat, sat_lon)
        expected = float(np.rad2deg(np.arctan2(v_hat @ se, v_hat @ sn)))
        assert rec.get("HEADING") == pytest.approx(expected, abs=5e-3)
        assert rec.source("HEADING") == "orbit"
        # a heading taken at the target differs by the meridian convergence (> 1 deg here)
        assert abs(rec.get("HEADING") - op.heading_expected) > 1.0
        info = rec.extras["opera"]["heading"]
        assert info["satellite_lat"] == pytest.approx(sat_lat, abs=2e-3)
        assert info["satellite_lon"] == pytest.approx(sat_lon, abs=2e-3)

    def test_ncorrlooks_formula(self, case):
        """Nw * dx * |dy| / (rangeRes/sin(inc) * azRes), Nw from half_window (5, 11)."""
        from mintpy.objects import sensor

        rec = case["rec"]
        iw2 = sensor.SENSOR_DICT["sen"]["IW2"]
        inc = rec.get("CENTER_INCIDENCE_ANGLE")
        nw = (2 * 5 + 1) * (2 * 11 + 1)
        expect = (nw * 5.0 * 10.0) / (
            iw2["range_resolution"] / np.sin(np.deg2rad(inc)) * iw2["azimuth_resolution"]
        )
        assert rec.get("NCORRLOOKS") == pytest.approx(expect, rel=1e-9)
        assert rec.source("NCORRLOOKS") == "derived"

    def test_ncorrlooks_stride_formula_without_half_window(self, case, tmp_path):
        from mintpy.objects import sensor

        work = tmp_path / "work"
        shutil.copytree(case["syn"].work_dir, work)
        cfg = work / "dolphin_config.yaml"
        text = cfg.read_text()
        import yaml

        d = yaml.safe_load(text)
        del d["phase_linking"]["half_window"]
        cfg.write_text(yaml.safe_dump(d))
        rec, _, _ = opera.build_opera(
            dio.find_products(work), case["op"].cslc_dir, case["op"].static_file, case["dem"]
        )
        iw2 = sensor.SENSOR_DICT["sen"]["IW2"]
        inc = rec.get("CENTER_INCIDENCE_ANGLE")
        expect = (15.0 * 30.0) / (
            iw2["range_resolution"] / np.sin(np.deg2rad(inc)) * iw2["azimuth_resolution"]
        )
        assert rec.get("NCORRLOOKS") == pytest.approx(expect, rel=1e-9)
        assert rec.source("NCORRLOOKS") == "fallback"
        assert any("NCORRLOOKS" in w for w in rec.warnings)

    def test_acquisition_for_manifest(self, case):
        acq = case["rec"].extras["acquisition"]
        syn = case["syn"]
        assert acq["relative_orbit"] == 137
        assert acq["subswaths"] == ["IW2"]
        assert acq["pass_direction"] == "ASCENDING"
        assert acq["platform"] == ["S1A"]
        assert acq["reference_date"] == syn.dates[0]
        assert acq["dates"] == list(syn.dates)
        assert "n_pairs" not in acq
        assert acq["half_window"] == [5, 11]
        assert acq["strides"] == list(syn.strides)

    def test_ncorrlooks_user_override(self, case, tmp_path):
        rec, _, _ = opera.build_opera(
            dio.find_products(case["syn"].work_dir),
            case["op"].cslc_dir,
            case["op"].static_file,
            case["dem"],
            ncorrlooks=7.5,
        )
        assert rec.get("NCORRLOOKS") == 7.5 and rec.source("NCORRLOOKS") == "user"

    def test_orbit_derived_numbers(self, case):
        rec, op = case["rec"], case["op"]
        # circular orbit through the scene at 850 km slant range, radius from synth construction
        r = np.linalg.norm(op.scene_xyz)  # noqa: F841
        speed = op.orbit_speed
        assert rec.get("AZIMUTH_PIXEL_SIZE") / 3 == pytest.approx(
            speed * op.azimuth_time_interval * 6371008.8 / 7.07e6, rel=0.02
        )
        assert 6.0e5 < rec.get("HEIGHT") < 7.5e5
        assert rec.source("HEIGHT") == "orbit"

    def test_mintpy_attrs_stringify_and_manifest_json(self, case, tmp_path):
        attrs = case["rec"].as_mintpy_attrs()
        assert attrs["UTM_ZONE"] == "10N" and attrs["EPSG"] == "32610"
        assert "DEM_VERTICAL_DATUM" not in attrs  # manifest only
        p = case["rec"].to_json(tmp_path / "metadata_manifest.json")
        import json

        d = json.loads(p.read_text())
        assert d["fields"]["DEM_VERTICAL_DATUM"]["value"] == "ellipsoid"
        assert d["extras"]["opera"]["shadowMask_rule"].startswith("layover_shadow_mask in {1,2,3}")
        assert set(d["extras"]["bperp_timeseries"]["values_m"]) == set(case["syn"].dates)


class TestGeometry:
    def test_shapes_and_dtypes(self, case):
        geom, syn = case["geom"], case["syn"]
        assert set(geom) == {
            "height",
            "incidenceAngle",
            "azimuthAngle",
            "slantRangeDistance",
            "shadowMask",
        }
        for k, v in geom.items():
            assert v.shape == syn.out_shape
            assert v.dtype == (np.bool_ if k == "shadowMask" else np.float32)

    def test_angles_equal_decimated_truth(self, case):
        geom, syn, op = case["geom"], case["syn"], case["op"]
        sy, sx = syn.strides
        inc = synth.decimate(op.inc_truth, sy, sx, syn.out_shape)
        az = synth.decimate(op.az_truth, sy, sx, syn.out_shape)
        np.testing.assert_allclose(geom["incidenceAngle"], inc, atol=2e-5)
        np.testing.assert_allclose(geom["azimuthAngle"], az, atol=2e-5)
        # the invalid footprint column (static j < 2) is 0 in both
        assert (geom["incidenceAngle"][:, 0] == 0).all()
        assert (geom["incidenceAngle"][:, 1:] > 0).all()

    def test_ascending_azimuth_about_plus_100(self, case):
        az = case["geom"]["azimuthAngle"]
        valid = az != 0
        assert 99.0 < az[valid].mean() < 102.0
        assert (az[valid] > 0).all()

    def test_shadow_mask_mapping_and_polarity(self, case):
        geom, syn, op = case["geom"], case["syn"], case["op"]
        sy, sx = syn.strides
        exp = synth.decimate(op.shadow_expected, sy, sx, syn.out_shape)
        np.testing.assert_array_equal(geom["shadowMask"], exp)
        assert geom["shadowMask"].any() and not geom["shadowMask"].all()
        assert not geom["shadowMask"][:, 0].any()  # 127 (nodata) -> False

    def test_slant_range_matches_independent_orbit_computation(self, case):
        """Range to the satellite at the minimum-range time of a closed-form circle."""
        from pyproj import Transformer
        from scipy.optimize import minimize_scalar

        geom, syn, op = case["geom"], case["syn"], case["op"]
        sl = geom["slantRangeDistance"]
        inc = geom["incidenceAngle"]
        valid = inc > 0
        assert (sl[~valid] == 0).all() and (sl[valid] > 5e5).all()
        circle = _circle(op, syn.offsets[syn.dates[0]])
        gt = syn.geotransform
        lout, wout = syn.out_shape
        rng = np.random.default_rng(3)
        picks = rng.choice(np.flatnonzero(valid.ravel()), 40, replace=False)
        tr = Transformer.from_crs(32610, 4326, always_xy=True)
        for k in picks:
            i, j = divmod(int(k), wout)
            lon, lat = tr.transform(gt[0] + gt[1] * (j + 0.5), gt[3] + gt[5] * (i + 0.5))
            x = synth.llh_to_ecef(lat, lon, float(geom["height"][i, j]))
            res = minimize_scalar(
                lambda t: np.linalg.norm(circle(t) - x),
                bracket=(54.0, 55.0, 56.0),
                tol=1e-12,
            )
            assert sl[i, j] == pytest.approx(res.fun, abs=0.5), (i, j)
        assert case["rec"].extras["opera"]["slant_range_method"] == "orbit"
        assert case["rec"].source("SLANT_RANGE_METHOD") == "orbit"

    def test_slant_range_grid_step1_is_exact_and_coarse_is_close(self, case):
        syn, op = case["syn"], case["op"]
        orbit = opera._read_cslc(op.cslc_files[0])["orbit"]
        shape = (70, 70)
        gt = (syn.geotransform[0], 30.0, 0.0, syn.geotransform[3], 0.0, -30.0)
        ii, jj = np.mgrid[0:70, 0:70]
        height = 200.0 + 150.0 * np.sin(jj / 3.0) * np.cos(ii / 2.0)  # relief within 32 pixels
        height[5:9, 10:14] = np.nan  # NaN -> 0 m, must not poison the result
        valid = np.ones(shape, bool)
        valid[:, :3] = False
        exact, m1 = opera.slant_range_grid(orbit, gt, shape, 32610, height, valid, step=1)
        coarse, m2 = opera.slant_range_grid(orbit, gt, shape, 32610, height, valid, step=32)
        assert m1 == m2 == "orbit"
        assert np.isfinite(exact).all() and (exact[:, :3] == 0).all()
        assert np.abs(exact - coarse).max() < 0.5

    def test_slant_range_spherical_fallback_without_orbit(self, case):
        rec, geom = case["rec"], case["geom"]
        attrs = {k: str(v) for k, v in rec.as_mintpy_attrs().items()}
        inc = geom["incidenceAngle"]
        valid = inc > 0
        sl, method = opera.slant_range_grid(
            None, (0, 1, 0, 0, 0, -1), inc.shape, 32610, None, valid, attrs=attrs, inc=inc
        )
        ref = ut0.incidence_angle2slant_range_distance(attrs, inc)
        assert method == "fallback"
        np.testing.assert_allclose(sl[valid], ref[valid], rtol=1e-6)
        assert (sl[~valid] == 0).all()

    def test_height_is_warped_plane(self, case):
        from pyproj import Transformer

        geom, syn, hfn = case["geom"], case["syn"], case["hfn"]
        gt = syn.geotransform
        lout, wout = syn.out_shape
        xs = gt[0] + gt[1] * (np.arange(wout) + 0.5)
        ys = gt[3] + gt[5] * (np.arange(lout) + 0.5)
        xg, yg = np.meshgrid(xs, ys)
        lon, lat = Transformer.from_crs(32610, 4326, always_xy=True).transform(xg, yg)
        np.testing.assert_allclose(geom["height"], hfn(lon, lat), atol=0.5)
        assert np.isfinite(geom["height"]).all()
        assert case["rec"].extras["opera"]["dem_nan_pixels"] == 0

    def test_dem_datum_validation_and_missing(self, case, tmp_path):
        prod = dio.find_products(case["syn"].work_dir)
        op = case["op"]
        with pytest.raises(ValueError, match="dem_datum"):
            opera.build_opera(prod, op.cslc_dir, op.static_file, case["dem"], "msl")
        with pytest.raises(ValueError, match="DEM"):
            opera.build_opera(prod, op.cslc_dir, op.static_file, None)

    def test_dem_not_covering_grid_raises(self, case, tmp_path):
        import rasterio
        from rasterio.transform import Affine

        far = tmp_path / "far.tif"
        with rasterio.open(
            str(far), "w", driver="GTiff", width=10, height=10, count=1, dtype="float32",
            crs="EPSG:4326", transform=Affine(0.001, 0, 10.0, 0, -0.001, 10.0),
        ) as dst:  # fmt: skip
            dst.write(np.full((10, 10), 5.0, np.float32), 1)
        with pytest.raises(ValueError, match="does not cover"):
            opera.build_opera(
                dio.find_products(case["syn"].work_dir),
                case["op"].cslc_dir,
                case["op"].static_file,
                far,
            )


class TestBperp:
    def test_pairs_match_oracle(self, case):
        np.testing.assert_allclose(case["bperp"], case["syn"].bperp_pairs, atol=1e-3)

    def test_timeseries_and_manifest(self, case):
        ts = case["rec"].extras["bperp_timeseries"]
        assert ts["reference_date"] == case["syn"].dates[0]
        for d, v in case["op"].bperp_by_date.items():
            assert ts["values_m"][d] == pytest.approx(v, abs=1e-3)

    def test_network_closure(self, case):
        syn, bp = case["syn"], case["bperp"]
        idx = {p: i for i, p in enumerate(syn.date12)}
        d = syn.dates
        # nearest-2 network: (0,1), (1,2), (0,2) close exactly
        assert bp[idx[f"{d[0]}_{d[1]}"]] + bp[idx[f"{d[1]}_{d[2]}"]] == pytest.approx(
            bp[idx[f"{d[0]}_{d[2]}"]], abs=1e-9
        )

    def test_sign_follows_isce_rule_not_flipped(self, case):
        """Offsets along +perp_dir (the ISCE2 sign) must give positive Bperp."""
        syn = case["syn"]
        assert syn.offsets[syn.dates[1]] > 0
        assert case["bperp"][0] > 0


class TestCropAndErrors:
    def test_cropped_dolphin_grid_slices_static_with_offset(self, tmp_path):
        syn, op = synth.build_geo_case(tmp_path, src_offset=(6, 3))
        dem, _ = synth.write_dem(tmp_path / "dem.tif", op)
        rec, geom, _ = opera.build_opera(
            dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem
        )
        assert rec.extras["opera"]["static_offset_xy"] == [6, 3]
        inc = synth.decimate(op.inc_truth, 3, 3, syn.out_shape, offset=(6, 3))
        np.testing.assert_allclose(geom["incidenceAngle"], inc, atol=2e-5)
        shadow = synth.decimate(op.shadow_expected, 3, 3, syn.out_shape, offset=(6, 3))
        np.testing.assert_array_equal(geom["shadowMask"], shadow)
        assert rec.get("X_FIRST") == synth.CSLC_X0_CENTER - 2.5 + 6 * 5.0
        assert rec.get("Y_FIRST") == synth.CSLC_Y0_CENTER + 5.0 - 3 * 10.0

    def test_missing_cslc_date(self, case, tmp_path):
        cdir = tmp_path / "cslc"
        shutil.copytree(case["op"].cslc_dir, cdir)
        sorted(cdir.glob("*.h5"))[2].unlink()
        with pytest.raises(FileNotFoundError, match="No CSLC file"):
            opera.build_opera(
                dio.find_products(case["syn"].work_dir), cdir, case["op"].static_file, case["dem"]
            )

    def test_burst_id_change_between_dates_rejected(self, case, tmp_path):
        cdir = tmp_path / "cslc"
        shutil.copytree(case["op"].cslc_dir, cdir)
        with h5py.File(sorted(cdir.glob("*.h5"))[1], "r+") as f:
            del f["identification/burst_id"]
            f["identification/burst_id"] = np.bytes_("t137_292330_iw2")
        with pytest.raises(ValueError, match="burst differs between dates"):
            opera.build_opera(
                dio.find_products(case["syn"].work_dir), cdir, case["op"].static_file, case["dem"]
            )

    def test_wavelength_mismatch_with_dolphin_config(self, tmp_path):
        syn, op = synth.build_geo_case(tmp_path)
        dem, _ = synth.write_dem(tmp_path / "dem.tif", op)
        cfg = syn.work_dir / "dolphin_config.yaml"
        txt = cfg.read_text()
        assert "0.05546576" in txt
        cfg.write_text(txt.replace("0.05546576", "0.0555"))
        with pytest.raises(ValueError, match="WAVELENGTH mismatch"):
            opera.build_opera(dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem)

    def test_dolphin_default_wavelength_is_accepted(self, tmp_path):
        syn, op = synth.build_geo_case(tmp_path)
        dem, _ = synth.write_dem(tmp_path / "dem.tif", op)
        cfg = syn.work_dir / "dolphin_config.yaml"
        txt = cfg.read_text()
        # dolphin/constants.py SENTINEL_1_WAVELENGTH; the CSLC holds the rounded 0.05546576
        cfg.write_text(txt.replace("0.05546576", repr(299_792_458 / 5.405e9)))
        rec, _, _ = opera.build_opera(
            dio.find_products(syn.work_dir), op.cslc_dir, op.static_file, dem
        )
        assert rec.get("WAVELENGTH") == 0.05546576

    def test_static_grid_mismatch_rejected(self, case, tmp_path):
        bad = tmp_path / "static.h5"
        shutil.copy(case["op"].static_file, bad)
        with h5py.File(bad, "r+") as f:
            f["data/x_coordinates"][-1] += 2.0
        with pytest.raises(ValueError, match="static layer coordinates"):
            opera.build_opera(
                dio.find_products(case["syn"].work_dir), case["op"].cslc_dir, bad, case["dem"]
            )

    def test_sensing_date_inconsistent_with_file_name(self, case, tmp_path):
        cdir = tmp_path / "cslc"
        shutil.copytree(case["op"].cslc_dir, cdir)
        with h5py.File(sorted(cdir.glob("*.h5"))[3], "r+") as f:
            p = "metadata/processing_information/input_burst_metadata/sensing_start"
            del f[p]
            f[p] = np.bytes_("2024-02-01 01:58:00.000000")
        with pytest.raises(ValueError, match="is not on"):
            opera.build_opera(
                dio.find_products(case["syn"].work_dir), cdir, case["op"].static_file, case["dem"]
            )

    def test_unsupported_crs_rejected(self):
        with pytest.raises(ValueError, match="UTM"):
            opera.utm_zone_from_epsg(3031)


class TestWriterIntegration:
    def test_geometry_and_stack_written_and_accepted_by_mintpy(self, case, tmp_path):
        from mintpy.utils import readfile
        from mintpy.utils import utils as ut

        syn, geom, rec = case["syn"], case["geom"], case["rec"]
        work = tmp_path / "mintpy"
        (work / "inputs").mkdir(parents=True)
        (work / "smallbaselineApp.cfg").write_text("mintpy.load.processor = auto\n")
        rec2 = MetaRecorder()
        rec2.update(
            {k: rec.get(k) for k in rec.keys() if rec.source(k) != "fallback"}, "derived", "copy"
        )
        prod = dio.find_products(syn.work_dir)
        writer.write_ifgram_stack(
            work / "inputs" / "ifgramStack.h5", prod, rec2, bperp=case["bperp"]
        )
        writer.write_geometry(work / "inputs" / "geometryGeo.h5", geom, rec2)
        stack, gfile, _, _ = ut.check_loaded_dataset(str(work), print_msg=False)
        assert gfile.endswith("geometryGeo.h5") and stack.endswith("ifgramStack.h5")
        atr = readfile.read_attribute(gfile)
        assert atr["UTM_ZONE"] == "10N" and atr["EPSG"] == "32610"
        inc = readfile.read(gfile, datasetName="incidenceAngle")[0]
        np.testing.assert_allclose(inc, geom["incidenceAngle"])


def _rewrite_orbit(path, keep):
    """Keep only the first ``keep`` state vectors of a CSLC (in place)."""
    with h5py.File(path, "r+") as f:
        orb = f["metadata/orbit"]
        for name in ("time", *(f"{k}_{c}" for k in ("position", "velocity") for c in "xyz")):
            data = orb[name][()][:keep]
            del orb[name]
            orb[name] = data


class TestOrbitSpan:
    def test_secondary_orbit_not_covering_zero_doppler_raises(self, case, tmp_path):
        cdir = tmp_path / "cslc"
        shutil.copytree(case["op"].cslc_dir, cdir)
        files = sorted(cdir.glob("*.h5"))
        _rewrite_orbit(files[2], 5)  # t = 0..40 s, zero Doppler at 55 s
        pattern = f"date {case['syn'].dates[2]}.*outside the orbit span"
        with pytest.raises(ValueError, match=pattern):
            opera.build_opera(
                dio.find_products(case["syn"].work_dir), cdir, case["op"].static_file, case["dem"]
            )

    def test_reference_orbit_not_covering_scene_centre_raises(self, case, tmp_path):
        cdir = tmp_path / "cslc"
        shutil.copytree(case["op"].cslc_dir, cdir)
        _rewrite_orbit(sorted(cdir.glob("*.h5"))[0], 5)
        with pytest.raises(ValueError, match="outside the orbit span"):
            opera.build_opera(
                dio.find_products(case["syn"].work_dir), cdir, case["op"].static_file, case["dem"]
            )


class TestBperpTarget:
    def test_target_is_cslc_burst_centre_with_dem_height(self, case):
        t = case["rec"].extras["bperp_timeseries"]["target"]
        op = case["op"]
        with h5py.File(op.cslc_files[0], "r") as f:
            lon, lat = f["metadata/processing_information/input_burst_metadata/center"][()]
        assert t["lon"] == pytest.approx(lon, abs=1e-12) and t["lat"] == pytest.approx(lat)
        assert t["height_m"] == pytest.approx(float(case["hfn"](lon, lat)), abs=0.5)
        assert "BPERP_TARGET_HEIGHT" not in case["rec"].keys()

    def test_centre_outside_dem_falls_back_to_zero_height_with_warning(self, case, tmp_path):
        cdir = tmp_path / "cslc"
        shutil.copytree(case["op"].cslc_dir, cdir)
        ref_file = sorted(cdir.glob("*.h5"))[0]
        with h5py.File(ref_file, "r+") as f:
            c = f["metadata/processing_information/input_burst_metadata/center"]
            c[...] = np.array([c[0], c[1] + 0.3])  # ~33 km along track, outside the DEM
        rec, _, _ = opera.build_opera(
            dio.find_products(case["syn"].work_dir), cdir, case["op"].static_file, case["dem"]
        )
        assert rec.source("BPERP_TARGET_HEIGHT") == "fallback"
        assert rec.extras["bperp_timeseries"]["target"]["height_m"] == 0.0
        assert any("BPERP_TARGET_HEIGHT" in w for w in rec.warnings)


def _dem_with_hole(case, tmp_path, ncols):
    """Copy of the DEM with the ``ncols`` easternmost columns set to nodata."""
    import rasterio

    dst = tmp_path / f"dem_hole{ncols}.tif"
    shutil.copy(case["dem"], dst)
    with rasterio.open(str(dst), "r+") as ds:
        arr = ds.read(1)
        arr[:, arr.shape[1] - ncols :] = ds.nodata
        ds.write(arr, 1)
    return dst


@pytest.mark.parametrize("sentinel", [-32768, -9999, 20000])
def test_undeclared_dem_voids_are_rejected(case, tmp_path, sentinel):
    import rasterio

    with rasterio.open(str(case["dem"])) as ds:
        arr, prof = ds.read(1), ds.profile
    arr[::4, ::4] = sentinel
    dem = tmp_path / "dem_void.tif"
    prof.update(nodata=None)
    with rasterio.open(str(dem), "w", **prof) as ds:
        ds.write(arr, 1)
    with pytest.raises(ValueError, match=r"(?s)DEM .*heights from .* to .*gdal_edit.py -a_nodata"):
        opera.build_opera(
            dio.find_products(case["syn"].work_dir),
            case["op"].cslc_dir,
            case["op"].static_file,
            dem,
        )


class TestPartialDem:
    def _frac(self, case, dem):
        syn = case["syn"]
        h = opera.warp_dem(dem, syn.geotransform, syn.out_shape, 32610)
        return float(np.isnan(h).mean())

    def _small_hole(self, case, tmp_path):
        """Widest eastern hole leaving 0 < NaN share < 4 %."""
        best = None
        for n in range(1, 60):
            dem = _dem_with_hole(case, tmp_path, n)
            f = self._frac(case, dem)
            if f >= 0.04:
                break
            if f > 0:
                best = (dem, f)
        assert best is not None, "no DEM hole gives a small NaN share"
        return best

    def test_small_hole_warns_and_records_fraction(self, case, tmp_path):
        dem, _ = self._small_hole(case, tmp_path)
        rec, geom, _ = opera.build_opera(
            dio.find_products(case["syn"].work_dir),
            case["op"].cslc_dir,
            case["op"].static_file,
            dem,
        )
        frac = rec.get("DEM_NAN_FRACTION")
        assert 0 < frac <= opera.DEM_NAN_ERROR_FRACTION
        assert rec.source("DEM_NAN_FRACTION") == "fallback"
        assert any("DEM_NAN_FRACTION" in w for w in rec.warnings)
        valid = geom["incidenceAngle"] > 0
        assert frac == pytest.approx((np.isnan(geom["height"]) & valid).sum() / valid.sum())
        assert (geom["slantRangeDistance"][valid] > 5e5).all()  # NaN height -> 0 m, not NaN
        assert rec.extras["opera"]["dem_nan_fraction_of_valid"] == pytest.approx(frac)

    def test_large_hole_is_an_error_unless_allowed(self, case, tmp_path):
        for n in range(1, 80):
            dem = _dem_with_hole(case, tmp_path, n)
            if self._frac(case, dem) > 0.2:
                break
        assert 0.2 < self._frac(case, dem) < 1.0
        args = (
            dio.find_products(case["syn"].work_dir),
            case["op"].cslc_dir,
            case["op"].static_file,
            dem,
        )
        with pytest.raises(ValueError, match="allow-partial-dem"):
            opera.build_opera(*args)
        rec, geom, _ = opera.build_opera(*args, allow_partial_dem=True)
        assert rec.get("DEM_NAN_FRACTION") > 0.05
        assert rec.extras["opera"]["allow_partial_dem"] is True
        assert np.isfinite(geom["slantRangeDistance"]).all()


class TestIncompleteBursts:
    def test_second_burst_on_one_date_only(self, case, tmp_path):
        cdir = tmp_path / "cslc"
        shutil.copytree(case["op"].cslc_dir, cdir)
        work = shutil.copytree(case["syn"].work_dir, tmp_path / "dolphin")
        first = sorted(cdir.glob("*.h5"))[0]
        other = first.with_name(first.name.replace("T137-292329-IW2", "T137-292330-IW2"))
        shutil.copy(first, other)
        args = (cdir, case["op"].static_file, case["dem"])
        # Dolphin's file list does not name the second burst: it is not part of the run
        rec, _, _ = opera.build_opera(dio.find_products(work), *args)
        assert "bursts" not in rec.extras["opera"]
        cfg = work / "dolphin_config.yaml"
        cfg.write_text(cfg.read_text().replace(first.name, f"{first.name}\n- /x/{other.name}"))
        with pytest.raises(FileNotFoundError, match="No CSLC file of burst t137_292330_iw2"):
            opera.build_opera(dio.find_products(work), *args)

    def test_message_names_the_rule(self, case, tmp_path):
        cdir = tmp_path / "cslc"
        shutil.copytree(case["op"].cslc_dir, cdir)
        with h5py.File(sorted(cdir.glob("*.h5"))[1], "r+") as f:
            del f["identification/burst_id"]
            f["identification/burst_id"] = np.bytes_("t137_292330_iw2")
        with pytest.raises(ValueError, match="same burst id"):
            opera.build_opera(
                dio.find_products(case["syn"].work_dir), cdir, case["op"].static_file, case["dem"]
            )


class TestWarpDemRasterio:
    """warp_dem uses rasterio; it must reproduce the GDAL warp the loader used before."""

    def test_float32_grid_and_nan_outside_coverage(self, case):
        syn = case["syn"]
        h = opera.warp_dem(case["dem"], syn.geotransform, syn.out_shape, syn.epsg)
        assert h.dtype == np.float32 and h.shape == syn.out_shape
        assert np.isfinite(h).all()
        gt = list(syn.geotransform)
        gt[0] += 1.0e6  # one thousand km east: outside the DEM
        far = opera.warp_dem(case["dem"], tuple(gt), syn.out_shape, syn.epsg)
        assert far.shape == syn.out_shape and np.isnan(far).all()

    def test_integer_dem_with_nodata(self, case, tmp_path):
        """An int16 DEM with a NoData column is warped to float32; NoData never leaks in."""
        import rasterio

        dem = tmp_path / "dem_i16.tif"
        with rasterio.open(case["dem"]) as src:
            prof = src.profile
            arr = np.rint(src.read(1)).astype(np.int16)
        arr[:, : arr.shape[1] // 2] = -32768
        prof.update(dtype="int16", nodata=-32768)
        with rasterio.open(dem, "w", **prof) as dst:
            dst.write(arr, 1)
        syn = case["syn"]
        h = opera.warp_dem(dem, syn.geotransform, syn.out_shape, syn.epsg)
        assert h.dtype == np.float32
        assert np.isnan(h).any() and np.isfinite(h).any()
        assert np.nanmin(h) > -1000.0  # no -32768 and no interpolated NoData

    def test_equals_exact_gdal_warp(self, case):
        """Same heights as ``gdal.Warp(errorThreshold=0)`` (GDAL exact transformer)."""
        gdal = pytest.importorskip("osgeo.gdal")
        gdal.UseExceptions()
        syn = case["syn"]
        x0, dx, _, y0, _, dy = syn.geotransform
        length, width = syn.out_shape
        opts = gdal.WarpOptions(
            format="MEM",
            dstSRS=f"EPSG:{syn.epsg}",
            outputBounds=(x0, y0 + dy * length, x0 + dx * width, y0),
            xRes=abs(dx),
            yRes=abs(dy),
            resampleAlg="bilinear",
            dstNodata=float("nan"),
            outputType=gdal.GDT_Float32,
            errorThreshold=0,
        )
        ds = gdal.Warp("", str(case["dem"]), options=opts)
        ref = ds.GetRasterBand(1).ReadAsArray()
        ds = None
        got = opera.warp_dem(case["dem"], syn.geotransform, syn.out_shape, syn.epsg)
        assert np.array_equal(np.isnan(ref), np.isnan(got))
        assert np.nanmax(np.abs(ref.astype(np.float64) - got)) < 1e-3

    def test_bilinear_is_exact_on_rough_terrain(self, tmp_path):
        """Heights equal a pixel-by-pixel bilinear sample of the DEM (no approximate warp).

        GDAL's default 0.125-pixel transformer error moves heights by metres on rough terrain,
        so a noisy DEM separates the exact warp from the approximate one.
        """
        import rasterio
        from pyproj import Transformer
        from rasterio.transform import Affine
        from scipy.ndimage import map_coordinates

        rng = np.random.default_rng(7)
        res = 0.00027777777777778
        sw, sh = 160, 120
        lon0, lat0 = -119.95, 36.10
        dem_arr = (500.0 + 40.0 * rng.standard_normal((sh, sw))).astype(np.float32)
        dem = tmp_path / "rough.tif"
        gt_src = Affine(res, 0, lon0, 0, -res, lat0)
        with rasterio.open(
            str(dem), "w", driver="GTiff", width=sw, height=sh, count=1, dtype="float32",
            crs="EPSG:4326", transform=gt_src,
        ) as dst:  # fmt: skip
            dst.write(dem_arr, 1)
        to_utm = Transformer.from_crs(4326, 32610, always_xy=True)
        cx, cy = to_utm.transform(lon0 + 80 * res, lat0 - 60 * res)
        length, width = 60, 90
        gt = (cx - 15.0 * width / 2, 15.0, 0.0, cy + 30.0 * length / 2, 0.0, -30.0)
        got = opera.warp_dem(dem, gt, (length, width), 32610)
        assert np.isfinite(got).all()
        rr, cc = np.meshgrid(np.arange(length), np.arange(width), indexing="ij")
        x = gt[0] + 15.0 * (cc + 0.5)
        y = gt[3] - 30.0 * (rr + 0.5)
        lon, lat = Transformer.from_crs(32610, 4326, always_xy=True).transform(x, y)
        col = (np.asarray(lon) - lon0) / res - 0.5
        row = (lat0 - np.asarray(lat)) / res - 0.5
        exact = map_coordinates(dem_arr.astype(np.float64), [row, col], order=1, mode="nearest")
        assert np.abs(got - exact).max() < 1e-2

    def test_declared_vertical_datum_does_not_shift_heights(self, case, tmp_path):
        """A DEM tagged ``WGS 84 + EGM2008 height`` warps like the same DEM without the datum.

        The loader stores heights unchanged and the rasterio warp never shifts them, whereas
        ``gdal.Warp`` can shift such heights to the ellipsoid when PROJ has the geoid grid.
        """
        import rasterio

        compound = tmp_path / "dem_compound.tif"
        with rasterio.open(case["dem"]) as src:
            prof = src.profile
            arr = src.read(1)
        prof.update(crs="EPSG:9518")  # WGS 84 + EGM2008 height
        with rasterio.open(compound, "w", **prof) as dst:
            dst.write(arr, 1)
        import pyproj

        with rasterio.open(compound) as chk:
            assert pyproj.CRS.from_wkt(chk.crs.to_wkt()).is_compound  # precondition
        syn = case["syn"]
        plain = opera.warp_dem(case["dem"], syn.geotransform, syn.out_shape, syn.epsg)
        tagged = opera.warp_dem(compound, syn.geotransform, syn.out_shape, syn.epsg)
        assert np.array_equal(plain, tagged)

    def test_missing_dem_is_oserror(self, case, tmp_path):
        syn = case["syn"]
        with pytest.raises(OSError, match="Cannot open DEM"):
            opera.warp_dem(tmp_path / "none.tif", syn.geotransform, syn.out_shape, syn.epsg)
