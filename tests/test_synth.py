"""Self-checks of the synthetic data generator (tests/synth.py): it must itself be correct."""

import os

import h5py
import numpy as np
import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")


def _dir_size(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


@pytest.fixture(scope="module")
def radar(tmp_path_factory):
    root = tmp_path_factory.mktemp("sr")
    return synth.build_radar_case(root)


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("sg")
    return synth.build_geo_case(root)


def test_small(radar, geo):
    assert _dir_size(radar[0].root) < 5e6
    assert _dir_size(geo[0].root) < 5e6


def test_deterministic(tmp_path):
    a = synth.make_dolphin_dir(tmp_path / "a", "radar", seed=3)
    b = synth.make_dolphin_dir(tmp_path / "b", "radar", seed=3)
    c = synth.make_dolphin_dir(tmp_path / "c", "radar", seed=4)
    k = a.date12[0]
    np.testing.assert_array_equal(a.unw[k], b.unw[k])
    assert not np.array_equal(a.unw[k], c.unw[k])


def test_shapes(radar, geo):
    r, g = radar[0], geo[0]
    assert r.full_shape == (60, 90) and r.strides == (3, 9) and r.out_shape == (20, 10)
    assert g.full_shape == (60, 90) and g.strides == (3, 3) and g.out_shape == (20, 30)
    assert r.epsg is None and g.epsg == 32610
    assert len(r.date12) == 7


def test_isce_geometry_readable_with_mintpy_decimation(radar):
    from mintpy.utils import readfile

    syn, isce = radar
    sy, sx = syn.strides
    lout, wout = syn.out_shape
    box = (0, 0, wout * sx, lout * sy)
    gd = isce.geom_dir
    names = {
        "height": ("hgt", "hgt"),
        "latitude": ("lat", "lat"),
        "longitude": ("lon", "lon"),
        "incidenceAngle": ("los", "inc"),
        "azimuthAngle": ("los", "az"),
        "shadowMask": ("shadowMask", "shadowMask"),
    }
    for ds, (fbase, tkey) in names.items():
        data = readfile.read(
            str(gd / f"{fbase}.rdr.full"),
            datasetName=ds,
            box=box,
            xstep=sx,
            ystep=sy,
            print_msg=False,
        )[0]
        expected = synth.decimate(isce.truth[tkey], sy, sx, syn.out_shape)
        assert data.shape == syn.out_shape, ds
        np.testing.assert_array_equal(data, expected, err_msg=ds)
    # los band 2 differs from band 1
    inc = readfile.read(str(gd / "los.rdr.full"), datasetName="incidenceAngle", print_msg=False)[0]
    az = readfile.read(str(gd / "los.rdr.full"), datasetName="azimuthAngle", print_msg=False)[0]
    assert not np.array_equal(inc, az) and inc.max() < 60 < az.min() + 400 and az.max() < 0


def test_hgt_decimation_index_is_centre(radar):
    syn, isce = radar
    h = synth.decimate(isce.truth["hgt"], 3, 9, syn.out_shape)
    assert h[0, 0] == 1000 * 1 + 4 and h[2, 3] == 1000 * 7 + 31


def test_baselines_readable(radar):
    from mintpy.utils import isce_utils

    syn, isce = radar
    bl = isce_utils.read_baseline_timeseries(str(isce.baseline_dir), processor="tops")
    assert sorted(bl) == syn.dates
    for d in syn.dates:
        assert bl[d][0] == pytest.approx(isce.bperp_by_date[d], abs=1e-9)
    assert bl[syn.dates[0]] == [0, 0]


def test_slc_vrt_variants(tmp_path):
    syn = synth.make_dolphin_dir(tmp_path, "radar", src_offset=(9, 3))
    isce = synth.make_isce2_inputs(tmp_path, syn)
    assert syn.in_shape == (57, 81) and syn.out_shape == (19, 9)
    vrt = syn.cslc_files[0].read_text()
    assert 'rasterXSize="81" rasterYSize="57"' in vrt
    assert 'SrcRect xOff="9" yOff="3" xSize="81" ySize="57"' in vrt
    assert 'DstRect xOff="0" yOff="0" xSize="81" ySize="57"' in vrt
    assert isce.geom_shape == (60, 90)
    syn0 = synth.make_dolphin_dir(tmp_path / "z", "radar")
    synth.make_isce2_inputs(tmp_path / "z", syn0)
    assert syn0.cslc_files[0].read_text().count("<SimpleSource>") == 2


def test_dolphin_nodata_contents(radar):
    syn = radar[0]
    k = syn.date12[0]
    cc = syn.cc_raw[k]
    assert (cc == 65535).any() and (cc == 0).any() and {1, 2, 3} <= set(np.unique(cc))
    assert np.array_equal(syn.unw[k] == 0, syn.nodata[k])
    assert np.array_equal(syn.coh[k] == 0, syn.nodata[k])
    assert syn.coh[k].dtype == np.float32
    assert np.array_equal(syn.cc_expected[k] == 0, (cc == 0) | syn.nodata[k])


def test_geo_dolphin_grid_matches_cslc(geo):
    syn, op = geo
    assert syn.geotransform == (724440.0, 15.0, 0.0, 4022520.0, 0.0, -30.0)
    assert op.x_coords[0] == 724442.5 and op.y_coords[0] == 4022515.0


def test_opera_cslc_layout(geo):
    syn, op = geo
    assert len(op.cslc_files) == 5
    with h5py.File(op.cslc_files[0], "r") as f:
        assert f["data/VV"].shape == (60, 90) and f["data/VV"].dtype == np.complex64
        assert int(f["data/projection"][()]) == 32610
        ib = "metadata/processing_information/input_burst_metadata/"
        assert f[ib + "wavelength"][()] == synth.WAVELENGTH
        assert f["identification/orbit_pass_direction"][()] == b"Ascending"
        assert f["identification/burst_id"][()] == b"t137_292329_iw2"
        assert f["identification/look_direction"][()] == b"Right"
        assert f["metadata/orbit/time"].shape == (12,)
        assert np.allclose(np.diff(f["metadata/orbit/time"][:]), 10.0)
        for p in ("position", "velocity"):
            for ax in "xyz":
                assert f[f"metadata/orbit/{p}_{ax}"].shape == (12,)
        assert f["metadata/orbit/reference_epoch"][()].startswith(b"2024-01-08 01:58:00")


def test_opera_static_layout_and_angles(geo):
    syn, op = geo
    with h5py.File(op.static_file, "r") as f:
        e = f["data/los_east"][:]
        n = f["data/los_north"][:]
        m = f["data/layover_shadow_mask"][:]
        assert f["data/los_east"].dtype == np.float32 and m.dtype == np.int8
        assert np.isnan(e[:, :2]).all() and (m[:, :2] == 127).all() and not np.isnan(e[:, 2:]).any()
        assert set(np.unique(m)) == {0, 1, 2, 3, 127}
        assert (f["data/x_coordinates"][:] == op.x_coords).all()
    v = op.valid
    up = np.sqrt(1 - e[v].astype(np.float64) ** 2 - n[v].astype(np.float64) ** 2)
    np.testing.assert_allclose(np.degrees(np.arccos(up)), op.inc_truth[v], atol=1e-9)
    np.testing.assert_allclose(
        np.degrees(np.arctan2(-e[v].astype(np.float64), n[v].astype(np.float64))),
        op.az_truth[v],
        atol=1e-9,
    )
    # asc: negative east, small negative north, az near +100
    assert (e[v] < 0).all() and (n[v] < 0).all() and 99 < op.az_truth[v].mean() < 103
    assert np.array_equal(op.shadow_expected, np.isin(m, (1, 2, 3)))


def test_opera_orbit_zero_doppler_and_bperp(geo):
    syn, op = geo
    x = op.scene_xyz
    sens = {}
    for d, fn in zip(syn.dates, op.cslc_files):
        with h5py.File(fn, "r") as f:
            t = f["metadata/orbit/time"][:]
            pos = np.stack([f[f"metadata/orbit/position_{a}"][:] for a in "xyz"], axis=1)
            vel = np.stack([f[f"metadata/orbit/velocity_{a}"][:] for a in "xyz"], axis=1)
        # (P - X).V is zero at t = ZERO_DOPPLER_T for every date (interpolate linearly: sample 5/6)
        g = np.einsum("ij,ij->i", pos - x, vel)
        t0 = synth.ZERO_DOPPLER_T
        g0 = np.interp(t0, t, g)
        assert abs(g0) < 2e-2 * np.linalg.norm(vel[0]) * 1e3  # small vs |r||v| ~ 6e9
        assert np.linalg.norm(vel, axis=1).mean() == pytest.approx(synth.ORBIT_SPEED, rel=1e-6)
        sens[d] = (t, pos, vel)
    # exact Bperp from the generator definition: offset along perp_dir at t0
    ref = syn.dates[0]
    p_ref = sens[ref][1]
    for d in syn.dates[1:]:
        dp = sens[d][1] - p_ref
        along = dp @ op.perp_dir
        np.testing.assert_allclose(along, op.bperp_by_date[d], atol=1e-6)
        # no component off perp_dir
        resid = dp - along[:, None] * op.perp_dir[None, :]
        assert np.abs(resid).max() < 1e-6
    # perp_dir is orthogonal to LOS and to the velocity at t0
    r0 = x - np.array([np.interp(t0, sens[ref][0], sens[ref][1][:, i]) for i in range(3)])
    # (r0 uses linear interpolation of a circular arc between 10 s samples: ~7e-5 error)
    assert abs(np.dot(op.perp_dir, r0 / np.linalg.norm(r0))) < 1e-3
    # same truth as the ISCE2-like baselines of the radar case
    assert op.bperp_by_date == {d: syn.offsets[d] - syn.offsets[syn.dates[0]] for d in syn.dates}
    assert op.center_line_utc == 1 * 3600 + 58 * 60 + 55


def test_dem_plane(geo, tmp_path):
    import rasterio

    syn, op = geo
    path, fn = synth.write_dem(tmp_path / "dem.tif", op)
    with rasterio.open(str(path)) as ds:
        gt = ds.transform.to_gdal()
        arr = ds.read(1)
        nodata = ds.nodata
    lon = gt[0] + gt[1] * (5 + 0.5)
    lat = gt[3] + gt[5] * (7 + 0.5)
    assert arr[7, 5] == pytest.approx(float(fn(lon, lat)), abs=1e-2)
    assert nodata == -32768.0
