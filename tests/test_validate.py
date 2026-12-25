"""Tests for dolphin2mintpy.validate: a correct stack passes, targeted corruptions fail."""

import json
import shutil

import h5py
import numpy as np
import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import dolphin_io as dio  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy import writer  # noqa: E402
from dolphin2mintpy.geometry import corner_refs  # noqa: E402
from dolphin2mintpy.manifest import MetaRecorder  # noqa: E402
from dolphin2mintpy.sources import opera as opera_src  # noqa: E402


def _heading_from_az(az):
    from mintpy.utils import utils0

    rad = np.deg2rad(az[np.isfinite(az) & (az != 0)])
    mean = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean()))
    return float(utils0.azimuth2heading_angle(mean))


def _consistent_heading(inc, az, lat, lon):
    """HEADING that satisfies the convergence rule: heading_from_azimuth - meridian convergence."""
    ok = np.isfinite(inc) & (inc != 0) & np.isfinite(az) & (az != 0)
    conv = val.convergence_deg(inc[ok], az[ok], lat[ok], lon[ok])
    return _heading_from_az(az) - float(np.mean(conv))


def build_mintpy_dir(root, kind, n_dates=5):
    """Dolphin synthetic case -> complete, correct MintPy directory. Returns (syn, work)."""
    syn = synth.make_dolphin_dir(root / "src", kind, n_dates=n_dates)
    prod = dio.find_products(syn.work_dir)
    sy, sx = syn.strides
    lout, wout = syn.out_shape
    if kind == "radar":
        iscetruth = synth.make_isce2_inputs(root / "src", syn).truth
        dec = lambda a: synth.decimate(a, sy, sx, syn.out_shape, syn.src_offset)  # noqa: E731
        inc, az = dec(iscetruth["inc"]), dec(iscetruth["az"])
        lat_g, lon_g = dec(iscetruth["lat"]), dec(iscetruth["lon"])
        geom = {
            "height": dec(iscetruth["hgt"]),
            "latitude": dec(iscetruth["lat"]),
            "longitude": dec(iscetruth["lon"]),
            "incidenceAngle": inc,
            "azimuthAngle": az,
            "shadowMask": dec(iscetruth["shadowMask"]),
        }
    else:
        op = synth.make_opera_inputs(root / "src", syn)
        dec = lambda a: synth.decimate(a, sy, sx, syn.out_shape, syn.src_offset)  # noqa: E731
        inc, az = dec(op.inc_truth), dec(op.az_truth)
        dem_path, _ = synth.write_dem(root / "src" / "dem.tif", op)
        height = opera_src.warp_dem(dem_path, syn.geotransform, syn.out_shape, syn.epsg)
        from pyproj import Transformer

        gt = syn.geotransform
        xx = gt[0] + (np.arange(wout) + 0.5) * gt[1]
        yy = gt[3] + (np.arange(lout) + 0.5) * gt[5]
        lon_g, lat_g = Transformer.from_crs(syn.epsg, 4326, always_xy=True).transform(
            *np.meshgrid(xx, yy)
        )
        geom = {
            "height": height,
            "incidenceAngle": inc,
            "azimuthAngle": az,
            "shadowMask": dec(op.shadow_expected),
        }
    near, dr = 846508.196, 2.329562 * sx
    from mintpy.utils import utils0

    r = MetaRecorder()
    r.set("LENGTH", lout, "raster")
    r.set("WIDTH", wout, "raster")
    r.set("WAVELENGTH", syn.wavelength, "dolphin_config")
    r.set("PROCESSOR", "isce", "derived")
    r.set("PLATFORM", "sen", "derived", "synthetic")
    r.set("D2M_MISSION", "S1A", "derived", "synthetic")
    r.set("STARTING_RANGE", near, "isce2_xml")
    r.set("RANGE_PIXEL_SIZE", dr, "isce2_xml")
    r.set("HEADING", _consistent_heading(inc, az, lat_g, lon_g), "derived")
    ok = np.isfinite(inc) & (inc != 0)
    centre_inc = (
        float(inc[lout // 2, wout // 2]) if ok[lout // 2, wout // 2] else float(inc[ok].mean())
    )
    r.set("CENTER_INCIDENCE_ANGLE", centre_inc, "derived")
    r.set("ALOOKS", sy, "dolphin_config")
    r.set("RLOOKS", sx, "dolphin_config")
    from mintpy.objects import sensor

    iw2 = sensor.SENSOR_DICT["sen"]["IW2"]
    if kind == "radar":
        da_full = 14.1
        r.set("AZIMUTH_PIXEL_SIZE", da_full * sy, "derived")
        nw = (2 * 5 + 1) * (2 * 14 + 1)
        ncorr = nw / ((iw2["range_resolution"] / 2.329562) * (iw2["azimuth_resolution"] / da_full))
    else:
        nw = (2 * 5 + 1) * (2 * 11 + 1)
        ground = iw2["range_resolution"] / np.sin(np.deg2rad(centre_inc))
        ncorr = nw * synth.CSLC_DX * abs(synth.CSLC_DY) / (ground * iw2["azimuth_resolution"])
    r.set("NCORRLOOKS", float(ncorr), "derived")
    r.set("D2M_VERSION", "1.0.0.dev0", "derived")
    r.set("ORBIT_DIRECTION", "ASCENDING", "derived", "synthetic ascending geometry")
    r.set(
        "CENTER_LINE_UTC",
        float(
            synth.EPOCH_TIME_OF_DAY[0] * 3600
            + synth.EPOCH_TIME_OF_DAY[1] * 60
            + synth.EPOCH_TIME_OF_DAY[2]
            + synth.ZERO_DOPPLER_T
        ),
        "derived",
        "synthetic sensing mid time",
    )
    r.set("DOLPHIN_STRIDES", syn.strides, "dolphin_config")
    if kind == "geo":
        gt = syn.geotransform
        r.set("X_FIRST", gt[0], "raster")
        r.set("Y_FIRST", gt[3], "raster")
        r.set("X_STEP", gt[1], "raster")
        r.set("Y_STEP", gt[5], "raster")
        r.set("EPSG", syn.epsg, "raster")
        r.set("UTM_ZONE", "10N", "derived")
        r.set("X_UNIT", "meters", "derived")
        r.set("Y_UNIT", "meters", "derived")
        lat_ref, lon_ref = corner_refs(gt[0], gt[3], gt[1], gt[5], lout, wout, "ASCENDING", "right")
        for i in range(4):
            r.set(f"LAT_REF{i + 1}", lat_ref[i], "derived")
            r.set(f"LON_REF{i + 1}", lon_ref[i], "derived")
        # slant range from the synthetic orbit, as the OPERA loader writes it
        cslc0 = opera_src._read_cslc(op.cslc_files[0])
        orbit = cslc0["orbit"]
        r.set("relative_orbit", cslc0["track"], "opera_cslc")
        slant, _ = opera_src.slant_range_grid(
            orbit, syn.geotransform, syn.out_shape, syn.epsg, height, np.isfinite(inc) & (inc != 0)
        )
        geom["slantRangeDistance"] = slant
        near = float(slant[slant > 0].min())
        r.set("STARTING_RANGE", near, "opera_cslc")
        # AZIMUTH_PIXEL_SIZE from the orbit speed at the Bperp target, as the loader derives it
        from dolphin2mintpy.constants import EARTH_RADIUS
        from dolphin2mintpy.orbit import llh_to_ecef

        _t, p_sat, v_sat = orbit.state_at_zero_doppler(llh_to_ecef(op.scene_lat, op.scene_lon, 0.0))
        r.set(
            "AZIMUTH_PIXEL_SIZE",
            float(np.linalg.norm(v_sat))
            * cslc0["azimuth_time_interval"]
            * EARTH_RADIUS
            / float(np.linalg.norm(p_sat))
            * sy,
            "orbit",
        )
    else:
        atr = {"STARTING_RANGE": near, "RANGE_PIXEL_SIZE": dr, "LENGTH": lout, "WIDTH": wout}
        geom["slantRangeDistance"] = utils0.range_distance(atr, 2, print_msg=False)

    work = root / "mintpy"
    (work / "inputs").mkdir(parents=True)
    (work / "smallbaselineApp.cfg").write_text("mintpy.load.processor = auto\n")
    writer.write_ifgram_stack(work / "inputs" / "ifgramStack.h5", prod, r, bperp=syn.bperp_pairs)
    name = "geometryGeo.h5" if kind == "geo" else "geometryRadar.h5"
    writer.write_geometry(work / "inputs" / name, geom, r)
    r.extras["acquisition"] = {"pass_direction": "ASCENDING"}
    if kind == "radar":
        ref_xml, _target = synth.write_isce_iw_xmls(
            root / "src" / "isce_stack",
            syn,
            iscetruth,
            near - (syn.src_offset[0] + sx // 2) * 2.329562,
            2.329562,
        )
        r.extras["isce2"] = {
            "baseline_reference_date": syn.dates[0],
            "isce_dir": str(root / "src" / "isce_stack"),
            "meta_file": str(ref_xml),
            "src_offset_x0y0": list(syn.src_offset),
            "geometry": {
                "extension": ".rdr.full",
                "files": _isce_paths(root),
                "box_x0y0x1y1": [0, 0, 1, 1],
                "xstep_ystep": [sx, sy],
            },
        }
    else:
        off = opera_src.static_offset(op.x_coords, op.y_coords, syn.geotransform, syn.strides)
        r.extras["opera"] = {
            "static_file": str(op.static_file),
            "dem_file": str(dem_path),
            "static_offset_xy": list(off),
            "burst_id": cslc0["burst_id"],
            "strides_yx": [sy, sx],
            "cslc_files": {d: str(f) for d, f in zip(syn.dates, op.cslc_files)},
        }
        r.extras["bperp_timeseries"] = {
            "reference_date": syn.dates[0],
            "target": {"lat": op.scene_lat, "lon": op.scene_lon, "height_m": 0.0},
        }
    r.to_json(work / "metadata_manifest.json")
    return syn, work


def _isce_paths(root):
    geom = root / "src" / "isce_stack" / "merged" / "geom_reference"
    return {b: str(geom / f"{b}.rdr.full") for b in ("hgt", "lat", "lon", "los", "shadowMask")}


@pytest.fixture(scope="module", params=["radar", "geo"])
def good(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    syn, work = build_mintpy_dir(root, request.param)
    return request.param, syn, work


def _by_name(report):
    return {c["name"]: c for c in report["checks"]}


def _corrupt(good, tmp_path):
    kind, syn, work = good
    dst = tmp_path / "mintpy"
    shutil.copytree(work, dst)
    return kind, syn, dst


class TestCorrectStack:
    def test_all_pass(self, good, tmp_path):
        kind, syn, work = good
        rep = val.validate(syn.work_dir, work, report_path=tmp_path / "r.json")
        bad = [c for c in rep["checks"] if c["status"] not in ("PASS", "INFO", "N/A")]
        assert not bad, val.format_report(rep)
        assert rep["summary"]["exit_code"] == 0 and val.exit_code(rep) == 0
        assert (tmp_path / "r.json").is_file()
        names = set(_by_name(rep))
        for n in (
            "matrix.unwrapPhase",
            "matrix.coherence",
            "matrix.connectComponent",
            "nodata_mask.connectComponent",
            "mintpy.nonzero_mask_connComp",
            "meta.wavelength",
            "meta.date_order",
            "meta.bperp_closure",
            "geometry.shapes",
            "geometry.azimuth_ne_incidence",
            "meta.heading_vs_azimuth",
            "meta.slant_range",
            "geo.x_first_y_first",
            "geo.epsg_utm_zone",
            "meta.center_incidence_angle",
            "mintpy.check_loaded_dataset",
            "stack.layout",
            "geometry.nan_on_valid_phase",
            "info.unw_zero_conncomp_positive",
            "geometry.source_reread.height",
            "geometry.source_reread.incidenceAngle",
            "geometry.source_reread.azimuthAngle",
        ):
            assert n in names, n
        for c in rep["checks"]:
            assert set(c) == {"name", "status", "measured", "expected", "detail"}

    def test_dolphin_default_wavelength_passes(self, good, tmp_path):
        kind, syn, work = good
        dolphin = tmp_path / "dolphin"
        shutil.copytree(syn.work_dir, dolphin)
        cfg = dolphin / "dolphin_config.yaml"
        txt = cfg.read_text()
        assert "0.05546576" in txt
        # dolphin/constants.py SENTINEL_1_WAVELENGTH; the stack holds the CSLC / XML value
        cfg.write_text(txt.replace("0.05546576", repr(299_792_458 / 5.405e9)))
        c = _by_name(val.validate(dolphin, work))["meta.wavelength"]
        assert c["status"] == "PASS", c

    def test_counts_are_real(self, good):
        kind, syn, work = good
        rep = _by_name(val.validate(syn.work_dir, work))
        n_nd = sum(int(syn.nodata[d].sum()) for d in syn.date12)
        n_cc0 = sum(int((syn.cc_raw[d] == 0).sum()) for d in syn.date12)
        m = rep["nodata_mask.connectComponent"]["measured"]
        assert m["source_nodata"] == n_nd and m["source_valid_zero"] == n_cc0
        assert m["target_zero"] == n_nd + n_cc0
        assert m["intersection_nodata_target_zero"] == n_nd
        assert m["symmetric_difference"] == 0
        mm = rep["matrix.unwrapPhase"]["measured"]
        assert mm["max_abs_diff"] == 0 and mm["exact_fraction"] == 1.0
        nz = rep["mintpy.nonzero_mask_connComp"]["measured"]
        assert nz["source_nodata_pixels_marked_valid"] == 0
        assert nz["mintpy_api_nonzero_mask_differs_from_emulation"] == 0

    def test_sample_pairs_and_small_blocks(self, good, monkeypatch):
        kind, syn, work = good
        monkeypatch.setattr(val, "BLOCK_PIXELS", 25)  # forces many tiny row blocks
        rep = val.validate(syn.work_dir, work, sample_pairs=3)
        assert rep["pairs_checked"] == 3 and rep["sampled"]
        assert rep["summary"]["n_fail"] == 0, val.format_report(rep)

    def test_does_not_write_into_mintpy_dir(self, good):
        kind, syn, work = good
        before = sorted(p.name for p in work.rglob("*"))
        val.validate(syn.work_dir, work)
        assert sorted(p.name for p in work.rglob("*")) == before

    def test_check_loaded_dataset_without_cfg(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        (work / "smallbaselineApp.cfg").unlink()
        c = _by_name(val.validate(syn.work_dir, work))["mintpy.check_loaded_dataset"]
        assert c["status"] == "PASS", c


def _fails(report, *names):
    by = _by_name(report)
    for n in names:
        assert by[n]["status"] == "FAIL", (n, by[n])


class TestCorruptions:
    def test_azimuth_equals_incidence(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        gname = "geometryGeo.h5" if kind == "geo" else "geometryRadar.h5"
        with h5py.File(work / "inputs" / gname, "r+") as f:
            f["azimuthAngle"][:] = f["incidenceAngle"][:]
        rep = val.validate(syn.work_dir, work)
        _fails(rep, "geometry.azimuth_ne_incidence", "meta.heading_vs_azimuth")
        assert val.exit_code(rep) == 1

    def test_conncomp_nodata_left_in(self, good, tmp_path):
        """65535 not mapped to 0 shows up as int16 -1 in the stack."""
        kind, syn, work = _corrupt(good, tmp_path)
        # a pixel that is nodata in some pair and never a valid zero, so that leaving 65535
        # in every nodata pair makes it "valid" in MintPy's common mask
        any_nd = np.any([syn.nodata[d] for d in syn.date12], axis=0)
        any_zero = np.any([(syn.cc_raw[d] == 0) & ~syn.nodata[d] for d in syn.date12], axis=0)
        idx = np.argwhere(any_nd & ~any_zero)
        assert len(idx) > 0
        idx = idx[:3]
        n_hit = 0
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            ds = f["connectComponent"]
            for i, d12 in enumerate(syn.date12):
                a = ds[i]
                for y, x in idx:
                    if syn.nodata[d12][y, x]:
                        a[y, x] = np.int16(-1)  # 65535 as int16
                        n_hit += 1
                ds[i] = a
        rep = val.validate(syn.work_dir, work)
        _fails(rep, "nodata_mask.connectComponent", "mintpy.nonzero_mask_connComp")
        by = _by_name(rep)
        assert by["nodata_mask.connectComponent"]["measured"]["nodata_not_zero_in_target"] == n_hit
        assert (
            by["mintpy.nonzero_mask_connComp"]["measured"]["source_nodata_pixels_marked_valid"] >= 1
        )

    def test_valid_label_zeroed(self, good, tmp_path):
        """A valid label overwritten with 0 breaks matrix equality and the mask equivalence."""
        kind, syn, work = _corrupt(good, tmp_path)
        d12 = syn.date12[1]
        cc = syn.cc_expected[d12]
        y, x = np.argwhere(cc > 0)[0]
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            f["connectComponent"][1, y, x] = 0
        rep = val.validate(syn.work_dir, work)
        _fails(rep, "matrix.connectComponent", "nodata_mask.connectComponent")

    def test_unw_value_changed(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            f["unwrapPhase"][2, 5, 5] += np.float32(1e-3)
        _fails(val.validate(syn.work_dir, work), "matrix.unwrapPhase")

    def test_wrong_wavelength(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        for name in ("ifgramStack.h5", "geometryGeo.h5" if kind == "geo" else "geometryRadar.h5"):
            with h5py.File(work / "inputs" / name, "r+") as f:
                f.attrs["WAVELENGTH"] = "0.0555"
        _fails(val.validate(syn.work_dir, work), "meta.wavelength")

    @pytest.mark.parametrize("value", [-20000.0, 20000.0])
    def test_height_out_of_range(self, good, tmp_path, value):
        kind, syn, work = _corrupt(good, tmp_path)
        path = work / "inputs" / ("geometryGeo.h5" if kind == "geo" else "geometryRadar.h5")
        name = "geometry.height_range"
        assert _by_name(val.validate(syn.work_dir, work))[name]["status"] == "PASS"
        with h5py.File(path, "r+") as f:
            f["height"][3, 4] = value
        _fails(val.validate(syn.work_dir, work), name)
        with h5py.File(path, "r+") as f:
            del f["height"]
        assert _by_name(val.validate(syn.work_dir, work))[name]["status"] == "N/A"

    def test_shifted_geometry(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        if kind == "geo":
            for name in ("ifgramStack.h5", "geometryGeo.h5"):
                with h5py.File(work / "inputs" / name, "r+") as f:
                    x0, dx = float(f.attrs["X_FIRST"]), float(f.attrs["X_STEP"])
                    f.attrs["X_FIRST"] = str(x0 + 3 * dx)
            _fails(val.validate(syn.work_dir, work), "geo.x_first_y_first")
        else:
            with h5py.File(work / "inputs" / "geometryRadar.h5", "r+") as f:
                f["slantRangeDistance"][:] = np.roll(f["slantRangeDistance"][:], 5, axis=1)
                f["incidenceAngle"][:] = np.roll(f["incidenceAngle"][:], 5, axis=1) + 2.0
            _fails(
                val.validate(syn.work_dir, work),
                "meta.slant_range",
                "meta.center_incidence_angle",
            )

    def test_geometry_wrong_shape(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        gname = "geometryGeo.h5" if kind == "geo" else "geometryRadar.h5"
        with h5py.File(work / "inputs" / gname, "r+") as f:
            data = f["incidenceAngle"][:, :-1]
            del f["incidenceAngle"]
            f.create_dataset("incidenceAngle", data=data)
        _fails(val.validate(syn.work_dir, work), "geometry.shapes")

    def test_bperp_not_closing(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            f["bperp"][0] += np.float32(5.0)
        _fails(val.validate(syn.work_dir, work), "meta.bperp_closure")

    def test_date_order(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            d = f["date"][:]
            d[[0, 1]] = d[[1, 0]]
            f["date"][:] = d
        _fails(val.validate(syn.work_dir, work), "meta.date_order")

    def test_epsg_utm_mismatch(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        if kind == "radar":
            pytest.skip("geocoded only")
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            f.attrs["UTM_ZONE"] = "11N"
        _fails(val.validate(syn.work_dir, work), "geo.epsg_utm_zone")

    def test_length_width_wrong(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            f.attrs["LENGTH"] = str(int(f.attrs["LENGTH"]) + 1)
        _fails(val.validate(syn.work_dir, work), "stack.layout")

    def test_missing_geometry_fails_acceptance(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        for p in (work / "inputs").glob("geometry*.h5"):
            p.unlink()
        rep = val.validate(syn.work_dir, work)
        _fails(rep, "geometry.shapes", "mintpy.check_loaded_dataset")

    def test_missing_stack(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path / "src", "radar", n_dates=3)
        rep = val.validate(syn.work_dir, tmp_path / "nowhere")
        assert rep["summary"]["status"] == "FAIL" and val.exit_code(rep) == 1


def test_format_report_lists_failures(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
        f["unwrapPhase"][0, 0, 0] += np.float32(1.0)
    txt = val.format_report(val.validate(syn.work_dir, work))
    assert "FAIL" in txt and "matrix.unwrapPhase" in txt


# ======================================================================================
# heading with meridian convergence, source re-read, NaN, INFO
# ======================================================================================
def _gname(kind):
    return "geometryGeo.h5" if kind == "geo" else "geometryRadar.h5"


def _status(rep, name):
    return _by_name(rep)[name]["status"]


def test_convergence_matches_geodesic_forward():
    """convergence_deg against a spherical forward geodesic from pyproj."""
    from pyproj import Geod

    sphere = Geod(a=6_371_008.8, b=6_371_008.8)
    rad, hgt = 6_371_008.8, 693_000.0
    cases = [(36.5, -120.0, 38.0, 100.0), (60.0, 10.0, 41.0, -80.0), (-30.0, 150.0, 33.0, 80.0)]
    for lat, lon, inc, az in cases:
        look = np.arcsin(rad * np.sin(np.deg2rad(inc)) / (rad + hgt))
        dist = (np.deg2rad(inc) - look) * rad
        lon2, lat2, _ = sphere.fwd(lon, lat, -az, dist)  # bearing = -azimuthAngle
        expected = (lon - lon2) * np.sin(np.deg2rad((lat + lat2) / 2))
        got = float(val.convergence_deg(inc, az, lat, lon, rad, hgt))
        assert got == pytest.approx(expected, abs=1e-6)


class TestHeadingConvergence:
    def test_uncorrected_heading_is_flagged(self, good, tmp_path):
        """HEADING taken straight from azimuth ignores the ~3 deg convergence: not PASS."""
        kind, syn, work = _corrupt(good, tmp_path)
        m0 = _by_name(val.validate(syn.work_dir, work))["meta.heading_vs_azimuth"]["measured"]
        conv = m0["meridian_convergence_deg"]
        assert abs(conv) > 1.0  # the synthetic scene really has a convergence to correct
        for name in ("ifgramStack.h5", _gname(kind)):
            with h5py.File(work / "inputs" / name, "r+") as f:
                f.attrs["HEADING"] = str(
                    float(f.attrs["HEADING"]) + conv
                )  # azimuth-derived heading without the convergence term
        c = _by_name(val.validate(syn.work_dir, work))["meta.heading_vs_azimuth"]
        assert c["status"] == ("WARN" if abs(conv) <= 3.0 else "FAIL"), c

    @pytest.mark.parametrize(("delta", "status"), [(0.9, "PASS"), (2.0, "WARN"), (3.5, "FAIL")])
    def test_thresholds_1_and_3_degrees(self, good, tmp_path, delta, status):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            f.attrs["HEADING"] = str(float(f.attrs["HEADING"]) + delta)
        rep = val.validate(syn.work_dir, work)
        assert _status(rep, "meta.heading_vs_azimuth") == status


class TestSourceReread:
    def test_shifted_by_one_pixel(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / _gname(kind), "r+") as f:
            for ds in ("height", "incidenceAngle", "azimuthAngle"):
                f[ds][:] = np.roll(f[ds][:], 1, axis=1)
        rep = val.validate(syn.work_dir, work)
        by = _by_name(rep)
        assert by["geometry.source_reread.incidenceAngle"]["status"] == "FAIL"
        assert by["geometry.source_reread.azimuthAngle"]["status"] == "FAIL"
        if kind == "radar":  # unique per-pixel heights; the geo DEM plane is smooth
            assert by["geometry.source_reread.height"]["status"] == "FAIL"
        assert val.exit_code(rep) == 1

    def test_radar_top_left_sampling_is_caught(self, good, tmp_path):
        """Geometry sampled at the block origin instead of the Dolphin centre sample."""
        kind, syn, work = _corrupt(good, tmp_path)
        if kind != "radar":
            pytest.skip("ISCE2 only")
        sy, sx = syn.strides
        with h5py.File(work / "inputs" / "geometryRadar.h5", "r+") as f:
            f["height"][:] = f["height"][:] - (sy // 2) * 1000.0 - (sx // 2)
        c = _by_name(val.validate(syn.work_dir, work))["geometry.source_reread.height"]
        assert c["status"] == "FAIL" and c["measured"]["max_abs_diff"] > 1.0

    def test_height_dem_tolerance(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        if kind != "geo":
            pytest.skip("OPERA only")
        name = "geometry.source_reread.height"
        with h5py.File(work / "inputs" / "geometryGeo.h5", "r+") as f:
            f["height"][:] = f["height"][:] + 0.005
        assert _status(val.validate(syn.work_dir, work), name) == "PASS"
        with h5py.File(work / "inputs" / "geometryGeo.h5", "r+") as f:
            f["height"][:] = f["height"][:] + 0.3  # +0.3 m is outside the height tolerance
        assert _status(val.validate(syn.work_dir, work), name) == "FAIL"

    def test_sample_is_seeded_and_capped(self, good, monkeypatch):
        kind, syn, work = good
        monkeypatch.setattr(val, "SOURCE_SAMPLE_SIZE", 20)
        a = _by_name(val.validate(syn.work_dir, work))["geometry.source_reread.incidenceAngle"]
        b = _by_name(val.validate(syn.work_dir, work))["geometry.source_reread.incidenceAngle"]
        assert a["measured"]["n_pixels"] == 20 and a["status"] == "PASS"
        assert a == b

    def test_default_sample_size_is_2000(self):
        assert val.SOURCE_SAMPLE_SIZE == 2000
        assert (val.SOURCE_ANGLE_TOL, val.SOURCE_HEIGHT_TOL, val.DEM_WARP_TOL) == (1e-4, 1e-3, 0.01)

    def test_missing_manifest_warns(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        (work / "metadata_manifest.json").unlink()
        rep = val.validate(syn.work_dir, work)
        assert _status(rep, "geometry.source_reread") == "WARN"
        assert val.exit_code(rep) == 0

    def test_unreachable_inputs_warn(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        mp = work / "metadata_manifest.json"
        man = json.loads(mp.read_text())
        man.pop("extras")  # drop recorded paths, keep a manifest that points nowhere
        man["inputs"] = {
            "geometry_files": {"hgt": "/nonexistent/hgt.rdr.full"},
            "geometry_extension": ".rdr.full",
            "src_offset_x0y0": [0, 0],
            "strides_yx": list(syn.strides),
            "static_file": "/nonexistent/static.h5",
            "dem_file": "/nonexistent/dem.tif",
            "static_offset_xy": [0, 0],
        }
        mp.write_text(json.dumps(man))
        rep = val.validate(syn.work_dir, work)
        reread = [c for n, c in _by_name(rep).items() if n.startswith("geometry.source_reread.")]
        assert any(c["status"] == "WARN" for c in reread)
        assert all(c["status"] in ("WARN", "PASS", "N/A") for c in reread)
        assert val.exit_code(rep) == 0

    def test_explicit_inputs_key_is_honoured(self):
        man = {
            "inputs": {"static_file": "a.h5", "dem_file": "d.tif"},
            "extras": {"opera": {"static_file": "other.h5", "strides_yx": [3, 3]}},
        }
        inp = val.manifest_inputs(man)
        assert inp["static_file"] == "a.h5" and inp["strides_yx"] == [3, 3]
        assert val.manifest_inputs(None) == {}


class TestGeometryNan:
    def test_nan_height_on_valid_phase_fails(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r") as f:
            u = f["unwrapPhase"][0]
        y, x = np.argwhere(np.isfinite(u) & (u != 0))[0]
        with h5py.File(work / "inputs" / _gname(kind), "r+") as f:
            f["height"][y, x] = np.nan
        rep = val.validate(syn.work_dir, work)
        c = _by_name(rep)["geometry.nan_on_valid_phase"]
        assert c["status"] == "FAIL" and c["measured"]["height"]["nan"] == 1
        assert val.exit_code(rep) == 1

    def test_nan_where_phase_invalid_is_ignored(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r") as f:
            ok = np.any([(np.isfinite(a) & (a != 0)) for a in f["unwrapPhase"][:]], axis=0)
        if ok.all():
            pytest.skip("no invalid-phase pixel in the synthetic stack")
        y, x = np.argwhere(~ok)[0]
        with h5py.File(work / "inputs" / _gname(kind), "r+") as f:
            f["height"][y, x] = np.nan
        c = _by_name(val.validate(syn.work_dir, work))["geometry.nan_on_valid_phase"]
        assert c["status"] == "PASS"


class TestUnwZeroConncompPositive:
    def test_counts_per_pair_are_info(self, good, tmp_path):
        kind, syn, work = _corrupt(good, tmp_path)
        with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
            cc, unw = f["connectComponent"][1], f["unwrapPhase"][1]
            hit = np.argwhere((cc > 0) & (unw != 0))[:3]
            assert len(hit) == 3
            for y, x in hit:
                f["unwrapPhase"][1, y, x] = 0.0
        rep = val.validate(syn.work_dir, work)
        c = _by_name(rep)["info.unw_zero_conncomp_positive"]
        assert c["status"] == "INFO"
        assert c["measured"]["total"] == 3
        assert c["measured"]["per_pair"][syn.date12[1]] == 3
        assert rep["summary"]["n_info"] == len([c for c in rep["checks"] if c["status"] == "INFO"])
        assert "INFO" in val.format_report(rep)


class TestRasterioMissing:
    def test_single_clear_error(self, good, monkeypatch):
        import importlib.util

        kind, syn, work = good
        real = importlib.util.find_spec

        def fake(name, *a, **k):
            return None if name == "rasterio" else real(name, *a, **k)

        monkeypatch.setattr(importlib.util, "find_spec", fake)
        rep = val.validate(syn.work_dir, work)
        assert [c["name"] for c in rep["checks"]] == ["env.rasterio"]
        assert rep["checks"][0]["status"] == "FAIL"
        assert (
            "rasterio" in rep["checks"][0]["detail"] and "pip install" in rep["checks"][0]["detail"]
        )
        assert val.exit_code(rep) == 1


def test_validate_passes_zeroed_mode(good, monkeypatch):
    """An explicit mode wins; otherwise the mode the loader recorded in the manifest is used."""
    seen = []
    real = val.find_products

    def spy(work_dir, **kw):
        seen.append(kw.get("zeroed"))
        return real(work_dir, **kw)

    monkeypatch.setattr(val, "find_products", spy)
    _kind, syn, work = good
    val.validate(syn.work_dir, work, zeroed="ignore")
    val.validate(syn.work_dir, work)
    assert seen[0] == "ignore"
    assert seen[1] in ("auto", "prefer", "ignore")


def test_geocoded_slant_range_ignores_margin_without_phase(good, tmp_path):
    """Range below STARTING_RANGE fails where Dolphin has phase, not in the static margin."""
    kind, syn, work = _corrupt(good, tmp_path)
    if kind != "geo":
        pytest.skip("geocoded stacks only")
    gp = work / "inputs" / "geometryGeo.h5"
    prod = dio.find_products(syn.work_dir)
    with h5py.File(gp) as f:
        sr = f["slantRangeDistance"][:]
    data = np.zeros(sr.shape, dtype=bool)
    for p in prod.unw:
        a = dio.read_block(p, (0, 0, sr.shape[1], sr.shape[0]))
        data |= np.isfinite(a) & (a != 0)
    assert data.any()
    with h5py.File(work / "inputs" / "ifgramStack.h5") as f:
        near = float(f.attrs["STARTING_RANGE"])

    def run(mask):
        with h5py.File(gp, "r+") as f:
            arr = f["slantRangeDistance"][:]
            arr[np.argwhere(mask)[0][0], np.argwhere(mask)[0][1]] = near - 500.0
            f["slantRangeDistance"][:] = arr
        return _status(val.validate(syn.work_dir, work), "meta.slant_range")

    if (~data & (sr != 0)).any():
        assert run(~data & (sr != 0)) == "PASS"
    assert run(data) == "FAIL"


# --------------------------------------------------------------------------- staged inputs
def test_relative_paths_run_check_loaded_dataset(good, tmp_path, monkeypatch):
    """Relative dolphin/mintpy paths must not break the staged inputs/ symlink."""
    kind, syn, work = good
    dst = tmp_path / "mintpy"
    shutil.copytree(work, dst)
    (dst / "smallbaselineApp.cfg").unlink()  # forces the staged-config branch
    monkeypatch.chdir(tmp_path)
    rep = val.validate(syn.work_dir, "mintpy")
    c = _by_name(rep)["mintpy.check_loaded_dataset"]
    assert c["status"] == "PASS", c
    assert rep["mintpy_dir"] == str(dst)


def _write_manifest_fallbacks(work, fields, warnings=()):
    p = work / "metadata_manifest.json"
    m = json.loads(p.read_text())
    m["fields"].update(fields)
    m["warnings"] = list(warnings)
    p.write_text(json.dumps(m))


def test_manifest_without_fallbacks_passes(good):
    kind, syn, work = good
    c = _by_name(val.validate(syn.work_dir, work))["manifest.fallbacks"]
    assert c["status"] == "PASS", c


def test_offset_fallback_in_manifest_warns(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    _write_manifest_fallbacks(
        work,
        {"src_offset_x0y0": {"value": [0, 0], "source": "fallback", "detail": "no VRT readable"}},
        ["metadata 'src_offset_x0y0' = [0, 0] uses a FALLBACK value (no VRT readable)"],
    )
    c = _by_name(val.validate(syn.work_dir, work))["manifest.fallbacks"]
    assert c["status"] == "WARN", c
    assert "alignment with the Dolphin grid could not be confirmed" in c["detail"]
    assert "src_offset_x0y0" in c["measured"]["fallbacks"]


@pytest.mark.parametrize("key", ["DEM_NAN_FRACTION", "BPERP_TARGET_HEIGHT", "NCORRLOOKS"])
def test_other_fallbacks_warn(good, tmp_path, key):
    kind, syn, work = _corrupt(good, tmp_path)
    _write_manifest_fallbacks(work, {key: {"value": 1, "source": "fallback", "detail": "x"}})
    c = _by_name(val.validate(syn.work_dir, work))["manifest.fallbacks"]
    assert c["status"] == "WARN" and key in c["measured"]["fallbacks"]


def test_loader_warnings_alone_warn(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    _write_manifest_fallbacks(work, {}, ["something odd"])
    c = _by_name(val.validate(syn.work_dir, work))["manifest.fallbacks"]
    assert c["status"] == "WARN" and c["measured"]["warnings"] == ["something odd"]


def test_nan_nodata_conncomp_does_not_crash(good, tmp_path):
    """Float conncomp rasters with NaN NoData are mapped like the writer does."""
    import rasterio

    kind, syn, work = good
    dol = tmp_path / "dol"
    shutil.copytree(syn.work_dir, dol)
    prod = dio.find_products(dol)
    for p in prod.conncomp:
        with rasterio.open(str(p)) as src:
            arr = src.read(1)
            nd = src.nodata
            profile = src.profile
        out = arr.astype(np.float32)
        if nd is not None:
            out[arr == nd] = np.nan
        profile.update(dtype="float32", nodata=float("nan"))
        with rasterio.open(str(p), "w", **profile) as ds:
            ds.write(out, 1)
    mint = tmp_path / "mintpy"
    shutil.copytree(work, mint)
    stack = mint / "inputs" / "ifgramStack.h5"
    with h5py.File(stack) as f:
        attrs = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in f.attrs.items()}
        bperp = f["bperp"][:]
    stack.unlink()
    counters = writer.write_ifgram_stack(stack, prod, attrs, bperp=bperp)
    assert counters["connectComponent"]["source_nodata"] == ["NaN"]
    by = _by_name(val.validate(dol, mint))
    assert by["matrix.connectComponent"]["status"] == "PASS", by["matrix.connectComponent"]
    assert by["nodata_mask.connectComponent"]["status"] == "PASS"
    assert "pixels.compare" not in by


def test_zero_angles_under_valid_phase_fail(good, tmp_path):
    """A zero-filled block under valid phase fails the source re-read and the NaN/zero check."""
    kind, syn, work = _corrupt(good, tmp_path)
    gp = work / "inputs" / _gname(kind)
    with h5py.File(work / "inputs" / "ifgramStack.h5") as f:
        unw = f["unwrapPhase"][0]
    rows, cols = np.nonzero(np.isfinite(unw) & (unw != 0))
    y0, x0 = int(rows.min()), int(cols.min())
    with h5py.File(gp, "r+") as f:
        for ds in ("incidenceAngle", "azimuthAngle"):
            a = f[ds][:]
            a[y0 : y0 + 4, x0 : x0 + 4] = 0
            f[ds][:] = a
    rep = val.validate(syn.work_dir, work)
    by = _by_name(rep)
    assert by["geometry.source_reread.incidenceAngle"]["status"] == "FAIL"
    assert by["geometry.source_reread.azimuthAngle"]["status"] == "FAIL"
    assert by["geometry.nan_on_valid_phase"]["status"] == "FAIL"
    assert val.exit_code(rep) == 1


def test_geocoded_slant_shift_is_caught(good, tmp_path):
    """+500 m on the whole slant range grid passes the bounds, not the orbit recompute."""
    kind, syn, work = _corrupt(good, tmp_path)
    if kind != "geo":
        pytest.skip("OPERA only")
    gp = work / "inputs" / "geometryGeo.h5"
    with h5py.File(gp, "r+") as f:
        a = f["slantRangeDistance"][:]
        a[a != 0] += 500.0
        f["slantRangeDistance"][:] = a
    rep = val.validate(syn.work_dir, work)
    c = _by_name(rep)["geometry.source_reread.slantRangeDistance"]
    assert c["status"] == "FAIL" and c["measured"]["max_abs_diff"] > 400, c
    assert val.exit_code(rep) == 1


def test_geocoded_slant_upper_bound(good, tmp_path):
    kind, syn, work = _corrupt(good, tmp_path)
    if kind != "geo":
        pytest.skip("OPERA only")
    with h5py.File(work / "inputs" / "geometryGeo.h5", "r+") as f:
        a = f["slantRangeDistance"][:]
        a[a != 0] += 1.0e6
        f["slantRangeDistance"][:] = a
    c = _by_name(val.validate(syn.work_dir, work))["meta.slant_range"]
    assert c["status"] == "FAIL" and c["measured"]["slant_max"] > c["measured"]["slant_max_bound"]


def test_geocoded_slant_bound_uses_static_extent_for_cropped_grid(good, tmp_path, monkeypatch):
    """A grid offset from the near range (bounds crop) is judged against the static extent."""
    kind, syn, work = _corrupt(good, tmp_path)
    if kind != "geo":
        pytest.skip("OPERA only")
    with h5py.File(work / "inputs" / "geometryGeo.h5", "r+") as f:
        a = f["slantRangeDistance"][:]
        a[a != 0] += 1.0e6
        f["slantRangeDistance"][:] = a
    assert _status(val.validate(syn.work_dir, work), "meta.slant_range") == "FAIL"
    monkeypatch.setattr(val, "_static_diagonal", lambda inp, bursts=None: 5.0e6)
    assert _status(val.validate(syn.work_dir, work), "meta.slant_range") == "PASS"


def test_static_diagonal_reads_the_static_grid(tmp_path):
    p = tmp_path / "s.h5"
    with h5py.File(p, "w") as f:
        f["data/x_coordinates"] = np.array([0.0, 3.0, 6.0])
        f["data/y_coordinates"] = np.array([8.0, 4.0, 0.0])
    assert val._static_diagonal({"static_file": str(p)}) == 10.0
    assert val._static_diagonal({}) == 0.0
    assert val._static_diagonal({"static_file": str(tmp_path / "none.h5")}) == 0.0


def test_info_checks_are_never_pass(good):
    kind, syn, work = good
    rep = val.validate(syn.work_dir, work)
    info = [c for c in rep["checks"] if c["name"].startswith("info.")]
    assert info and all(c["status"] == "INFO" for c in info)
    assert rep["summary"]["n_info"] == sum(c["status"] == "INFO" for c in rep["checks"])
    assert val._rec("info.x", val.PASS)["status"] == "INFO"


def test_pixel_pass_crash_is_a_fail_without_traceback(good, monkeypatch, caplog):
    kind, syn, work = good

    def boom(ctx):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(val, "_pixel_pass", boom)
    with caplog.at_level("INFO", logger=val.logger.name):
        rep = val.validate(syn.work_dir, work)
    c = _by_name(rep)["pixels.compare"]
    assert c["status"] == "FAIL" and "synthetic failure" in c["measured"]
    assert not [r for r in caplog.records if r.exc_info]


def test_check_crash_is_a_fail_without_traceback(caplog):
    def boom():
        raise RuntimeError("synthetic failure")

    with caplog.at_level("INFO", logger=val.logger.name):
        out = val._safe("x.y", boom)
    assert out[0]["status"] == "FAIL" and "synthetic failure" in out[0]["measured"]
    assert not [r for r in caplog.records if r.exc_info]


def test_heading_residual_helper_matches_validate_rule():
    from mintpy.utils import utils0

    inc, az = np.array([38.0, 40.0]), np.array([-100.0, -100.0])
    lat, lon = np.array([36.5, 36.5]), np.array([-120.0, -119.9])
    conv = float(np.mean(val.convergence_deg(inc, az, lat, lon)))
    head_az = float(utils0.azimuth2heading_angle(-100.0))
    res = val.heading_residual(-100.0, inc, az, lat, lon, head_az - conv)
    assert res["abs_diff_deg"] < 1e-9
    assert res["meridian_convergence_deg"] == pytest.approx(conv)


def test_progress_callback_counts_the_pairs(good):
    kind, syn, work = good
    calls = []
    val.validate(syn.work_dir, work, progress=lambda done, total: calls.append((done, total)))
    total = len(syn.date12)
    assert calls[0] == (0, total) and calls[-1] == (total, total)
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)
    calls.clear()
    val.validate(syn.work_dir, work, sample_pairs=2, progress=lambda d, t: calls.append((d, t)))
    assert calls[-1] == (2, 2)
