"""Real tests for dolphin2mintpy.writer: exact values, nodata mapping, MintPy readability."""

import h5py
import numpy as np
import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import dolphin_io as dio  # noqa: E402
from dolphin2mintpy import writer  # noqa: E402
from dolphin2mintpy.manifest import MetaRecorder  # noqa: E402


def make_meta(syn, geocoded=None):
    geocoded = syn.kind == "geo" if geocoded is None else geocoded
    lout, wout = syn.out_shape
    r = MetaRecorder()
    r.set("LENGTH", lout, "raster")
    r.set("WIDTH", wout, "raster")
    r.set("WAVELENGTH", syn.wavelength, "dolphin_config")
    r.set("PROCESSOR", "isce", "derived")
    r.set("PLATFORM", "Sen", "fallback", "synthetic")
    r.set("ALOOKS", syn.strides[0], "dolphin_config")
    r.set("RLOOKS", syn.strides[1], "dolphin_config")
    r.set("D2M_VERSION", "1.0.0.dev0", "derived")
    r.set("DOLPHIN_STRIDES", syn.strides, "dolphin_config")
    if geocoded:
        gt = syn.geotransform
        r.set("X_FIRST", gt[0], "raster")
        r.set("Y_FIRST", gt[3], "raster")
        r.set("X_STEP", gt[1], "raster")
        r.set("Y_STEP", gt[5], "raster")
        r.set("X_UNIT", "meters", "derived")
        r.set("Y_UNIT", "meters", "derived")
        r.set("EPSG", syn.epsg, "raster")
        r.set("UTM_ZONE", "10N", "derived")
    return r


@pytest.fixture(scope="module")
def radar(tmp_path_factory):
    return synth.make_dolphin_dir(tmp_path_factory.mktemp("radar"), "radar")


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    return synth.make_dolphin_dir(tmp_path_factory.mktemp("geo"), "geo")


@pytest.fixture(scope="module")
def radar_stack(radar, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "inputs" / "ifgramStack.h5"
    prod = dio.find_products(radar.work_dir)
    counters = writer.write_ifgram_stack(
        out, prod, make_meta(radar), bperp=radar.bperp_pairs, block_rows=7
    )
    return out, prod, counters


class TestIfgramStack:
    def test_layout_and_dtypes(self, radar, radar_stack):
        out, prod, _ = radar_stack
        m, (length, width) = 7, radar.out_shape
        with h5py.File(out, "r") as f:
            assert f["date"].dtype == np.dtype("S8") and f["date"].shape == (m, 2)
            assert f["bperp"].dtype == np.float32 and f["bperp"].shape == (m,)
            assert f["dropIfgram"].dtype == np.bool_ and f["dropIfgram"][:].all()
            assert f["unwrapPhase"].dtype == np.float32
            assert f["coherence"].dtype == np.float32
            assert f["connectComponent"].dtype == np.int16
            for k in ("unwrapPhase", "coherence", "connectComponent"):
                assert f[k].shape == (m, length, width)
            assert f.attrs["FILE_TYPE"] == "ifgramStack"
            assert f.attrs["LENGTH"] == str(length) and f.attrs["WIDTH"] == str(width)
            assert f.attrs["PLATFORM"] == "Sen" and f.attrs["DOLPHIN_STRIDES"] == "3,9"
            assert all(isinstance(v, str) for v in f.attrs.values())

    def test_dates_and_bperp(self, radar, radar_stack):
        out, prod, _ = radar_stack
        with h5py.File(out, "r") as f:
            dates = [[a.decode(), b.decode()] for a, b in f["date"][:]]
            assert ["_".join(p) for p in dates] == prod.date12
            assert all(a < b for a, b in dates)
            np.testing.assert_array_equal(f["bperp"][:], radar.bperp_pairs.astype(np.float32))

    def test_values_exact(self, radar, radar_stack):
        out, prod, _ = radar_stack
        with h5py.File(out, "r") as f:
            for i, d12 in enumerate(prod.date12):
                np.testing.assert_array_equal(f["unwrapPhase"][i], radar.unw[d12])
                np.testing.assert_array_equal(f["coherence"][i], radar.coh[d12])
                np.testing.assert_array_equal(f["connectComponent"][i], radar.cc_expected[d12])

    def test_nodata_semantics(self, radar, radar_stack):
        """65535 -> 0 only for conncomp; unw/coh nodata stays 0; valid-zero conncomp stays 0."""
        out, prod, counters = radar_stack
        n_nd = sum(int(radar.nodata[d].sum()) for d in prod.date12)
        n_cc0 = sum(int((radar.cc_raw[d] == 0).sum()) for d in prod.date12)
        cc = counters["connectComponent"]
        assert cc["nodata_to_zero"] == n_nd
        assert cc["source_zero_valid"] == n_cc0
        assert cc["zero_pixels"] == n_nd + n_cc0
        assert cc["max_label"] == 3 and cc["source_nodata"] == [65535]
        assert counters["unwrapPhase"]["zero_pixels"] == n_nd
        assert counters["coherence"]["zero_pixels"] == n_nd
        assert counters["unwrapPhase"]["nan_to_zero"] == 0
        assert counters["num_pairs"] == 7 and counters["shape"] == radar.out_shape
        with h5py.File(out, "r") as f:
            ccs = f["connectComponent"][:]
            assert ccs.min() == 0 and ccs.max() == 3
            for i, d12 in enumerate(prod.date12):
                assert np.array_equal(ccs[i] == 0, (radar.cc_raw[d12] == 0) | radar.nodata[d12])

    def test_block_size_independent(self, radar, radar_stack, tmp_path):
        out, prod, counters = radar_stack
        out2 = tmp_path / "ifgramStack.h5"
        c2 = writer.write_ifgram_stack(
            out2, prod, make_meta(radar), bperp=radar.bperp_pairs, block_rows=512
        )
        assert c2 == counters
        with h5py.File(out, "r") as a, h5py.File(out2, "r") as b:
            for k in ("unwrapPhase", "coherence", "connectComponent"):
                np.testing.assert_array_equal(a[k][:], b[k][:])

    def test_box_subset(self, radar, radar_stack, tmp_path):
        _, prod, _ = radar_stack
        meta = make_meta(radar)
        meta.set("LENGTH", 8, "raster")
        meta.set("WIDTH", 5, "raster")
        out = tmp_path / "sub.h5"
        writer.write_ifgram_stack(out, prod, meta, box=(2, 4, 7, 12), bperp=radar.bperp_pairs)
        with h5py.File(out, "r") as f:
            assert f["unwrapPhase"].shape == (7, 8, 5)
            for i, d12 in enumerate(prod.date12):
                np.testing.assert_array_equal(f["unwrapPhase"][i], radar.unw[d12][4:12, 2:7])
                np.testing.assert_array_equal(
                    f["connectComponent"][i], radar.cc_expected[d12][4:12, 2:7]
                )

    def test_mintpy_opens_stack(self, radar_stack):
        from mintpy.objects import ifgramStack
        from mintpy.utils import readfile

        out, prod, _ = radar_stack
        atr = readfile.read_attribute(str(out))
        assert atr["FILE_TYPE"] == "ifgramStack"
        obj = ifgramStack(str(out))
        obj.open(print_msg=False)
        assert obj.numIfgram == 7 and obj.get_date12_list() == prod.date12

    def test_extra_keys_ignored_by_mintpy(self, radar_stack):
        """D2M_/DOLPHIN_ attributes do not disturb MintPy's own attribute reader."""
        from mintpy.utils import readfile

        out, _, _ = radar_stack
        atr = readfile.read_attribute(str(out))
        assert atr["D2M_VERSION"] == "1.0.0.dev0"
        assert int(atr["LENGTH"]) == 20 and float(atr["WAVELENGTH"]) == synth.WAVELENGTH

    def test_mask_conncomp_semantics(self, radar, radar_stack):
        """MintPy nonzero_mask: no source-nodata pixel of any pair counts as valid."""
        from mintpy.objects import ifgramStack

        out, prod, _ = radar_stack
        mask = ifgramStack(str(out)).nonzero_mask()  # connectComponent
        any_nodata = np.any([radar.nodata[d] for d in prod.date12], axis=0)
        assert not mask[any_nodata].any()
        expected = ~np.any([(radar.cc_raw[d] == 0) | radar.nodata[d] for d in prod.date12], axis=0)
        np.testing.assert_array_equal(mask, expected)

    def test_errors(self, radar, radar_stack, tmp_path):
        _, prod, _ = radar_stack
        with pytest.raises(ValueError, match="bperp is required"):
            writer.write_ifgram_stack(tmp_path / "a.h5", prod, make_meta(radar), bperp=None)
        with pytest.raises(ValueError, match="bperp has"):
            writer.write_ifgram_stack(tmp_path / "a.h5", prod, make_meta(radar), bperp=[1.0])
        bad = make_meta(radar)
        bad.set("LENGTH", 21, "raster")
        with pytest.raises(ValueError, match="LENGTH/WIDTH"):
            writer.write_ifgram_stack(tmp_path / "a.h5", prod, bad, bperp=radar.bperp_pairs)
        assert not (tmp_path / "a.h5").exists()


class TestGuards:
    def test_label_above_int16_raises_and_cleans(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        prod = dio.find_products(syn.work_dir)
        cc = syn.cc_raw[prod.date12[1]].copy()
        cc[5, 5] = 40000
        synth._write_tif(prod.conncomp[1], cc, syn.geotransform, None, 65535, "GDT_UInt16")
        out = tmp_path / "o" / "ifgramStack.h5"
        with pytest.raises(ValueError, match="int16"):
            writer.write_ifgram_stack(out, prod, make_meta(syn), bperp=syn.bperp_pairs)
        assert not out.exists()

    def test_label_32767_ok(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        prod = dio.find_products(syn.work_dir)
        cc = syn.cc_raw[prod.date12[0]].copy()
        cc[5, 5] = 32767
        synth._write_tif(prod.conncomp[0], cc, syn.geotransform, None, 65535, "GDT_UInt16")
        out = tmp_path / "ifgramStack.h5"
        c = writer.write_ifgram_stack(out, prod, make_meta(syn), bperp=syn.bperp_pairs)
        assert c["connectComponent"]["max_label"] == 32767
        with h5py.File(out, "r") as f:
            assert f["connectComponent"][0, 5, 5] == 32767

    def test_nan_mapped_and_counted(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        prod = dio.find_products(syn.work_dir)
        unw = syn.unw[prod.date12[0]].copy()
        unw[6, 6] = np.nan
        unw[7, 6] = np.nan
        synth._write_tif(prod.unw[0], unw, syn.geotransform, None, 0.0, "GDT_Float32")
        coh = syn.coh[prod.date12[2]].astype(np.float32).copy()
        coh[8, 3] = np.nan
        synth._write_tif(prod.coh[2], coh, syn.geotransform, None, 0.0, "GDT_Float32")
        out = tmp_path / "ifgramStack.h5"
        c = writer.write_ifgram_stack(out, prod, make_meta(syn), bperp=syn.bperp_pairs)
        assert c["unwrapPhase"]["nan_to_zero"] == 2
        assert c["coherence"]["nan_to_zero"] == 1
        with h5py.File(out, "r") as f:
            assert f["unwrapPhase"][0, 6, 6] == 0 and f["unwrapPhase"][0, 7, 6] == 0
            assert f["coherence"][2, 8, 3] == 0
            assert not np.isnan(f["unwrapPhase"][:]).any()


class TestK7Guards:
    @pytest.mark.parametrize("rows", [0, -3])
    def test_block_rows_below_one(self, radar, radar_stack, tmp_path, rows):
        _, prod, _ = radar_stack
        out = tmp_path / "a.h5"
        with pytest.raises(ValueError, match="block_rows must be >= 1"):
            writer.write_ifgram_stack(
                out, prod, make_meta(radar), bperp=radar.bperp_pairs, block_rows=rows
            )
        assert not out.exists()

    def test_non_integer_conncomp_labels(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        prod = dio.find_products(syn.work_dir)
        cc = syn.cc_raw[prod.date12[0]].astype(np.float32)
        cc[4, 4] = 1.5
        synth._write_tif(prod.conncomp[0], cc, syn.geotransform, None, 65535, "GDT_Float32")
        out = tmp_path / "o" / "ifgramStack.h5"
        with pytest.raises(ValueError, match="not integers"):
            writer.write_ifgram_stack(out, prod, make_meta(syn), bperp=syn.bperp_pairs)
        assert not out.exists()

    def test_integral_float_conncomp_is_accepted(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        prod = dio.find_products(syn.work_dir)
        cc = syn.cc_raw[prod.date12[0]].astype(np.float32)  # 65535.0 stays the nodata value
        synth._write_tif(prod.conncomp[0], cc, syn.geotransform, None, 65535, "GDT_Float32")
        out = tmp_path / "ifgramStack.h5"
        writer.write_ifgram_stack(out, prod, make_meta(syn), bperp=syn.bperp_pairs)
        with h5py.File(out, "r") as f:
            expected = np.where(syn.cc_raw[prod.date12[0]] == 65535, 0, syn.cc_raw[prod.date12[0]])
            np.testing.assert_array_equal(f["connectComponent"][0], expected)

    def test_nan_nodata_is_handled_as_nodata(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        prod = dio.find_products(syn.work_dir)
        unw = syn.unw[prod.date12[0]].copy()
        unw[6, 6] = np.nan
        synth._write_tif(prod.unw[0], unw, syn.geotransform, None, np.nan, "GDT_Float32")
        coh = syn.coh[prod.date12[0]].astype(np.float32).copy()
        coh[2, 2] = np.nan
        synth._write_tif(prod.coh[0], coh, syn.geotransform, None, np.nan, "GDT_Float32")
        cc = syn.cc_raw[prod.date12[0]].astype(np.float32)
        n_nd = int((cc == 65535).sum())
        cc[cc == 65535] = np.nan
        cc[3, 3] = np.nan
        synth._write_tif(prod.conncomp[0], cc, syn.geotransform, None, np.nan, "GDT_Float32")
        assert np.isnan(dio.grid_info(prod.unw[0]).nodata)
        out = tmp_path / "ifgramStack.h5"
        c = writer.write_ifgram_stack(out, prod, make_meta(syn), bperp=syn.bperp_pairs)
        assert c["unwrapPhase"]["nodata_to_zero"] == 1 and c["unwrapPhase"]["nan_to_zero"] == 0
        assert c["coherence"]["nodata_to_zero"] == 1
        assert c["connectComponent"]["source_nodata"] == [65535, "NaN"]
        assert c["connectComponent"]["nodata_to_zero"] >= n_nd + 1
        with h5py.File(out, "r") as f:
            assert f["unwrapPhase"][0, 6, 6] == 0 and f["connectComponent"][0, 3, 3] == 0
            assert not np.isnan(f["unwrapPhase"][:]).any()
            assert not np.isnan(f["coherence"][:]).any()

    def test_integer_conncomp_with_nan_declared_falls_back_to_65535(self):
        arr = np.array([[1, 65535, 2]], dtype=np.uint16)
        counter = {"nodata_to_zero": 0, "source_zero_valid": 0, "max_label": 0, "zero_pixels": 0}
        out = writer._map_conncomp(arr, None, counter, "x")
        assert out.tolist() == [[1, 0, 2]] and counter["nodata_to_zero"] == 1


class TestGeometry:
    def _geom(self, syn):
        lout, wout = syn.out_shape
        ii, jj = np.mgrid[0:lout, 0:wout]
        return {
            "height": (100.0 + ii + jj).astype(np.float64),
            "incidenceAngle": (35.0 + 0.1 * jj).astype(np.float64),
            "azimuthAngle": np.full((lout, wout), -99.0),
            "slantRangeDistance": (8.5e5 + 20.0 * jj).astype(np.float64),
            "latitude": 36.0 - 1e-3 * ii,
            "longitude": -120.0 + 1e-3 * jj,
            "shadowMask": (ii % 5 == 0),
            "waterMask": np.ones((lout, wout), dtype=np.uint8),
        }

    def test_dtypes_and_attrs(self, radar, tmp_path):
        g = self._geom(radar)
        out = writer.write_geometry(tmp_path / "inputs" / "geometryRadar.h5", g, make_meta(radar))
        with h5py.File(out, "r") as f:
            assert f.attrs["FILE_TYPE"] == "geometry"
            for k in ("height", "incidenceAngle", "azimuthAngle", "slantRangeDistance"):
                assert f[k].dtype == np.float32, k
            assert f["latitude"].dtype == np.float32
            assert f["shadowMask"].dtype == np.bool_ and f["waterMask"].dtype == np.bool_
            np.testing.assert_array_equal(f["shadowMask"][:], g["shadowMask"])
            np.testing.assert_array_equal(f["height"][:], g["height"].astype(np.float32))

    def test_name_must_match_coordinate_type(self, radar, geo, tmp_path):
        g = self._geom(radar)
        with pytest.raises(ValueError, match="geometryRadar.h5"):
            writer.write_geometry(tmp_path / "geometryGeo.h5", g, make_meta(radar))
        with pytest.raises(ValueError, match="geometryGeo.h5"):
            writer.write_geometry(tmp_path / "geometryRadar.h5", g, make_meta(geo))

    def test_shape_and_height_checks(self, radar, tmp_path):
        g = self._geom(radar)
        g["incidenceAngle"] = g["incidenceAngle"][:-1]
        with pytest.raises(ValueError, match="shape"):
            writer.write_geometry(tmp_path / "geometryRadar.h5", g, make_meta(radar))
        g = self._geom(radar)
        del g["height"]
        with pytest.raises(ValueError, match="height"):
            writer.write_geometry(tmp_path / "geometryRadar.h5", g, make_meta(radar))


class TestMintPyAcceptance:
    """check_loaded_dataset on a directory written entirely by this package."""

    @pytest.mark.parametrize("kind", ["radar", "geo"])
    def test_check_loaded_dataset(self, kind, tmp_path):
        from mintpy.utils import utils as ut

        syn = synth.make_dolphin_dir(tmp_path / "src", kind, n_dates=4)
        prod = dio.find_products(syn.work_dir)
        meta = make_meta(syn)
        work = tmp_path / "mintpy"
        (work / "inputs").mkdir(parents=True)
        (work / "smallbaselineApp.cfg").write_text("mintpy.load.processor = auto\n")
        writer.write_ifgram_stack(
            work / "inputs" / "ifgramStack.h5", prod, meta, bperp=syn.bperp_pairs
        )
        lout, wout = syn.out_shape
        geom = {
            "height": np.zeros((lout, wout)),
            "incidenceAngle": np.full((lout, wout), 38.0),
            "slantRangeDistance": np.full((lout, wout), 8.6e5),
        }
        name = "geometryGeo.h5" if kind == "geo" else "geometryRadar.h5"
        if kind == "radar":
            geom["latitude"] = np.full((lout, wout), 36.0)
            geom["longitude"] = np.full((lout, wout), -120.0)
        writer.write_geometry(work / "inputs" / name, geom, meta)
        stack, gfile, lookup, _ = ut.check_loaded_dataset(str(work), print_msg=False)
        assert stack.endswith("ifgramStack.h5") and gfile.endswith(name)
