"""Real (non-mocked) tests for dolphin2mintpy.dolphin_io on synthetic Dolphin outputs."""

import os
import shutil

import numpy as np
import pytest
import synth

pytest.importorskip("rasterio")

from dolphin2mintpy import dolphin_io as dio  # noqa: E402


@pytest.fixture(scope="module")
def radar(tmp_path_factory):
    root = tmp_path_factory.mktemp("radar")
    return synth.make_dolphin_dir(root, "radar")


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("geo")
    return synth.make_dolphin_dir(root, "geo")


class TestConfig:
    def test_radar(self, radar):
        cfg = dio.read_dolphin_config(radar.work_dir)
        assert cfg["strides"] == (3, 9)
        assert cfg["wavelength"] == synth.WAVELENGTH
        assert cfg["subdataset"] is None
        assert cfg["half_window"] == (5, 14)
        assert cfg["bounds"] is None and cfg["bounds_epsg"] == 4326
        assert cfg["dolphin_version"] == "0.42.8"
        assert len(cfg["cslc_file_list"]) == 5
        assert cfg["cslc_file_list"][0].endswith("20240108.slc.full.vrt")

    def test_geo(self, geo):
        cfg = dio.read_dolphin_config(geo.work_dir)
        assert cfg["strides"] == (3, 3)
        assert cfg["subdataset"] == "/data/VV"
        assert cfg["cslc_file_list"][0].endswith(".h5")

    def test_version_from_yaml_and_missing(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        (syn.work_dir / "dolphin.log").unlink()
        assert dio.read_dolphin_config(syn.work_dir)["dolphin_version"] is None
        cfgp = syn.work_dir / "dolphin_config.yaml"
        cfgp.write_text(cfgp.read_text() + "dolphin_version: 0.99.1\n")
        assert dio.read_dolphin_config(syn.work_dir)["dolphin_version"] == "0.99.1"

    @pytest.mark.parametrize(
        ("block", "expected"),
        [
            ("max_bandwidth: 3", ("max-bandwidth", 3)),
            ("reference_idx: 0", ("single-reference", None)),
            ("max_temporal_baseline: 48", ("max-temporal-baseline", None)),
            ("network_type: custom\n  max_bandwidth: 2", ("custom", 2)),
        ],
    )
    def test_network(self, tmp_path, block, expected):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        cfgp = syn.work_dir / "dolphin_config.yaml"
        cfgp.write_text(cfgp.read_text() + f"interferogram_network:\n  {block}\n")
        net = dio.read_dolphin_config(syn.work_dir)["network"]
        assert (net["network_type"], net["max_bandwidth"]) == expected

    def test_network_absent(self, radar):
        net = dio.read_dolphin_config(radar.work_dir)["network"]
        assert net["network_type"] is None and net["max_bandwidth"] is None

    def test_missing_config(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            dio.read_dolphin_config(tmp_path)


class TestFindProducts:
    def test_basic(self, radar):
        p = dio.find_products(radar.work_dir)
        assert p.date12 == sorted(radar.date12) and p.num_pairs == 7
        assert p.zeroed is False
        assert p.dates == radar.dates
        assert all(f.name.startswith(d) for f, d in zip(p.unw, p.date12))
        assert all(f.name.endswith(".unw.tif") for f in p.unw)
        assert all(f.name.endswith(".unw.conncomp.tif") for f in p.conncomp)
        assert all(f.name.endswith(".int.cor.tif") for f in p.coh)
        assert p.temporal_coherence_average.name.startswith("temporal_coherence_average_")
        assert p.ps_mask.name == "ps_mask_looked.tif"

    def test_missing_lists_everything(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=4)
        (syn.work_dir / "unwrapped" / f"{syn.date12[0]}.unw.conncomp.tif").unlink()
        (syn.work_dir / "interferograms" / f"{syn.date12[1]}.int.cor.tif").unlink()
        with pytest.raises(FileNotFoundError) as e:
            dio.find_products(syn.work_dir)
        msg = str(e.value)
        assert f"{syn.date12[0]}: conncomp" in msg
        assert f"{syn.date12[1]}: coh" in msg

    @staticmethod
    def _make_zeroed(syn, pairs, *, coh=False):
        """Copy plain files to their .zeroed names for the given date12 list."""
        u, i = syn.work_dir / "unwrapped", syn.work_dir / "interferograms"
        for d12 in pairs:
            shutil.copy(u / f"{d12}.unw.tif", u / f"{d12}.unw.zeroed.tif")
            shutil.copy(u / f"{d12}.unw.conncomp.tif", u / f"{d12}.unw.conncomp.zeroed.tif")
            if coh:
                shutil.copy(i / f"{d12}.int.cor.tif", i / f"{d12}.int.cor.zeroed.tif")

    def test_zeroed_set_used_when_complete_for_all_pairs(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        self._make_zeroed(syn, syn.date12, coh=True)
        p = dio.find_products(syn.work_dir)
        assert p.zeroed is True and p.extras["zeroed_pairs"] == p.date12
        assert all(f.name.endswith(".unw.zeroed.tif") for f in p.unw)
        assert all(f.name.endswith(".unw.conncomp.zeroed.tif") for f in p.conncomp)
        assert all(f.name.endswith(".int.cor.zeroed.tif") for f in p.coh)

    def test_zeroed_without_zeroed_coherence_keeps_plain_coherence(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        self._make_zeroed(syn, syn.date12)
        p = dio.find_products(syn.work_dir)
        assert p.zeroed and all(f.name.endswith(".int.cor.tif") for f in p.coh)

    def test_partial_zeroed_triplet_is_an_error(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        u = syn.work_dir / "unwrapped"
        d12 = syn.date12[0]
        shutil.copy(u / f"{d12}.unw.tif", u / f"{d12}.unw.zeroed.tif")  # no conncomp.zeroed
        with pytest.raises(ValueError, match="--prefer-zeroed") as e:
            dio.find_products(syn.work_dir)
        assert f"{d12}: only unw zeroed" in str(e.value) and "--ignore-zeroed" in str(e.value)
        # explicit choices resolve it
        p = dio.find_products(syn.work_dir, zeroed="ignore")
        assert p.zeroed is False and all(f.name.endswith(".unw.tif") for f in p.unw)
        p = dio.find_products(syn.work_dir, zeroed="prefer")  # incomplete set is not used
        assert p.zeroed is False

    def test_only_some_pairs_zeroed_is_an_error_in_auto(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        self._make_zeroed(syn, syn.date12[:1])
        with pytest.raises(ValueError, match="no zeroed set, but other pairs have one"):
            dio.find_products(syn.work_dir)
        p = dio.find_products(syn.work_dir, zeroed="prefer")
        assert p.extras["zeroed_pairs"] == syn.date12[:1]
        i = p.date12.index(syn.date12[0])
        assert p.unw[i].name.endswith(".unw.zeroed.tif")
        assert all(f.name.endswith(".unw.tif") for j, f in enumerate(p.unw) if j != i)

    def test_stale_zeroed_file_is_an_error_in_auto(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        self._make_zeroed(syn, syn.date12)
        stale = syn.work_dir / "unwrapped" / f"{syn.date12[1]}.unw.zeroed.tif"
        old = stale.stat().st_mtime - 3600
        os.utime(stale, (old, old))
        with pytest.raises(ValueError, match="older than the plain file"):
            dio.find_products(syn.work_dir)
        assert dio.find_products(syn.work_dir, zeroed="prefer").zeroed is True
        assert dio.find_products(syn.work_dir, zeroed="ignore").zeroed is False

    def test_ignore_zeroed_with_only_zeroed_files_reports_missing(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        self._make_zeroed(syn, syn.date12)
        u = syn.work_dir / "unwrapped"
        (u / f"{syn.date12[0]}.unw.tif").unlink()
        with pytest.raises(FileNotFoundError, match=f"{syn.date12[0]}: unw"):
            dio.find_products(syn.work_dir, zeroed="ignore")

    def test_bad_zeroed_mode(self, tmp_path):
        with pytest.raises(ValueError, match="zeroed must be one of"):
            dio.find_products(tmp_path, zeroed="always")

    def test_duplicate_date12_is_an_error(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        u = syn.work_dir / "unwrapped"
        d12 = syn.date12[0]
        shutil.copy(u / f"{d12}.unw.tif", u / f"{d12}_copy.unw.tif")
        with pytest.raises(ValueError, match=f"Two files resolve to date12 {d12}"):
            dio.find_products(syn.work_dir)

    def test_duplicate_coherence_date12_is_an_error(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        i = syn.work_dir / "interferograms"
        d12 = syn.date12[0]
        shutil.copy(i / f"{d12}.int.cor.tif", i / f"{d12}x.int.cor.tif")
        with pytest.raises(ValueError, match="Two files resolve to date12"):
            dio.find_products(syn.work_dir)

    def test_bad_date_order(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        u = syn.work_dir / "unwrapped"
        shutil.copy(u / f"{syn.date12[0]}.unw.tif", u / "20240120_20240108.unw.tif")
        with pytest.raises(ValueError, match="ref < sec"):
            dio.find_products(syn.work_dir)

    def test_no_dirs(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            dio.find_products(tmp_path)


class TestGridInfo:
    def test_radar_grid(self, radar):
        p = dio.find_products(radar.work_dir)
        g = dio.grid_info(p.unw[0])
        assert (g.width, g.length) == (10, 20)
        assert g.geotransform == (0.0, 9.0, 0.0, 0.0, 0.0, 3.0)
        assert g.epsg is None and g.is_geocoded is False
        assert g.nodata == 0.0 and g.dtype == "float32"

    def test_dtypes_and_nodata(self, radar):
        p = dio.find_products(radar.work_dir)
        gc = dio.grid_info(p.conncomp[0])
        assert gc.dtype == "uint16" and gc.nodata == 65535.0
        gh = dio.grid_info(p.coh[0])
        assert gh.dtype == radar.coh_dtype and gh.nodata == 0.0
        if synth._float16_available():
            assert gh.dtype == "float16"

    def test_geo_grid(self, geo):
        p = dio.find_products(geo.work_dir)
        g = dio.grid_info(p.unw[0])
        assert (g.width, g.length) == (30, 20)
        assert g.geotransform == (724440.0, 15.0, 0.0, 4022520.0, 0.0, -30.0)
        assert g.epsg == 32610 and g.is_geocoded is True

    def test_epsg_not_9122(self, geo):
        # MintPy's GDAL path reports the angular-unit code 9122 for these rasters
        g = dio.grid_info(dio.find_products(geo.work_dir).unw[0])
        assert g.epsg != 9122

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("WGS 84 / UTM zone 10N", 32610),
            ("WGS 84 / UTM zone 11N", 32611),
            ("WGS 84 / UTM zone 55S", 32755),
            ("NAD83 / UTM zone 9N", 32609),
            ("WGS 84", None),
            ("", None),
            (None, None),
            ("WGS 84 / UTM zone 99N", None),
        ],
    )
    def test_epsg_from_name(self, name, expected):
        assert dio._epsg_from_name(name) == expected

    @pytest.mark.parametrize("zone,north,expected", [(10, True, 32610), (55, False, 32755)])
    def test_epsg_without_authority_uses_name(self, tmp_path, zone, north, expected):
        """A CRS with no EPSG authority node still resolves via the UTM-name regex."""
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import Affine

        name = f"WGS 84 / UTM zone {zone}{'N' if north else 'S'}"
        wkt = (
            f'PROJCS["{name}",GEOGCS["WGS 84",DATUM["WGS_1984",'
            'SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
            'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
            f'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",{6 * zone - 183}],'
            'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
            f'PARAMETER["false_northing",{0 if north else 10000000}],UNIT["metre",1]]'
        )
        assert "AUTHORITY" not in wkt  # precondition of this test
        path = tmp_path / "noauth.tif"
        with rasterio.open(
            str(path), "w", driver="GTiff", width=4, height=3, count=1, dtype="float32",
            crs=CRS.from_wkt(wkt), transform=Affine(10.0, 0, 500000.0, 0, -10.0, 4000000.0),
        ) as dst:  # fmt: skip
            dst.write(np.zeros((3, 4), np.float32), 1)
        assert dio.grid_info(path).epsg == expected
        assert dio._resolve_epsg(CRS.from_wkt(wkt)) == expected
        assert dio._resolve_epsg(None) is None


class TestSameGrid:
    def test_ok(self, geo):
        p = dio.find_products(geo.work_dir)
        g = dio.check_same_grid(p.unw + p.conncomp + p.coh)
        assert (g.width, g.length) == (30, 20)

    def test_size_mismatch(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        p = dio.find_products(syn.work_dir)
        bad = tmp_path / "bad.tif"
        synth._write_tif(
            bad, np.zeros((5, 5), np.float32), syn.geotransform, None, 0.0, "GDT_Float32"
        )
        with pytest.raises(ValueError, match="size"):
            dio.check_same_grid([p.unw[0], bad])

    def test_geotransform_mismatch(self, tmp_path):
        syn = synth.make_dolphin_dir(tmp_path, "radar", n_dates=3)
        p = dio.find_products(syn.work_dir)
        bad = tmp_path / "bad.tif"
        synth._write_tif(
            bad,
            np.zeros(syn.out_shape, np.float32),
            (0.0, 3.0, 0, 0.0, 0, 9.0),
            None,
            0.0,
            "GDT_Float32",
        )
        with pytest.raises(ValueError, match="geotransform"):
            dio.check_same_grid([p.unw[0], bad])

    def test_empty(self):
        with pytest.raises(ValueError):
            dio.check_same_grid([])


class TestReadBlock:
    def test_full_and_sub_box(self, radar):
        p = dio.find_products(radar.work_dir)
        d12 = p.date12[2]
        full = dio.read_block(p.unw[2], (0, 0, 10, 20))
        assert full.dtype == np.float32 and full.shape == (20, 10)
        np.testing.assert_array_equal(full, radar.unw[d12])
        sub = dio.read_block(p.unw[2], (2, 5, 7, 9))
        assert sub.shape == (4, 5)
        np.testing.assert_array_equal(sub, radar.unw[d12][5:9, 2:7])

    def test_float16_promoted_exactly(self, radar):
        p = dio.find_products(radar.work_dir)
        d12 = p.date12[0]
        coh = dio.read_block(p.coh[0], (0, 0, 10, 20))
        assert coh.dtype == np.float32
        np.testing.assert_array_equal(coh, radar.coh[d12])

    def test_conncomp_kept_uint16(self, radar):
        p = dio.find_products(radar.work_dir)
        cc = dio.read_block(p.conncomp[0], (0, 0, 10, 20))
        assert cc.dtype == np.uint16
        np.testing.assert_array_equal(cc, radar.cc_raw[p.date12[0]])
        assert (cc == 65535).any() and (cc == 0).any() and {1, 2, 3} <= set(np.unique(cc))

    @pytest.mark.parametrize("box", [(0, 0, 11, 20), (0, 0, 10, 21), (3, 3, 3, 9), (-1, 0, 4, 4)])
    def test_bad_box(self, radar, box):
        p = dio.find_products(radar.work_dir)
        with pytest.raises(ValueError):
            dio.read_block(p.unw[0], box)


class TestRasterioReads:
    def test_read_block_window_and_errors(self, geo, tmp_path):
        p = dio.find_products(geo.work_dir).unw[0]
        full = dio.read_block(p, (0, 0, 30, 20))
        assert full.shape == (20, 30)
        assert np.array_equal(dio.read_block(p, (4, 5, 9, 11)), full[5:11, 4:9])
        with pytest.raises(ValueError, match="exceeds raster size"):
            dio.read_block(p, (0, 0, 31, 20))
        with pytest.raises(ValueError, match="Invalid box"):
            dio.read_block(p, (3, 3, 3, 9))
        with pytest.raises(OSError, match="Cannot open raster"):
            dio.read_block(tmp_path / "missing.tif", (0, 0, 1, 1))
        with pytest.raises(OSError, match="Cannot open raster"):
            dio.grid_info(tmp_path / "missing.tif")

    def test_float16_raster_is_read_through_vrt_conversion(self, tmp_path):
        """rasterio 1.4 cannot open GDAL Float16 files; they must still read as float32."""
        if not synth._float16_available():
            pytest.skip("needs GDAL Python bindings with Float16 to write the fixture")
        arr = (np.arange(24, dtype=np.float32).reshape(4, 6) / 8).astype(np.float16)
        gt = (500000.0, 15.0, 0.0, 4000000.0, 0.0, -30.0)
        path = tmp_path / "coh16.tif"
        synth._write_tif(path, arr, gt, 32610, 0.0, "GDT_Float16")
        g = dio.grid_info(path)
        assert g.dtype == "float16" and g.nodata == 0.0 and g.epsg == 32610
        assert (g.width, g.length) == (6, 4) and g.geotransform == gt
        block = dio.read_block(path, (1, 1, 5, 3))
        assert block.dtype == np.float32
        assert np.array_equal(block, arr[1:3, 1:5].astype(np.float32))


def test_appledouble_files_are_ignored(tmp_path):
    for sub, suffix in (("unwrapped", ".unw.tif"), ("unwrapped", ".unw.conncomp.tif"),
                        ("interferograms", ".int.cor.tif")):  # fmt: skip
        (tmp_path / sub).mkdir(exist_ok=True)
        (tmp_path / sub / f"20240108_20240120{suffix}").write_bytes(b"x")
        (tmp_path / sub / f"._20240108_20240120{suffix}").write_bytes(b"\0\x05\x16\x07")
        (tmp_path / sub / f"._20240108_20240120{suffix[:-4]}.zeroed.tif").write_bytes(b"\0")
    products = dio.find_products(tmp_path)
    assert products.date12 == ["20240108_20240120"] and not products.zeroed
    assert products.unw[0].name == "20240108_20240120.unw.tif"
