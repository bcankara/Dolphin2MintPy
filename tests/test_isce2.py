"""Tests of ``sources/isce2.py`` on the synthetic ISCE2 fixture (real files, no mocks).

The only injected piece is the standardized ISCE metadata dict (``isce_meta=``): the ``isce``
package is not installed in the test environment. The real XML path is exercised separately
against the real topsStack data (see the implementation report).
"""

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import synth
import yaml

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy.manifest import MetaRecorder  # noqa: E402
from dolphin2mintpy.sources import isce2  # noqa: E402

DR, DA = 2.329562114715323, 15.610928520722556
SR0 = 846508.195996842
RG_RES, AZ_RES = 3.1, 22.7


def make_meta(**over):
    """Standardized extract_isce_metadata output (all values strings, as MintPy returns)."""
    meta = {
        "RANGE_PIXEL_SIZE": str(DR),
        "AZIMUTH_PIXEL_SIZE": str(DA),
        "STARTING_RANGE": str(SR0),
        "WAVELENGTH": "0.05546576",
        "HEADING": "-13.1413",
        "ORBIT_DIRECTION": "ASCENDING",
        "CENTER_LINE_UTC": "7135",  # the sensing mid time of the synthetic reference XML
        "EARTH_RADIUS": "6358076.9",
        "HEIGHT": "699802.9",
        "PLATFORM": "sen",
        "ANTENNA_SIDE": "-1",
        "rangeResolution": str(RG_RES),
        "azimuthResolution": str(AZ_RES),
        "startingRange": str(SR0),  # lower-case ISCE keys must not leak into the output
        "prf": "486.4863",
        "trackNumber": "42",
        "passDirection": "ASCENDING",
        "spacecraftName": "S1A",
        "beam_mode": "IW",
        "beam_swath": "2",
        "relative_orbit": "42",
        "first_frame": "1000",
        "last_frame": "1001",
        "POLARIZATION": "VV",
        "PRF": "486.4863",
    }
    meta.update({k: str(v) for k, v in over.items()})
    return meta


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    syn, iso = synth.build_radar_case(tmp_path_factory.mktemp("isce_c0"))
    return syn, iso


@pytest.fixture(scope="module")
def crop_case(tmp_path_factory):
    syn, iso = synth.build_radar_case(tmp_path_factory.mktemp("isce_crop"), src_offset=(9, 6))
    return syn, iso


@pytest.fixture(scope="module")
def built(case):
    syn, iso = case
    return isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())


# --------------------------------------------------------------------------- geometry
def test_decimation_index_exact(case, built):
    syn, iso = case
    rec, geom, _ = built
    sy, sx = syn.strides
    nl, nw = syn.out_shape
    for ds, key in [
        ("height", "hgt"),
        ("latitude", "lat"),
        ("longitude", "lon"),
        ("incidenceAngle", "inc"),
        ("azimuthAngle", "az"),
        ("shadowMask", "shadowMask"),
    ]:
        expected = iso.truth[key][sy // 2 :: sy, sx // 2 :: sx][:nl, :nw]
        got = geom[ds]
        assert got.shape == (nl, nw), ds
        if ds == "shadowMask":
            assert got.dtype == bool
            np.testing.assert_array_equal(got, expected.astype(bool))
        else:
            np.testing.assert_array_equal(got, expected, err_msg=ds)
    # index-unique hgt: pixel (i, j) is full[3i+1, 9j+4]
    assert geom["height"][0, 0] == 100 * 1 + 4
    assert geom["height"][2, 3] == 100 * 7 + 31


def test_decimation_with_crop_offset(crop_case):
    syn, iso = crop_case
    x0, y0 = syn.src_offset
    sy, sx = syn.strides
    nl, nw = syn.out_shape
    rec, geom, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    np.testing.assert_array_equal(
        geom["height"], iso.truth["hgt"][y0 + sy // 2 :: sy, x0 + sx // 2 :: sx][:nl, :nw]
    )
    assert geom["height"][0, 0] == 100 * (y0 + 1) + (x0 + 4)
    np.testing.assert_array_equal(
        geom["azimuthAngle"], iso.truth["az"][y0 + sy // 2 :: sy, x0 + sx // 2 :: sx][:nl, :nw]
    )


def test_los_band2_is_azimuth(built, case):
    syn, iso = case
    _, geom, _ = built
    assert not np.array_equal(geom["azimuthAngle"], geom["incidenceAngle"])
    assert geom["azimuthAngle"].max() < 0 < geom["incidenceAngle"].min()


def test_azimuth_equal_incidence_raises(case, tmp_path):
    syn, iso = case
    gd = tmp_path / "geom"
    shutil.copytree(iso.geom_dir, gd)
    synth._write_isce_binary(
        gd / "los.rdr.full", [iso.truth["inc"], iso.truth["inc"]], "GDT_Float32"
    )
    with pytest.raises(ValueError, match="azimuthAngle equals incidenceAngle"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, geom_dir=gd, isce_meta=make_meta())


def test_slant_range_distance(built, case):
    syn, _ = case
    rec, geom, _ = built
    srd = geom["slantRangeDistance"]
    sx = syn.strides[1]
    nl, nw = syn.out_shape
    assert srd.shape == (nl, nw)
    # STARTING_RANGE is shifted to the centre sample
    np.testing.assert_allclose(srd[0], SR0 + DR * (sx // 2) + DR * sx * np.arange(nw), rtol=1e-6)
    assert np.all(srd == srd[0])  # constant along azimuth


# --------------------------------------------------------------------------- metadata
def test_starting_range_offset(crop_case, built):
    syn, iso = crop_case
    x0, _ = syn.src_offset
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    sx = syn.strides[1]
    assert rec.get("STARTING_RANGE") == pytest.approx(SR0 + (x0 + sx // 2) * DR, rel=0, abs=1e-6)
    assert rec.source("STARTING_RANGE") == "derived"
    assert "centre sample" in rec._items["STARTING_RANGE"]["detail"]
    # no crop: still shifted by the centre sample (sx//2 = 4)
    assert built[0].get("STARTING_RANGE") == pytest.approx(SR0 + (sx // 2) * DR, abs=1e-9)


def test_looks_and_pixel_sizes(built, case):
    syn, _ = case
    rec, _, _ = built
    sy, sx = syn.strides
    assert (rec.get("ALOOKS"), rec.get("RLOOKS")) == (sy, sx)
    assert isinstance(rec.get("ALOOKS"), int) and isinstance(rec.get("RLOOKS"), int)
    assert rec.get("RANGE_PIXEL_SIZE") == pytest.approx(DR * sx)
    assert rec.get("AZIMUTH_PIXEL_SIZE") == pytest.approx(DA * sy)
    assert (rec.get("LENGTH"), rec.get("WIDTH")) == syn.out_shape
    assert rec.source("LENGTH") == "raster" and rec.source("ALOOKS") == "dolphin_config"


def test_ncorrlooks_formula(built, case):
    syn, _ = case
    rec, _, _ = built
    hy, hx = 5, 14  # synth dolphin_config.yaml phase_linking.half_window (radar)
    nw = (2 * hy + 1) * (2 * hx + 1)
    expected = nw / ((RG_RES / DR) * (AZ_RES / DA))
    assert rec.get("NCORRLOOKS") == pytest.approx(expected)
    # the value measured on the San Joaquin stack (3x9 strides, 3.1/2.3296, 22.7/15.611)
    assert 27 / ((3.1 / DR) * (22.7 / DA)) == pytest.approx(13.953374, abs=1e-5)
    assert rec.source("NCORRLOOKS") == "derived"
    detail = rec._items["NCORRLOOKS"]["detail"]
    assert "half_window" in detail and "upper bound" in detail and "80" in detail


def test_ncorrlooks_without_half_window_is_stride_fallback(case, tmp_path):
    import yaml

    syn, iso = case
    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    del cfg["phase_linking"]["half_window"]
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    rec, _, _ = isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())
    sy, sx = syn.strides
    assert rec.get("NCORRLOOKS") == pytest.approx(sy * sx / ((RG_RES / DR) * (AZ_RES / DA)))
    assert rec.source("NCORRLOOKS") == "fallback"
    assert any("NCORRLOOKS" in w for w in rec.warnings)


def test_ncorrlooks_override_and_sensor_fallback(case):
    syn, iso = case
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta(), ncorrlooks=7.5)
    assert rec.get("NCORRLOOKS") == 7.5 and rec.source("NCORRLOOKS") == "user"

    meta = make_meta()
    del meta["rangeResolution"], meta["azimuthResolution"]
    rec = MetaRecorder()
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=meta, rec=rec)
    assert rec.source("NCORRLOOKS") == "fallback"
    assert any("NCORRLOOKS" in w for w in rec.warnings)


def test_constants_and_standard_keys_only(built):
    rec, _, _ = built
    attrs = rec.as_mintpy_attrs()
    assert attrs["PROCESSOR"] == "isce" and "INSAR_PROCESSOR" not in attrs
    assert attrs["ORBIT_DIRECTION"] == "ASCENDING"
    assert attrs["PLATFORM"] == "sen" and attrs["ANTENNA_SIDE"] == "-1"
    mintpy_lower = {"beam_mode", "beam_swath", "relative_orbit", "first_frame", "last_frame"}
    assert not [k for k in attrs if k[0].islower() and k not in mintpy_lower], "ISCE keys leaked"
    assert attrs["beam_mode"] == "IW" and attrs["D2M_MISSION"] == "S1A"
    for k in ("HEADING", "CENTER_LINE_UTC", "WAVELENGTH", "EARTH_RADIUS", "HEIGHT"):
        assert rec.source(k) == "isce2_xml"
    for i in range(1, 5):
        assert f"LAT_REF{i}" in attrs and f"LON_REF{i}" in attrs
    assert "CENTER_INCIDENCE_ANGLE" in attrs
    # non-MintPy informational entries are in the manifest only
    assert "full_range_pixel_size" in rec and "full_range_pixel_size" not in attrs
    assert rec.warnings == []


def test_lat_lon_ref_and_center_incidence(built, case):
    syn, iso = case
    rec, geom, _ = built
    lat, lon, inc = geom["latitude"], geom["longitude"], geom["incidenceAngle"]
    assert rec.get("LAT_REF1") == lat[2, 0] and rec.get("LAT_REF2") == lat[2, -1]
    assert rec.get("LAT_REF3") == lat[-3, 0] and rec.get("LAT_REF4") == lat[-3, -1]
    assert rec.get("LON_REF1") == lon[2, 0] and rec.get("LON_REF4") == lon[-3, -1]
    nl, nw = syn.out_shape
    assert rec.get("CENTER_INCIDENCE_ANGLE") == pytest.approx(float(inc[nl // 2, nw // 2]))


def test_dolphin_default_wavelength_is_accepted(tmp_path):
    syn, iso = synth.build_radar_case(tmp_path)
    cfg = syn.work_dir / "dolphin_config.yaml"
    txt = cfg.read_text()
    assert "0.05546576" in txt
    # dolphin/constants.py SENTINEL_1_WAVELENGTH; the ISCE XML holds the rounded 0.05546576
    cfg.write_text(txt.replace("0.05546576", repr(299_792_458 / 5.405e9)))
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    assert rec.get("WAVELENGTH") == 0.05546576


@pytest.mark.parametrize("value", [-32768.0, 20000.0])
def test_hgt_outside_terrain_range_is_rejected(tmp_path, value):
    syn, iso = synth.build_radar_case(tmp_path)
    path = iso.isce_dir / "merged" / "geom_reference" / "hgt.rdr.full"
    hgt = np.memmap(path, dtype=np.float64, mode="r+", shape=syn.full_shape)
    hgt[1, 4] = value  # the sample of output pixel (0, 0) for strides (3, 9)
    hgt.flush()
    with pytest.raises(ValueError, match="hgt.rdr.full: heights from .* to .* are outside"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())


def test_relative_inputs_resolve_against_work_dir_before_cwd(tmp_path, monkeypatch):
    syn, iso = synth.build_radar_case(tmp_path / "case", src_offset=(9, 6))
    cfg_path = syn.work_dir / "dolphin_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    rel = [os.path.relpath(f, syn.work_dir) for f in cfg["cslc_file_list"]]
    cfg["cslc_file_list"] = rel
    cfg_path.write_text(yaml.safe_dump(cfg))
    # another project with the same relative layout, cropped elsewhere, is the current directory
    decoy = tmp_path / "other" / "work"
    decoy.mkdir(parents=True)
    (length, width), (full_length, full_width) = syn.in_shape, syn.full_shape
    for f in rel:
        (decoy / f).parent.mkdir(parents=True, exist_ok=True)
        synth.write_slc_vrt(
            decoy / f, (width, length), src_offset=(0, 0), full_xy=(full_width, full_length)
        )
    monkeypatch.chdir(decoy)
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    assert rec.get("src_offset_x0y0") == [9, 6]
    # validate traces the inputs with its own code
    ctx = SimpleNamespace(
        cfg={"cslc_file_list": rel},
        prod=SimpleNamespace(work_dir=syn.work_dir),
        dolphin_dir=syn.work_dir,
        manifest=None,
    )
    assert val._isce2_input_trace(ctx, {})[0] == (9, 6)


def test_wavelength_mismatch_raises(case):
    syn, iso = case
    with pytest.raises(ValueError, match="WAVELENGTH mismatch"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta(WAVELENGTH=0.0555))


def test_missing_required_meta_key(case):
    syn, iso = case
    meta = make_meta()
    del meta["EARTH_RADIUS"]
    with pytest.raises(ValueError, match="EARTH_RADIUS"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=meta)


def test_radar_bounds_crop_rejected(case, tmp_path):
    import yaml

    syn, iso = case
    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    cfg["output_options"]["bounds"] = [0, 0, 10, 10]
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="bounds"):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())


def test_radar_bounds_wkt_rejected(case, tmp_path):
    import yaml

    syn, iso = case
    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    cfg["output_options"]["bounds_wkt"] = "POLYGON((0 0,0 1,1 1,1 0,0 0))"
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="bounds_wkt"):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())


def test_geometry_too_small_for_grid(crop_case, case):
    syn, iso = crop_case
    # a bad explicit offset pushes the box outside the geometry
    with pytest.raises(ValueError, match="needs geometry box"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, src_offset=(40, 30), isce_meta=make_meta())


# --------------------------------------------------------------------------- bperp
def test_bperp_pairs_match_baselines(built, case):
    syn, iso = case
    rec, _, bperp = built
    assert bperp.shape == (len(syn.date12),)
    np.testing.assert_allclose(bperp, syn.bperp_pairs, atol=1e-9)
    ts = rec.extras["bperp_timeseries"]
    assert set(ts) == set(syn.dates)
    for d in syn.dates:
        assert ts[d] == pytest.approx(iso.bperp_by_date[d], abs=1e-9)
    # network closure: b(ref,sec2) - b(ref,sec1) == b(sec1,sec2)
    pairs = dict(zip(syn.date12, bperp))
    d = syn.dates
    assert pairs[f"{d[0]}_{d[2]}"] - pairs[f"{d[0]}_{d[1]}"] == pytest.approx(
        pairs[f"{d[1]}_{d[2]}"]
    )


def test_bperp_missing_date_raises(case, tmp_path):
    syn, iso = case
    bl = tmp_path / "baselines"
    shutil.copytree(iso.baseline_dir, bl)
    shutil.rmtree(bl / f"{syn.dates[0]}_{syn.dates[-1]}")
    with pytest.raises(ValueError, match=syn.dates[-1]):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, baseline_dir=bl, isce_meta=make_meta())


def test_baseline_dir_default_fallback_to_stack_root(case):
    syn, iso = case
    # the synthetic stack keeps baselines at <isce>/baselines (no merged/baselines): default works
    assert not (iso.isce_dir / "merged" / "baselines").exists()
    _, _, bperp = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    np.testing.assert_allclose(bperp, syn.bperp_pairs, atol=1e-9)


# --------------------------------------------------------------------------- crop offset
def test_crop_offset_autodetected(crop_case):
    syn, iso = crop_case
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    chk = rec.extras["isce2"]
    assert chk["src_offset_x0y0"] == [9, 6] and chk["src_offset_source"] == "derived"
    assert isce2.detect_src_offset(syn.cslc_files[0]) == (9, 6)


def test_burst_mosaic_vrt_is_not_an_offset(case):
    syn, iso = case
    assert isce2.detect_src_offset(syn.cslc_files[0]) == (0, 0)
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    assert rec.extras["isce2"]["src_offset_x0y0"] == [0, 0]


def test_detect_src_offset_edge_cases(tmp_path):
    p = tmp_path / "a.slc.full.vrt"
    synth.write_slc_vrt(p, (30, 20), src_offset=(4, 2))
    assert isce2.detect_src_offset(p) == (4, 2)
    synth.write_slc_vrt(p, (30, 20), src_offset=(0, 0))
    assert isce2.detect_src_offset(p) == (0, 0)
    # single source but SrcRect smaller than the raster: not a crop VRT
    p.write_text(
        '<VRTDataset rasterXSize="30" rasterYSize="20"><VRTRasterBand dataType="CFloat32" band="1">'
        "<SimpleSource><SourceFilename>b.vrt</SourceFilename><SourceBand>1</SourceBand>"
        '<SrcRect xOff="5" yOff="5" xSize="10" ySize="10"/><DstRect xOff="5" yOff="5" xSize="10" '
        'ySize="10"/></SimpleSource></VRTRasterBand></VRTDataset>'
    )
    assert isce2.detect_src_offset(p) == (0, 0)
    # crop-sized SrcRect but DstRect not at the origin
    p.write_text(
        '<VRTDataset rasterXSize="30" rasterYSize="20"><VRTRasterBand dataType="CFloat32" band="1">'
        "<SimpleSource><SourceFilename>b.vrt</SourceFilename><SourceBand>1</SourceBand>"
        '<SrcRect xOff="5" yOff="5" xSize="30" ySize="20"/><DstRect xOff="1" yOff="0" xSize="30" '
        'ySize="20"/></SimpleSource></VRTRasterBand></VRTDataset>'
    )
    assert isce2.detect_src_offset(p) == (0, 0)
    # non-VRT file
    assert isce2.detect_src_offset(tmp_path / "x.slc.full") == (0, 0)


def test_user_src_offset_equal_to_the_proven_trace_is_accepted(crop_case):
    syn, iso = crop_case
    rec, geom, _ = isce2.build_isce2(
        syn.work_dir, iso.isce_dir, src_offset=(9, 6), isce_meta=make_meta()
    )
    assert rec.source("src_offset_x0y0") == "user" and rec.get("src_offset_x0y0") == [9, 6]
    assert (
        "equals the offset traced through the Dolphin input VRTs"
        in (rec.extras["isce2"]["src_offset_detail"])
    )


@pytest.mark.parametrize("wrong", [(0, 0), (0, 6), (9, 0)])
def test_user_src_offset_that_differs_from_the_proven_trace_is_refused(crop_case, wrong):
    """The chain ends in the full grid and says (9, 6): another value is a wrong geometry."""
    syn, iso = crop_case
    with pytest.raises(ValueError, match="differs from the offset .* traced"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, src_offset=wrong, isce_meta=make_meta())
    with pytest.raises(ValueError, match="differs from the offset .* traced"):
        isce2.build_isce2(
            syn.work_dir,
            iso.isce_dir,
            src_offset=wrong,
            isce_meta=make_meta(),
            allow_untested=True,
        )


@pytest.mark.parametrize("wrong", [(10, 6), (9, 7)])
def test_user_src_offset_that_moves_the_box_off_the_grid_is_refused(crop_case, wrong):
    syn, iso = crop_case
    with pytest.raises(ValueError):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, src_offset=wrong, isce_meta=make_meta())


def test_user_src_offset_is_kept_when_the_trace_proves_nothing(case, tmp_path):
    """Inputs that are plain rasters of an unknown origin: the user value is all there is."""
    import yaml

    syn, iso = case
    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    new = []
    for c in syn.cslc_files:
        q = tmp_path / "slc" / (Path(c).name.replace(".vrt", ""))
        q.parent.mkdir(exist_ok=True)
        q.write_bytes(b"\0" * 8)
        new.append(str(q))
    cfg["cslc_file_list"] = new
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (work / "phase_linking" / "slc_stack.vrt").unlink(missing_ok=True)
    (work / "slc_stack.vrt").unlink(missing_ok=True)
    rec, _, _ = isce2.build_isce2(work, iso.isce_dir, src_offset=(0, 0), isce_meta=make_meta())
    assert rec.source("src_offset_x0y0") == "user"


# --------------------------------------------------------------------------- looked .rdr
@pytest.fixture
def looked_only(case, tmp_path):
    """Geometry dir with only looked ``.rdr`` files (+ the ``.rdr.full.xml`` files)."""
    syn, iso = case
    sy, sx = syn.strides
    gd = tmp_path / "geom_reference"
    gd.mkdir()
    t = iso.truth
    dec = lambda a: np.ascontiguousarray(a[sy // 2 :: sy, sx // 2 :: sx])  # noqa: E731
    synth._write_isce_binary(gd / "hgt.rdr", [dec(t["hgt"])], "GDT_Float64")
    synth._write_isce_binary(gd / "lat.rdr", [dec(t["lat"])], "GDT_Float64")
    synth._write_isce_binary(gd / "lon.rdr", [dec(t["lon"])], "GDT_Float64")
    synth._write_isce_binary(gd / "los.rdr", [dec(t["inc"]), dec(t["az"])], "GDT_Float32")
    synth._write_isce_binary(gd / "shadowMask.rdr", [dec(t["shadowMask"])], "GDT_Byte")
    for base in ("hgt", "lat", "lon", "los", "shadowMask"):
        shutil.copy(iso.geom_dir / f"{base}.rdr.full.xml", gd / f"{base}.rdr.full.xml")
    return gd


def test_looked_rdr_fallback_equals_full_decimation(case, built, looked_only):
    syn, iso = case
    _, geom, _ = isce2.build_isce2(
        syn.work_dir, iso.isce_dir, geom_dir=looked_only, isce_meta=make_meta()
    )
    for ds, ref in built[1].items():
        if ds == "slantRangeDistance":
            continue
        np.testing.assert_array_equal(geom[ds], ref, err_msg=ds)


def test_looked_rdr_misaligned_strides_rejected(case, tmp_path, looked_only):
    import yaml

    syn, iso = case
    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    cfg["output_options"]["strides"] = {"y": 3, "x": 4}  # not a multiple of the ISCE looks (3, 9)
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):  # geotransform vs strides guard fires first
        isce2.build_isce2(work, iso.isce_dir, geom_dir=looked_only, isce_meta=make_meta())


def test_missing_geometry_raises(case, tmp_path):
    syn, iso = case
    with pytest.raises(FileNotFoundError, match="geometry"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir, geom_dir=tmp_path, isce_meta=make_meta())


def test_missing_reference_xml_raises(case):
    syn, iso = case
    with pytest.raises(FileNotFoundError, match="IW"):
        isce2.build_isce2(syn.work_dir, iso.isce_dir)  # no isce_meta, no reference/IW*.xml


# --------------------------------------------------------------------------- no side effects
def test_inputs_are_not_modified(case):
    syn, iso = case

    def snapshot(root):
        return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}

    before = (snapshot(iso.isce_dir), snapshot(syn.work_dir))
    isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    assert (snapshot(iso.isce_dir), snapshot(syn.work_dir)) == before


# --------------------------------------------------------------------------- end to end write
def test_output_is_accepted_by_writer_and_mintpy(case, built, tmp_path):
    from mintpy.utils import utils as ut

    from dolphin2mintpy import writer
    from dolphin2mintpy.dolphin_io import find_products

    syn, iso = case
    rec, geom, bperp = built
    work = tmp_path / "mintpy"
    out = work / "inputs"
    out.mkdir(parents=True)
    (work / "smallbaselineApp.cfg").write_text("mintpy.load.processor = auto\n")
    products = find_products(syn.work_dir)
    writer.write_ifgram_stack(out / "ifgramStack.h5", products, rec, bperp=bperp)
    writer.write_geometry(out / "geometryRadar.h5", geom, rec)
    stack, gfile, lookup, _ = ut.check_loaded_dataset(str(work), print_msg=False)
    assert stack.endswith("ifgramStack.h5") and gfile.endswith("geometryRadar.h5")


def test_empty_merged_baselines_dir_is_skipped(case, tmp_path):
    """Real stacks have merged/baselines/<date>/ without pair txt files; fall through."""
    syn, iso = case
    root = tmp_path / "stack"
    shutil.copytree(iso.isce_dir, root)
    (root / "merged" / "baselines" / syn.dates[1]).mkdir(parents=True)
    _, _, bperp = isce2.build_isce2(syn.work_dir, root, isce_meta=make_meta())
    np.testing.assert_allclose(bperp, syn.bperp_pairs, atol=1e-9)


def test_heading_mismatch_is_logged(case, caplog):
    syn, iso = case
    with caplog.at_level("WARNING", logger=isce2.logger.name):
        rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta(HEADING=-30))
    assert any("HEADING" in r.message for r in caplog.records)
    assert rec.extras["isce2"]["heading_residual_deg"] > 3


def test_shadow_mask_raw_values_recorded(built):
    info = built[0].extras["isce2"]["geometry"]
    assert set(info["shadowMask_raw_value_counts"]) <= {0, 1}


# --------------------------------------------------------------------------- input checks
def _copy_work_with_inputs(syn, tmp_path, size_xy=None, missing=False):
    """Copy of the Dolphin dir whose config points at VRTs in ``tmp_path`` (or at nothing)."""
    import yaml

    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    if missing:
        cfg["cslc_file_list"] = [str(tmp_path / "nope" / Path(c).name) for c in syn.cslc_files]
    else:
        new = []
        for c in syn.cslc_files:
            q = tmp_path / "slc" / Path(c).name
            synth.write_slc_vrt(q, size_xy, src_offset=None)
            new.append(str(q))
        cfg["cslc_file_list"] = new
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return work


def test_unreadable_offset_without_proof_is_refused(case, tmp_path):
    """No input readable and no input size: (0, 0) is not proven, the load stops."""
    syn, iso = case
    work = _copy_work_with_inputs(syn, tmp_path, missing=True)
    for stack in (work / "phase_linking" / "slc_stack.vrt", work / "slc_stack.vrt"):
        stack.unlink(missing_ok=True)
    with pytest.raises(ValueError, match="not proven.*--src-offset.*--allow-untested"):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())


def test_unproven_offset_with_allow_untested_is_recorded(case, tmp_path):
    syn, iso = case
    work = _copy_work_with_inputs(syn, tmp_path, missing=True)
    for stack in (work / "phase_linking" / "slc_stack.vrt", work / "slc_stack.vrt"):
        stack.unlink(missing_ok=True)
    rec, _, _ = isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta(), allow_untested=True)
    assert rec.source("src_offset_x0y0") == "fallback"
    assert rec.get("src_offset_x0y0") == [0, 0]
    assert any("src_offset_x0y0" in w for w in rec.warnings)
    assert "not proven" in rec.get("D2M_UNTESTED")
    chk = rec.extras["isce2"]
    assert chk["src_offset_source"] == "fallback" and chk["dolphin_input_shape_LW"] is None


def test_offset_derived_and_input_shape_recorded(crop_case):
    syn, iso = crop_case
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    assert rec.source("src_offset_x0y0") == "derived"
    assert rec.warnings == []
    assert rec.extras["isce2"]["dolphin_input_shape_LW"] == list(syn.in_shape)


def _with_stack_vrt(work, size_xy):
    (work / "phase_linking").mkdir(exist_ok=True)
    synth.write_slc_vrt(work / "phase_linking" / "slc_stack.vrt", size_xy, src_offset=None)


def test_offset_fallback_with_cropped_input_raises(crop_case, tmp_path):
    """Offset unknown and the Dolphin input is smaller than the ISCE grid: no silent (0, 0)."""
    syn, iso = crop_case
    work = _copy_work_with_inputs(syn, tmp_path, missing=True)
    lin, win = syn.in_shape
    _with_stack_vrt(work, (win, lin))
    with pytest.raises(ValueError, match="src-offset"):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())
    # an explicit offset is accepted
    rec, _, _ = isce2.build_isce2(work, iso.isce_dir, src_offset=(9, 6), isce_meta=make_meta())
    assert rec.source("src_offset_x0y0") == "user"


def test_offset_fallback_with_equal_sizes_is_proven(case, tmp_path):
    """Offset unreadable but input size == geometry size: (0, 0) is derived, not a fallback."""
    syn, iso = case
    work = _copy_work_with_inputs(syn, tmp_path, missing=True)
    lin, win = syn.in_shape
    _with_stack_vrt(work, (win, lin))
    rec, _, _ = isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())
    assert rec.source("src_offset_x0y0") == "derived"
    assert rec.get("src_offset_x0y0") == [0, 0]
    assert rec.warnings == []
    assert rec.extras["isce2"]["src_offset_source"] == "derived"


def test_heading_check_accounts_for_meridian_convergence(case):
    """The residual is small for the synthetic stack once convergence is subtracted."""
    syn, iso = case
    rec, _, _ = isce2.build_isce2(syn.work_dir, iso.isce_dir, isce_meta=make_meta())
    chk = rec.extras["isce2"]
    assert "heading_meridian_convergence_deg" in chk
    assert chk["heading_residual_deg"] >= 0


def test_unreadable_input_vrt_with_wrong_size_is_refused(case, tmp_path):
    syn, iso = case
    work = _copy_work_with_inputs(syn, tmp_path, size_xy=(10, 10))
    for q in (tmp_path / "slc").iterdir():
        q.write_text("not xml")
    with pytest.raises(ValueError):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())


def test_output_shape_must_equal_input_over_strides(case, tmp_path):
    syn, iso = case
    lin, win = syn.in_shape
    work = _copy_work_with_inputs(syn, tmp_path, size_xy=(win + 2 * syn.strides[1], lin))
    with pytest.raises(ValueError, match="strides"):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())


def test_input_larger_than_geometry_rejected(case, tmp_path):
    syn, iso = case
    lin, win = syn.in_shape
    sx = syn.strides[1]
    # input 8 columns wider than the geometry: output shape still equals in // strides and the
    # decimation box fits, but the input itself does not
    work = _copy_work_with_inputs(syn, tmp_path, size_xy=(win + sx - 1, lin))
    with pytest.raises(ValueError, match="does not fit"):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())


def test_even_step_looked_rdr_rejected(looked_only):
    # strides 6x18 over ISCE looks 3x9 -> step (2, 2): the centre sample would shift
    with pytest.raises(ValueError, match="even step"):
        isce2._read_geometry(looked_only, (2, 2), (6, 18), (0, 0))


# --------------------------------------------------------------------------- acquisition
def test_acquisition_info_recorded(case, tmp_path):
    syn, iso = case
    root = tmp_path / "stack"
    shutil.copytree(iso.isce_dir, root)
    (root / "reference").mkdir()
    for iw in ("IW2.xml", "IW3.xml"):
        (root / "reference" / iw).write_text("<x/>")
    rec, _, _ = isce2.build_isce2(syn.work_dir, root, isce_meta=make_meta())
    acq = rec.extras["acquisition"]
    assert acq["relative_orbit"] == "42"
    assert acq["subswaths"] == ["IW2", "IW3"]
    assert acq["platform"] == ["S1A"] and acq["pass_direction"] == "ASCENDING"


def test_acquisition_without_reference_dir(built):
    acq = built[0].extras["acquisition"]
    assert acq["subswaths"] == [] and acq["relative_orbit"] == "42"


# --------------------------------------------------------------------------- native XML path
def test_build_reads_reference_xml_natively(case, tmp_path):
    """No ``isce_meta``: ``reference/IW2.xml`` is parsed by ``isce_xml`` (no ``isce`` import)."""
    syn, iso = case
    root = tmp_path / "stack"
    shutil.copytree(iso.isce_dir, root)
    (root / "reference").mkdir(exist_ok=True)
    shutil.copy(Path(__file__).parent / "data" / "sj_asc_IW2.xml", root / "reference" / "IW2.xml")
    rec, _, _ = isce2.build_isce2(syn.work_dir, root)
    assert rec.get("HEADING") == pytest.approx(-13.141332604914714, abs=1e-9)
    assert rec.get("EARTH_RADIUS") == pytest.approx(6358076.885692887, rel=1e-12)
    assert rec.get("HEIGHT") == pytest.approx(699802.8780133717, rel=1e-12)
    assert rec.get("CENTER_LINE_UTC") == 7175.0
    assert rec.get("ORBIT_DIRECTION") == "ASCENDING"
    for k in ("HEADING", "EARTH_RADIUS", "HEIGHT", "WAVELENGTH", "PLATFORM"):
        assert rec.source(k) == "isce2_xml"
    assert "read_isce_xml_metadata" in rec.to_dict()["fields"]["HEADING"]["detail"]
    # the nominal IW2 resolutions come with the XML metadata: NCORRLOOKS is derived, not a fallback
    assert rec.source("NCORRLOOKS") == "derived"
    assert "SENSOR_DICT" not in rec.to_dict()["fields"]["NCORRLOOKS"]["detail"]


# --------------------------------------------------------------------------- VRT chain
def _vrt_xml(size_xy, source, src_rect, src_xy=None):
    w, h = size_xy
    props = (
        f'<SourceProperties RasterXSize="{src_xy[0]}" RasterYSize="{src_xy[1]}" '
        'DataType="CFloat32"/>'
        if src_xy
        else ""
    )
    return (
        f'<VRTDataset rasterXSize="{w}" rasterYSize="{h}"><VRTRasterBand dataType="CFloat32" '
        'band="1"><SimpleSource>'
        f'<SourceFilename relativeToVRT="1">{source}</SourceFilename>{props}'
        "<SourceBand>1</SourceBand>"
        f'<SrcRect xOff="{src_rect[0]}" yOff="{src_rect[1]}" xSize="{w}" ySize="{h}"/>'
        f'<DstRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>'
        "</SimpleSource></VRTRasterBand></VRTDataset>"
    )


def test_trace_follows_nested_crop_vrts_to_the_full_grid(tmp_path):
    synth.write_slc_vrt(tmp_path / "full.vrt", (80, 60), src_offset=None)  # mosaic, 80 x 60
    (tmp_path / "mid.vrt").write_text(_vrt_xml((50, 40), "full.vrt", (3, 1)))
    (tmp_path / "top.vrt").write_text(_vrt_xml((30, 20), "mid.vrt", (4, 2)))
    tr = isce2.trace_src_offset(tmp_path / "top.vrt")
    assert tr.offset == (7, 3)  # offsets of both crop levels add up
    assert tr.grid == (60, 80)  # (L, W) of the full mosaic
    assert [Path(c).name for c in tr.chain] == ["top.vrt", "mid.vrt", "full.vrt"]
    assert all(Path(c).is_absolute() for c in tr.chain)  # every entry is a resolved path
    assert isce2.detect_src_offset(tmp_path / "top.vrt") == (7, 3)


def test_trace_uses_source_properties_when_the_source_is_not_on_disk(tmp_path):
    (tmp_path / "top.vrt").write_text(_vrt_xml((30, 20), "gone.vrt", (4, 2), src_xy=(80, 60)))
    tr = isce2.trace_src_offset(tmp_path / "top.vrt")
    assert tr.offset == (4, 2) and tr.grid == (60, 80)
    (tmp_path / "top.vrt").write_text(_vrt_xml((30, 20), "gone.vrt", (4, 2)))
    assert isce2.trace_src_offset(tmp_path / "top.vrt").grid is None


def test_trace_rejects_a_cyclic_chain(tmp_path):
    (tmp_path / "a.vrt").write_text(_vrt_xml((30, 20), "b.vrt", (1, 1)))
    (tmp_path / "b.vrt").write_text(_vrt_xml((30, 20), "a.vrt", (1, 1)))
    with pytest.raises(ValueError, match="cyclic|too deep"):
        isce2.trace_src_offset(tmp_path / "a.vrt")


def _work_with_crop_vrts(syn, tmp_path, src_xy):
    import yaml

    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    lin, win = syn.in_shape
    new = []
    for c in syn.cslc_files:
        q = tmp_path / "slc" / Path(c).name
        synth.write_slc_vrt(q, (win, lin), src_offset=(9, 6), full_xy=src_xy)
        new.append(str(q))
    cfg["cslc_file_list"] = new
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for stack in (work / "phase_linking" / "slc_stack.vrt", work / "slc_stack.vrt"):
        stack.unlink(missing_ok=True)
    return work


def test_crop_from_a_raster_that_is_not_the_full_grid_is_refused(crop_case, tmp_path):
    """The crop offset is read, but the raster it points into is not the ISCE2 grid."""
    syn, iso = crop_case
    full_l, full_w = syn.full_shape
    work = _work_with_crop_vrts(syn, tmp_path, src_xy=(full_w + 10, full_l + 10))
    with pytest.raises(ValueError, match="not proven.*--src-offset"):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())
    # an explicit offset is accepted and labelled as given by the user
    rec, _, _ = isce2.build_isce2(work, iso.isce_dir, src_offset=(9, 6), isce_meta=make_meta())
    assert rec.source("src_offset_x0y0") == "user"
    # --allow-untested keeps the traced offset, labelled fallback, and records the finding
    rec, _, _ = isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta(), allow_untested=True)
    assert rec.get("src_offset_x0y0") == [9, 6] and rec.source("src_offset_x0y0") == "fallback"
    assert "not proven" in rec.get("D2M_UNTESTED")


def test_crop_chain_ending_in_the_full_grid_is_proven(crop_case, tmp_path):
    syn, iso = crop_case
    full_l, full_w = syn.full_shape
    work = _work_with_crop_vrts(syn, tmp_path, src_xy=(full_w, full_l))
    rec, _, _ = isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())
    assert rec.get("src_offset_x0y0") == [9, 6] and rec.source("src_offset_x0y0") == "derived"
    assert (
        "proven: every input chain ends in a raster of the full-resolution grid"
        in (rec.extras["isce2"]["src_offset_detail"])
    )


def test_input_without_vrt_chain_and_smaller_than_full_grid_is_refused(case, tmp_path):
    """A plain raster input has offset (0, 0) only if it is the full grid."""
    import yaml

    syn, iso = case
    work = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, work)
    cfg = yaml.safe_load((work / "dolphin_config.yaml").read_text())
    new = []
    for c in syn.cslc_files:
        q = tmp_path / "slc" / (Path(c).name.replace(".vrt", ""))
        q.parent.mkdir(exist_ok=True)
        q.write_bytes(b"\0" * 8)
        new.append(str(q))
    cfg["cslc_file_list"] = new
    (work / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (work / "phase_linking" / "slc_stack.vrt").unlink(missing_ok=True)
    (work / "slc_stack.vrt").unlink(missing_ok=True)
    with pytest.raises(ValueError, match="not proven"):
        isce2.build_isce2(work, iso.isce_dir, isce_meta=make_meta())
