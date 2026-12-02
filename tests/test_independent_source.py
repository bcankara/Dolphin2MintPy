"""The source-side readings of ``validate`` agree with the loader on correct input.

``dolphin2mintpy.independent_source`` repeats, without the loader modules, rules that the loader
also implements (stride sampling, corner order, crop chain, static offset, range geometry). On
correct input both must give the same numbers; the checks that use this module rely on that.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import h5py
import numpy as np
import pytest

from dolphin2mintpy import independent_source as isrc
from dolphin2mintpy.geometry import corner_refs, strided_sample_transform
from dolphin2mintpy.sources import isce2, isce_xml, opera

DATA = Path(__file__).parent / "data"


def test_the_module_imports_nothing_from_the_loader():
    text = Path(inspect.getsourcefile(isrc)).read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"^\s*(from|import)\s+dolphin2mintpy", code, re.M)


# --------------------------------------------------------------------------- range geometry
def test_range_geometry_equals_the_loader_reading():
    xml = DATA / "sj_asc_IW2.xml"
    assert isrc.read_range_geometry(xml) == isce_xml.read_range_geometry(xml)


def test_range_geometry_without_burst_raises(tmp_path):
    (tmp_path / "x.xml").write_text("<root><component name='other'/></root>")
    with pytest.raises(ValueError, match="burst1"):
        isrc.read_range_geometry(tmp_path / "x.xml")


# --------------------------------------------------------------------------- stride sampling
@pytest.mark.parametrize("stride", [1, 2, 3, 4, 5, 6, 9])
def test_sample_centre_equals_the_strided_transform(stride):
    first, step = 500000.0, 30.0 * stride
    x0, dx, _, _, _, _ = strided_sample_transform(
        (first, step, 0.0, 0.0, 0.0, -step), (stride, stride)
    )
    idx = np.arange(7)
    np.testing.assert_allclose(
        isrc.sample_centre(first, step, stride, idx), x0 + (idx + 0.5) * dx, rtol=0, atol=1e-9
    )
    assert isrc.dolphin_origin_for_samples(first, step, stride) == pytest.approx(x0, abs=1e-9)


def test_sample_centre_of_an_even_stride_is_half_a_pixel_after_the_block_centre():
    # stride 4: block [0, 4) has its centre at 2.0 full pixels, the sample 4 // 2 = 2 at 2.5
    assert isrc.sample_centre(0.0, 4.0, 4, 0) == pytest.approx(2.5)
    assert isrc.sample_centre(0.0, 3.0, 3, 0) == pytest.approx(1.5)  # odd: block centre


# --------------------------------------------------------------------------- corners
@pytest.mark.parametrize("direction", ["ASCENDING", "DESCENDING"])
@pytest.mark.parametrize("look", ["right", "left"])
@pytest.mark.parametrize("y_step", [-30.0, 30.0])
@pytest.mark.parametrize("x_step", [30.0, -30.0])
def test_expected_corners_equal_the_loader_table(direction, look, y_step, x_step):
    want = corner_refs(1000.0, 5000.0, x_step, y_step, 20, 30, direction, look)
    got = isrc.expected_corners(
        1000.0, 5000.0, x_step, y_step, 20, 30, direction.startswith("A"), look == "right"
    )
    assert got[0] == pytest.approx(want[0])
    assert got[1] == pytest.approx(want[1])


def test_expected_corners_of_a_right_looking_ascending_pass():
    lat, lon = isrc.expected_corners(0.0, 100.0, 10.0, -10.0, 10, 20, True, True)
    # first line in the south (y 0), near range in the west (x 0)
    assert lat == [0.0, 0.0, 100.0, 100.0]
    assert lon == [0.0, 200.0, 0.0, 200.0]


# --------------------------------------------------------------------------- crop chain
def _vrt(size_xy, source, src_rect, src_xy=None):
    w, h = size_xy
    props = (
        f'<SourceProperties RasterXSize="{src_xy[0]}" RasterYSize="{src_xy[1]}"/>' if src_xy else ""
    )
    return (
        f'<VRTDataset rasterXSize="{w}" rasterYSize="{h}"><VRTRasterBand band="1"><SimpleSource>'
        f'<SourceFilename relativeToVRT="1">{source}</SourceFilename>{props}'
        f'<SrcRect xOff="{src_rect[0]}" yOff="{src_rect[1]}" xSize="{w}" ySize="{h}"/>'
        f'<DstRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>'
        "</SimpleSource></VRTRasterBand></VRTDataset>"
    )


def _mosaic(path, size_xy):
    w, h = size_xy
    path.write_text(
        f'<VRTDataset rasterXSize="{w}" rasterYSize="{h}"><VRTRasterBand band="1">'
        "<SimpleSource><SourceFilename>a.bin</SourceFilename>"
        '<SrcRect xOff="0" yOff="0" xSize="5" ySize="5"/>'
        '<DstRect xOff="0" yOff="0" xSize="5" ySize="5"/></SimpleSource>'
        "<SimpleSource><SourceFilename>b.bin</SourceFilename>"
        '<SrcRect xOff="0" yOff="0" xSize="5" ySize="5"/>'
        '<DstRect xOff="5" yOff="0" xSize="5" ySize="5"/></SimpleSource>'
        "</VRTRasterBand></VRTDataset>"
    )


def test_nested_crop_levels_add_up_and_end_in_the_mosaic(tmp_path):
    _mosaic(tmp_path / "full.vrt", (80, 60))
    (tmp_path / "mid.vrt").write_text(_vrt((50, 40), "full.vrt", (3, 1)))
    (tmp_path / "top.vrt").write_text(_vrt((30, 20), "mid.vrt", (4, 2)))
    tr = isrc.trace_crop_chain(tmp_path / "top.vrt")
    assert tr.offset == (7, 3) and tr.grid == (60, 80) and tr.size == (20, 30)
    ref = isce2.trace_src_offset(tmp_path / "top.vrt")
    assert (tr.offset, tr.grid) == (ref.offset, ref.grid)


def test_source_properties_give_the_size_of_a_source_that_is_not_on_disk(tmp_path):
    (tmp_path / "top.vrt").write_text(_vrt((30, 20), "gone.vrt", (4, 2), src_xy=(80, 60)))
    tr = isrc.trace_crop_chain(tmp_path / "top.vrt")
    assert tr.offset == (4, 2) and tr.grid == (60, 80)
    (tmp_path / "top.vrt").write_text(_vrt((30, 20), "gone.vrt", (4, 2)))
    assert isrc.trace_crop_chain(tmp_path / "top.vrt").grid is None


def test_a_mosaic_is_not_a_crop(tmp_path):
    _mosaic(tmp_path / "m.vrt", (10, 5))
    tr = isrc.trace_crop_chain(tmp_path / "m.vrt")
    assert tr.offset == (0, 0) and tr.grid == (5, 10)


def test_a_cyclic_chain_is_rejected(tmp_path):
    (tmp_path / "a.vrt").write_text(_vrt((30, 20), "b.vrt", (1, 1)))
    (tmp_path / "b.vrt").write_text(_vrt((30, 20), "a.vrt", (1, 1)))
    with pytest.raises(ValueError, match="loops"):
        isrc.trace_crop_chain(tmp_path / "a.vrt")


def test_a_chain_deeper_than_the_limit_is_rejected(tmp_path):
    n = isrc.MAX_CHAIN + 2
    for i in range(n):
        (tmp_path / f"v{i}.vrt").write_text(_vrt((30, 20), f"v{i + 1}.vrt", (1, 0)))
    (tmp_path / f"v{n}.vrt").write_text(_vrt((30, 20), "gone.vrt", (0, 0)))
    with pytest.raises(ValueError, match="deeper"):
        isrc.trace_crop_chain(tmp_path / "v0.vrt")


# --------------------------------------------------------------------------- static offset
def _static(path, x0, y0, dx, dy, n=6):
    with h5py.File(path, "w") as f:
        f["/data/x_coordinates"] = x0 + dx * np.arange(n)
        f["/data/y_coordinates"] = y0 + dy * np.arange(n)


def test_static_grid_offset_equals_the_loader_rule(tmp_path):
    _static(tmp_path / "s.h5", 1000.5, 5000.5 + 0.0, 5.0, -10.0)
    sx = 1000.5 + 5.0 * np.arange(6)
    sy = 5000.5 - 10.0 * np.arange(6)
    # Dolphin corner 3 static pixels east and 2 south of the static corner
    x_first = float(sx[0]) - 2.5 + 3 * 5.0
    y_first = float(sy[0]) + 5.0 - 2 * 10.0
    got = isrc.static_grid_offset(tmp_path / "s.h5", x_first, y_first)
    want = opera.static_offset(sx, sy, (x_first, 15.0, 0, y_first, 0, -30.0), (3, 3))
    assert got == (3, 2) and tuple(want[:2]) == got


def test_static_grid_offset_rejects_a_corner_inside_a_pixel(tmp_path):
    _static(tmp_path / "s.h5", 1000.5, 5000.5, 5.0, -10.0)
    with pytest.raises(ValueError, match="static pixels"):
        isrc.static_grid_offset(tmp_path / "s.h5", 998.0 + 1.0, 5005.0)
