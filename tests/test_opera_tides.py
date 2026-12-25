"""The solid Earth tide flags of the CSLC files in the manifest."""

import json

import h5py
import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import loader  # noqa: E402

GROUP = "metadata/processing_information/parameters/"


@pytest.fixture
def case(tmp_path):
    syn, op = synth.build_geo_case(tmp_path, strides=(3, 3))
    dem, _ = synth.write_dem(tmp_path / "dem.tif", op)
    return {"syn": syn, "op": op, "dem": dem, "out": tmp_path / "mintpy"}


def _flag(files, los, azimuth):
    for path in files:
        with h5py.File(path, "r+") as f:
            f[GROUP + "los_solid_earth_tides_applied"] = los
            f[GROUP + "azimuth_solid_earth_tides_applied"] = azimuth


def _manifest_entry(case):
    loader.load(
        case["syn"].work_dir,
        "opera",
        case["out"],
        cslc_dir=case["op"].cslc_dir,
        static_file=case["op"].static_file,
        dem_file=case["dem"],
        dem_datum="ellipsoid",
    )
    man = json.loads((case["out"] / "metadata_manifest.json").read_text())
    return man["extras"]["opera"].get("solid_earth_tides")


def test_the_flags_of_the_cslc_files_are_counted(case):
    files = sorted(case["op"].cslc_dir.glob("*.h5"))
    _flag(files, True, False)
    entry = _manifest_entry(case)
    n = len(files)
    assert entry["n_dates"] == n and entry["los_solid_earth_tides_applied_dates"] == n
    assert entry["azimuth_solid_earth_tides_applied_dates"] == 0
    assert f"{n} of {n} CSLC files" in entry["note"]


def test_files_that_disagree_are_counted_as_they_are(case):
    files = sorted(case["op"].cslc_dir.glob("*.h5"))
    _flag(files[:1], False, False)
    _flag(files[1:], True, False)
    assert _manifest_entry(case)["los_solid_earth_tides_applied_dates"] == len(files) - 1


def test_nothing_is_written_when_a_file_lacks_the_flags(case):
    _flag(sorted(case["op"].cslc_dir.glob("*.h5"))[1:], True, False)
    assert _manifest_entry(case) is None
