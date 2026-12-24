"""Tests for dolphin2mintpy.manifest.MetaRecorder."""

import json
import logging

import numpy as np
import pytest

from dolphin2mintpy.manifest import SOURCES, MetaRecorder


def test_source_vocabulary_matches_spec():
    assert SOURCES == (
        "isce2_xml",
        "opera_cslc",
        "opera_static",
        "orbit",
        "dolphin_config",
        "raster",
        "derived",
        "user",
        "fallback",
    )


def test_set_get_and_source():
    r = MetaRecorder()
    r.set("WAVELENGTH", 0.05546576, "dolphin_config", "input_options.wavelength")
    assert r.get("WAVELENGTH") == 0.05546576
    assert r.source("WAVELENGTH") == "dolphin_config"
    assert r.get("NOPE") is None and r.get("NOPE", 7) == 7
    assert "WAVELENGTH" in r and len(r) == 1 and r.keys() == ["WAVELENGTH"]


def test_unknown_source_rejected():
    with pytest.raises(ValueError, match="Unknown metadata source"):
        MetaRecorder().set("X", 1, "guess")


def test_fallback_warns(caplog):
    r = MetaRecorder()
    with caplog.at_level(logging.WARNING):
        r.set("PLATFORM", "Sen", "fallback", "not in XML")
    assert len(r.warnings) == 1 and "PLATFORM" in r.warnings[0] and "not in XML" in r.warnings[0]
    assert any("FALLBACK" in m for m in caplog.messages)
    r.set("EARTH_RADIUS", 6371008.8, "derived")
    assert len(r.warnings) == 1


def test_real_source_supersedes_fallback_warning():
    r = MetaRecorder()
    r.set("PLATFORM", "Sen", "fallback")
    r.set("PLATFORM", "S1A", "opera_cslc")
    assert r.warnings == []
    assert r.source("PLATFORM") == "opera_cslc"


def test_as_mintpy_attrs_stringified_only_mintpy_keys():
    r = MetaRecorder()
    r.set("LENGTH", np.int64(20), "raster")
    r.set("WIDTH", 10, "raster")
    r.set("WAVELENGTH", np.float64(0.05546576), "dolphin_config")
    r.set("ANTENNA_SIDE", -1, "derived")
    r.set("DOLPHIN_STRIDES", (3, 9), "dolphin_config")
    r.set("note_only", "x", "user", mintpy=False)
    a = r.as_mintpy_attrs()
    assert a == {
        "LENGTH": "20",
        "WIDTH": "10",
        "WAVELENGTH": "0.05546576",
        "ANTENNA_SIDE": "-1",
        "DOLPHIN_STRIDES": "3,9",
    }
    assert all(isinstance(v, str) for v in a.values())


def test_to_json_roundtrip(tmp_path):
    r = MetaRecorder()
    r.set("LENGTH", np.int64(20), "raster", "unw.tif")
    r.set("PLATFORM", "Sen", "fallback", "no xml")
    r.extras["bperp_timeseries"] = {"20240108": np.float64(0.0), "20240120": np.float32(38.8)}
    r.extras["counters"] = {"shape": (20, 10), "arr": np.arange(3)}
    out = r.to_json(tmp_path / "sub" / "metadata_manifest.json")
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["fields"]["LENGTH"] == {"value": 20, "source": "raster", "detail": "unw.tif"}
    assert d["fields"]["PLATFORM"]["source"] == "fallback"
    assert len(d["warnings"]) == 1
    assert d["extras"]["bperp_timeseries"]["20240108"] == 0.0
    assert d["extras"]["counters"] == {"shape": [20, 10], "arr": [0, 1, 2]}


def test_update_many():
    r = MetaRecorder()
    r.update({"A": 1, "B": 2}, "derived", "test")
    assert r.get("A") == 1 and r.source("B") == "derived"


# ----------------------------------------------------------------------------- sections
class TestEnvironment:
    def test_collect_environment(self):
        from dolphin2mintpy import __version__
        from dolphin2mintpy.manifest import collect_environment

        env = collect_environment()
        assert set(env) == {
            "python", "numpy", "h5py", "rasterio", "gdal", "mintpy", "pyyaml",
            "dolphin2mintpy", "git_commit", "git_dirty", "platform",
        }  # fmt: skip
        assert env["dolphin2mintpy"] == __version__
        assert env["numpy"] == np.__version__
        import rasterio

        assert env["rasterio"] == rasterio.__version__
        assert env["gdal"] == rasterio.__gdal_version__  # the GDAL bundled with rasterio
        assert env["python"].count(".") >= 1 and env["platform"]
        json.dumps(env)

    def test_git_commit_outside_checkout_is_unknown(self, tmp_path):
        from dolphin2mintpy.manifest import git_commit

        # tmp_path lies below no .git directory
        assert git_commit(tmp_path) == "unknown"

    @staticmethod
    def _repo(tmp_path):
        import shutil
        import subprocess

        if shutil.which("git") is None:
            pytest.skip("git not installed")
        repo = tmp_path / "repo"
        pkg = repo / "src" / "pkg"
        pkg.mkdir(parents=True)

        def git(*a):
            return subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", *a],
                cwd=repo, check=True, capture_output=True, text=True,
            ).stdout.strip()  # fmt: skip

        git("init", "-q")
        (pkg / "m.py").write_text("x = 1\n")
        git("add", ".")
        git("commit", "-q", "-m", "init", "--no-gpg-sign")
        return repo, pkg, git

    def test_git_commit_in_clean_checkout(self, tmp_path):
        from dolphin2mintpy.manifest import git_commit, git_state

        repo, pkg, git = self._repo(tmp_path)
        head = git("rev-parse", "HEAD")
        assert len(head) == 40
        assert git_state(pkg) == (head, False)
        assert git_commit(pkg) == head

    def test_git_commit_of_modified_tree_is_marked_dirty(self, tmp_path):
        from dolphin2mintpy.manifest import git_commit, git_state

        repo, pkg, git = self._repo(tmp_path)
        head = git("rev-parse", "HEAD")
        (pkg / "m.py").write_text("x = 2\n")  # tracked file modified
        assert git_state(pkg) == (head, True)
        assert git_commit(pkg) == f"{head}-dirty"
        git("checkout", "--", ".")
        assert git_state(pkg) == (head, False)
        (pkg / "new.py").write_text("y = 1\n")  # untracked file
        assert git_state(pkg) == (head, True)

    def test_git_state_outside_checkout(self, tmp_path):
        from dolphin2mintpy.manifest import git_state

        assert git_state(tmp_path) == ("unknown", None)

    def test_installed_package_inside_a_user_repository_is_unknown(self, tmp_path):
        from dolphin2mintpy.manifest import git_state

        repo, _pkg, git = self._repo(tmp_path)
        installed = repo / ".venv" / "lib" / "site-packages" / "dolphin2mintpy"
        installed.mkdir(parents=True)
        (repo / ".gitignore").write_text(".venv/\n")
        git("add", ".gitignore")
        git("commit", "-q", "-m", "ignore", "--no-gpg-sign")
        assert git_state(installed) == ("unknown", None)

    def test_missing_package_version_is_none(self):
        from dolphin2mintpy.manifest import _module_version

        assert _module_version("definitely_not_installed_pkg") is None


class TestAcquisition:
    class P:
        dates = ["20240108", "20240120", "20240201"]
        num_pairs = 2

    CFG = {"strides": (3, 9), "half_window": (5, 14),
           "network": {"network_type": "max-bandwidth", "max_bandwidth": 1}}  # fmt: skip

    def test_filled_from_recorder_and_config(self):
        from dolphin2mintpy.manifest import build_acquisition

        r = MetaRecorder()
        r.set("relative_orbit", 64, "opera_cslc")
        r.set("beam_swath", 2, "opera_cslc")
        r.set("ORBIT_DIRECTION", "ASCENDING", "opera_cslc")
        r.set("PLATFORM", "S1A", "opera_cslc")
        r.extras["bperp_timeseries"] = {"reference_date": "20240108"}
        acq = build_acquisition(r, self.P, self.CFG, "opera")
        assert "n_pairs" not in acq
        assert acq == {
            "relative_orbit": 64, "subswaths": ["IW2"], "pass_direction": "ASCENDING",
            "platform": "S1A", "reference_date": "20240108",
            "dates": self.P.dates, "num_pairs": 2, "half_window": [5, 14],
            "strides": [3, 9], "network_type": "max-bandwidth", "max_bandwidth": 1,
            "source": "opera",
        }  # fmt: skip

    def test_source_values_win_and_missing_stay_none(self):
        from dolphin2mintpy.manifest import build_acquisition

        r = MetaRecorder()
        r.extras["acquisition"] = {"relative_orbit": 12, "subswaths": ["IW1", "IW2"]}
        r.extras["isce2"] = {"baseline_reference_date": "20240120"}
        cfg = {"strides": (1, 1), "half_window": None, "network": {}}
        acq = build_acquisition(r, self.P, cfg, "isce2")
        assert acq["relative_orbit"] == 12 and acq["subswaths"] == ["IW1", "IW2"]
        assert acq["reference_date"] == "20240120"
        assert acq["platform"] is None and acq["pass_direction"] is None
        assert acq["half_window"] is None and acq["max_bandwidth"] is None
