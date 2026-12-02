"""Run file: schema, reading, writing, init settings."""

from __future__ import annotations

import textwrap

import pytest
import synth

pytest.importorskip("rasterio")

from dolphin2mintpy import runconfig  # noqa: E402
from dolphin2mintpy.constants import OutputsExistError  # noqa: E402


def write(tmp_path, text, name="run.yaml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_read_isce2_run_file_resolves_relative_paths_against_the_file(tmp_path):
    path = write(
        tmp_path,
        """\
        dolphin_dir: dolphin
        source: isce2
        out: /abs/mintpy
        zeroed: prefer
        ncorrlooks: 12
        isce2:
          isce_dir: ../stack
          src_offset: [9, 6]
        validate:
          sample_pairs: 3
        """,
    )
    got = runconfig.read_run_file(path)
    assert got == {
        "dolphin_dir": str(tmp_path / "dolphin"),
        "source": "isce2",
        "out": "/abs/mintpy",
        "zeroed": "prefer",
        "ncorrlooks": 12.0,
        "isce_dir": str(tmp_path.parent / "stack"),
        "src_offset": (9, 6),
        "sample_pairs": 3,
    }


def test_read_opera_run_file_and_empty_values_are_unset(tmp_path):
    path = write(
        tmp_path,
        """\
        dolphin_dir: /d
        source: opera
        out: /o
        ncorrlooks:
        opera:
          cslc_dir: /c
          static: /s.h5
          dem: /dem.tif
          dem_datum: ellipsoid
          allow_partial_dem: true
        """,
    )
    got = runconfig.read_run_file(path)
    assert "ncorrlooks" not in got
    assert got["dem_datum"] == "ellipsoid" and got["allow_partial_dem"] is True
    assert got["static"] == "/s.h5"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("dolphin_dir: /d\nbogus: 1\n", "unknown key"),
        ("isce2:\n  nope: 1\n", "unknown key.*nope.*in isce2"),
        ("source: gdal\n", "source must be one of"),
        ("zeroed: sometimes\n", "zeroed must be one of"),
        ("ncorrlooks: 0\n", "greater than 0"),
        ("ncorrlooks: abc\n", "must be a number"),
        ("overwrite: maybe\n", "true or false"),
        ("opera:\n  dem_datum: sea\n", "dem_datum must be one of"),
        ("validate:\n  sample_pairs: 1.5\n", "sample_pairs"),
        ("isce2:\n  src_offset: [-1, 2]\n", "src_offset"),
        ("isce2: 3\n", "must be a mapping"),
        ("- a\n- b\n", "top level must be a mapping"),
        ("source: opera\nisce2:\n  isce_dir: /x\n", "does not apply to source opera"),
        ("dolphin_dir: [a]\n", "non-empty text"),
        ("a: [unclosed\n", "not valid YAML"),
    ],
)
def test_read_rejects_bad_files(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        runconfig.read_run_file(write(tmp_path, text))


def test_read_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="run file"):
        runconfig.read_run_file(tmp_path / "nope.yaml")


def test_empty_file_is_an_empty_settings_dict(tmp_path):
    assert runconfig.read_run_file(write(tmp_path, "# nothing\n")) == {}


def test_check_load_settings_rules():
    check = runconfig.check_load_settings
    assert "--dolphin-dir is required" in check({})
    assert "--out is required" in check({"dolphin_dir": "d", "source": "isce2"})
    assert check({"dolphin_dir": "d", "source": "isce2", "out": "o"}) == (
        "--source isce2 requires --isce-dir"
    )
    assert "--static, --dem" in check(
        {"dolphin_dir": "d", "source": "opera", "out": "o", "cslc_dir": "c"}
    )
    base = {"dolphin_dir": "d", "out": "o", "isce_dir": "i", "dem": "x.tif"}
    assert check({**base, "source": "isce2"}) == (
        "--dem only applies to --source opera, not to isce2"
    )
    assert check({"dolphin_dir": "d", "source": "isce2", "out": "o", "isce_dir": "i"}) is None
    ok = {
        "dolphin_dir": "d", "source": "opera", "out": "o", "cslc_dir": "c", "static": "s",
        "dem": "m", "allow_partial_dem": False,
    }  # fmt: skip
    assert check(ok) is None  # False is "not given" for the flag


def test_load_kwargs_defaults_and_names():
    kw = runconfig.load_kwargs(
        {
            "dolphin_dir": "d",
            "source": "opera",
            "out": "o",
            "cslc_dir": "c",
            "static": "s",
            "dem": "m",
        }  # fmt: skip
    )
    assert kw["out_dir"] == "o" and kw["static_file"] == "s" and kw["dem_file"] == "m"
    assert kw["zeroed"] == "auto" and kw["dem_datum"] == "unknown"
    assert kw["overwrite"] is False and kw["allow_partial_dem"] is False
    assert kw["ncorrlooks"] is None and kw["src_offset"] is None


def test_render_then_read_roundtrip_isce2(tmp_path):
    settings = {
        "dolphin_dir": "/data/dolphin", "source": "isce2", "out": "/data/mintpy",
        "overwrite": True, "zeroed": "ignore", "ncorrlooks": 4.5, "isce_dir": "/data/stack",
        "meta_file": "/data/stack/reference/IW2.xml", "src_offset": (9, 6), "sample_pairs": 2,
    }  # fmt: skip
    path = runconfig.write_run_file(tmp_path / "r.yaml", settings)
    text = path.read_text()
    assert text.startswith("# dolphin2mintpy run file")
    assert "The input is always a Dolphin run" in text
    assert "# geom_dir:" in text  # unset optional values appear commented out
    assert runconfig.read_run_file(path) == settings


def test_render_then_read_roundtrip_opera(tmp_path):
    settings = {
        "dolphin_dir": "/d", "source": "opera", "out": "/o", "overwrite": False, "zeroed": "auto",
        "cslc_dir": "/c", "static": "/s.h5", "dem": "/dem file.tif", "dem_datum": "geoid",
        "allow_partial_dem": True,
    }  # fmt: skip
    path = runconfig.write_run_file(tmp_path / "r.yaml", settings)
    assert runconfig.read_run_file(path) == settings


def test_unset_required_values_are_commented_and_read_back_as_missing(tmp_path):
    path = runconfig.write_run_file(
        tmp_path / "r.yaml", {"dolphin_dir": "/d", "source": "opera", "out": "/o"}
    )
    assert "# dem:" in path.read_text()
    got = runconfig.read_run_file(path)
    assert "dem" not in got and "--dem" in runconfig.check_load_settings(got)


def test_write_refuses_to_replace_without_overwrite(tmp_path):
    settings = {"dolphin_dir": "/d", "source": "isce2", "out": "/o"}
    path = runconfig.write_run_file(tmp_path / "sub" / "r.yaml", settings)
    with pytest.raises(OutputsExistError, match="--overwrite"):
        runconfig.write_run_file(path, settings)
    runconfig.write_run_file(path, {**settings, "out": "/p"}, overwrite=True)
    assert runconfig.read_run_file(path)["out"] == "/p"


def test_build_settings_for_both_sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("rc_geo")
    syn, op = synth.build_geo_case(root)
    settings, pre = runconfig.build_settings(syn.work_dir)
    assert pre["ok"] and settings["source"] == "opera"
    assert settings["cslc_dir"] == str(op.cslc_dir) and settings["static"] == str(op.static_file)
    assert settings["out"] == str(syn.work_dir.resolve().parent / "mintpy")
    assert settings["dolphin_dir"] == str(syn.work_dir.resolve())

    root = tmp_path_factory.mktemp("rc_radar")
    syn, isce = synth.build_radar_case(root)
    settings, _ = runconfig.build_settings(syn.work_dir, root / "elsewhere")
    assert settings["source"] == "isce2" and settings["isce_dir"] == str(isce.isce_dir)
    assert settings["out"] == str((root / "elsewhere").resolve())
    assert "cslc_dir" not in settings


def test_build_settings_source_override_uses_that_sources_suggestions(tmp_path_factory):
    root = tmp_path_factory.mktemp("rc_override")
    syn, _ = synth.build_geo_case(root)
    settings, _ = runconfig.build_settings(syn.work_dir, source="isce2")
    assert settings["source"] == "isce2" and "cslc_dir" not in settings


def test_build_settings_errors(tmp_path):
    with pytest.raises(ValueError, match="not a directory"):
        runconfig.build_settings(tmp_path / "none")
    with pytest.raises(FileNotFoundError, match="dolphin_config.yaml"):
        runconfig.build_settings(tmp_path)
    (tmp_path / "dolphin_config.yaml").write_text("cslc_file_list: [a.tif]\n")
    with pytest.raises(ValueError, match="pass --source"):
        runconfig.build_settings(tmp_path)
    settings, _ = runconfig.build_settings(tmp_path, source="opera")
    assert settings["source"] == "opera"


@pytest.mark.parametrize("name", ["run_opera.yaml", "run_isce2.yaml"])
def test_example_run_files_are_valid_and_complete(name):
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / name
    settings = runconfig.read_run_file(path)
    assert runconfig.check_load_settings(settings) is None
    assert settings["source"] == name.split("_")[1].split(".")[0]


# --------------------------------------------------------------------------- dem_georef_fix
def test_dem_georef_fix_defaults_to_on_and_is_a_load_argument():
    base = {"dolphin_dir": "d", "source": "opera", "out": "o", "cslc_dir": "c", "static": "s"}
    assert runconfig.load_kwargs({**base, "dem": "m"})["dem_georef_fix"] is True
    assert (
        runconfig.load_kwargs({**base, "dem": "m", "dem_georef_fix": True})["dem_georef_fix"]
        is True
    )
    assert (
        runconfig.load_kwargs({**base, "dem": "m", "dem_georef_fix": False})["dem_georef_fix"]
        is False
    )
    assert "dem_georef_fix" in runconfig.LOAD_KEYS


def test_dem_georef_fix_roundtrip_and_unset_is_commented(tmp_path):
    settings = {
        "dolphin_dir": "/d", "source": "opera", "out": "/o", "cslc_dir": "/c", "static": "/s.h5",
        "dem": "/dem.vrt", "dem_georef_fix": False,
    }  # fmt: skip
    path = runconfig.write_run_file(tmp_path / "r.yaml", settings)
    assert "dem_georef_fix: false" in path.read_text()
    assert runconfig.read_run_file(path)["dem_georef_fix"] is False
    unset = {k: v for k, v in settings.items() if k != "dem_georef_fix"}
    text = runconfig.write_run_file(tmp_path / "u.yaml", unset).read_text()
    assert "# dem_georef_fix:  (unset: true)" in text
    assert "dem_georef_fix" not in runconfig.read_run_file(tmp_path / "u.yaml")


def test_dem_georef_fix_must_be_a_boolean_and_belongs_to_opera(tmp_path):
    bad = write(
        tmp_path,
        """\
        dolphin_dir: /d
        source: opera
        out: /o
        opera:
          dem_georef_fix: maybe
        """,
    )
    with pytest.raises(ValueError, match="dem_georef_fix must be true or false"):
        runconfig.read_run_file(bad)
    wrong = write(
        tmp_path,
        """\
        dolphin_dir: /d
        source: isce2
        out: /o
        opera:
          dem_georef_fix: false
        """,
        "wrong.yaml",
    )
    with pytest.raises(ValueError, match="does not apply to source isce2"):
        runconfig.read_run_file(wrong)
    msg = runconfig.check_load_settings(
        {
            "dolphin_dir": "d",
            "source": "isce2",
            "out": "o",
            "isce_dir": "i",
            "dem_georef_fix": False,
        }
    )
    assert msg and "only apply to --source opera" in msg


def test_summary_names_a_disabled_dem_georef_fix():
    from dolphin2mintpy.tui import model

    base = {"dolphin_dir": "/d", "source": "opera", "out": "/o", "zeroed": "auto"}
    assert ("DEM georeference fix", "off") in model.summary_rows({**base, "dem_georef_fix": False})
    assert "DEM georeference fix" not in dict(model.summary_rows(base))
    assert "DEM georeference fix" not in dict(model.summary_rows({**base, "dem_georef_fix": True}))
