"""Tests of the command-line interface (init, load, validate, mintpy-config, info, tui)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy.cli import _parse_offset, main  # noqa: E402


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli_geo")
    syn, op = synth.build_geo_case(root)
    dem, _ = synth.write_dem(root / "dem.tif", op)
    return {"syn": syn, "op": op, "dem": dem}


def load_args(geo, out, *extra):
    return [
        "load",
        "--dolphin-dir", str(geo["syn"].work_dir),
        "--source", "opera",
        "--cslc-dir", str(geo["op"].cslc_dir),
        "--static", str(geo["op"].static_file),
        "--dem", str(geo["dem"]),
        "--dem-datum", "ellipsoid",
        "--out", str(out),
        *extra,
    ]  # fmt: skip


def run(argv):
    with pytest.raises(SystemExit) as e:
        main(argv)
    return e.value.code


def test_load_validate_mintpy_config_info_workflow(geo, tmp_path, capsys):
    out = tmp_path / "mp"
    main(load_args(geo, out))
    assert (out / "inputs" / "ifgramStack.h5").is_file()
    assert (out / "inputs" / "geometryGeo.h5").is_file()
    assert (out / "metadata_manifest.json").is_file()
    assert "pairs" in capsys.readouterr().out

    report = tmp_path / "r" / "report.json"
    code = run(
        ["validate", "--dolphin-dir", str(geo["syn"].work_dir), "--mintpy-dir", str(out),
         "--report", str(report)]
    )  # fmt: skip
    assert code == 0
    assert json.loads(report.read_text())["summary"]["status"] == "PASS"
    assert "PASS" in capsys.readouterr().out

    main(["mintpy-config", "--mintpy-dir", str(out)])
    assert (out / "smallbaselineApp.cfg").is_file()

    main(["info", "--dolphin-dir", str(geo["syn"].work_dir)])
    text = capsys.readouterr().out
    assert f"{geo['syn'].out_shape[0]} x {geo['syn'].out_shape[1]}" in text
    assert str(geo["syn"].epsg) in text


def test_load_existing_output_exit_3_then_overwrite(geo, tmp_path, capsys):
    out = tmp_path / "mp"
    main(load_args(geo, out))
    assert run(load_args(geo, out)) == 3
    assert "overwrite" in capsys.readouterr().err
    main(load_args(geo, out, "--overwrite"))


def test_load_bad_input_exit_2(geo, tmp_path, capsys):
    assert run(["load", "--dolphin-dir", str(geo["syn"].work_dir), "--source", "isce2",
                "--out", str(tmp_path / "m")]) == 2  # fmt: skip
    assert "--isce-dir" in capsys.readouterr().err


def test_validate_exit_1_on_failure(geo, tmp_path):
    out = tmp_path / "mp"
    main(load_args(geo, out))
    import h5py

    with h5py.File(out / "inputs" / "ifgramStack.h5", "a") as f:
        f.attrs["WAVELENGTH"] = "0.5"
    argv = ["validate", "--dolphin-dir", str(geo["syn"].work_dir), "--mintpy-dir", str(out)]
    assert run(argv) == 1


def test_load_passes_isce2_arguments_to_loader(tmp_path):
    with patch("dolphin2mintpy.loader.load") as m:
        m.return_value = {
            "stack": "s", "geometry": "g", "manifest": "m", "num_pairs": 1,
            "shape": (2, 3), "seconds": 0.0, "warnings": ["w"],
        }  # fmt: skip
        main(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o", "--isce-dir", "i",
              "--meta-file", "x.xml", "--geom-dir", "g", "--baseline-dir", "b",
              "--src-offset", "9,6", "--ncorrlooks", "4", "--overwrite"])  # fmt: skip
    kw = m.call_args.kwargs
    assert m.call_args.args == ("d", "isce2", "o")
    assert kw["isce_dir"] == "i" and kw["meta_file"] == "x.xml" and kw["geom_dir"] == "g"
    assert kw["baseline_dir"] == "b" and kw["src_offset"] == (9, 6)
    assert kw["ncorrlooks"] == 4.0 and kw["overwrite"] is True


def test_parse_offset():
    assert _parse_offset("9, 6") == (9, 6)
    assert _parse_offset("9 6") == (9, 6)
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        _parse_offset("-1,2")

    with pytest.raises(argparse.ArgumentTypeError):
        _parse_offset("9")
    assert run(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o",
                "--src-offset", "abc"]) == 2  # fmt: skip


def test_source_choice_is_restricted():
    assert run(["load", "--dolphin-dir", "d", "--source", "unknown_source", "--out", "o"]) == 2


def test_info_on_missing_dir_exit_2(tmp_path, capsys):
    assert run(["info", "--dolphin-dir", str(tmp_path / "nope")]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_help_lists_commands(capsys):
    assert run(["--help"]) == 0
    out = capsys.readouterr().out
    for name in ("load", "validate", "mintpy-config", "info", "init", "tui"):
        assert name in out
    import re

    assert not re.search(r"gui", out)
    assert not re.search(r"^    config ", out, re.M)
    assert "questionary" not in out


def test_no_arguments_without_terminal_prints_help_and_exits_0(capsys):
    with patch("dolphin2mintpy.cli._interactive", return_value=False):
        with patch("dolphin2mintpy.tui.run_tui") as tui:
            assert run([]) == 0
    tui.assert_not_called()
    out = capsys.readouterr().out
    assert "usage: dolphin2mintpy" in out and "load" in out
    assert "The input is always a Dolphin run" in out


def test_no_arguments_in_a_terminal_starts_the_interface():
    with patch("dolphin2mintpy.cli._interactive", return_value=True):
        with patch.dict("os.environ", {"TERM": "xterm-256color"}):
            with patch("dolphin2mintpy.tui.run_tui", return_value=0) as tui:
                assert run([]) == 0
    tui.assert_called_once_with()


def test_tui_and_its_alias_wizard_start_the_same_interface():
    for name in ("tui", "wizard"):
        with patch("dolphin2mintpy.cli._interactive", return_value=True):
            with patch.dict("os.environ", {"TERM": "xterm"}):
                with patch("dolphin2mintpy.tui.run_tui", return_value=0) as tui:
                    assert run([name]) == 0
        tui.assert_called_once_with()


def test_guided_mode_does_not_configure_log_output():
    with patch("dolphin2mintpy.cli._interactive", return_value=True):
        with patch.dict("os.environ", {"TERM": "xterm"}):
            with patch("dolphin2mintpy.tui.run_tui", return_value=0):
                with patch("logging.basicConfig") as basic:
                    run([])
                    run(["tui"])
    basic.assert_not_called()
    with patch("dolphin2mintpy.cli._interactive", return_value=False):
        with patch("logging.basicConfig") as basic:
            run([])
    basic.assert_called_once()


def test_tui_subcommand_needs_a_terminal(capsys):
    with patch("dolphin2mintpy.cli._interactive", return_value=False):
        with patch("dolphin2mintpy.tui.run_tui") as tui:
            assert run(["tui"]) == 2
    tui.assert_not_called()
    err = capsys.readouterr().err
    assert "interactive terminal" in err and "dolphin2mintpy init" in err


def test_tui_passes_the_exit_status_through():
    with patch("dolphin2mintpy.cli._interactive", return_value=True):
        with patch.dict("os.environ", {"TERM": "xterm"}):
            for code in (130, 1, 3):
                with patch("dolphin2mintpy.tui.run_tui", return_value=code):
                    assert run(["tui"]) == code


def test_tui_on_a_dumb_terminal_suggests_init(capsys):
    with patch("dolphin2mintpy.cli._interactive", return_value=True):
        with patch.dict("os.environ", {"TERM": "dumb"}):
            with patch("dolphin2mintpy.tui.run_tui") as tui:
                assert run(["tui"]) == 2
    tui.assert_not_called()
    err = capsys.readouterr().err
    assert "dumb" in err and "dolphin2mintpy init" in err and "Traceback" not in err


def test_tui_that_cannot_start_suggests_init(capsys):
    with patch("dolphin2mintpy.cli._interactive", return_value=True):
        with patch.dict("os.environ", {"TERM": "xterm"}):
            with patch("dolphin2mintpy.tui.run_tui", side_effect=OSError("no tty driver")):
                assert run(["tui"]) == 2
    err = capsys.readouterr().err
    assert "could not start" in err and "no tty driver" in err
    assert "dolphin2mintpy init" in err and "Traceback" not in err


def test_tui_without_textual_gives_install_hint(capsys):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "dolphin2mintpy.tui":
            raise ModuleNotFoundError("No module named 'textual'", name="textual")
        return real(name, *a, **k)

    with patch("dolphin2mintpy.cli._interactive", return_value=True):
        with patch.dict("os.environ", {"TERM": "xterm"}):
            with patch("builtins.__import__", side_effect=fake):
                assert run(["tui"]) == 2
    err = capsys.readouterr().err
    assert "textual" in err and "Traceback" not in err


def test_keyboard_interrupt_exits_130_without_traceback(capsys):
    with patch("dolphin2mintpy.loader.load", side_effect=KeyboardInterrupt):
        code = run(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o",
                    "--isce-dir", "i"])  # fmt: skip
    assert code == 130
    err = capsys.readouterr().err
    assert "Interrupted" in err and "Traceback" not in err


def test_unknown_command_exits_2(capsys):
    assert run(["nonexistent", "x"]) == 2


def test_gui_and_config_are_not_subcommands(capsys):
    assert run(["gui"]) == 2
    assert run(["config", "--mintpy-dir", "m"]) == 2
    assert "invalid choice" in capsys.readouterr().err


def test_mintpy_config_does_not_overwrite_without_flag(tmp_path, capsys):
    main(["mintpy-config", "--mintpy-dir", str(tmp_path)])
    cfg = tmp_path / "smallbaselineApp.cfg"
    cfg.write_text("mine")
    assert run(["mintpy-config", "--mintpy-dir", str(tmp_path)]) == 3
    assert "--overwrite" in capsys.readouterr().err
    assert cfg.read_text() == "mine"
    main(["mintpy-config", "--mintpy-dir", str(tmp_path), "--overwrite"])
    assert cfg.read_text() != "mine"


def test_load_passes_opera_arguments_to_loader():
    with patch("dolphin2mintpy.loader.load") as m:
        m.return_value = {
            "stack": "s", "geometry": "g", "manifest": "m", "num_pairs": 1,
            "shape": (2, 3), "seconds": 0.0, "warnings": [],
        }  # fmt: skip
        main(["load", "--dolphin-dir", "d", "--source", "opera", "--out", "o",
              "--cslc-dir", "c", "--static", "s.h5", "--dem", "dem.tif", "--dem-datum", "geoid",
              "--allow-partial-dem", "--prefer-zeroed"])  # fmt: skip
    kw = m.call_args.kwargs
    assert kw["cslc_dir"] == "c" and kw["static_file"] == "s.h5" and kw["dem_file"] == "dem.tif"
    assert kw["dem_datum"] == "geoid" and kw["allow_partial_dem"] is True
    assert kw["zeroed"] == "prefer" and kw["overwrite"] is False


def test_load_defaults_for_new_options():
    with patch("dolphin2mintpy.loader.load") as m:
        m.return_value = {
            "stack": "s", "geometry": "g", "manifest": "m", "num_pairs": 1,
            "shape": (2, 3), "seconds": 0.0, "warnings": [],
        }  # fmt: skip
        main(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o",
              "--isce-dir", "i", "--ignore-zeroed"])  # fmt: skip
    kw = m.call_args.kwargs
    assert kw["zeroed"] == "ignore" and kw["allow_partial_dem"] is False
    assert kw["ncorrlooks"] is None and kw["src_offset"] is None
    assert kw["dem_georef_fix"] is True


def _load_opera_kwargs(*extra):
    with patch("dolphin2mintpy.loader.load") as m:
        m.return_value = {
            "stack": "s", "geometry": "g", "manifest": "m", "num_pairs": 1,
            "shape": (2, 3), "seconds": 0.0, "warnings": [],
        }  # fmt: skip
        main(["load", "--dolphin-dir", "d", "--source", "opera", "--out", "o",
              "--cslc-dir", "c", "--static", "s.h5", "--dem", "dem.vrt", *extra])  # fmt: skip
    return m.call_args.kwargs


def test_dem_georef_fix_option_switches_the_correction():
    assert _load_opera_kwargs()["dem_georef_fix"] is True
    assert _load_opera_kwargs("--dem-georef-fix")["dem_georef_fix"] is True
    assert _load_opera_kwargs("--no-dem-georef-fix")["dem_georef_fix"] is False


def test_dem_georef_fix_is_refused_for_isce2(capsys):
    with pytest.raises(SystemExit):
        main(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o",
              "--isce-dir", "i", "--no-dem-georef-fix"])  # fmt: skip
    assert "only apply to --source opera" in capsys.readouterr().err


def test_zeroed_flags_are_exclusive():
    assert run(["info", "--dolphin-dir", "d", "--prefer-zeroed", "--ignore-zeroed"]) == 2


@pytest.mark.parametrize(
    ("argv", "text"),
    [
        (["--source", "isce2", "--isce-dir", "i", "--dem", "x.tif"],
         "--dem only applies to --source opera"),
        (["--source", "opera", "--cslc-dir", "c", "--static", "s", "--dem", "d",
          "--isce-dir", "i"], "--isce-dir"),
        (["--source", "opera", "--cslc-dir", "c"], "--static, --dem"),
    ],
)  # fmt: skip
def test_source_specific_options_are_checked(argv, text, capsys):
    with patch("dolphin2mintpy.loader.load") as m:
        assert run(["load", "--dolphin-dir", "d", "--out", "o", *argv]) == 2
    m.assert_not_called()
    assert text in capsys.readouterr().err


def test_ncorrlooks_must_be_positive():
    assert run(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o", "--isce-dir",
                "i", "--ncorrlooks", "0"]) == 2  # fmt: skip


@pytest.mark.parametrize(
    ("missing", "text"),
    [
        ("rasterio", "mamba install -c conda-forge rasterio"),
        ("mintpy", "mamba install -c conda-forge mintpy"),
    ],
)
def test_missing_dependencies_give_install_hint(missing, text, capsys):
    exc = ModuleNotFoundError(f"No module named {missing!r}", name=missing)
    with patch("dolphin2mintpy.loader.load", side_effect=exc):
        code = run(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o",
                    "--isce-dir", "i"])  # fmt: skip
    assert code == 2
    err = capsys.readouterr().err
    assert text in err
    assert "Traceback" not in err


def test_unexpected_error_is_a_message_not_a_traceback(capsys):
    with patch("dolphin2mintpy.loader.load", side_effect=KeyError("boom")):
        code = run(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o",
                    "--isce-dir", "i"])  # fmt: skip
    assert code == 2
    err = capsys.readouterr().err
    assert "KeyError" in err and "--debug" in err and "Traceback" not in err


def test_debug_prints_traceback_and_exits_2(capsys):
    for argv in (
        ["--debug", "load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o",
         "--isce-dir", "i"],
        ["load", "--debug", "--dolphin-dir", "d", "--source", "isce2", "--out", "o",
         "--isce-dir", "i"],
    ):  # fmt: skip
        with patch("dolphin2mintpy.loader.load", side_effect=KeyError("boom")):
            assert run(argv) == 2
        err = capsys.readouterr().err
        assert "Traceback" in err and "KeyError" in err


def test_there_is_no_verbose_option(capsys):
    from dolphin2mintpy.cli import build_parser

    assert "--verbose" not in build_parser().format_help()
    assert run(["-v", "info", "--dolphin-dir", "d"]) == 2  # argparse usage error


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "0", "-1", "abc"])
def test_ncorrlooks_rejects_non_finite_and_non_positive(value):
    assert run(["load", "--dolphin-dir", "d", "--source", "isce2", "--out", "o", "--isce-dir",
                "i", "--ncorrlooks", value]) == 2  # fmt: skip


def test_inputs_file_is_exit_2_not_3(geo, tmp_path, capsys):
    out = tmp_path / "mp"
    out.mkdir()
    (out / "inputs").write_text("a file")
    assert run(load_args(geo, out)) == 2
    err = capsys.readouterr().err
    assert "not a directory" in err and "--overwrite" not in err


def test_validate_missing_directories_exit_2(geo, tmp_path, capsys):
    syn = str(geo["syn"].work_dir)
    assert run(["validate", "--dolphin-dir", syn, "--mintpy-dir", str(tmp_path / "none")]) == 2
    assert "--mintpy-dir" in capsys.readouterr().err
    assert run(["validate", "--dolphin-dir", str(tmp_path / "none"), "--mintpy-dir",
                str(tmp_path)]) == 2  # fmt: skip
    assert "--dolphin-dir" in capsys.readouterr().err


def test_validate_without_rasterio_exit_2_with_hint(tmp_path, capsys):
    with patch("importlib.util.find_spec", return_value=None):
        code = run(["validate", "--dolphin-dir", str(tmp_path), "--mintpy-dir", str(tmp_path)])
    assert code == 2
    assert "mamba install -c conda-forge rasterio" in capsys.readouterr().err


def test_validate_report_may_not_go_into_input_directory(geo, tmp_path, capsys):
    out = tmp_path / "mp"
    main(load_args(geo, out))
    capsys.readouterr()
    dolphin = geo["syn"].work_dir
    base = ["validate", "--dolphin-dir", str(dolphin), "--mintpy-dir", str(out)]
    assert run([*base, "--report", str(dolphin / "report.json")]) == 2
    assert "--report" in capsys.readouterr().err and not (dolphin / "report.json").exists()
    assert run([*base, "--report", str(geo["dem"])]) == 2  # a recorded input file
    assert "--dem input file" in capsys.readouterr().err
    assert run([*base, "--report", str(out / "inputs" / "r.json")]) == 2
    assert run([*base, "--report", str(out / "report.json")]) == 0


def test_mintpy_config_out_may_not_go_into_recorded_input(geo, tmp_path, capsys):
    out = tmp_path / "mp"
    main(load_args(geo, out))
    capsys.readouterr()
    target = geo["syn"].work_dir / "x.cfg"
    assert run(["mintpy-config", "--mintpy-dir", str(out), "--out", str(target)]) == 2
    assert "--dolphin-dir input" in capsys.readouterr().err and not target.exists()


def test_mintpy_config_next_step_hint_has_work_dir(tmp_path, capsys):
    main(["mintpy-config", "--mintpy-dir", str(tmp_path / "mp")])
    out = capsys.readouterr().out
    cfg = (tmp_path / "mp" / "smallbaselineApp.cfg").resolve()
    assert f"Next step: smallbaselineApp.py {cfg} --work-dir {(tmp_path / 'mp').resolve()}" in out


def test_readme_layout_dem_in_project_root_loads(geo, tmp_path, monkeypatch):
    """--dem ./dem.tif next to --out ./mintpy: the DEM file is protected, not its directory."""
    import shutil

    root = tmp_path / "project"
    root.mkdir()
    shutil.copy(geo["dem"], root / "dem.tif")
    monkeypatch.chdir(root)
    argv = [
        "load", "--dolphin-dir", str(geo["syn"].work_dir), "--source", "opera",
        "--cslc-dir", str(geo["op"].cslc_dir), "--static", str(geo["op"].static_file),
        "--dem", "./dem.tif", "--dem-datum", "ellipsoid", "--out", "./mintpy",
    ]  # fmt: skip
    main(argv)
    assert (root / "mintpy" / "inputs" / "ifgramStack.h5").is_file()
    assert (root / "dem.tif").is_file()


def test_info_output_format(geo, capsys):
    main(["info", "--dolphin-dir", str(geo["syn"].work_dir)])
    text = capsys.readouterr().out
    syn = geo["syn"]
    d0, dn = syn.dates[0], syn.dates[-1]
    assert f"{d0[:4]}-{d0[4:6]}-{d0[6:]} -> {dn[:4]}-{dn[4:6]}-{dn[6:]}" in text
    assert "Strides (y, x):      " + ", ".join(str(v) for v in syn.strides) in text
    assert "Half window (y, x):  5, 11" in text
    assert "(5, 11)" not in text and "None" not in text


def test_info_helpers_print_not_set_instead_of_none():
    from dolphin2mintpy.cli import _iso, _pair, _text

    assert _pair(None) == "not set" and _text(None) == "not set"
    assert _pair((5, 11)) == "5, 11" and _pair([3, 3]) == "3, 3"
    assert _iso("20240108") == "2024-01-08" and _iso("x") == "x"


def test_module_docstring_says_compare_not_prove():
    import dolphin2mintpy.cli as cli

    assert "prove" not in cli.__doc__ and "compare" in cli.__doc__


def test_load_rejects_output_containing_input(geo, tmp_path, capsys):
    # --out is a parent of the Dolphin directory
    out = geo["syn"].work_dir.parent
    assert run(load_args(geo, out)) == 2
    assert "--dolphin-dir input" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-3", "1.5", "abc"])
def test_sample_pairs_must_be_a_positive_integer(value, capsys):
    with patch("dolphin2mintpy.validate.validate") as m:
        code = run(["validate", "--dolphin-dir", "d", "--mintpy-dir", "m", "--sample-pairs", value])
    assert code == 2
    m.assert_not_called()
    assert "--sample-pairs" in capsys.readouterr().err


def test_missing_dem_names_option_and_absolute_path(geo, tmp_path, capsys):
    argv = load_args(geo, tmp_path / "mp")
    argv[argv.index("--dem") + 1] = str(tmp_path / "nope.tif")
    assert run(argv) == 2
    err = capsys.readouterr().err
    assert f"--dem {tmp_path / 'nope.tif'}" in err and "is not a file" in err
    assert not (tmp_path / "mp").exists()


def test_missing_meta_file_names_option_and_absolute_path(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    argv = ["load", "--dolphin-dir", "d", "--source", "isce2", "--isce-dir", "i",
            "--meta-file", "nope.xml", "--out", "o"]  # fmt: skip
    assert run(argv) == 2
    assert f"--meta-file {tmp_path / 'nope.xml'}" in capsys.readouterr().err
