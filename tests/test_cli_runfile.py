"""CLI: init, load / validate from a run file, flag overrides, validate --html, python -m."""

from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import patch

import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import runconfig  # noqa: E402
from dolphin2mintpy.cli import main  # noqa: E402

FAKE_RESULT = {
    "stack": "s", "geometry": "g", "manifest": "m", "num_pairs": 1,
    "shape": (2, 3), "seconds": 0.0, "warnings": [],
}  # fmt: skip


def run(argv):
    with pytest.raises(SystemExit) as e:
        main(argv)
    return e.value.code


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("rf_geo")
    syn, op = synth.build_geo_case(root)
    dem, _ = synth.write_dem(root / "dem.tif", op)
    return {"root": root, "syn": syn, "op": op, "dem": dem}


@pytest.fixture(scope="module")
def radar(tmp_path_factory):
    root = tmp_path_factory.mktemp("rf_radar")
    syn, isce = synth.build_radar_case(root)
    return {"root": root, "syn": syn, "isce": isce}


def test_init_writes_a_prefilled_run_file_for_isce2(radar, tmp_path, capsys):
    out = tmp_path / "run.yaml"
    main(["init", "--dolphin-dir", str(radar["syn"].work_dir), "--out", str(out)])
    text = capsys.readouterr().out
    assert "Input type: isce2" in text and "Run file written" in text
    got = runconfig.read_run_file(out)
    assert got["source"] == "isce2" and got["isce_dir"] == str(radar["isce"].isce_dir)
    assert got["out"] == str(radar["syn"].work_dir.resolve().parent / "mintpy")
    assert "Next: edit" in text and "dolphin2mintpy load" in text


def test_init_for_opera_says_what_is_still_missing(geo, tmp_path, capsys):
    out = tmp_path / "run.yaml"
    main(["init", "--dolphin-dir", str(geo["syn"].work_dir), "--out", str(out),
          "--mintpy-dir", str(tmp_path / "mp")])  # fmt: skip
    text = capsys.readouterr().out
    assert "Still to fill in: --dem" in text
    got = runconfig.read_run_file(out)
    assert got["static"] == str(geo["op"].static_file) and "dem" not in got
    assert got["out"] == str(tmp_path / "mp")


def test_init_does_not_replace_a_file_without_overwrite(geo, tmp_path, capsys):
    out = tmp_path / "run.yaml"
    out.write_text("mine")
    argv = ["init", "--dolphin-dir", str(geo["syn"].work_dir), "--out", str(out)]
    assert run(argv) == 3
    assert "--overwrite" in capsys.readouterr().err and out.read_text() == "mine"
    main([*argv, "--overwrite"])
    assert out.read_text() != "mine"


def test_init_errors_exit_2(tmp_path, capsys):
    assert run(["init", "--dolphin-dir", str(tmp_path / "none")]) == 2
    assert "not a directory" in capsys.readouterr().err
    assert run(["init", "--dolphin-dir", str(tmp_path)]) == 2
    assert "dolphin_config.yaml" in capsys.readouterr().err


def test_load_from_run_file_then_validate_with_html(geo, tmp_path, capsys):
    run_file = tmp_path / "run.yaml"
    out = tmp_path / "mp"
    main(["init", "--dolphin-dir", str(geo["syn"].work_dir), "--out", str(run_file),
          "--mintpy-dir", str(out)])  # fmt: skip
    text = run_file.read_text().replace("# dem:", f"dem: {geo['dem']}\n  # dem_was:", 1)
    text = text.replace("dem_datum: unknown", "dem_datum: ellipsoid")
    run_file.write_text(text)
    capsys.readouterr()

    main(["load", str(run_file)])
    assert (out / "inputs" / "ifgramStack.h5").is_file()
    assert f"dolphin2mintpy validate {run_file}" in capsys.readouterr().out

    html = tmp_path / "rep" / "report.html"
    report = tmp_path / "rep" / "report.json"
    assert run(["validate", str(run_file), "--html", str(html), "--report", str(report)]) == 0
    page = html.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>") and "<script" not in page
    assert "Metadata manifest" in page and "ORBIT_DIRECTION" in page
    assert json.loads(report.read_text())["summary"]["status"] == "PASS"
    assert "HTML report written" in capsys.readouterr().out


def test_options_override_the_run_file(tmp_path):
    run_file = tmp_path / "run.yaml"
    runconfig.write_run_file(
        run_file,
        {"dolphin_dir": "/d", "source": "isce2", "out": "/file_out", "zeroed": "ignore",
         "ncorrlooks": 4.0, "isce_dir": "/stack", "overwrite": True},
    )  # fmt: skip
    with patch("dolphin2mintpy.loader.load", return_value=FAKE_RESULT) as m:
        main(["load", str(run_file), "--out", "/cli_out", "--prefer-zeroed", "--no-overwrite",
              "--ncorrlooks", "9"])  # fmt: skip
    assert m.call_args.args == ("/d", "isce2", "/cli_out")
    kw = m.call_args.kwargs
    assert kw["zeroed"] == "prefer" and kw["overwrite"] is False and kw["ncorrlooks"] == 9.0
    assert kw["isce_dir"] == "/stack"  # from the file


def test_run_file_values_apply_when_no_option_is_given(tmp_path):
    run_file = tmp_path / "run.yaml"
    runconfig.write_run_file(
        run_file,
        {"dolphin_dir": "/d", "source": "opera", "out": "/o", "zeroed": "prefer",
         "cslc_dir": "/c", "static": "/s.h5", "dem": "/dem.tif", "dem_datum": "geoid",
         "allow_partial_dem": True, "overwrite": True},
    )  # fmt: skip
    with patch("dolphin2mintpy.loader.load", return_value=FAKE_RESULT) as m:
        main(["load", str(run_file)])
    kw = m.call_args.kwargs
    assert kw["dem_datum"] == "geoid" and kw["allow_partial_dem"] is True
    assert kw["overwrite"] is True and kw["zeroed"] == "prefer"
    assert kw["static_file"] == "/s.h5" and kw["dem_file"] == "/dem.tif"


def test_source_override_conflicting_with_file_is_an_error(tmp_path, capsys):
    run_file = tmp_path / "run.yaml"
    runconfig.write_run_file(
        run_file, {"dolphin_dir": "/d", "source": "isce2", "out": "/o", "isce_dir": "/i"}
    )
    with patch("dolphin2mintpy.loader.load") as m:
        argv = ["load", str(run_file), "--source", "opera", "--cslc-dir", "c", "--static", "s",
                "--dem", "d"]  # fmt: skip
        assert run(argv) == 2
    m.assert_not_called()
    assert "--isce-dir only applies to --source isce2" in capsys.readouterr().err


def test_load_run_file_errors_exit_2(tmp_path, capsys):
    assert run(["load", str(tmp_path / "missing.yaml")]) == 2
    assert "not found" in capsys.readouterr().err
    bad = tmp_path / "bad.yaml"
    bad.write_text("bogus: 1\n")
    assert run(["load", str(bad)]) == 2
    assert "unknown key" in capsys.readouterr().err
    assert run(["load"]) == 2
    assert "--dolphin-dir is required" in capsys.readouterr().err


def test_validate_takes_dirs_from_the_run_file(tmp_path):
    run_file = tmp_path / "run.yaml"
    d, o = tmp_path / "dolphin", tmp_path / "mp"
    d.mkdir()
    o.mkdir()
    runconfig.write_run_file(
        run_file,
        {"dolphin_dir": str(d), "source": "isce2", "out": str(o), "zeroed": "prefer"},
    )
    report = {"summary": {"status": "PASS", "n_pass": 1, "n_warn": 0, "n_fail": 0, "n_info": 0,
                          "exit_code": 0}, "checks": []}  # fmt: skip
    with patch("dolphin2mintpy.validate.validate", return_value=report) as m:
        assert run(["validate", str(run_file), "--sample-pairs", "2"]) == 0
    assert m.call_args.args == (str(d), str(o))
    assert m.call_args.kwargs["zeroed"] is None  # the mode recorded in the manifest, not the file
    assert m.call_args.kwargs["sample_pairs"] == 2


def test_validate_without_directories_exit_2(capsys):
    assert run(["validate"]) == 2
    assert "--dolphin-dir is required" in capsys.readouterr().err
    assert run(["validate", "--dolphin-dir", "x"]) == 2
    assert "--mintpy-dir is required" in capsys.readouterr().err


def test_html_report_may_not_go_into_input_directory(geo, tmp_path, capsys):
    out = tmp_path / "mp"
    main(["load", "--dolphin-dir", str(geo["syn"].work_dir), "--source", "opera",
          "--cslc-dir", str(geo["op"].cslc_dir), "--static", str(geo["op"].static_file),
          "--dem", str(geo["dem"]), "--dem-datum", "ellipsoid", "--out", str(out)])  # fmt: skip
    capsys.readouterr()
    base = ["validate", "--dolphin-dir", str(geo["syn"].work_dir), "--mintpy-dir", str(out)]
    target = geo["syn"].work_dir / "r.html"
    assert run([*base, "--html", str(target)]) == 2
    assert "--html" in capsys.readouterr().err and not target.exists()
    assert run([*base, "--html", str(out / "inputs" / "r.html")]) == 2


def test_python_dash_m_runs_the_cli():
    done = subprocess.run(
        [sys.executable, "-m", "dolphin2mintpy", "--version"], capture_output=True, text=True
    )
    assert done.returncode == 0 and done.stdout.startswith("dolphin2mintpy ")
    done = subprocess.run(
        [sys.executable, "-m", "dolphin2mintpy"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    assert done.returncode == 0 and "usage: dolphin2mintpy" in done.stdout


def test_next_step_names_the_overridden_directories(tmp_path, capsys):
    run_file = tmp_path / "run.yaml"
    runconfig.write_run_file(
        run_file,
        {"dolphin_dir": "/d", "source": "isce2", "out": "/file_out", "isce_dir": "/stack"},
    )
    with patch("dolphin2mintpy.loader.load", return_value=FAKE_RESULT):
        main(["load", str(run_file)])
        assert f"Next: dolphin2mintpy validate {run_file}" in capsys.readouterr().out
        main(["load", str(run_file), "--out", "/cli_out"])
        text = capsys.readouterr().out
    assert "Next: dolphin2mintpy validate --dolphin-dir /d --mintpy-dir /cli_out" in text
    assert str(run_file) not in text.split("Next:")[1]


def test_dem_georef_fix_from_the_run_file_and_the_option_that_overrides_it(tmp_path):
    run_file = tmp_path / "run.yaml"
    runconfig.write_run_file(
        run_file,
        {"dolphin_dir": "/d", "source": "opera", "out": "/o", "cslc_dir": "/c",
         "static": "/s.h5", "dem": "/dem.vrt", "dem_georef_fix": False},
    )  # fmt: skip
    with patch("dolphin2mintpy.loader.load", return_value=FAKE_RESULT) as m:
        main(["load", str(run_file)])
    assert m.call_args.kwargs["dem_georef_fix"] is False
    with patch("dolphin2mintpy.loader.load", return_value=FAKE_RESULT) as m:
        main(["load", str(run_file), "--dem-georef-fix"])
    assert m.call_args.kwargs["dem_georef_fix"] is True


def test_tilde_in_path_arguments_means_the_home_directory(geo, tmp_path, monkeypatch, capsys):
    home, cwd = tmp_path / "home", tmp_path / "cwd"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(cwd)
    work = str(geo["syn"].work_dir)

    main(["init", "--dolphin-dir", work, "--out=~/run.yaml", "--mintpy-dir=~/mp"])
    assert runconfig.read_run_file(home / "run.yaml")["out"] == str(home / "mp")
    main(["load", "--dolphin-dir", work, "--source", "opera", "--cslc-dir",
          str(geo["op"].cslc_dir), "--static", str(geo["op"].static_file), "--dem",
          str(geo["dem"]), "--dem-datum", "ellipsoid", "--out=~/mp"])  # fmt: skip
    assert (home / "mp" / "inputs" / "ifgramStack.h5").is_file()
    assert run(["validate", "--dolphin-dir", work, "--mintpy-dir=~/mp",
                "--report=~/r.json", "--html=~/r.html"]) == 0  # fmt: skip
    assert (home / "r.json").is_file() and (home / "r.html").is_file()
    capsys.readouterr()
    main(["mintpy-config", "--mintpy-dir=~/mp", "--out=~/my.cfg"])
    assert (home / "my.cfg").is_file() and "~" not in capsys.readouterr().out
    assert list(cwd.iterdir()) == []


def test_tilde_in_library_arguments_is_checked_against_the_inputs(geo, tmp_path, monkeypatch):
    from dolphin2mintpy.config import generate_config
    from dolphin2mintpy.loader import load
    from dolphin2mintpy.validate import validate

    monkeypatch.setenv("HOME", str(geo["syn"].work_dir))
    monkeypatch.setenv("USERPROFILE", str(geo["syn"].work_dir))
    monkeypatch.chdir(tmp_path)
    kw = {"cslc_dir": geo["op"].cslc_dir, "static_file": geo["op"].static_file,
          "dem_file": geo["dem"]}  # fmt: skip
    with pytest.raises(ValueError, match="inside the --dolphin-dir"):
        load(geo["syn"].work_dir, "opera", "~/mintpy", **kw)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    load(geo["syn"].work_dir, "opera", "~/mp", **kw)
    report = validate(geo["syn"].work_dir, "~/mp", report_path="~/r.json")
    assert report["summary"]["status"] != "FAIL" and (tmp_path / "home" / "r.json").is_file()
    assert generate_config("~/mp") == tmp_path / "home" / "mp" / "smallbaselineApp.cfg"
    runconfig.build_settings(geo["syn"].work_dir, "~/x")
    path = runconfig.write_run_file("~/w.yaml", {"source": "opera"})
    assert path == tmp_path / "home" / "w.yaml"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["home"]


def test_validate_run_file_keeps_the_zeroed_mode_recorded_by_load(geo, tmp_path, capsys):
    import shutil

    import rasterio

    work, out = tmp_path / "dolphin", tmp_path / "mp"
    shutil.copytree(geo["syn"].work_dir, work)
    for pair in geo["syn"].date12:  # a newer zeroed set with another mask
        for suffix, value in ((".unw", 0), (".unw.conncomp", 65535)):
            dst = work / "unwrapped" / f"{pair}{suffix}.zeroed.tif"
            shutil.copy(work / "unwrapped" / f"{pair}{suffix}.tif", dst)
            with rasterio.open(dst, "r+") as ds:
                data = ds.read(1)
                data[:4, :8] = value
                ds.write(data, 1)
    run_file = tmp_path / "run.yaml"
    runconfig.write_run_file(
        run_file,
        {"dolphin_dir": str(work), "source": "opera", "out": str(out), "zeroed": "auto",
         "cslc_dir": str(geo["op"].cslc_dir), "static": str(geo["op"].static_file),
         "dem": str(geo["dem"]), "dem_datum": "ellipsoid"},
    )  # fmt: skip
    main(["load", str(run_file), "--ignore-zeroed"])
    report = tmp_path / "report.json"
    assert run(["validate", str(run_file), "--report", str(report)]) == 0
    assert json.loads(report.read_text())["summary"]["n_fail"] == 0
    # an option on the command line still decides
    assert run(["validate", str(run_file), "--prefer-zeroed"]) == 1


@pytest.mark.parametrize("relative_to", ["work_dir", "cwd"])
def test_init_writes_absolute_paths_for_relative_cslc_entries(
    geo, tmp_path, monkeypatch, relative_to
):
    import os
    import shutil

    import yaml

    work, cwd = tmp_path / "dolphin", tmp_path / "a" / "b"
    shutil.copytree(geo["syn"].work_dir, work)
    cwd.mkdir(parents=True)
    base = work if relative_to == "work_dir" else cwd
    config = work / "dolphin_config.yaml"
    cfg = yaml.safe_load(config.read_text())
    cfg["cslc_file_list"] = [os.path.relpath(f, base) for f in cfg["cslc_file_list"]]
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(cwd)

    run_file = tmp_path / "runs" / "deep" / "run.yaml"
    main(["init", "--dolphin-dir", str(work), "--out", str(run_file)])
    written = yaml.safe_load(run_file.read_text())["opera"]
    assert written["cslc_dir"] == str(geo["op"].cslc_dir.resolve())
    assert written["static"] == str(geo["op"].static_file.resolve())


# the signal is sent from inside the load, while the staging directory holds the stack
_SIGNAL_DURING_LOAD = """
import os, signal, sys, time
from dolphin2mintpy import cli, loader
signum = getattr(signal, sys.argv[1])
if sys.argv[2] == "ignored":
    signal.signal(signum, signal.SIG_IGN)
before = signal.getsignal(signum)
write = loader.write_geometry
def interrupted(*args, **kwargs):
    os.kill(os.getpid(), signum)
    time.sleep(0.2)
    return write(*args, **kwargs)
loader.write_geometry = interrupted
try:
    cli.main(sys.argv[3:])
finally:
    print("restored", signal.getsignal(signum) == before)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize(
    "name, state", [("SIGTERM", "default"), ("SIGHUP", "default"), ("SIGHUP", "ignored")]
)
def test_load_cleans_up_on_termination_signals(geo, tmp_path, name, state):
    out = tmp_path / "mp"
    argv = ["load", "--dolphin-dir", str(geo["syn"].work_dir), "--source", "opera", "--cslc-dir",
            str(geo["op"].cslc_dir), "--static", str(geo["op"].static_file), "--dem",
            str(geo["dem"]), "--dem-datum", "ellipsoid", "--out", str(out)]  # fmt: skip
    proc = subprocess.run(
        [sys.executable, "-c", _SIGNAL_DURING_LOAD, name, state, *argv],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "restored True" in proc.stdout, proc.stderr
    if state == "ignored":  # nohup
        assert proc.returncode == 0, proc.stderr
        assert (out / "inputs" / "ifgramStack.h5").is_file()
    else:
        assert proc.returncode == 130, proc.stderr
        assert "Interrupted." in proc.stderr
        assert list(out.iterdir()) == []
