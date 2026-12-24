"""``validate --strict``: a WARN also gives exit status 1."""

import json

import h5py
import pytest
from test_validate import build_mintpy_dir

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import runconfig  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402
from dolphin2mintpy.cli import main  # noqa: E402


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return build_mintpy_dir(tmp_path_factory.mktemp("strict_clean"), "radar")


@pytest.fixture(scope="module")
def warned(tmp_path_factory):
    syn, work = build_mintpy_dir(tmp_path_factory.mktemp("strict_warn"), "radar")
    with h5py.File(work / "inputs" / "ifgramStack.h5", "r+") as f:
        f.attrs["my_note"] = "x"  # unrecorded lower-case attribute: WARN
    return syn, work


def _cli(syn, work, *extra):
    with pytest.raises(SystemExit) as exc:
        main(["validate", "--dolphin-dir", str(syn.work_dir), "--mintpy-dir", str(work), *extra])
    return exc.value.code


def test_strict_passes_a_stack_without_warnings_although_it_has_na_checks(clean, tmp_path):
    syn, work = clean
    rep = val.validate(syn.work_dir, work, report_path=tmp_path / "r.json", strict=True)
    assert rep["summary"]["n_warn"] == 0 and rep["summary"]["n_na"] > 0
    assert rep["summary"]["strict"] is True and val.exit_code(rep) == 0
    assert json.loads((tmp_path / "r.json").read_text())["summary"]["strict"] is True
    assert "exit 1" not in val.format_report(rep)
    assert _cli(syn, work, "--strict") == 0


def test_a_warning_gives_exit_1_only_when_strict(warned):
    syn, work = warned
    loose = val.validate(syn.work_dir, work)
    assert loose["summary"]["n_warn"] >= 1 and loose["summary"]["n_fail"] == 0
    assert val.exit_code(loose) == 0 and "strict" not in loose["summary"]
    assert "exit 1" not in val.format_report(loose)
    rep = val.validate(syn.work_dir, work, strict=True)
    assert val.exit_code(rep) == 1 and rep["summary"]["status"] == "WARN"
    assert "exit 1 : strict mode" in val.format_report(rep)
    assert _cli(syn, work) == 0
    assert _cli(syn, work, "--strict") == 1


def test_strict_from_the_run_file_and_the_option_overrides_it(warned, tmp_path, capsys):
    syn, work = warned
    run_file = runconfig.write_run_file(
        tmp_path / "run.yaml",
        {"dolphin_dir": str(syn.work_dir), "source": "isce2", "out": str(work), "strict": True},
    )
    assert runconfig.read_run_file(run_file)["strict"] is True
    for extra, code in (([], 1), (["--no-strict"], 0)):
        with pytest.raises(SystemExit) as exc:
            main(["validate", str(run_file), *extra])
        assert exc.value.code == code, capsys.readouterr().out


def test_strict_in_the_run_file_must_be_a_boolean(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("validate:\n  strict: 1\n")
    with pytest.raises(ValueError, match="strict must be true or false"):
        runconfig.read_run_file(path)
