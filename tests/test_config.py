"""Tests of the pre-built-input ``smallbaselineApp.cfg`` generator."""

from __future__ import annotations

import pytest

from dolphin2mintpy import __version__
from dolphin2mintpy.config import generate_config
from dolphin2mintpy.constants import OutputsExistError


def parse(path):
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = (t.strip() for t in line.split("=", 1))
            out[k] = v
    return out


def test_default_location_and_content(tmp_path):
    path = generate_config(tmp_path / "mp")
    assert path == tmp_path / "mp" / "smallbaselineApp.cfg"
    text = path.read_text()
    assert f"v{__version__}" in text
    opts = parse(path)
    assert opts["mintpy.load.processor"] == "isce"
    assert opts["mintpy.troposphericDelay.method"] == "no"


def test_every_load_option_is_auto_and_has_no_path(tmp_path):
    opts = parse(generate_config(tmp_path))
    load = {
        k: v
        for k, v in opts.items()
        if k.startswith("mintpy.load.") and k != "mintpy.load.processor"
    }
    assert load and all(v == "auto" for v in load.values())
    assert not any("/" in v or "\\" in v for v in opts.values())


def test_tropo_comment_explains_default(tmp_path):
    text = generate_config(tmp_path).read_text()
    assert "pyaps" in text and "credentials" in text


def test_custom_out_name_and_tropo(tmp_path):
    path = generate_config(tmp_path / "mp", "my.cfg", tropo="gacos")
    assert path == tmp_path / "mp" / "my.cfg"
    assert parse(path)["mintpy.troposphericDelay.method"] == "gacos"
    expected = f"smallbaselineApp.py {path.resolve()} --work-dir {(tmp_path / 'mp').resolve()}"
    assert expected in path.read_text()


def test_absolute_out_path_is_respected(tmp_path):
    target = tmp_path / "elsewhere" / "x.cfg"
    assert generate_config(tmp_path / "mp", target) == target and target.is_file()


def test_all_options_are_known_to_mintpy(tmp_path):
    """Every key of the template exists in MintPy's own default template."""
    pytest.importorskip("mintpy")
    import os

    import mintpy
    from mintpy.utils import readfile

    defaults = readfile.read_template(
        os.path.join(mintpy.__path__[0], "defaults", "smallbaselineApp.cfg")
    )
    unknown = set(parse(generate_config(tmp_path))) - set(defaults)
    assert not unknown


def test_existing_file_is_not_overwritten_by_default(tmp_path):
    path = generate_config(tmp_path)
    path.write_text("edited by hand")
    with pytest.raises(OutputsExistError, match="--overwrite"):
        generate_config(tmp_path)
    assert path.read_text() == "edited by hand"
    generate_config(tmp_path, overwrite=True)
    assert path.read_text() != "edited by hand"


def test_run_hint_names_work_dir(tmp_path):
    text = generate_config(tmp_path / "mp").read_text()
    line = next(line for line in text.splitlines() if "Run with:" in line)
    assert "--work-dir" in line and str((tmp_path / "mp").resolve()) in line


def _manifest(mintpy, inputs):
    import json

    mintpy.mkdir(parents=True, exist_ok=True)
    doc = {"extras": {"loader": {"dolphin_dir": inputs["--dolphin-dir"], "inputs": inputs}}}
    (mintpy / "metadata_manifest.json").write_text(json.dumps(doc))


def test_out_may_not_be_written_into_a_recorded_input(tmp_path):
    dolphin = tmp_path / "dolphin"
    dolphin.mkdir()
    _manifest(tmp_path / "mp", {"--dolphin-dir": str(dolphin)})
    with pytest.raises(ValueError, match="--out .*x.cfg is inside the --dolphin-dir input"):
        generate_config(tmp_path / "mp", dolphin / "x.cfg")
    assert not (dolphin / "x.cfg").exists()
    assert generate_config(tmp_path / "mp", tmp_path / "ok.cfg").is_file()


def test_out_may_not_be_a_recorded_input_file(tmp_path):
    dem = tmp_path / "dem.tif"
    dem.write_text("x")
    _manifest(tmp_path / "mp", {"--dolphin-dir": str(tmp_path / "d"), "--dem": str(dem)})
    with pytest.raises(ValueError, match="--dem input file"):
        generate_config(tmp_path / "mp", dem, overwrite=True)
    assert dem.read_text() == "x"
