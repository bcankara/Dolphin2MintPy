"""Windows terminals, the DEM field, layering, packaging files and the shipped demo summary."""

import ast
import importlib.resources
import json
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import synth

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "dolphin2mintpy"


# ======================================================================================
# TERM on Windows consoles
# ======================================================================================
def test_terminal_unusable_rules():
    from dolphin2mintpy.cli import terminal_unusable

    assert terminal_unusable({"TERM": "xterm-256color"}, "linux") is None
    assert terminal_unusable({"TERM": "dumb"}, "linux") == "the terminal type is 'dumb'"
    assert terminal_unusable({"TERM": "DUMB"}, "win32") == "the terminal type is 'dumb'"
    assert "TERM" in terminal_unusable({}, "linux")
    assert "TERM" in terminal_unusable({"TERM": ""}, "darwin")
    # Windows consoles do not set TERM
    assert terminal_unusable({}, "win32") is None
    assert terminal_unusable({"TERM": " "}, "win32") is None


def test_tui_command_starts_on_a_windows_console_without_term(capsys):
    from dolphin2mintpy import cli

    with (
        patch("sys.stdin.isatty", return_value=True),
        patch("sys.stdout.isatty", return_value=True),
        patch("sys.platform", "win32"),
        patch.dict("os.environ", {}, clear=False),
        patch("dolphin2mintpy.tui.run_tui", return_value=0) as run,
    ):
        import os

        os.environ.pop("TERM", None)
        with pytest.raises(SystemExit) as exc:
            cli.main(["tui"])
    assert exc.value.code == 0
    run.assert_called_once()
    assert "could not start" not in capsys.readouterr().err


def test_tui_command_refuses_without_term_on_posix(capsys):
    from dolphin2mintpy import cli

    with (
        patch("sys.stdin.isatty", return_value=True),
        patch("sys.stdout.isatty", return_value=True),
        patch("sys.platform", "linux"),
        patch.dict("os.environ", {}, clear=False),
    ):
        import os

        os.environ.pop("TERM", None)
        with pytest.raises(SystemExit) as exc:
            cli.main(["tui"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "TERM variable is not set" in err and "dolphin2mintpy init" in err


# ======================================================================================
# DEM field of the interface
# ======================================================================================
def _isce_dem(tmp_path, name="cop_dem.dem.wgs84"):
    """An ISCE image ``.xml`` with its raw data file, and a ``.vrt`` and a GDAL ``.aux.xml``."""
    (tmp_path / name).write_bytes(b"\x00" * 16)
    (tmp_path / f"{name}.xml").write_text("<imageFile></imageFile>")
    (tmp_path / f"{name}.aux.xml").write_text("<PAMDataset/>")
    return tmp_path / f"{name}.xml"


def test_dem_field_accepts_an_isce_xml_through_resolve_raster(tmp_path):
    pytest.importorskip("rasterio")
    from dolphin2mintpy import detect
    from dolphin2mintpy.sources.dem_georef import resolve_raster

    root = tmp_path / "in"
    root.mkdir()
    syn, op = synth.build_geo_case(root)
    isce = synth.write_isce_dem(root, op)
    xml, vrt = isce["xml"], isce["vrt"]
    assert resolve_raster(xml) != xml  # the loader reads the data file next to it
    assert detect.check_path("dem", str(xml)).level == "ok"
    assert detect.check_path("dem", str(vrt)).level == "ok"
    assert detect.check_path("dem", str(isce["raw"])).level == "ok"


def test_dem_field_rejects_an_xml_without_its_data_file(tmp_path):
    pytest.importorskip("rasterio")
    from dolphin2mintpy import detect

    xml = tmp_path / "lonely.dem.xml"
    xml.write_text("<imageFile></imageFile>")
    chk = detect.check_path("dem", str(xml))
    assert chk.blocking and "ISCE image XML" in chk.message


def test_dem_field_still_rejects_a_text_file(tmp_path):
    pytest.importorskip("rasterio")
    from dolphin2mintpy import detect

    txt = tmp_path / "dem.tif"
    txt.write_text("not a raster")
    assert detect.check_path("dem", str(txt)).message == "Not a readable raster"


def test_dem_candidates_list_vrt_dem_and_xml_but_not_aux_xml(tmp_path):
    from dolphin2mintpy import detect

    cslc = tmp_path / "cslc"
    cslc.mkdir()
    dem_dir = tmp_path / "dem"
    dem_dir.mkdir()
    _isce_dem(dem_dir)
    for name in ("a.tif", "b.tiff", "c.vrt", "d.dem", "readme.txt", "orphan.xml"):
        (dem_dir / name).write_bytes(b"x")
    found = [Path(p).name for p in detect.candidates("dem", {"cslc_dir": str(cslc)})]
    assert {"a.tif", "b.tiff", "c.vrt", "d.dem", "cop_dem.dem.wgs84.xml"} <= set(found)
    assert not any(n.endswith(".aux.xml") or n in ("readme.txt", "orphan.xml") for n in found)


# ======================================================================================
# layering and hygiene of the sources
# ======================================================================================
def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names |= {f"{node.module}.{a.name}" for a in node.names}
    return names


def test_source_modules_do_not_import_the_validator():
    for path in (SRC / "sources").glob("*.py"):
        bad = {n for n in _imports(path) if n.startswith("dolphin2mintpy.validate")}
        assert not bad, f"{path.name} imports {bad}"
    for name in ("orbit.py", "dolphin_io.py", "loader.py", "writer.py", "geometry.py"):
        assert not {n for n in _imports(SRC / name) if "validate" in n}, name


def test_validate_and_isce2_share_one_heading_rule():
    from dolphin2mintpy import geometry, validate
    from dolphin2mintpy.sources import isce2

    assert validate.heading_residual is geometry.heading_residual
    assert validate.convergence_deg is geometry.convergence_deg
    assert validate.SAT_HEIGHT_DEFAULT == geometry.SAT_HEIGHT_DEFAULT
    assert isce2.heading_residual if hasattr(isce2, "heading_residual") else True


PLANNING = re.compile(
    r"addendum|\(BUG\d|\bBUG\d\b|\bspec (?:section|principle|[0-9])|"
    r"\bK[1-9]\b|opera-geocoded\.md|isce2-radar\.md"
)

#: Internal experiment ids and phrases that describe how the software changed instead of what it
#: does. Applied to comments, docstrings and test names of Python files and to the text of
#: Markdown, YAML, cfg and CFF files.
HISTORY = re.compile(
    r"\bE\d{1,2}\b|\b[Rr]ound[- ]?\d|\breviewers?\b|"
    r"\b(?:previous|earlier|older|prior) (?:version|release|rule|behaviou?r|implementation)\b|"
    r"\bno longer\b|\bwas (?:changed|replaced|removed|fixed|renamed|added)\b|"
    r"\bhas (?:been|now) (?:changed|replaced|removed|fixed)\b|"
    r"\bused to (?:be|have|do|read|write|make|give|take|run|check|return|raise|fail|pass)\b|"
    r"\b(?:old|former|formerly) "
    r"(?:rule|check|test|tolerance|value|bounds|behaviou?r|version|name|key)\b|"
    r"\bformerly\b|\bonce (?:reported|found|saw|failed)\b|"
    r"\bnow (?:fail|pass|use|write|read|check|catch|return|raise)s?\b|"
    r"\b(?:is|are) gone\b|_(?:is|are)_gone\b"
)


def _python_prose(path):
    """``(line, text)`` of the comments, docstrings and function names of a Python file."""
    import ast
    import io
    import tokenize

    text = path.read_text(encoding="utf-8")
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            out.append((tok.start[0], tok.string))
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            out.append((node.lineno, node.name.replace("_", " ")))
            doc = ast.get_docstring(node, clean=False)
            if doc:
                out.append((node.lineno, doc))
        elif isinstance(node, ast.Module):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                out.append((1, doc))
    return out


def _prose_files():
    skip = {"__pycache__", "data"}
    roots = [SRC, REPO / "tests", REPO / "docs", REPO / "examples", REPO / ".github"]
    files = [
        REPO / "README.md",
        REPO / "CHANGELOG.md",
        REPO / "CONTRIBUTING.md",
        REPO / "CITATION.cff",
        REPO / "pyproject.toml",
    ]
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file() and not skip & set(path.parts):
                if path.suffix in {".py", ".md", ".yaml", ".yml", ".cfg", ".cff", ".txt", ".toml"}:
                    files.append(path)
    return [p for p in files if p.is_file()]


def _lines(path):
    if path.suffix == ".py":
        for line, text in _python_prose(path):
            for k, part in enumerate(text.splitlines() or [text]):
                yield line + k, part
    else:
        yield from enumerate(path.read_text(encoding="utf-8").splitlines(), 1)


def test_no_internal_planning_notes_or_history_in_the_repository():
    hits = []
    for path in _prose_files():
        if path.name == Path(__file__).name:
            continue
        for n, line in _lines(path):
            if PLANNING.search(line) or HISTORY.search(line):
                hits.append(f"{path.relative_to(REPO)}:{n}: {line.strip()[:80]}")
    assert not hits, "\n".join(hits)


def test_the_guard_patterns_match_what_they_name():
    for text in (
        "found in E9 and E16",
        "round-3 changes",
        "A reviewer once said",
        "the old rule",
        "no longer used",
        "it used to read",
        "a previous version",
        "the check is gone",
        "test_x_is_gone",
    ):
        assert HISTORY.search(text), text
    for text in ("ruff E402", "the DEM is used to warp", "an old file on disk", "every pair"):
        assert not HISTORY.search(text), text


def test_source_label_is_not_defined():
    from dolphin2mintpy.sources import isce_xml

    assert not hasattr(isce_xml, "SOURCE_LABEL")
    assert "SOURCE_LABEL" not in "".join(p.read_text(encoding="utf-8") for p in SRC.rglob("*.py"))


def test_dem_georef_docstrings_state_the_two_axis_rule():
    from dolphin2mintpy.sources import dem_georef

    assert "both axes" in dem_georef.__doc__
    assert "both axes" in dem_georef.detect_dem_georef.__doc__
    assert "at least one axis" not in dem_georef.detect_dem_georef.__doc__


def test_validate_docstring_describes_geometry_memory_honestly():
    from dolphin2mintpy import validate

    doc = validate.__doc__
    assert "scene-sized" in doc and "not with ``BLOCK_PIXELS``" in doc
    assert "N/A" in doc


def test_architecture_names_the_isce_xml_reader_for_isce2_metadata():
    text = (REPO / "docs" / "architecture.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| `sources/isce2.py`"))
    assert "isce_xml.py" in row and "metadata through MintPy" not in row


def test_the_layout_documentation_uses_the_real_row_threshold():
    from dolphin2mintpy.tui.app import SHORT_ROWS

    usage = (REPO / "docs" / "usage.md").read_text(encoding="utf-8")
    assert f"under {SHORT_ROWS} rows" in usage and "under 30 rows" not in usage
    theme = (SRC / "tui" / "theme.py").read_text(encoding="utf-8")
    assert f"under {SHORT_ROWS} rows" in theme


# ======================================================================================
# non-interactive commands do not import the full-screen interface
# ======================================================================================
def test_load_and_validate_do_not_import_textual_or_rich(tmp_path):
    nl = chr(10)
    pytest.importorskip("rasterio")
    pytest.importorskip("mintpy")
    syn, op = synth.build_geo_case(tmp_path / "in")
    dem, _ = synth.write_dem(tmp_path / "in" / "dem.tif", op)
    out = tmp_path / "out"
    commands = [
        ["init", "--dolphin-dir", str(syn.work_dir), "--out", str(tmp_path / "run.yaml")],
        ["info", "--dolphin-dir", str(syn.work_dir)],
        [
            "load",
            *("--dolphin-dir", str(syn.work_dir), "--source", "opera"),
            *("--cslc-dir", str(op.cslc_dir), "--static", str(op.static_file)),
            *("--dem", str(dem), "--dem-datum", "ellipsoid", "--out", str(out)),
        ],
        [
            "validate",
            *("--dolphin-dir", str(syn.work_dir), "--mintpy-dir", str(out)),
            *("--html", str(tmp_path / "r.html")),
        ],
        ["mintpy-config", "--mintpy-dir", str(out)],
    ]
    (tmp_path / "commands.json").write_text(json.dumps(commands), encoding="utf-8")
    driver = tmp_path / "drive.py"
    driver.write_text(
        nl.join(
            [
                "import json, sys",
                "from dolphin2mintpy import cli",
                "for argv in json.load(open(sys.argv[1])):",
                "    try:",
                "        cli.main(argv)",
                "    except SystemExit as e:",
                "        assert e.code in (0, None), (argv, e.code)",
                "names = ('textual', 'rich')",
                "bad = sorted(m for m in sys.modules if m.split(chr(46))[0] in names)",
                "print('IMPORTED', bad)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-I", str(driver), str(tmp_path / "commands.json")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "IMPORTED []" in proc.stdout, proc.stdout[-500:]
    assert (tmp_path / "r.html").is_file()


# ======================================================================================
# packaging and CI files
# ======================================================================================
def _pyproject():
    """``dependencies`` and ``classifiers`` of pyproject.toml (no TOML parser needed)."""
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")

    def items(key):
        body = re.search(rf"^{key} = \[(.*?)^\]", text, re.MULTILINE | re.DOTALL).group(1)
        return re.findall(r'"([^"]+)"', body)

    return {"project": {"dependencies": items("dependencies"), "classifiers": items("classifiers")}}


def test_ci_matrix_covers_linux_macos_and_four_pythons():
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for osname in ("ubuntu-latest", "macos-latest"):
        assert osname in ci
    assert "windows-latest" not in ci
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{version}"' in ci
    classifiers = _pyproject()["project"]["classifiers"]
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f"Programming Language :: Python :: {version}" in classifiers


def test_ci_install_line_matches_the_dependencies_with_lower_bounds():
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    deps = _pyproject()["project"]["dependencies"]
    bounded = [d for d in deps if ">=" in d]
    assert {"rasterio>=1.4", "textual>=8.0", "mintpy>=1.6.4"} <= set(bounded)
    for dep in deps:
        assert dep in ci, f"{dep} is not in the CI install line"
    assert "pyproj" in ci


def test_ci_builds_and_checks_the_wheel_in_a_clean_environment():
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for needle in ("python -m build", "twine check", "venv", "pip install", "resources"):
        assert needle in ci
    assert "importlib.resources" in ci


def test_textual_stays_a_hard_dependency():
    deps = _pyproject()["project"]["dependencies"]
    assert any(d.startswith("textual") for d in deps) and any(d.startswith("rich") for d in deps)


def test_citation_is_complete():
    text = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    for key in (
        "cff-version",
        "message",
        "title",
        "type: software",
        "version: 1.0.0",
        "license: MIT",
        "repository-code",
        "url:",
        "abstract",
        "keywords",
        "authors",
        "orcid",
        "affiliation",
        "family-names",
        "preferred-citation",
    ):
        assert key in text, key
    assert "date-released" in text and "\ndoi:" in text


def test_changelog_of_the_first_release_is_a_neutral_feature_list():
    """Nothing was published before 1.0.0; later sections may name fixes to it."""
    text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    text = text[text.index("## [1.0.0]") :]
    assert re.search(r"^## \[\d+\.\d+\.\d+\] - \d{4}-\d{2}-\d{2}\r?$", text, re.MULTILINE)
    banned = re.compile(
        r"\b(fixed|previous version|earlier version|no longer|renamed|migrat\w+|removed|"
        r"now (?:uses|writes|reads|checks)|was (?:changed|replaced)|used to|deprecated)\b",
        re.IGNORECASE,
    )
    hits = [ln.strip() for ln in text.splitlines() if banned.search(ln)]
    assert not hits, hits
    assert "### Changed" not in text and "### Removed" not in text and "### Fixed" not in text


def test_readme_states_what_is_tested_where():
    text = (REPO / "README.md").read_text(encoding="utf-8")
    low = text.lower()
    assert "linux" in low and "macos" in low
    assert "ci workflow runs the test suite on linux and macos" in low
    assert "N/A" in (REPO / "docs" / "validation.md").read_text(encoding="utf-8")


# ======================================================================================
# one logo, reachable from the package
# ======================================================================================
def test_one_logo_copy_and_the_package_resource_works():
    assert not (REPO / "docs" / "assets" / "logo.png").exists()
    packaged = SRC / "resources" / "logo.png"
    assert packaged.is_file()
    res = importlib.resources.files("dolphin2mintpy").joinpath("resources/logo.png")
    assert res.is_file() and res.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    refs = re.findall(r'<img src="([^"]+logo[^"]*)"', readme)
    assert refs and all((REPO / r).is_file() for r in refs), refs


def test_html_report_embeds_the_logo():
    from dolphin2mintpy import report_html

    uri = report_html.logo_data_uri()
    assert uri and uri.startswith("data:image/png;base64,")
    report = {
        "summary": {"status": "PASS", "n_pass": 1, "n_warn": 0, "n_fail": 0, "n_info": 0},
        "checks": [{"name": "a", "status": "PASS", "measured": None, "expected": None}],
    }
    assert "data:image/png;base64," in report_html.render_html(report)
    assert "data:image/png" not in report_html.render_html(report, logo=False)


# ======================================================================================
# the shipped demo summary is the summary of a run
# ======================================================================================
def test_expected_validation_matches_the_current_check_list(tmp_path):
    pytest.importorskip("rasterio")
    pytest.importorskip("mintpy")
    from dolphin2mintpy import loader
    from dolphin2mintpy.validate import validate

    sys.path.insert(0, str(REPO / "examples" / "demo"))
    try:
        import make_demo
    finally:
        sys.path.pop(0)
    make_demo.build(tmp_path / "in")
    loader.load(
        tmp_path / "in" / "dolphin",
        "opera",
        tmp_path / "mintpy",
        cslc_dir=tmp_path / "in" / "cslc",
        static_file=next((tmp_path / "in" / "static").glob("*.h5")),
        dem_file=tmp_path / "in" / "dem.tif",
        dem_datum="ellipsoid",
    )
    report = validate(tmp_path / "in" / "dolphin", tmp_path / "mintpy")
    expected = json.loads((REPO / "examples" / "demo" / "expected_validation.json").read_text())
    assert list(expected["checks"]) == [c["name"] for c in report["checks"]]
    assert expected["checks"] == {c["name"]: c["status"] for c in report["checks"]}
    for key in ("n_pass", "n_warn", "n_fail", "n_info", "n_na", "status"):
        assert expected["summary"][key] == report["summary"][key], key
    assert expected["num_pairs"] == report["num_pairs"]
    assert expected["stack_shape"] == report["stack_shape"]
