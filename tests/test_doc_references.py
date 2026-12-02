"""Every file that README.md, docs/*.md and examples/** point to must exist in the repository.

The test reads the documents and fails when a relative link, an image, a path that starts with a
repository directory, or a file name of this package is missing. Names of files that a run
creates or that belong to MintPy or Dolphin are not checked; they are listed below.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "dolphin2mintpy"
REPO_DIRS = ("src", "tests", "docs", "examples", ".github")

#: File names that appear in the documents and are created by a run, are inputs of the user, or
#: belong to MintPy. They do not exist in the repository by design.
PLACEHOLDER_NAMES = {
    "run.yaml",  # written by `init` or the interface
    "dolphin_config.yaml",  # in the user's Dolphin work directory
    "smallbaselineApp.cfg",  # written by `mintpy-config`
}


def _mintpy_file_names():
    """Names of the files of the installed MintPy, or None when MintPy is not installed.

    docs/metadata_sources.md names the MintPy files that read each attribute; they are checked
    against the installed package instead of being listed here.
    """
    import importlib.util

    spec = importlib.util.find_spec("mintpy")
    if spec is None or not spec.submodule_search_locations:
        return None
    return {p.name for loc in spec.submodule_search_locations for p in Path(loc).rglob("*.py")}


MINTPY_FILES = _mintpy_file_names()
#: Path prefixes of MintPy source files cited in docs/metadata_sources.md (not in this repository).
EXTERNAL_PREFIXES = ("utils/", "objects/", "mintpy/", "simulation/", "site-packages/")
#: Extensions of data files made or supplied at run time; never checked.
DATA_EXTENSIONS = {".h5", ".tif", ".json", ".html", ".xml", ".vrt", ".txt", ".full"}
CHECKED_EXTENSIONS = {
    ".md",
    ".py",
    ".sh",
    ".svg",
    ".png",
    ".jpg",
    ".cff",
    ".toml",
    ".yml",
    ".yaml",
    ".cfg",
}


def documents():
    files = [ROOT / "README.md", ROOT / "CONTRIBUTING.md"]
    files += sorted((ROOT / "docs").glob("*.md"))
    files += sorted(
        p for p in (ROOT / "examples").rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    return [f for f in files if f.exists() and f.suffix in {".md", ".yaml", ".cfg", ".sh", ".py"}]


def _repo_has_name(name):
    return any(
        p.name == name
        for base in (ROOT,) + tuple(ROOT / d for d in REPO_DIRS)
        for p in base.rglob(name)
        if "__pycache__" not in p.parts
    )


def _strip_location(token):
    """``orbit.py:296-297`` -> ``orbit.py``."""
    return re.sub(r":\d+(-\d+)?$", "", token)


def find_problems(path: Path, text: str, root: Path = ROOT) -> list[str]:
    """Missing files named in one document; each entry says what and where."""
    problems = []
    where = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name

    def missing(kind, name):
        problems.append(f"{where}: {kind} {name!r} does not exist")

    # relative links and images (Markdown and <img src>)
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'<img[^>]*\ssrc="([^"]+)"', text)
    for target in targets:
        if re.match(r"[a-z]+:", target):
            continue  # http(s):, mailto:
        file_part, _, fragment = target.partition("#")
        if not file_part:
            if fragment and not _heading_exists(text, fragment):
                missing("anchor", "#" + fragment)
            continue
        resolved = (path.parent / file_part).resolve()
        if not resolved.exists():
            missing("link", target)
        elif (
            fragment
            and resolved.suffix == ".md"
            and not _heading_exists(resolved.read_text("utf-8"), fragment)
        ):
            missing("anchor", target)

    # paths that start with a repository directory, anywhere in the text
    for match in re.finditer(
        r"(?<![\w/.~-])((?:src|tests|docs|examples|\.github)/[\w./{}-]+)", text
    ):
        token = _strip_location(match.group(1).rstrip(".,;:"))
        if "{" in token or token.endswith("/") and (root / token).is_dir():
            continue
        if not (root / token).exists():
            missing("path", token)

    # backticked names: package modules, bare file names and shell-relative files
    for span in re.findall(r"`([^`\n]+)`", text):
        for raw in span.split():
            token = _strip_location(raw.strip(",;:()"))
            suffix = Path(token).suffix
            if suffix in DATA_EXTENSIONS or suffix not in CHECKED_EXTENSIONS:
                continue
            if any(c in token for c in "*<>{}$") or token.startswith(("-", "/", "http")):
                continue
            if token in PLACEHOLDER_NAMES or token.startswith(EXTERNAL_PREFIXES):
                continue
            if token.startswith(tuple(d + "/" for d in REPO_DIRS)):
                continue  # checked above
            name = token[2:] if token.startswith("./") else token
            if "/" in name:
                found = (root / name).exists() or (root / "src" / "dolphin2mintpy" / name).exists()
            else:
                found = _repo_has_name(name) if root == ROOT else any(root.rglob(name))
            if not found and suffix == ".py" and "/" not in name:
                found = MINTPY_FILES is None or name in MINTPY_FILES
            if not found:
                missing("file", token)

    # shell scripts: $HERE/<file> is next to the script
    if path.suffix == ".sh":
        for name in re.findall(r"\$\{?HERE\}?/([\w.-]+)", text):
            if not (path.parent / name).exists():
                missing("script file", name)
    return problems


def _heading_exists(markdown, fragment):
    """GitHub-style anchor of any heading of ``markdown``."""
    for line in markdown.splitlines():
        m = re.match(r"#{1,6}\s+(.*)", line)
        if m:
            slug = re.sub(r"[^\w\- ]", "", m.group(1).strip().lower()).replace(" ", "-")
            if slug == fragment:
                return True
    return False


@pytest.mark.parametrize("doc", documents(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_file_named_in_the_document_exists(doc):
    problems = find_problems(doc, doc.read_text(encoding="utf-8"))
    assert not problems, "\n".join(problems)


def test_the_checker_reports_missing_files(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "there.md").write_text("x")
    doc = tmp_path / "README.md"
    text = (
        "[ok](docs/there.md) [gone](docs/gone.md) ![img](docs/assets/none.svg)\n"
        "`examples/missing.yaml` and `run.yaml` and `absent_module.py`\n"
    )
    problems = find_problems(doc, text, root=tmp_path)
    joined = "\n".join(problems)
    assert "docs/gone.md" in joined and "docs/assets/none.svg" in joined
    assert "examples/missing.yaml" in joined and "absent_module.py" in joined
    assert "there.md" not in joined and "run.yaml'" not in joined
