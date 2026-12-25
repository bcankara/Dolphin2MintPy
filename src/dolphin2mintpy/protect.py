"""Protection of input locations: output paths may not overlap what was read.

A directory input is protected as a whole: an output may neither lie inside it nor contain it.
A file input is protected as the file only: an output may not be that file, and an output
directory may not contain it. A file kept next to the output (for example a DEM in the project
root while the output is ``./mintpy``) is therefore allowed. Symbolic links are resolved
before comparing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# command-line option of every input that load reads, and whether it names a file
FILE_OPTIONS = ("--meta-file", "--static", "--dem")
LOAD_OPTIONS = {
    "dolphin_dir": "--dolphin-dir",
    "isce_dir": "--isce-dir",
    "meta_file": "--meta-file",
    "geom_dir": "--geom-dir",
    "baseline_dir": "--baseline-dir",
    "cslc_dir": "--cslc-dir",
    "static_file": "--static",
    "dem_file": "--dem",
}


def expand(path, *, absolute: bool = False) -> str | None:
    """``path`` with a leading ``~`` replaced by the home directory; None stays None.

    Public functions apply it once on entry, so that a path is checked and used in one form.
    With ``absolute`` it is also made absolute, without resolving symbolic links, for a path
    that is stored and opened again from another directory.
    """
    if path is None:
        return None
    path = os.path.expanduser(os.fspath(path))
    return os.path.abspath(path) if absolute else path


def resolve(path) -> Path:
    """Absolute path with symbolic links resolved (the path need not exist)."""
    return Path(os.path.abspath(os.path.expanduser(str(path)))).resolve()


def _within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def split_inputs(inputs: dict) -> tuple[list, list]:
    """Split ``{option: path}`` into ``(dirs, files)`` lists of ``(option, path)``."""
    dirs, files = [], []
    for opt, value in inputs.items():
        if value is None:
            continue
        # --static also takes a directory (one STATIC file per burst)
        is_file = opt in FILE_OPTIONS and not (opt == "--static" and resolve(value).is_dir())
        (files if is_file else dirs).append((opt, value))
    return dirs, files


def check_not_input(target, option: str, inputs: dict, *, target_is_dir: bool = True) -> None:
    """Raise ``ValueError`` if ``target`` overlaps an input.

    Parameters
    ----------
    target : str or Path
        Output directory (``target_is_dir``) or output file.
    option : str
        Option name used in the message, for example ``--out``.
    inputs : dict
        ``{option: path}`` of the inputs, for example ``{"--dolphin-dir": "/data/work"}``.
    """
    t = resolve(target)
    dirs, files = split_inputs(inputs)
    for opt, p in dirs:
        d = resolve(p)
        if t == d:
            raise ValueError(f"{option} {t} is the {opt} input directory")
        if _within(t, d):
            raise ValueError(f"{option} {t} is inside the {opt} input {d}")
        if target_is_dir and _within(d, t):
            raise ValueError(
                f"{option} {t} contains the {opt} input {d}; "
                "choose an output directory that is separate from every input"
            )
    for opt, p in files:
        f = resolve(p)
        if t == f:
            raise ValueError(f"{option} {t} is the {opt} input file")
        if target_is_dir and _within(f, t):
            raise ValueError(
                f"{option} {t} contains the {opt} input file {f}; "
                "choose an output directory that does not contain it"
            )


def recorded_inputs(mintpy_dir) -> dict:
    """``{option: path}`` of the inputs recorded in ``<mintpy_dir>/metadata_manifest.json``.

    Empty if there is no readable manifest. Manifests written without the ``inputs`` record
    give only the Dolphin directory.
    """
    path = Path(mintpy_dir) / "metadata_manifest.json"
    try:
        loader = json.loads(path.read_text(encoding="utf-8"))["extras"]["loader"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if not isinstance(loader, dict):
        return {}
    inputs = loader.get("inputs")
    if isinstance(inputs, dict):
        return {str(k): str(v) for k, v in inputs.items() if v}
    if loader.get("dolphin_dir"):
        return {"--dolphin-dir": str(loader["dolphin_dir"])}
    return {}


def report_inputs(dolphin_dir, mintpy_dir) -> dict:
    """``{option: path}`` that a validation report may not overwrite.

    The Dolphin directory, the inputs recorded in the manifest and MintPy's ``inputs/``.
    """
    inputs = {"--dolphin-dir": dolphin_dir, **recorded_inputs(mintpy_dir)}
    inputs["MintPy inputs/"] = str(Path(mintpy_dir) / "inputs")
    return inputs
