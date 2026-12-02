"""Find Dolphin runs below a directory, with a hard bound on the work done.

A folder is a Dolphin run when it holds ``dolphin_config.yaml``; that is the file every other
part of dolphin2mintpy needs. The scan is breadth first (shallow runs come first), skips hidden
folders and folders that are known to be large and unrelated, does not look inside a run, gives
up on a folder with more than ``max_entries`` entries, and stops after ``time_limit`` seconds.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_NAME = "dolphin_config.yaml"
SKIP_NAMES = frozenset(
    {"node_modules", "__pycache__", "site-packages", "proc", "sys", "dev", "venv", "envs", "pkgs"}
)

__all__ = ["CONFIG_NAME", "Discovery", "find_runs", "is_dolphin_run", "is_mintpy_output"]


def is_dolphin_run(path) -> bool:
    """True when ``path`` is a directory that holds ``dolphin_config.yaml``."""
    try:
        return (Path(path) / CONFIG_NAME).is_file()
    except OSError:
        return False


def is_mintpy_output(path) -> bool:
    """True when ``path`` looks like a MintPy output of dolphin2mintpy.

    That is a folder with an ``inputs/`` sub-folder or a ``metadata_manifest.json``.
    """
    try:
        base = Path(path)
        return (base / "inputs").is_dir() or (base / "metadata_manifest.json").is_file()
    except OSError:
        return False


@dataclass
class Discovery:
    """Result of :func:`find_runs`."""

    root: Path
    runs: list[Path] = field(default_factory=list)
    folders_seen: int = 0
    stopped_early: bool = False  # the time limit was reached
    skipped_large: int = 0  # folders not entered because they hold too many entries


def find_runs(
    root,
    *,
    max_depth: int = 3,
    time_limit: float = 2.0,
    max_entries: int = 2000,
    clock=time.monotonic,
) -> Discovery:
    """Dolphin runs in ``root`` and in its subfolders down to ``max_depth`` levels."""
    base = Path(root)
    result = Discovery(root=base)
    deadline = clock() + time_limit
    level = [base]
    for depth in range(max_depth + 1):
        following: list[Path] = []
        for folder in level:
            if clock() > deadline:
                result.stopped_early = True
                return result
            result.folders_seen += 1
            if is_dolphin_run(folder):
                result.runs.append(folder)
                continue  # the inside of a run is not searched
            if depth == max_depth:
                continue
            try:
                with os.scandir(folder) as it:
                    entries = []
                    for entry in it:
                        entries.append(entry)
                        if len(entries) > max_entries:
                            break
            except OSError:
                continue
            if len(entries) > max_entries:
                result.skipped_large += 1
                continue
            for entry in sorted(entries, key=lambda e: e.name):
                if entry.name.startswith(".") or entry.name in SKIP_NAMES:
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        following.append(Path(entry.path))
                except OSError:
                    continue
        level = following
        if not level:
            break
    return result
