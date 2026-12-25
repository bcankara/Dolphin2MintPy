"""Run file: a YAML description of one ``load`` (and the ``validate`` that follows).

The file mirrors the arguments of :func:`dolphin2mintpy.loader.load` and
:func:`dolphin2mintpy.validate.validate`::

    dolphin_dir: /data/dolphin
    source: isce2            # where the radar geometry and orbit metadata come from
    out: /data/mintpy
    overwrite: false
    zeroed: auto
    ncorrlooks:              # empty: derived from the Dolphin half_window
    isce2:                   # only the section of the chosen source
      isce_dir: /data/isce_stack
    validate:
      sample_pairs:
      strict: false

``dolphin2mintpy init`` writes such a file, ``dolphin2mintpy load run.yaml`` runs it, and any
command-line option overrides the value in the file. A relative path in the file is relative to
the directory of the file (a relative path on the command line is relative to the working
directory). :func:`read_run_file` returns a flat dict that uses the command-line argument names.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from dolphin2mintpy.constants import OutputsExistError
from dolphin2mintpy.detect import DATUMS, ISCE2, OPERA, ZEROED_MODES, preflight
from dolphin2mintpy.offsets import parse_offset
from dolphin2mintpy.protect import expand

__all__ = [
    "LOAD_KEYS",
    "SOURCES",
    "build_settings",
    "check_load_settings",
    "load_kwargs",
    "read_run_file",
    "render_run_file",
    "write_run_file",
]

SOURCES = (ISCE2, OPERA)

#: top-level scalar keys of the file
_TOP = ("dolphin_dir", "source", "out", "overwrite", "zeroed", "ncorrlooks", "allow_untested")
#: section name -> keys. The names are the argument names of the command line.
_SECTIONS = {
    ISCE2: ("isce_dir", "meta_file", "geom_dir", "baseline_dir", "src_offset"),
    OPERA: ("cslc_dir", "static", "dem", "dem_datum", "allow_partial_dem", "dem_georef_fix"),
    "validate": ("sample_pairs", "strict"),
}
_PATH_KEYS = (
    "dolphin_dir",
    "out",
    "isce_dir",
    "meta_file",
    "geom_dir",
    "baseline_dir",
    "cslc_dir",
    "static",
    "dem",
)
#: every key a settings dict may hold
LOAD_KEYS = (*_TOP, *_SECTIONS[ISCE2], *_SECTIONS[OPERA])
ALL_KEYS = (*LOAD_KEYS, *_SECTIONS["validate"])

_REQUIRED = {
    ISCE2: {"--isce-dir": "isce_dir"},
    OPERA: {"--cslc-dir": "cslc_dir", "--static": "static", "--dem": "dem"},
}
_FOREIGN = {
    ISCE2: {"--cslc-dir": "cslc_dir", "--static": "static", "--dem": "dem",
            "--allow-partial-dem": "allow_partial_dem"},
    OPERA: {"--isce-dir": "isce_dir", "--meta-file": "meta_file", "--geom-dir": "geom_dir",
            "--baseline-dir": "baseline_dir", "--src-offset": "src_offset"},
}  # fmt: skip


# --------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------
def _fail(where: str, message: str):
    raise ValueError(f"{where}: {message}")


def _check_type(where: str, key: str, value):
    """Validate one value; returns it in its final form (offset as ``(x0, y0)``)."""
    if value is None:
        return None
    if key in _PATH_KEYS or key == "source" or key == "zeroed" or key == "dem_datum":
        if not isinstance(value, str) or not value.strip():
            _fail(where, f"{key} must be a non-empty text, got {value!r}")
        value = value.strip()
        if key == "source" and value not in SOURCES:
            _fail(where, f"source must be one of {', '.join(SOURCES)}, got {value!r}")
        if key == "zeroed" and value not in ZEROED_MODES:
            _fail(where, f"zeroed must be one of {', '.join(ZEROED_MODES)}, got {value!r}")
        if key == "dem_datum" and value not in DATUMS:
            _fail(where, f"dem_datum must be one of {', '.join(DATUMS)}, got {value!r}")
        return value
    if key in ("overwrite", "allow_partial_dem", "dem_georef_fix", "allow_untested", "strict"):
        if not isinstance(value, bool):
            _fail(where, f"{key} must be true or false, got {value!r}")
        return value
    if key == "ncorrlooks":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _fail(where, f"ncorrlooks must be a number, got {value!r}")
        if not (math.isfinite(value) and value > 0):
            _fail(where, f"ncorrlooks must be a finite number greater than 0, got {value!r}")
        return float(value)
    if key == "sample_pairs":
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            _fail(where, f"sample_pairs must be an integer greater than 0, got {value!r}")
        return value
    if key == "src_offset":
        text = ",".join(str(v) for v in value) if isinstance(value, (list, tuple)) else value
        try:
            return parse_offset(text if isinstance(text, str) else str(text))
        except ValueError as exc:
            _fail(where, f"src_offset: {exc}")
    raise AssertionError(key)  # pragma: no cover - every key is handled above


def read_run_file(path) -> dict:
    """Read and validate a run file; return ``{argument name: value}`` for the keys it sets.

    Empty values are treated as not set. Relative paths are resolved against the directory of
    the file. Raises ``ValueError`` for an unknown key, a wrong type, or a section that does
    not belong to the chosen source; ``FileNotFoundError`` if the file is missing.
    """
    import yaml

    path = Path(path)
    where = str(path)
    if not path.is_file():
        raise FileNotFoundError(f"run file {path} not found")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{where}: not valid YAML ({exc})") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        _fail(where, "the top level must be a mapping of keys to values")
    unknown = sorted(set(data) - set(_TOP) - set(_SECTIONS), key=str)
    if unknown:
        allowed = ", ".join((*_TOP, *_SECTIONS))
        _fail(where, f"unknown key(s) {', '.join(map(str, unknown))} (allowed: {allowed})")

    flat: dict = {}
    for key in _TOP:
        value = _check_type(where, key, data.get(key))
        if value is not None:
            flat[key] = value
    for section, keys in _SECTIONS.items():
        block = data.get(section)
        if block is None:
            continue
        if not isinstance(block, dict):
            _fail(where, f"{section} must be a mapping, got {type(block).__name__}")
        bad = sorted(set(block) - set(keys), key=str)
        if bad:
            _fail(where, f"unknown key(s) {', '.join(map(str, bad))} in {section} "
                  f"(allowed: {', '.join(keys)})")  # fmt: skip
        for key in keys:
            value = _check_type(where, key, block.get(key))
            if value is not None:
                flat[key] = value

    base = path.resolve().parent
    for key in _PATH_KEYS:
        if key in flat:
            p = Path(flat[key]).expanduser()
            flat[key] = os.path.normpath(p if p.is_absolute() else base / p)

    source = flat.get("source")
    if source in SOURCES:
        other = OPERA if source == ISCE2 else ISCE2
        stray = [k for k in _SECTIONS[other] if k in flat]
        if stray:
            _fail(where, f"{', '.join(stray)} in the {other} section does not apply to "
                  f"source {source}")  # fmt: skip
    return flat


# --------------------------------------------------------------------------------------
# merging and conversion to function arguments
# --------------------------------------------------------------------------------------
def check_load_settings(settings: dict) -> str | None:
    """Rules that tie the source to its side data; returns an error text or None."""
    for key in ("dolphin_dir", "source", "out"):
        if settings.get(key) is None:
            flag = "--" + key.replace("_", "-")
            return f"{flag} is required (give it as an option or in the run file)"
    source = settings["source"]
    if source not in SOURCES:
        return f"source must be one of {', '.join(SOURCES)}, got {source!r}"
    missing = [f for f, k in _REQUIRED[source].items() if settings.get(k) is None]
    if missing:
        return f"--source {source} requires {', '.join(missing)}"
    given = [f for f, k in _FOREIGN[source].items() if settings.get(k) not in (None, False)]
    if given:
        other = OPERA if source == ISCE2 else ISCE2
        verb = "applies" if len(given) == 1 else "apply"
        return f"{', '.join(given)} only {verb} to --source {other}, not to {source}"
    if source == ISCE2 and settings.get("dem_georef_fix") is not None:
        return "--dem-georef-fix / --no-dem-georef-fix only apply to --source opera, not to isce2"
    return None


def load_kwargs(settings: dict) -> dict:
    """Keyword arguments for :func:`dolphin2mintpy.loader.load` (after ``check_load_settings``).

    Defaults: ``zeroed="auto"``, ``dem_datum="unknown"``, ``overwrite=False``,
    ``allow_partial_dem=False``, ``dem_georef_fix=True``. Options of the other source are not
    passed.
    """
    s = settings
    return {
        "dolphin_dir": s["dolphin_dir"],
        "source": s["source"],
        "out_dir": s["out"],
        "isce_dir": s.get("isce_dir"),
        "meta_file": s.get("meta_file"),
        "geom_dir": s.get("geom_dir"),
        "baseline_dir": s.get("baseline_dir"),
        "src_offset": s.get("src_offset"),
        "cslc_dir": s.get("cslc_dir"),
        "static_file": s.get("static"),
        "dem_file": s.get("dem"),
        "dem_datum": s.get("dem_datum") or "unknown",
        "allow_partial_dem": bool(s.get("allow_partial_dem")),
        "dem_georef_fix": s.get("dem_georef_fix") is not False,
        "zeroed": s.get("zeroed") or "auto",
        "ncorrlooks": s.get("ncorrlooks"),
        "overwrite": bool(s.get("overwrite")),
        "allow_untested": bool(s.get("allow_untested")),
    }


# --------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------
def _scalar(value) -> str:
    """One YAML scalar or flow list as text."""
    import yaml

    if isinstance(value, tuple):
        value = list(value)
    text = yaml.safe_dump(value, default_flow_style=True, width=10_000).rstrip()
    if text.endswith("\n..."):
        text = text[:-4].rstrip()
    return text


def _line(key: str, value, comment: str = "", indent: int = 0, hint: str = "") -> str:
    pad = " " * indent
    if value is None:
        return f"{pad}# {key}:{('  ' + hint) if hint else ''}"
    tail = f"  # {comment}" if comment else ""
    return f"{pad}{key}: {_scalar(value)}{tail}"


def render_run_file(settings: dict, *, detected: dict | None = None) -> str:
    """The run file as commented YAML text.

    ``settings`` uses the argument names (``dolphin_dir``, ``source``, ``out``, ...). Values
    that are not set appear as commented lines. ``detected`` (optional, from
    :func:`build_settings`) adds the detection note to the header.
    """
    from dolphin2mintpy import __version__

    s = settings
    source = s.get("source") or ISCE2
    lines = [
        f"# dolphin2mintpy run file (written by dolphin2mintpy {__version__}).",
        "# Run it with:  dolphin2mintpy load THIS_FILE   (options on the command line override it)",
        "# Check it with: dolphin2mintpy validate THIS_FILE",
        "# Relative paths in this file are relative to the directory of this file.",
        "#",
        "# The input is always a Dolphin run. 'source' only says where the radar geometry and",
        "# orbit metadata come from, because Dolphin does not store them.",
    ]
    if detected and detected.get("source_reason"):
        lines.append(f"# Detected from dolphin_config.yaml: {detected['source_reason']}.")
    lines += [
        "",
        "# Dolphin work directory (contains dolphin_config.yaml, unwrapped/, interferograms/).",
        _line("dolphin_dir", s.get("dolphin_dir")),
        "# isce2: ISCE2 topsStack (radar geometry).  opera: OPERA CSLC-S1 + STATIC + DEM (UTM).",
        _line("source", source),
        "# MintPy work directory; inputs/ and metadata_manifest.json are written here.",
        _line("out", s.get("out")),
        "# Replace existing outputs once the new ones are complete.",
        _line("overwrite", bool(s.get("overwrite"))),
        "# How *.zeroed.tif products are used: auto, prefer or ignore.",
        _line("zeroed", s.get("zeroed") or "auto"),
        "# Override the NCORRLOOKS derived from the Dolphin half_window (recorded as 'user').",
        _line("ncorrlooks", s.get("ncorrlooks"), hint="(unset: derived)"),
        "",
    ]
    if source == ISCE2:
        lines += [
            "isce2:",
            "  # topsStack root directory (contains reference/, merged/, baselines/).",
            _line("isce_dir", s.get("isce_dir"), indent=2),
            "  # Reference XML; default reference/IW*.xml.",
            _line("meta_file", s.get("meta_file"), indent=2, hint="(unset: default)"),
            "  # Default merged/geom_reference.",
            _line("geom_dir", s.get("geom_dir"), indent=2, hint="(unset: default)"),
            "  # Default merged/baselines or baselines.",
            _line("baseline_dir", s.get("baseline_dir"), indent=2, hint="(unset: default)"),
            "  # Crop offset of the Dolphin input in full-resolution pixels, [x0, y0].",
            _line("src_offset", s.get("src_offset"), indent=2, hint="(unset: detected)"),
        ]
    else:
        lines += [
            "opera:",
            "  # Directory with the OPERA CSLC-S1 .h5 files.",
            _line("cslc_dir", s.get("cslc_dir"), indent=2),
            "  # OPERA CSLC-S1-STATIC .h5 file, or a directory with one per burst.",
            _line("static", s.get("static"), indent=2),
            "  # DEM raster (height layer). Not stored by Dolphin; give it explicitly.",
            _line("dem", s.get("dem"), indent=2),
            "  # Vertical datum of the DEM: ellipsoid, geoid or unknown (recorded, not applied).",
            _line("dem_datum", s.get("dem_datum") or "unknown", indent=2),
            "  # Continue when the DEM leaves more than 5 % of the valid grid without height.",
            _line("allow_partial_dem", bool(s.get("allow_partial_dem")), indent=2),
            "  # Correct the half-pixel shift of an ISCE2 .vrt DEM when its .xml/.hdr shows it.",
            _line("dem_georef_fix", s.get("dem_georef_fix"), indent=2, hint="(unset: true)"),
        ]
    lines += [
        "",
        "validate:",
        "  # Run the pixel checks on N evenly spaced pairs only (unset: all pairs).",
        _line("sample_pairs", s.get("sample_pairs"), indent=2, hint="(unset: all pairs)"),
        "  # Exit with status 1 also when a check is WARN (unset: only on FAIL).",
        _line("strict", s.get("strict"), indent=2, hint="(unset: false)"),
        "",
    ]
    return "\n".join(lines)


def write_run_file(path, settings: dict, *, overwrite: bool = False, detected=None) -> Path:
    """Write ``settings`` as a run file; refuse to replace a file without ``overwrite``."""
    path = Path(expand(path))
    if path.exists() and not overwrite:
        raise OutputsExistError(f"{path} already exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_run_file(settings, detected=detected), encoding="utf-8")
    return path


def build_settings(dolphin_dir, out_dir=None, *, source: str | None = None) -> tuple[dict, dict]:
    """Settings for ``init``: detected source and side-data paths for a Dolphin directory.

    Returns ``(settings, preflight result)``. ``source`` overrides the detection; the side-data
    suggestions are those of the detected source only. ``out_dir`` defaults to ``mintpy`` next
    to the Dolphin directory. Raises ``ValueError`` when the directory is not a Dolphin run or
    no source can be determined and none is given.
    """
    from dolphin2mintpy.detect import suggest_fields
    from dolphin2mintpy.dolphin_io import read_dolphin_config

    work = Path(expand(dolphin_dir))
    out_dir = expand(out_dir)
    if not work.is_dir():
        raise ValueError(f"--dolphin-dir {work.resolve()} is not a directory")
    pre = preflight(work)
    cfg = read_dolphin_config(work)  # FileNotFoundError when it is not a Dolphin directory
    chosen = source or pre["source"]
    if chosen is None:
        raise ValueError(
            f"cannot detect the input type ({pre['source_reason']}); pass --source isce2 or opera"
        )
    suggestions = pre["suggestions"]
    if chosen != pre["source"]:
        suggestions = suggest_fields(chosen, cfg["cslc_file_list"], work)
    work_abs = work.resolve()
    settings = {
        "dolphin_dir": str(work_abs),
        "source": chosen,
        "out": str(Path(out_dir).resolve() if out_dir else work_abs.parent / "mintpy"),
        "overwrite": False,
        "zeroed": "auto",
        **suggestions,
    }
    return settings, pre
