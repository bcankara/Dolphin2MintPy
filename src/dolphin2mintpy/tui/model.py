"""Pure helpers of the full-screen interface: settings, summary rows, output checks."""

from __future__ import annotations

import os
from pathlib import Path

from dolphin2mintpy import detect

ZEROED_CHOICES = (
    ("auto: use *.zeroed.tif only when the set is complete and current", "auto"),
    ("prefer: use *.zeroed.tif wherever unw and conncomp both exist zeroed", "prefer"),
    ("ignore: use the plain products only", "ignore"),
)
DATUM_CHOICES = (
    ("unknown: record that the datum is not known (heights are not changed)", "unknown"),
    ("ellipsoid: heights are above the WGS84 ellipsoid", "ellipsoid"),
    ("geoid: heights are above the geoid (orthometric)", "geoid"),
)
SOURCE_CHOICES = (
    ("isce2: ISCE2 topsStack", detect.ISCE2),
    ("opera: OPERA CSLC-S1", detect.OPERA),
)

#: one-line help under each side-data field
FIELD_HELP = {
    "isce_dir": "Root of the topsStack run: holds reference/, merged/ and baselines/",
    "meta_file": "Reference IW*.xml; empty: the default search is used",
    "geom_dir": "Folder with hgt.rdr, lat.rdr, lon.rdr, los.rdr; empty: default search",
    "baseline_dir": "Folder with the Bperp pair files; empty: default search",
    "cslc_dir": "Folder with the CSLC-S1 .h5 files that Dolphin read",
    "static": "The CSLC-S1-STATIC .h5 file; several bursts: the folder with one per burst",
    "dem": "Height raster used for the run (Dolphin does not store it)",
}

#: option name of each input, in the wording of the command line
INPUT_FLAGS = {
    "isce_dir": "--isce-dir",
    "meta_file": "--meta-file",
    "geom_dir": "--geom-dir",
    "baseline_dir": "--baseline-dir",
    "cslc_dir": "--cslc-dir",
    "static": "--static",
    "dem": "--dem",
}


def absolute(text) -> str:
    """Absolute path text with ``~`` expanded (the path need not exist)."""
    return str(Path(os.path.expanduser(str(text).strip())).absolute())


def fields_of(source: str) -> list[str]:
    """Side-data fields that are typed as paths (the crop offset is an option, not a path)."""
    return [
        k for k, (_l, kind, _r, src) in detect.FIELDS.items() if src == source and kind != "offset"
    ]


def output_problem(text: str, settings: dict) -> str | None:
    """Reason the output directory cannot be used, or None."""
    from dolphin2mintpy.protect import check_not_input

    if not (text or "").strip():
        return "Enter an output directory"
    inputs = {"--dolphin-dir": settings.get("dolphin_dir")}
    for key, flag in INPUT_FLAGS.items():
        if settings.get(key):
            inputs[flag] = settings[key]
    try:
        check_not_input(absolute(text), "Output directory", inputs, target_is_dir=True)
    except ValueError as exc:
        return str(exc)
    return None


def number_problem(text: str) -> str | None:
    """NCORRLOOKS must be empty or a number above zero."""
    if not (text or "").strip():
        return None
    try:
        value = float(text)
    except ValueError:
        return "Enter a number greater than 0, or leave empty"
    return None if 0 < value < float("inf") else "Enter a number greater than 0, or leave empty"


def summary_rows(s: dict) -> list[tuple[str, str]]:
    """``(label, value)`` rows describing what will be loaded."""
    rows = [("Dolphin directory", s["dolphin_dir"]), ("Input type", s["source"])]
    for key, (label, _kind, _req, src) in detect.FIELDS.items():
        if src == s["source"] and s.get(key) not in (None, ""):
            value = s[key]
            if key == "src_offset":
                value = f"{value[0]}, {value[1]}"
            rows.append((label, str(value)))
    for key, label in (("dem_datum", "DEM datum"), ("ncorrlooks", "NCORRLOOKS")):
        if s.get(key) not in (None, ""):
            rows.append((label, str(s[key])))
    if s.get("allow_partial_dem"):
        rows.append(("Allow partial DEM", "yes"))
    if s.get("dem_georef_fix") is False:
        rows.append(("DEM georeference fix", "off"))
    if s.get("sample_pairs") is not None:
        rows.append(("Validation sample", f"{s['sample_pairs']} pairs"))
    rows += [("Zeroed products", s.get("zeroed", "auto")), ("Output directory", s["out"])]
    if s.get("overwrite"):
        rows.append(("Existing outputs", "will be replaced"))
    return rows


def shorten(text: str, width: int) -> str:
    """Keep the end of a long path: ``...tail`` of at most ``width`` characters."""
    if width < 8 or len(text) <= width:
        return text
    return "..." + text[-(width - 3) :]
