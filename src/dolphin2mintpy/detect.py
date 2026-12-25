"""Detection of the input type and of side-data paths from a Dolphin work directory.

Shared by ``dolphin2mintpy init`` (pre-fills the run file) and the full-screen interface (pre-fills
the fields). Nothing here writes a file or runs a conversion:

* :func:`detect_source` infers ``isce2`` or ``opera`` from the inputs listed in
  ``dolphin_config.yaml``. Dolphin does not store the radar geometry or the orbit, so the type
  only says where that side data comes from.
* :func:`suggest_fields` proposes side-data paths from the input paths in the same file.
* :func:`candidates` lists files that could fill one field (for a selection prompt).
* :func:`preflight` summarises the Dolphin run (grid, pairs, dates, strides) without loading it.
* :func:`check_path` tests one path field the way the interface needs it.
"""

from __future__ import annotations

import os
from pathlib import Path

from dolphin2mintpy.dolphin_io import find_products, grid_info, read_dolphin_config
from dolphin2mintpy.offsets import parse_offset

__all__ = [
    "DATUMS",
    "FIELDS",
    "ISCE2",
    "OPERA",
    "ZEROED_MODES",
    "FieldCheck",
    "candidates",
    "check_path",
    "detect_source",
    "existing_outputs",
    "isce_defaults",
    "preflight",
    "suggest_fields",
]

ISCE2 = "isce2"
OPERA = "opera"
ZEROED_MODES = ("auto", "prefer", "ignore")
DATUMS = ("unknown", "ellipsoid", "geoid")

#: field name -> (label, kind, required, source). ``kind`` is dir / file / offset. The names
#: are the argument names of the command line and of the run file.
FIELDS: dict[str, tuple[str, str, bool, str]] = {
    "isce_dir": ("ISCE2 stack directory", "dir", True, ISCE2),
    "meta_file": ("Reference XML", "file", False, ISCE2),
    "geom_dir": ("Geometry directory", "dir", False, ISCE2),
    "baseline_dir": ("Baseline directory", "dir", False, ISCE2),
    "src_offset": ("Crop offset x0,y0", "offset", False, ISCE2),
    "cslc_dir": ("CSLC-S1 directory", "dir", True, OPERA),
    "static": ("CSLC-S1-STATIC file or folder", "file", True, OPERA),
    "dem": ("DEM raster", "file", True, OPERA),
}

OK, WARN, ERROR, EMPTY = "ok", "warn", "error", "empty"
_RASTER_SUFFIXES = (".tif", ".tiff", ".vrt", ".dem", ".img")


class FieldCheck:
    """Result of checking one field: ``level`` is ok / warn / error / empty."""

    def __init__(self, level: str, message: str = ""):
        self.level = level
        self.message = message

    @property
    def blocking(self) -> bool:
        return self.level == ERROR

    def __repr__(self) -> str:
        return f"FieldCheck({self.level!r}, {self.message!r})"


# --------------------------------------------------------------------------------------
# source detection and suggestions
# --------------------------------------------------------------------------------------
def detect_source(cfg: dict) -> tuple[str | None, str]:
    """Infer ``isce2`` / ``opera`` from a :func:`read_dolphin_config` result.

    OPERA inputs are ``.h5`` files read through a ``subdataset``; ISCE2 inputs are
    ``*.slc.full.vrt``. Returns ``(source or None, reason)``.
    """
    files = [str(f) for f in cfg.get("cslc_file_list") or []]
    if not files:
        return None, "cslc_file_list is empty"
    h5 = [f for f in files if f.lower().endswith((".h5", ".hdf5"))]
    vrt = [f for f in files if f.endswith(".slc.full.vrt")]
    if h5 and not vrt:
        if cfg.get("subdataset"):
            return OPERA, f"{len(h5)} .h5 inputs, subdataset {cfg['subdataset']}"
        return OPERA, f"{len(h5)} .h5 inputs (no subdataset in the config)"
    if vrt and not h5:
        return ISCE2, f"{len(vrt)} .slc.full.vrt inputs"
    return None, "cslc_file_list mixes input types or has an unknown extension"


def _common_parent(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    parents = {p.parent for p in paths}
    return parents.pop() if len(parents) == 1 else None


def _visible(paths):
    """``paths`` without the names starting with a dot (macOS keeps ``._*`` files)."""
    return (p for p in paths if not p.name.startswith("."))


def _single(paths) -> Path | None:
    paths = sorted(_visible(paths))
    return paths[0] if len(paths) == 1 else None


def isce_defaults(isce_dir) -> dict[str, str]:
    """Default side-data locations inside a topsStack root (existing paths only).

    ``geom_dir`` is ``merged/geom_reference``, ``baseline_dir`` is ``merged/baselines`` or
    ``baselines`` (the one that holds ``*/*.txt`` pair files; the first existing otherwise),
    ``meta_file`` is the single ``reference/IW*.xml``.
    """
    root = Path(isce_dir).expanduser()
    out: dict[str, str] = {}
    geom = root / "merged" / "geom_reference"
    if geom.is_dir():
        out["geom_dir"] = str(geom)
    # same rule as the loader: merged/baselines can hold per-date sub-directories without the
    # pair *.txt files, which then live in baselines/; prefer the directory that has them
    cands = [c for c in (root / "merged" / "baselines", root / "baselines") if c.is_dir()]
    with_files = [c for c in cands if any(_visible(c.glob("*/*.txt")))]
    if with_files or cands:
        out["baseline_dir"] = str((with_files or cands)[0])
    xml = _single((root / "reference").glob("IW*.xml"))
    if xml is not None:
        out["meta_file"] = str(xml)
    return out


def _absolute(entry, work_dir) -> Path:
    """An entry of ``cslc_file_list`` as an absolute path.

    A relative entry is taken from the Dolphin work directory if the file is there, otherwise
    from the current directory.
    """
    path = Path(entry).expanduser()
    if not path.is_absolute() and work_dir is not None and (Path(work_dir) / path).exists():
        path = Path(work_dir) / path
    return Path(os.path.abspath(path))


def suggest_fields(source: str, cslc_file_list: list[str], work_dir=None) -> dict[str, str]:
    """Propose field values from the ``cslc_file_list`` paths (existing paths only, absolute).

    ISCE2: ``<isce>/merged/SLC/<date>/<date>.slc.full.vrt`` gives ``isce_dir`` and, when
    present, the default geometry, baseline and reference XML. OPERA: the common parent of
    the ``.h5`` files is ``cslc_dir``; a single ``*static*.h5`` next to it is ``static``, or the
    directory that holds several. The DEM cannot be inferred and is never suggested.
    """
    files = [_absolute(f, work_dir) for f in cslc_file_list]
    out: dict[str, str] = {}
    if source == ISCE2:
        roots = {
            f.parents[3]
            for f in files
            if len(f.parents) > 3 and f.parents[1].name == "SLC" and f.parents[2].name == "merged"
        }
        if len(roots) == 1:
            root = roots.pop()
            if root.is_dir():
                out["isce_dir"] = str(root)
                out.update(isce_defaults(root))
    elif source == OPERA:
        cslc_dir = _common_parent(files)
        if cslc_dir is not None and cslc_dir.is_dir():
            out["cslc_dir"] = str(cslc_dir)
            for where in (cslc_dir, cslc_dir.parent / "static", cslc_dir / "static"):
                if where.is_dir():
                    found = [p for p in _visible(where.glob("*.h5")) if "static" in p.name.lower()]
                    if found:
                        # several bursts: the directory with one STATIC file per burst
                        out["static"] = str(found[0] if len(found) == 1 else where)
                        break
    return out


def expected_fields(source: str, cslc_file_list: list[str]) -> dict[str, str]:
    """Where the run read its inputs from, as written in the config (the paths need not exist).

    ISCE2: ``isce_dir`` from ``<isce>/merged/SLC/<date>/<date>.slc.full.vrt``. OPERA: the common
    parent of the ``.h5`` files is ``cslc_dir``. Used to say what is missing when a folder was
    moved or deleted after the run.
    """
    files = [Path(f) for f in cslc_file_list]
    out: dict[str, str] = {}
    if source == ISCE2:
        roots = {
            f.parents[3]
            for f in files
            if len(f.parents) > 3 and f.parents[1].name == "SLC" and f.parents[2].name == "merged"
        }
        if len(roots) == 1:
            out["isce_dir"] = str(roots.pop())
    elif source == OPERA:
        cslc_dir = _common_parent(files)
        if cslc_dir is not None:
            out["cslc_dir"] = str(cslc_dir)
    return out


_DEM_SUFFIXES = (".tif", ".tiff", ".vrt", ".dem", ".xml")


def _dem_candidate(p: Path) -> bool:
    """A file the DEM field can take: GeoTIFF, VRT, ISCE ``.dem`` or ISCE image ``.xml``.

    An ``.xml`` counts only when the data file (or its ``.vrt``) is next to it and it is not a
    GDAL ``.aux.xml``.
    """
    suffix = p.suffix.lower()
    if not p.is_file() or suffix not in _DEM_SUFFIXES:
        return False
    if suffix == ".xml":
        if p.name.lower().endswith(".aux.xml"):
            return False
        base = p.with_suffix("")
        return base.is_file() or Path(f"{base}.vrt").is_file()
    return True


def candidates(field: str, context: dict[str, str] | None = None, limit: int = 12) -> list[str]:
    """Existing files that could fill ``field``, nearest first (empty when nothing is found).

    ``context`` holds values already chosen: ``isce_dir`` (for ``meta_file``), ``cslc_dir``
    and ``dolphin_dir`` (for ``static`` and ``dem``). Only the immediate contents of a few
    well-known directories are listed; no tree is walked.
    """
    ctx = {k: v for k, v in (context or {}).items() if v}
    found: list[Path] = []
    if field == "meta_file" and ctx.get("isce_dir"):
        found = sorted((Path(ctx["isce_dir"]) / "reference").glob("IW*.xml"))
    elif field == "static" and ctx.get("cslc_dir"):
        cslc = Path(ctx["cslc_dir"])
        for where in (cslc, cslc.parent / "static", cslc / "static"):
            if where.is_dir():
                found += sorted(
                    p for p in _visible(where.glob("*.h5")) if "static" in p.name.lower()
                )
    elif field == "dem":
        roots = []
        for key in ("cslc_dir", "dolphin_dir"):
            if ctx.get(key):
                base = Path(ctx[key])
                roots += [base.parent / "dem", base.parent, base / "dem"]
        roots.append(Path.cwd())
        for where in roots:
            if where.is_dir():
                found += sorted(p for p in _visible(where.iterdir()) if _dem_candidate(p))
    seen, out = set(), []
    for p in found:
        s = str(p)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:limit]


def existing_outputs(out_dir) -> list[Path]:
    """Outputs of an earlier load in ``out_dir``."""
    out = Path(out_dir)
    names = [
        out / "inputs" / "ifgramStack.h5",
        out / "inputs" / "geometryRadar.h5",
        out / "inputs" / "geometryGeo.h5",
        out / "metadata_manifest.json",
    ]
    return [p for p in names if p.exists()]


# --------------------------------------------------------------------------------------
# preflight
# --------------------------------------------------------------------------------------
def _fmt_date(d: str) -> str:
    return f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d


def preflight(dolphin_dir, zeroed: str = "auto") -> dict:
    """Read-only summary of a Dolphin work directory.

    Returns a dict with ``ok`` (bool), ``error`` (text when not ok), ``hint`` (text for the
    empty state), ``source``, ``source_reason``, ``suggestions``, ``expected`` and ``rows`` (a
    list of ``(label, value)`` pairs: strides, grid, pairs, dates, half window, network). Partial
    information is returned when a later step fails, so that the config can still be shown.
    """
    result: dict = {
        "ok": False,
        "error": "",
        "hint": "",
        "source": None,
        "source_reason": "",
        "suggestions": {},
        "expected": {},
        "rows": [],
    }
    work = Path(str(dolphin_dir)) if dolphin_dir else None
    if work is None or not str(dolphin_dir).strip():
        result["hint"] = "Select a Dolphin work directory"  # empty state, not an error
        return result
    if not work.is_dir():
        result["error"] = "Not a directory"
        return result
    try:
        cfg = read_dolphin_config(work)
    except FileNotFoundError:
        result["error"] = "dolphin_config.yaml not found in this directory"
        return result
    except Exception as exc:  # noqa: BLE001 - shown to the user
        result["error"] = f"Cannot read dolphin_config.yaml: {exc}"
        return result

    source, reason = detect_source(cfg)
    result["source"], result["source_reason"] = source, reason
    result["suggestions"] = suggest_fields(source, cfg["cslc_file_list"], work) if source else {}
    result["expected"] = expected_fields(source, cfg["cslc_file_list"]) if source else {}
    sy, sx = cfg["strides"]
    rows = [("Strides (y, x)", f"{sy}, {sx}")]
    hw = cfg.get("half_window")
    if hw:
        rows.append(("Half window (y, x)", f"{hw[0]}, {hw[1]}"))
    net = cfg.get("network") or {}
    if net.get("network_type"):
        rows.append(("Network", str(net["network_type"])))
    if cfg.get("dolphin_version"):
        rows.append(("Dolphin", str(cfg["dolphin_version"])))
    result["rows"] = rows
    if source is None:
        result["error"] = f"Source not recognised: {reason}"
        return result

    try:
        products = find_products(work, zeroed=zeroed)
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        return result
    dates = products.dates
    rows.append(("Pairs", str(products.num_pairs)))
    if dates:
        rows.append(("Dates", f"{len(dates)}, {_fmt_date(dates[0])} to {_fmt_date(dates[-1])}"))
    if products.extras.get("zeroed_pairs"):
        rows.append(("Zeroed pairs", str(len(products.extras["zeroed_pairs"]))))
    try:
        g = grid_info(products.unw[0])
        kind = "geocoded" if g.is_geocoded else "radar"
        rows.insert(1, ("Grid (L x W)", f"{g.length} x {g.width}, {kind}"))
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"Cannot read the Dolphin grid: {exc}"
        return result
    result["ok"] = True
    return result


# --------------------------------------------------------------------------------------
# field checks
# --------------------------------------------------------------------------------------
def _is_raster(path: Path) -> bool:
    try:
        import rasterio

        with rasterio.open(path) as ds:
            return ds.count >= 1
    except ImportError:
        return path.suffix.lower() in _RASTER_SUFFIXES
    except Exception:  # noqa: BLE001 - any open failure means "not a readable raster"
        return False


def check_path(name: str, value: str) -> FieldCheck:
    """Immediate check of one input field: does it exist and is it the right kind."""
    _label, kind, required, _source = FIELDS[name]
    text = (value or "").strip()
    if not text:
        return FieldCheck(ERROR if required else EMPTY, "Required" if required else "")
    if kind == "offset":
        try:
            parse_offset(text)
        except ValueError as exc:
            return FieldCheck(ERROR, str(exc))
        return FieldCheck(OK)
    path = Path(text).expanduser()
    if kind == "dir":
        if not path.is_dir():
            return FieldCheck(ERROR, "Directory not found")
        if name == "isce_dir" and not (path / "merged").is_dir():
            return FieldCheck(WARN, "No merged/ subdirectory")
        if name == "cslc_dir" and not any(_visible(path.glob("*.h5"))):
            return FieldCheck(ERROR, "No .h5 files in this directory")
        if name == "geom_dir" and not any(path.glob("hgt.rdr*")):
            return FieldCheck(WARN, "No hgt.rdr* file found")
        return FieldCheck(OK)
    if name == "static" and path.is_dir():
        # one STATIC file per burst
        if any("static" in p.name.lower() for p in _visible(path.glob("*.h5"))):
            return FieldCheck(OK)
        return FieldCheck(ERROR, "No *STATIC*.h5 file in this directory")
    if not path.is_file():
        return FieldCheck(ERROR, "File not found")
    if name == "meta_file":
        return FieldCheck(OK) if path.suffix.lower() == ".xml" else FieldCheck(ERROR, "Not an XML")
    if name == "static":
        try:
            import h5py

            if not h5py.is_hdf5(str(path)):
                return FieldCheck(ERROR, "Not an HDF5 file")
        except ImportError:
            if path.suffix.lower() not in (".h5", ".hdf5"):
                return FieldCheck(ERROR, "Not an HDF5 file")
        if "static" not in path.name.lower():
            return FieldCheck(WARN, "Name does not contain STATIC")
        return FieldCheck(OK)
    if name == "dem":
        # the same resolution the loader uses: an ISCE .xml is read through the data file or
        # .vrt next to it
        from dolphin2mintpy.sources.dem_georef import resolve_raster

        try:
            raster = resolve_raster(path)
        except FileNotFoundError as exc:
            return FieldCheck(ERROR, str(exc))
        except ImportError:
            raster = path
        return FieldCheck(OK) if _is_raster(raster) else FieldCheck(ERROR, "Not a readable raster")
    return FieldCheck(OK)
