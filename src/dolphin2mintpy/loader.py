"""
One-step loader: Dolphin work directory (+ ISCE2 or OPERA side data) -> MintPy inputs.

``load`` builds the metadata, geometry and Bperp with a source module, writes
``<out>/inputs/ifgramStack.h5`` and ``<out>/inputs/geometry{Radar,Geo}.h5`` with
:mod:`dolphin2mintpy.writer`, and records the provenance of every metadata field in
``<out>/metadata_manifest.json``. Input directories are never written.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

from dolphin2mintpy import __version__
from dolphin2mintpy.constants import OutputsExistError
from dolphin2mintpy.dolphin_io import check_same_grid, find_products, read_dolphin_config
from dolphin2mintpy.manifest import MetaRecorder, build_acquisition, collect_environment
from dolphin2mintpy.protect import LOAD_OPTIONS, check_not_input, expand, resolve
from dolphin2mintpy.writer import write_geometry, write_ifgram_stack

logger = logging.getLogger(__name__)

SOURCES = ("isce2", "opera")
MANIFEST_NAME = "metadata_manifest.json"
STACK_NAME = "ifgramStack.h5"
GEOMETRY_NAMES = ("geometryRadar.h5", "geometryGeo.h5")


def _input_options(dolphin_dir, **paths) -> dict:
    """``{command-line option: path}`` of every input that must stay untouched."""
    given = {"dolphin_dir": dolphin_dir, **paths}
    return {LOAD_OPTIONS[k]: str(v) for k, v in given.items() if v is not None}


def _existing_outputs(out_dir: Path) -> list[Path]:
    inputs = out_dir / "inputs"
    names = [inputs / STACK_NAME] + [inputs / n for n in GEOMETRY_NAMES]
    names.append(out_dir / MANIFEST_NAME)
    return [p for p in names if p.exists()]


def _check_hdf5(path, option: str) -> None:
    """Raise a ``ValueError`` naming the option if ``path`` is not a readable HDF5 file."""
    import h5py

    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{option} {p} is not a file")
    try:
        with h5py.File(p, "r"):
            pass
    except OSError as exc:
        raise ValueError(f"{option} {p} is not a readable HDF5 file ({exc})") from exc


def _commit(stage: Path, h5_stage: Path, out_dir: Path, geom_name: str) -> None:
    """Move the staged outputs into ``out_dir``; restore the previous ones on failure.

    ``h5_stage`` is on the filesystem of ``inputs/`` and ``stage`` on that of ``out_dir``, so
    every move, backups included, is a rename.
    """
    new = [
        (h5_stage / STACK_NAME, out_dir / "inputs" / STACK_NAME),
        (h5_stage / geom_name, out_dir / "inputs" / geom_name),
        (stage / MANIFEST_NAME, out_dir / MANIFEST_NAME),
    ]
    # every earlier output goes, including the geometry file of the other type
    old = _existing_outputs(out_dir)
    moved, placed = [], []
    try:
        (out_dir / "inputs").mkdir(exist_ok=True)
        for p in old:
            dest = (stage if p.parent == out_dir else h5_stage) / "backup" / p.name
            dest.parent.mkdir(exist_ok=True)
            os.replace(p, dest)
            moved.append((p, dest))
        for src, dst in new:
            os.replace(src, dst)
            placed.append(dst)
    except BaseException:
        for dst in placed:
            dst.unlink(missing_ok=True)
        for p, dest in moved:
            os.replace(dest, p)
        raise


def load(
    dolphin_dir,
    source: str,
    out_dir,
    *,
    isce_dir=None,
    meta_file=None,
    geom_dir=None,
    baseline_dir=None,
    src_offset=None,
    cslc_dir=None,
    static_file=None,
    dem_file=None,
    dem_datum: str = "unknown",
    ncorrlooks: float | None = None,
    overwrite: bool = False,
    block_rows: int = 512,
    isce_meta: dict | None = None,
    allow_partial_dem: bool = False,
    dem_georef_fix: bool = True,
    zeroed: str = "auto",
    allow_untested: bool = False,
) -> dict:
    """Build MintPy ``inputs/`` from a Dolphin run.

    Parameters
    ----------
    dolphin_dir : str or Path
        Dolphin work directory (``dolphin_config.yaml``, ``unwrapped/``, ``interferograms/``).
    source : {"isce2", "opera"}
        Origin of the SLC stack; selects the metadata/geometry/Bperp module.
    out_dir : str or Path
        MintPy work directory. ``inputs/`` and ``metadata_manifest.json`` are written here.
    isce_dir, meta_file, geom_dir, baseline_dir, src_offset
        ``isce2`` source options, see :func:`dolphin2mintpy.sources.isce2.build_isce2`.
        ``isce_dir`` is required.
    cslc_dir, static_file, dem_file, dem_datum
        ``opera`` source options, see :func:`dolphin2mintpy.sources.opera.build_opera`.
        ``cslc_dir``, ``static_file`` and ``dem_file`` are required. For a run over several
        bursts ``static_file`` is a directory with one STATIC file per burst.
    allow_partial_dem : bool
        ``opera`` only: accept a DEM that leaves more than 5 % of the valid grid without
        height (passed to the source module only when True).
    dem_georef_fix : bool
        ``opera`` only: correct the half-pixel shift of an ISCE2 ``.vrt`` DEM when its ISCE
        ``.xml``/``.hdr`` sidecar shows it (default True; False keeps the georeference GDAL
        reads). Passed to the source module only when False.
    zeroed : {"auto", "prefer", "ignore"}
        How ``.zeroed`` Dolphin products are handled, see
        :func:`dolphin2mintpy.dolphin_io.find_products`.
    ncorrlooks : float, optional
        Overrides the derived ``NCORRLOOKS`` (recorded with source ``user``).
    allow_untested : bool
        Load input outside the tested envelope (an unrecognised polarisation, a platform that
        is not Sentinel-1, several reference subswath files). Without it such input stops the
        load with a message; with it the acceptance is recorded in the ``D2M_UNTESTED``
        attribute and in the manifest.
    overwrite : bool
        Replace existing outputs once the new ones are complete. Without it, existing outputs
        raise ``OutputsExistError``. A failed load leaves existing outputs unchanged.
    block_rows : int
        Rows per I/O block of the stack writer.
    isce_meta : dict, optional
        Pre-extracted standardized ISCE2 metadata dict for the ``isce2`` source. Skips reading
        ``reference/IW*.xml`` (used by tests).

    Returns
    -------
    dict
        ``stack``, ``geometry``, ``manifest`` (paths), ``source``, ``num_pairs``, ``shape``,
        ``counters`` (nodata counters), ``warnings`` (fallback fields), ``seconds``.

    Raises
    ------
    ValueError
        Unknown source, missing source arguments, output inside an input directory, grid
        mismatches, or any error raised by the source modules.
    OutputsExistError
        Outputs exist and ``overwrite`` is False (a ``FileExistsError``).
    """
    t0 = time.time()
    if int(block_rows) < 1:
        raise ValueError(f"block_rows must be >= 1, got {block_rows}")
    if source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}; choose from {', '.join(SOURCES)}")
    out_dir = Path(expand(out_dir))
    # input paths are stored in the manifest, and validate may run from another directory
    dolphin_dir = Path(expand(dolphin_dir, absolute=True))
    isce_dir, meta_file, geom_dir, baseline_dir, cslc_dir, static_file, dem_file = (
        expand(p, absolute=True)
        for p in (isce_dir, meta_file, geom_dir, baseline_dir, cslc_dir, static_file, dem_file)
    )

    if source == "isce2":
        if isce_dir is None:
            raise ValueError("source 'isce2' needs isce_dir")
        input_opts = _input_options(
            dolphin_dir,
            isce_dir=isce_dir,
            meta_file=meta_file,
            geom_dir=geom_dir,
            baseline_dir=baseline_dir,
        )
    else:
        needed = (("cslc_dir", cslc_dir), ("static_file", static_file), ("dem_file", dem_file))
        missing = [n for n, v in needed if v is None]
        if missing:
            raise ValueError(f"source 'opera' needs {', '.join(missing)}")
        input_opts = _input_options(
            dolphin_dir, cslc_dir=cslc_dir, static_file=static_file, dem_file=dem_file
        )
    check_not_input(out_dir, "--out", input_opts)
    for opt, path in (("--dem", dem_file), ("--meta-file", meta_file)):
        if path is not None and not Path(path).is_file():
            raise ValueError(f"{opt} {Path(path).resolve()} is not a file")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--out {out_dir.resolve()} exists and is not a directory")
    linked = out_dir / "inputs"
    if linked.is_symlink():  # the outputs go where the link points
        if not linked.exists():
            raise ValueError(f"{linked} is a link to {resolve(linked)}, which does not exist")
        check_not_input(linked, f"{linked} ->", input_opts)
    if linked.exists() and not linked.is_dir():
        raise ValueError(f"{linked.resolve()} exists and is not a directory")

    existing = _existing_outputs(out_dir)
    if existing and not overwrite:
        names = ", ".join(str(p) for p in existing)
        raise OutputsExistError(f"Outputs already exist ({names}); pass overwrite=True to replace")

    products = find_products(dolphin_dir, zeroed=zeroed)
    cfg = read_dolphin_config(dolphin_dir)
    grid = check_same_grid(list(products.unw) + list(products.conncomp) + list(products.coh))
    logger.info(
        "Dolphin run: %d pairs, %d dates, grid %d x %d (%s)",
        products.num_pairs,
        len(products.dates),
        grid.length,
        grid.width,
        "geocoded" if grid.is_geocoded else "radar",
    )

    rec = MetaRecorder()
    if source == "isce2":
        from dolphin2mintpy.sources.isce2 import build_isce2

        rec, geom, bperp = build_isce2(
            products,
            isce_dir,
            meta_file=meta_file,
            geom_dir=geom_dir,
            baseline_dir=baseline_dir,
            src_offset=src_offset,
            rec=rec,
            ncorrlooks=ncorrlooks,
            isce_meta=isce_meta,
            allow_untested=allow_untested,
        )
    else:
        from dolphin2mintpy.sources.opera import build_opera
        from dolphin2mintpy.sources.opera_bursts import static_files

        for path in static_files(static_file):
            _check_hdf5(path, "--static")
        opera_kw = {"allow_partial_dem": True} if allow_partial_dem else {}
        if not dem_georef_fix:
            opera_kw["dem_georef_fix"] = False
        rec, geom, bperp = build_opera(
            products,
            cslc_dir,
            static_file,
            dem_file,
            dem_datum=dem_datum,
            rec=rec,
            ncorrlooks=ncorrlooks,
            allow_untested=allow_untested,
            **opera_kw,
        )

    if (int(rec.get("LENGTH")), int(rec.get("WIDTH"))) != (grid.length, grid.width):
        raise ValueError(
            f"source metadata grid {rec.get('LENGTH')} x {rec.get('WIDTH')} differs from the "
            f"Dolphin rasters {grid.length} x {grid.width}"
        )

    sy, sx = cfg["strides"]
    rec.set("D2M_VERSION", __version__, "derived", "dolphin2mintpy version")
    rec.set("D2M_SOURCE", source, "user", "--source")
    rec.set("DOLPHIN_STRIDES", (sy, sx), "dolphin_config", "strides (y,x)")
    if cfg.get("dolphin_version"):
        rec.set("DOLPHIN_VERSION", cfg["dolphin_version"], "dolphin_config", "")
    else:
        logger.info("Dolphin version not found in config or log; DOLPHIN_VERSION not written")
    rec.set("DOLPHIN_WORK_DIR", str(dolphin_dir.resolve()), "user", "--dolphin-dir")

    inputs = out_dir / "inputs"
    geom_name = "geometryGeo.h5" if "Y_FIRST" in rec else "geometryRadar.h5"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Everything is written to a staging directory next to the outputs and moved into place
    # only after all files exist, so a failed load leaves earlier outputs untouched.
    stage = Path(tempfile.mkdtemp(prefix=".d2m_stage_", dir=out_dir))
    h5_stage = stage / "inputs"
    try:
        # an existing inputs/ may be a link or a mount to another filesystem: stage inside it
        if inputs.is_dir():
            h5_stage = Path(tempfile.mkdtemp(prefix=".d2m_stage_", dir=inputs))
        else:
            h5_stage.mkdir()
        counters = write_ifgram_stack(
            h5_stage / STACK_NAME, products, rec, bperp=bperp, block_rows=block_rows
        )
        with contextlib.redirect_stdout(io.StringIO()) as mintpy_out:
            write_geometry(h5_stage / geom_name, geom, rec)
        for line in mintpy_out.getvalue().splitlines():
            logger.debug("MintPy: %s", line.replace(str(h5_stage), str(inputs)))
        rec.extras["nodata_counters"] = counters
        rec.extras["environment"] = collect_environment()
        rec.extras["acquisition"] = build_acquisition(rec, products, cfg, source)
        rec.extras["loader"] = {
            "version": __version__,
            "source": source,
            "dolphin_dir": str(dolphin_dir.resolve()),
            "out_dir": str(out_dir.resolve()),
            "inputs": {k: str(resolve(v)) for k, v in input_opts.items()},
            "num_pairs": products.num_pairs,
            "num_dates": len(products.dates),
            "geocoded": bool(grid.is_geocoded),
            "geometry_datasets": sorted(geom),
            "zeroed_mode": zeroed,
            "zeroed_pairs": products.extras.get("zeroed_pairs", []),
            "allow_partial_dem": bool(allow_partial_dem),
            "dem_georef_fix": bool(dem_georef_fix),
            "allow_untested": bool(allow_untested),
            "stack": str((inputs / STACK_NAME).resolve()),
            "geometry": str((inputs / geom_name).resolve()),
        }
        rec.to_json(stage / MANIFEST_NAME)
        _commit(stage, h5_stage, out_dir, geom_name)
    finally:
        shutil.rmtree(h5_stage, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
    manifest = out_dir / MANIFEST_NAME
    geom_path = inputs / geom_name

    if rec.warnings:
        logger.warning(
            "%d metadata field(s) use fallback values; see %s", len(rec.warnings), manifest
        )
    return {
        "stack": inputs / STACK_NAME,
        "geometry": geom_path,
        "manifest": manifest,
        "source": source,
        "num_pairs": products.num_pairs,
        "shape": (grid.length, grid.width),
        "counters": counters,
        "warnings": rec.warnings,
        "seconds": time.time() - t0,
    }
