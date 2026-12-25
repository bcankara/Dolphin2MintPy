"""Validate a MintPy input directory written by dolphin2mintpy against its Dolphin sources.

The pixel checks (matrix equality, nodata-mask equivalence and the MintPy ``nonzero_mask``
emulation) run in one pass over the stack in row blocks of at most ``BLOCK_PIXELS`` pixels per
array, so the pixel pass does not scale with the number of pairs. The geometry checks load whole
geometry layers (float64 copies of ``(LENGTH, WIDTH)`` arrays, about 16 MB per million pixels
each) and the scene-sized boolean masks of the pixel pass, so their memory grows with the scene,
not with ``BLOCK_PIXELS``.

Every check returns a record ``{name, status, measured, expected, detail}`` with ``status`` in
``PASS`` / ``WARN`` / ``FAIL``, ``INFO`` (counts that are reported but never judged) or ``N/A``
(the check does not apply, for example the geocoded checks on a radar stack). ``N/A`` records
are counted separately from ``PASS`` and do not affect the overall status or the exit code.

Beyond the stack-versus-Dolphin comparison, the geometry is re-read from its source (ISCE2
``.rdr.full`` files or the OPERA static layers, located through the input paths recorded in
``metadata_manifest.json``) on seeded random pixels, ``HEADING`` is tested against
``azimuthAngle`` after correcting for meridian convergence, and the metadata that MintPy
consumes (``NCORRLOOKS``, ``ALOOKS``/``RLOOKS``, ``PLATFORM``, the corner coordinates) is checked
against the Dolphin configuration and the manifest.

``unwrapPhase`` and ``coherence`` are compared with the source after the cast to the stack dtype
(the cast the loader applies), with tolerance 0. Attributes in the loaded files that the manifest
does not record are listed by ``meta.unrecorded_attributes``; those that MintPy reads are a FAIL.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dolphin2mintpy.constants import DOLPHIN_CCL_NODATA, EARTH_RADIUS
from dolphin2mintpy.dolphin_io import (
    check_same_grid,
    find_products,
    grid_info,
    read_block,
    read_dolphin_config,
)
from dolphin2mintpy.geometry import (  # noqa: F401 - re-exported for callers of validate
    SAT_HEIGHT_DEFAULT,
    ang_diff,
    convergence_deg,
    heading_residual,
    is_sentinel1,
)
from dolphin2mintpy.independent_mintpy_keys import MINTPY_CONSUMED_ATTRS, is_consumed
from dolphin2mintpy.protect import expand
from dolphin2mintpy.stack_checks import closure, dolphin_version, pairs_complete

logger = logging.getLogger(__name__)

__all__ = ["exit_code", "format_report", "validate"]

PASS, WARN, FAIL, INFO, NA = "PASS", "WARN", "FAIL", "INFO", "N/A"
MANIFEST_NAME = "metadata_manifest.json"

#: Pixels per array per I/O block of the pixel pass (about 8 MB as float32).
BLOCK_PIXELS = 2_000_000
#: Stacks up to this many pixels (pairs x L x W) are also checked against MintPy's own
#: ``ifgramStack.nonzero_mask``; larger ones use the emulation only.
MINTPY_MASK_MAX_PIXELS = 50_000_000

HEADING_TOL_PASS = 1.0  # degrees, after the meridian-convergence correction
HEADING_TOL_FAIL = 3.0  # WARN up to here, FAIL beyond
HEADING_SAMPLE = 20_000  # valid pixels used to average the convergence
# m; Dolphin fills c / 5.405 GHz, CSLC / ISCE XML hold it rounded to 8 decimals. 1e-8 m is 2e-7
# relative, no effect on displacement.
WAVELENGTH_TOL = 1e-8
# m; terrain lies between the Dead Sea shore and Everest (undeclared DEM voids do not)
HEIGHT_RANGE = (-500.0, 9000.0)
SOURCE_SAMPLE_SEED = 20241124
SOURCE_SAMPLE_SIZE = 2000
SOURCE_ANGLE_TOL = 1e-4  # degrees
SOURCE_HEIGHT_TOL = 1e-3  # m (ISCE2 hgt.rdr.full re-read)
DEM_WARP_TOL = 0.01  # m (OPERA height vs an independent DEM warp; clean runs differ by 0)
DEM_WARP_TOLERANCE_PX = 1e-6  # warp transformer error bound in source pixels (0 is rejected)
SLANT_RECOMPUTE_TOL = 1.0  # m (OPERA slantRangeDistance recomputed from the orbit)
SLANT_RADAR_TOL_M = 0.01  # m (radar slantRangeDistance vs STARTING_RANGE + col x pixel size)
SLANT_ZERO_SAMPLE = 500  # max sampled valid-phase pixels whose stored geometry is 0
INCIDENCE_TOL = 1e-3  # degrees (centre pixel against the attribute)
BPERP_TOL_PASS = 1e-3  # m (float32 storage)
BPERP_TOL_FAIL = 0.05
AZ_EQ_INC_FRACTION = 0.01  # fraction of pixels allowed to coincide


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _jsonable(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return str(v)
    return v


def _rec(name, status, measured=None, expected=None, detail=""):
    if name.startswith("info.") and status == PASS:
        status = INFO  # info checks are reported, never judged
    return {
        "name": name,
        "status": status,
        "measured": _jsonable(measured),
        "expected": _jsonable(expected),
        "detail": detail,
    }


def _abs(path) -> Path:
    """Absolute path without resolving symlinks."""
    return Path(os.path.abspath(os.fspath(path)))


def _na(name, why):
    """A check that does not apply: its own status, counted apart from PASS."""
    return _rec(name, NA, None, None, why)


def _attr(attrs: dict, key, default=None):
    v = attrs.get(key, default)
    if isinstance(v, bytes):
        v = v.decode()
    return v


def _fattr(attrs: dict, key):
    """Float attribute or None."""
    v = _attr(attrs, key)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _all_attrs(h5obj) -> dict:
    out = {}
    for k, v in h5obj.attrs.items():
        if isinstance(v, bytes):
            v = v.decode()
        elif isinstance(v, np.ndarray) and v.size == 1:
            v = v.item()
            if isinstance(v, bytes):
                v = v.decode()
        out[k] = v
    return out


@dataclass
class _Ctx:
    dolphin_dir: Path
    mintpy_dir: Path
    stack_path: Path
    prod: object = None
    cfg: dict = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)
    geom_path: Path | None = None
    gattrs: dict = field(default_factory=dict)
    gnames: list = field(default_factory=list)
    gshape: dict = field(default_factory=dict)
    stack_ds: dict = field(default_factory=dict)  # name -> (shape, dtype)
    pairs_idx: np.ndarray = None  # indices checked at pixel level
    sampled: bool = False
    grid: object = None
    grid_error: str | None = None
    date_pairs: list = field(default_factory=list)
    bperp: np.ndarray | None = None
    drop: np.ndarray | None = None
    cache: dict = field(default_factory=dict)
    manifest: dict | None = None
    any_valid_phase: np.ndarray | None = None  # pixels with finite non-zero unw in >=1 pair
    progress: object = None  # optional callable(done, total) during the pixel pass

    @property
    def geocoded(self) -> bool:
        return "Y_FIRST" in self.attrs

    @property
    def m(self) -> int:
        return len(self.date_pairs)

    def geom(self, name):
        """Geometry dataset as float64 array, or None if absent."""
        if name not in self.gnames:
            return None
        if name not in self.cache:
            import h5py

            with h5py.File(self.geom_path, "r") as f:
                self.cache[name] = np.asarray(f[name][:], dtype=np.float64)
        return self.cache[name]


# --------------------------------------------------------------------------------------
# pixel checks (single pass)
# --------------------------------------------------------------------------------------
_DATASETS = ("unwrapPhase", "coherence", "connectComponent")


def _new_acc():
    return {
        "max_abs_diff": 0.0,
        "n_valid": 0,
        "n_exact": 0,
        "worst_pair": None,
        "src_nodata": 0,
        "src_valid_zero": 0,
        "tgt_zero": 0,
        "nodata_and_tgt_zero": 0,
        "nodata_not_zero": 0,
        "unexpected_zero": 0,
        "symdiff": 0,
        "per_pair_max": {},
        "src_dtypes": set(),
    }


def _pixel_pass(ctx: _Ctx):
    """Compare source rasters and stack in row blocks. Returns ``{dataset: acc, ...}``."""
    import h5py

    prod = ctx.prod
    length, width = ctx.stack_ds["unwrapPhase"][0][1:]
    rows = max(1, BLOCK_PIXELS // max(width, 1))
    accs = {d: _new_acc() for d in _DATASETS}
    nodata_cc = []
    for p in prod.conncomp:
        nd = grid_info(p).nodata
        if nd is None:
            nodata_cc.append(DOLPHIN_CCL_NODATA)
        elif np.isnan(nd):
            nodata_cc.append(None)  # NaN nodata (float raster), as in writer._map_conncomp
        else:
            nodata_cc.append(int(nd))
    nd_float = {
        "unwrapPhase": [grid_info(p).nodata for p in prod.unw],
        "coherence": [grid_info(p).nodata for p in prod.coh],
    }
    src_files = {"unwrapPhase": prod.unw, "coherence": prod.coh, "connectComponent": prod.conncomp}

    drop = ctx.drop if ctx.drop is not None else np.ones(ctx.m, dtype=bool)
    mask_tgt = np.ones((length, width), dtype=bool)  # emulated MintPy nonzero_mask
    mask_src = np.ones((length, width), dtype=bool)  # same rule from the source rasters
    any_src_nodata = np.zeros((length, width), dtype=bool)
    any_valid_phase = np.zeros((length, width), dtype=bool)
    unw0_cc_pos: dict = {}  # date12 -> pixels with unw == 0 and connectComponent > 0
    n_mask_pairs = 0

    with h5py.File(ctx.stack_path, "r") as f:
        n_total = len(ctx.pairs_idx)
        for n_done, i in enumerate(ctx.pairs_idx):
            if ctx.progress is not None:
                ctx.progress(n_done, n_total)
            i = int(i)
            use_mask = bool(drop[i])
            n_mask_pairs += use_mask
            unw0_cc_pos[prod.date12[i]] = 0
            for y0 in range(0, length, rows):
                y1 = min(y0 + rows, length)
                box = (0, y0, width, y1)
                tgt_unw = None
                for ds in _DATASETS:
                    src = read_block(src_files[ds][i], box)
                    tgt = np.asarray(f[ds][i, y0:y1, :])
                    acc = accs[ds]
                    if ds == "unwrapPhase":
                        tgt_unw = tgt
                        any_valid_phase[y0:y1] |= np.isfinite(tgt) & (tgt != 0)
                    elif ds == "connectComponent":
                        unw0_cc_pos[prod.date12[i]] += int(((tgt_unw == 0) & (tgt > 0)).sum())
                    if ds == "connectComponent":
                        nd = nodata_cc[i]
                        src_arr = np.asarray(src)
                        if src_arr.dtype.kind == "f":
                            # same rule as writer._map_conncomp: NaN is nodata, labels -> int
                            is_nd = np.isnan(src_arr)
                            src64 = np.where(is_nd, 0, src_arr).astype(np.int64)
                            if nd is not None:
                                is_nd = is_nd | (src64 == nd)
                        else:
                            src64 = src_arr.astype(np.int64)
                            is_nd = src64 == (DOLPHIN_CCL_NODATA if nd is None else nd)
                        valid = ~is_nd
                        a = src64
                        b = tgt.astype(np.int64)
                        diff = np.abs(a - b).astype(np.float64)
                        src_zero = src64 == 0
                    else:
                        nd = nd_float[ds][i]
                        src = np.asarray(src)
                        acc["src_dtypes"].add(src.dtype.name)
                        # The loader stores the source in the stack dtype (float32 for MintPy).
                        # Compare with the source after the same cast, so that a float64 source
                        # equals the stack when the stack holds float32(source); a change of
                        # any size after the load still differs.
                        cast = tgt.dtype if tgt.dtype.kind == "f" else np.dtype(np.float64)
                        with np.errstate(over="ignore"):
                            srcf = src.astype(cast)
                            is_nd = np.isnan(srcf)
                            nd_val = 0.0 if nd is None else float(nd)
                            if np.isfinite(nd_val):
                                is_nd |= srcf == cast.type(nd_val)
                        valid = ~is_nd
                        diff = np.abs(srcf.astype(np.float64) - tgt.astype(np.float64))
                        src_zero = srcf == 0
                    diff = np.where(np.isnan(diff), np.inf, diff)
                    dv = diff[valid]
                    nv = int(dv.size)
                    if nv:
                        mx = float(dv.max())
                        acc["max_abs_diff"] = max(acc["max_abs_diff"], mx)
                        acc["n_exact"] += int((dv == 0).sum())
                        pm = acc["per_pair_max"].get(prod.date12[i], 0.0)
                        acc["per_pair_max"][prod.date12[i]] = max(pm, mx)
                        if mx >= acc["max_abs_diff"] and mx > 0:
                            acc["worst_pair"] = prod.date12[i]
                    acc["n_valid"] += nv
                    tgt_zero = tgt == 0
                    src_zero_valid = src_zero & ~is_nd
                    acc["src_nodata"] += int(is_nd.sum())
                    acc["src_valid_zero"] += int(src_zero_valid.sum())
                    acc["tgt_zero"] += int(tgt_zero.sum())
                    acc["nodata_and_tgt_zero"] += int((is_nd & tgt_zero).sum())
                    acc["nodata_not_zero"] += int((is_nd & ~tgt_zero).sum())
                    acc["unexpected_zero"] += int((tgt_zero & ~is_nd & ~src_zero).sum())
                    acc["symdiff"] += int((tgt_zero ^ (is_nd | src_zero)).sum())
                    if ds == "connectComponent" and use_mask:
                        # MintPy ifgramStack.nonzero_mask rule: ==0 or NaN -> invalid
                        mask_tgt[y0:y1][tgt == 0] = False
                        mask_src[y0:y1][is_nd | src_zero] = False
                        any_src_nodata[y0:y1] |= is_nd
    if ctx.progress is not None:
        ctx.progress(n_total, n_total)
    accs["_mask"] = {
        "tgt": mask_tgt,
        "src": mask_src,
        "any_src_nodata": any_src_nodata,
        "n_pairs": n_mask_pairs,
    }
    accs["_any_valid_phase"] = any_valid_phase
    accs["_unw0_cc_pos"] = unw0_cc_pos
    return accs


def _matrix_checks(ctx, accs) -> list:
    out = []
    for ds in _DATASETS:
        a = accs[ds]
        frac = (a["n_exact"] / a["n_valid"]) if a["n_valid"] else None
        measured = {
            "max_abs_diff": a["max_abs_diff"],
            "exact_fraction": frac,
            "n_valid_pixels": a["n_valid"],
            "n_pairs": len(ctx.pairs_idx),
        }
        if a["worst_pair"]:
            measured["worst_pair"] = a["worst_pair"]
        ok = a["n_valid"] > 0 and a["max_abs_diff"] == 0.0
        detail = "valid pixels only (source nodata excluded); tolerance 0"
        stack_dtype = ctx.stack_ds.get(ds, (None, None))[1]
        cast_from = sorted(
            d for d in a["src_dtypes"] if stack_dtype is not None and d != stack_dtype.name
        )
        if cast_from:
            measured["source_dtype"] = cast_from
            detail += (
                f"; source ({', '.join(cast_from)}) compared after the cast to the stack dtype "
                f"{stack_dtype.name}, the cast the loader applies"
            )
        if ctx.sampled:
            detail += f"; sampled {len(ctx.pairs_idx)} of {ctx.m} pairs"
        if a["n_valid"] == 0:
            detail = "no valid pixels to compare"
        out.append(
            _rec(
                f"matrix.{ds}",
                PASS if ok else FAIL,
                measured,
                {"max_abs_diff": 0.0, "exact_fraction": 1.0},
                detail,
            )
        )
    return out


def _mask_checks(ctx, accs) -> list:
    out = []
    for ds in _DATASETS:
        a = accs[ds]
        measured = {
            "source_nodata": a["src_nodata"],
            "source_valid_zero": a["src_valid_zero"],
            "target_zero": a["tgt_zero"],
            "intersection_nodata_target_zero": a["nodata_and_tgt_zero"],
            "nodata_not_zero_in_target": a["nodata_not_zero"],
            "unexpected_target_zero": a["unexpected_zero"],
            "symmetric_difference": a["symdiff"],
        }
        ok = a["symdiff"] == 0 and a["nodata_not_zero"] == 0
        detail = (
            "target==0 set must equal (source nodata U source valid zero); counts summed over pairs"
        )
        if ds == "connectComponent":
            detail += "; source nodata 65535 -> 0, valid zeros stay 0"
        if ctx.sampled:
            detail += f"; sampled {len(ctx.pairs_idx)} of {ctx.m} pairs"
        out.append(
            _rec(
                f"nodata_mask.{ds}",
                PASS if ok else FAIL,
                measured,
                {"symmetric_difference": 0, "nodata_not_zero_in_target": 0},
                detail,
            )
        )
    return out


def _nonzero_mask_check(ctx, accs) -> dict:
    mk = accs["_mask"]
    tgt, src, anynd = mk["tgt"], mk["src"], mk["any_src_nodata"]
    nodata_valid = int((tgt & anynd).sum())
    mismatch = int((tgt ^ src).sum())
    measured = {
        "n_pairs_in_mask": mk["n_pairs"],
        "valid_pixels_target": int(tgt.sum()),
        "valid_pixels_expected_from_source": int(src.sum()),
        "source_nodata_pixels_marked_valid": nodata_valid,
        "mismatching_pixels": mismatch,
    }
    detail = "MintPy nonzero_mask rule (==0 or NaN invalid) on connectComponent; dropIfgram kept"
    status = PASS if (nodata_valid == 0 and mismatch == 0) else FAIL
    if ctx.sampled:
        detail += f"; sampled {len(ctx.pairs_idx)} of {ctx.m} pairs"
    elif ctx.m * tgt.size <= MINTPY_MASK_MAX_PIXELS:
        from mintpy.objects import ifgramStack

        with contextlib.redirect_stdout(io.StringIO()):
            api = ifgramStack(str(ctx.stack_path)).nonzero_mask("connectComponent", print_msg=False)
        api_diff = int((np.asarray(api, dtype=bool) ^ tgt).sum())
        measured["mintpy_api_nonzero_mask_differs_from_emulation"] = api_diff
        detail += "; cross-checked with ifgramStack.nonzero_mask"
        if api_diff:
            status = FAIL
    return _rec(
        "mintpy.nonzero_mask_connComp",
        status,
        measured,
        {"source_nodata_pixels_marked_valid": 0, "mismatching_pixels": 0},
        detail,
    )


# --------------------------------------------------------------------------------------
# structural / metadata checks
# --------------------------------------------------------------------------------------
def _check_stack_layout(ctx) -> dict:
    exp_dtype = {
        "unwrapPhase": np.dtype("float32"),
        "coherence": np.dtype("float32"),
        "connectComponent": np.dtype("int16"),
    }
    problems = []
    measured = {}
    length = width = None
    for ds in _DATASETS:
        if ds not in ctx.stack_ds:
            problems.append(f"dataset {ds} missing")
            continue
        shape, dtype = ctx.stack_ds[ds]
        measured[ds] = {"shape": list(shape), "dtype": str(dtype)}
        if np.dtype(dtype) != exp_dtype[ds]:
            problems.append(f"{ds} dtype {dtype}, expected {exp_dtype[ds]}")
        if len(shape) != 3 or shape[0] != ctx.m:
            problems.append(f"{ds} shape {shape} inconsistent with {ctx.m} pairs")
        elif length is None:
            length, width = shape[1:]
        elif (length, width) != tuple(shape[1:]):
            problems.append(f"{ds} grid {shape[1:]} differs from {(length, width)}")
    ft = _attr(ctx.attrs, "FILE_TYPE")
    if ft != "ifgramStack":
        problems.append(f"FILE_TYPE={ft!r}")
    if length is not None:
        if int(_fattr(ctx.attrs, "LENGTH") or -1) != length:
            problems.append(f"LENGTH attr {_attr(ctx.attrs, 'LENGTH')} != dataset {length}")
        if int(_fattr(ctx.attrs, "WIDTH") or -1) != width:
            problems.append(f"WIDTH attr {_attr(ctx.attrs, 'WIDTH')} != dataset {width}")
    if ctx.grid is not None and length is not None:
        if (ctx.grid.length, ctx.grid.width) != (length, width):
            problems.append(
                f"stack grid {(length, width)} != Dolphin raster "
                f"{(ctx.grid.length, ctx.grid.width)}"
            )
        measured["raster_grid"] = [ctx.grid.length, ctx.grid.width]
    elif ctx.grid_error:
        problems.append(f"Dolphin rasters: {ctx.grid_error}")
    if ctx.drop is not None and not ctx.drop.all():
        problems.append(f"{int((~ctx.drop).sum())} pair(s) flagged dropIfgram=False")
        status = WARN
    else:
        status = PASS
    hard = [p for p in problems if "dropIfgram" not in p]
    if hard:
        status = FAIL
    return _rec(
        "stack.layout",
        status,
        measured,
        {"LENGTH/WIDTH": "== Dolphin raster", "dtypes": "f4/f4/i2"},
        "; ".join(problems) or "datasets, dtypes, LENGTH/WIDTH and grid consistent",
    )


def _check_wavelength(ctx) -> dict:
    exp = ctx.cfg.get("wavelength")
    got = _fattr(ctx.attrs, "WAVELENGTH")
    if exp is None:
        return _rec(
            "meta.wavelength", WARN, got, None, "wavelength not in dolphin_config.yaml; unverified"
        )
    if got is None:
        return _rec("meta.wavelength", FAIL, None, exp, "WAVELENGTH missing in stack")
    ok = abs(got - exp) <= WAVELENGTH_TOL
    return _rec("meta.wavelength", PASS if ok else FAIL, got, exp, "stack vs dolphin_config.yaml")


def _check_dates(ctx) -> dict:
    prod = ctx.prod
    got = ["_".join(p) for p in ctx.date_pairs]
    problems = []
    if got != list(prod.date12):
        only_stack = sorted(set(got) - set(prod.date12))
        only_src = sorted(set(prod.date12) - set(got))
        problems.append(
            f"stack dates differ from file names (only in stack {only_stack[:3]}, "
            f"only in files {only_src[:3]}, order equal={sorted(got) == sorted(prod.date12)})"
        )
    bad = [g for g in got if not g.split("_")[0] < g.split("_")[1]]
    if bad:
        problems.append(f"ref >= sec in {bad[:3]}")
    if len(set(got)) != len(got):
        problems.append("duplicate pairs")
    return _rec(
        "meta.date_order",
        FAIL if problems else PASS,
        {"num_pairs_stack": len(got), "num_pairs_files": len(prod.date12)},
        "ref < sec; same order and names as Dolphin files",
        "; ".join(problems) or "date dataset equals sorted file-name date12",
    )


def _check_bperp(ctx) -> dict:
    b = ctx.bperp
    if b is None:
        return _rec("meta.bperp_closure", FAIL, None, None, "bperp dataset missing")
    if b.shape[0] != ctx.m or not np.all(np.isfinite(b)):
        return _rec(
            "meta.bperp_closure", FAIL, {"shape": list(b.shape)}, None, "bperp shape or NaN"
        )
    val = {p: float(b[i]) for i, p in enumerate(ctx.date_pairs)}
    by_ref: dict = {}
    for r, s in val:
        by_ref.setdefault(r, []).append(s)
    n_tri, worst = 0, 0.0
    for (i, j), bij in val.items():
        for k in by_ref.get(j, []):
            if (i, k) in val:
                n_tri += 1
                worst = max(worst, abs(val[(i, k)] - (bij + val[(j, k)])))
    measured = {"n_triplets": n_tri, "max_closure_error_m": worst}
    expected = {"max_closure_error_m": f"<= {BPERP_TOL_PASS}"}
    if n_tri == 0:
        return _rec(
            "meta.bperp_closure",
            NA,
            measured,
            expected,
            "no closed triplet (for example a single-reference network, a chain or disjoint "
            "pairs): the closure of Bperp is not defined; the Bperp values are checked "
            "against the orbits by meta.bperp_independent",
        )
    if not np.any(b != 0):
        return _rec("meta.bperp_closure", WARN, measured, expected, "all bperp values are zero")
    if worst <= BPERP_TOL_PASS:
        status = PASS
    elif worst <= BPERP_TOL_FAIL:
        status = WARN
    else:
        status = FAIL
    return _rec(
        "meta.bperp_closure",
        status,
        measured,
        expected,
        "b(i,k) == b(i,j) + b(j,k) over all triplets (PASS<=1e-3 m, WARN<=0.05 m)",
    )


def _written_geometry_datasets(ctx) -> list[str]:
    """Geometry datasets the manifest says the loader wrote (``height`` is always required)."""
    extras = (ctx.manifest or {}).get("extras") or {}
    names = (extras.get("loader") or {}).get("geometry_datasets")
    if names is None:  # manifests written before the list was recorded: the source sections
        isce = ((extras.get("isce2") or {}).get("geometry") or {}).get("files") or {}
        layers = {
            "lat": ("latitude",),
            "lon": ("longitude",),
            "los": ("incidenceAngle", "azimuthAngle", "slantRangeDistance"),
            "shadowMask": ("shadowMask",),
        }
        names = [n for base in isce for n in layers.get(base, ())]
        if (extras.get("opera") or {}).get("static_file"):
            names = ["incidenceAngle", "azimuthAngle", "slantRangeDistance", "shadowMask"]
    return sorted({"height", *names})


def _check_geometry_files(ctx) -> dict:
    exp_name = "geometryGeo.h5" if ctx.geocoded else "geometryRadar.h5"
    if ctx.geom_path is None:
        return _rec(
            "geometry.shapes",
            FAIL,
            None,
            exp_name,
            f"inputs/{exp_name} missing in {ctx.mintpy_dir}",
        )
    length = int(_fattr(ctx.attrs, "LENGTH") or -1)
    width = int(_fattr(ctx.attrs, "WIDTH") or -1)
    required = _written_geometry_datasets(ctx)
    problems = [f"{n} missing" for n in required if n not in ctx.gnames]
    for n in ctx.gnames:
        if ctx.gshape[n] != (length, width):
            problems.append(f"{n} shape {ctx.gshape[n]} != {(length, width)}")
    if _attr(ctx.gattrs, "FILE_TYPE") != "geometry":
        problems.append(f"FILE_TYPE={_attr(ctx.gattrs, 'FILE_TYPE')!r}")
    for k in ("LENGTH", "WIDTH", "X_FIRST", "Y_FIRST", "X_STEP", "Y_STEP", "WAVELENGTH"):
        a, g = _attr(ctx.attrs, k), _attr(ctx.gattrs, k)
        if a is None and g is None:
            continue
        fa, fg = _fattr(ctx.attrs, k), _fattr(ctx.gattrs, k)
        same = (a == g) if fa is None or fg is None else abs(fa - fg) <= 1e-9 * max(1, abs(fa))
        if not same:
            problems.append(f"{k}: stack {a} vs geometry {g}")
    if ctx.geocoded != ("Y_FIRST" in ctx.gattrs):
        problems.append("stack and geometry disagree on geocoded/radar type")
    return _rec(
        "geometry.shapes",
        FAIL if problems else PASS,
        {"file": ctx.geom_path.name, "datasets": {n: list(ctx.gshape[n]) for n in ctx.gnames}},
        {"shape": [length, width], "required": required},
        "; ".join(problems) or "all datasets match LENGTH/WIDTH; stack and geometry attrs agree",
    )


def _check_height_range(ctx) -> dict:
    name = "geometry.height_range"
    h = None if ctx.geom_path is None else ctx.geom("height")
    if h is None:
        return _na(name, "no height layer")
    h = h[np.isfinite(h)]
    if not h.size:
        return _na(name, "height has no finite value")
    lo, hi = HEIGHT_RANGE
    measured = {"min": float(h.min()), "max": float(h.max())}
    ok = measured["min"] >= lo and measured["max"] <= hi
    return _rec(
        name,
        PASS if ok else FAIL,
        measured,
        {"min": f">= {lo:.0f} m", "max": f"<= {hi:.0f} m"},
        "height is within the terrain range"
        if ok
        else "not terrain heights: most likely DEM voids without a NoData tag",
    )


def _valid_pair(a, b):
    ok = np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)
    return ok


def _check_az_ne_inc(ctx) -> dict:
    name = "geometry.azimuth_ne_incidence"
    if ctx.geom_path is None:
        return _rec(name, FAIL, None, None, "geometry file missing")
    inc, az = ctx.geom("incidenceAngle"), ctx.geom("azimuthAngle")
    if inc is None:
        return _rec(name, FAIL, None, None, "incidenceAngle missing in geometry")
    if az is None:
        return _rec(name, WARN, None, None, "azimuthAngle missing in geometry; unverified")
    ok = _valid_pair(inc, az)
    n = int(ok.sum())
    if n == 0:
        return _rec(name, FAIL, {"valid_pixels": 0}, None, "no valid pixels in geometry")
    d = np.abs(ang_diff(az[ok], inc[ok]))
    frac = float((d < 1e-6).mean())
    measured = {"fraction_equal": frac, "mean_abs_diff_deg": float(d.mean()), "valid_pixels": n}
    return _rec(
        name,
        FAIL if frac > AZ_EQ_INC_FRACTION else PASS,
        measured,
        {"fraction_equal": f"<= {AZ_EQ_INC_FRACTION}"},
        "azimuthAngle must not be a copy of incidenceAngle (los band 2 != band 1)",
    )


def _valid_rows_cols(arrs, limit, seed):
    """Seeded sample (rows, cols) of pixels where every array is finite and non-zero."""
    ok = np.ones(arrs[0].shape, dtype=bool)
    for a in arrs:
        ok &= np.isfinite(a) & (a != 0)
    rows, cols = np.nonzero(ok)
    if rows.size > limit:
        pick = np.random.default_rng(seed).choice(rows.size, limit, replace=False)
        pick.sort()
        rows, cols = rows[pick], cols[pick]
    return rows, cols


def _target_latlon(ctx, rows, cols):
    """Latitude/longitude of pixel centres: geometry file (radar) or the UTM grid (geocoded)."""
    if ctx.geocoded:
        from pyproj import Transformer

        x0, dx = _fattr(ctx.attrs, "X_FIRST"), _fattr(ctx.attrs, "X_STEP")
        y0, dy = _fattr(ctx.attrs, "Y_FIRST"), _fattr(ctx.attrs, "Y_STEP")
        epsg = _fattr(ctx.attrs, "EPSG")
        if None in (x0, dx, y0, dy, epsg):
            return None
        tr = Transformer.from_crs(int(epsg), 4326, always_xy=True)
        lon, lat = tr.transform(x0 + (cols + 0.5) * dx, y0 + (rows + 0.5) * dy)
        return np.asarray(lat), np.asarray(lon)
    lat, lon = ctx.geom("latitude"), ctx.geom("longitude")
    if lat is None or lon is None:
        return None
    return lat[rows, cols], lon[rows, cols]


def _check_heading(ctx) -> dict:
    """HEADING vs azimuthAngle, corrected for the meridian convergence."""
    name = "meta.heading_vs_azimuth"
    az = ctx.geom("azimuthAngle") if ctx.geom_path else None
    inc = ctx.geom("incidenceAngle") if ctx.geom_path else None
    heading = _fattr(ctx.attrs, "HEADING")
    if az is None:
        return _rec(name, WARN, heading, None, "azimuthAngle missing; unverified")
    if heading is None:
        return _rec(name, WARN, None, None, "HEADING missing in stack; unverified")
    v = az[np.isfinite(az) & (az != 0)]
    if v.size == 0:
        return _rec(name, FAIL, None, None, "no valid azimuthAngle pixels")
    rad = np.deg2rad(v)
    mean_az = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))
    look = _attr(ctx.attrs, "ANTENNA_SIDE", "-1")
    look_dir = "left" if str(look).strip() == "1" else "right"
    expected = {"abs_diff_deg": f"<= {HEADING_TOL_PASS} (WARN <= {HEADING_TOL_FAIL})"}
    if inc is None:
        return _rec(
            name, WARN, {"HEADING": heading}, expected, "incidenceAngle missing; unverified"
        )
    rows, cols = _valid_rows_cols([az, inc], HEADING_SAMPLE, SOURCE_SAMPLE_SEED)
    ll = _target_latlon(ctx, rows, cols) if rows.size else None
    if ll is None:
        return _rec(
            name,
            WARN,
            {"HEADING": heading},
            expected,
            "target latitude/longitude unavailable (no latitude/longitude in geometry, no "
            "X_FIRST/EPSG); convergence cannot be corrected; unverified",
        )
    radius = _fattr(ctx.attrs, "EARTH_RADIUS") or EARTH_RADIUS
    sat_h = _fattr(ctx.attrs, "HEIGHT")
    sat_note = "HEIGHT from stack"
    if sat_h is None:
        sat_h, sat_note = SAT_HEIGHT_DEFAULT, f"HEIGHT missing, assumed {SAT_HEIGHT_DEFAULT:.0f} m"
    res = heading_residual(
        mean_az, inc[rows, cols], az[rows, cols], ll[0], ll[1], heading, look_dir, radius, sat_h
    )
    head_az, conv, diff = (
        res["heading_from_mean_azimuth"],
        res["meridian_convergence_deg"],
        res["abs_diff_deg"],
    )
    status = PASS if diff <= HEADING_TOL_PASS else WARN if diff <= HEADING_TOL_FAIL else FAIL
    return _rec(
        name,
        status,
        {
            "HEADING": heading,
            "heading_from_mean_azimuth": head_az,
            "meridian_convergence_deg": conv,
            "abs_diff_deg": diff,
            "mean_azimuth": mean_az,
            "n_pixels": int(rows.size),
        },
        expected,
        f"|heading_from_azimuth - (HEADING + convergence)|; spherical convergence "
        f"(R={radius:.0f} m; {sat_note}); look direction {look_dir}",
    )


def _static_diagonal(inp, bursts=None) -> float:
    """Ground diagonal in metres of the OPERA static layers; 0.0 when they cannot be read.

    Several ``bursts`` (:func:`dolphin2mintpy.independent_bursts.recorded_bursts`) count together.
    """
    files = [b["static_file"] for b in (bursts or {}).values()] or [inp.get("static_file")]
    if not all(p and Path(p).is_file() for p in files):
        return 0.0
    xs, ys = [], []
    try:
        import h5py

        for path in files:
            with h5py.File(path, "r") as f:
                x, y = f["data/x_coordinates"], f["data/y_coordinates"]
                if x.shape[0] < 2 or y.shape[0] < 2:
                    return 0.0
                xs += [float(x[0]), float(x[-1])]
                ys += [float(y[0]), float(y[-1])]
    except (OSError, KeyError, ValueError):
        return 0.0
    return float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))


def _slant_range_tol(max_range: float) -> float:
    """Radar slantRangeDistance tolerance in metres.

    The layer is stored as float32, so one float32 step at the largest range is the floor
    (about 6 cm at 900 km); above that 1 cm. Far below one output range pixel.
    """
    return max(SLANT_RADAR_TOL_M, float(np.spacing(np.float32(max_range))))


def _check_slant_range(ctx) -> dict:
    from mintpy.utils import utils0

    name = "meta.slant_range"
    sr = ctx.geom("slantRangeDistance") if ctx.geom_path else None
    near = _fattr(ctx.attrs, "STARTING_RANGE")
    dr = _fattr(ctx.attrs, "RANGE_PIXEL_SIZE")
    if sr is None:
        return _rec(name, WARN, None, None, "slantRangeDistance absent; MintPy derives it")
    if near is None or dr is None:
        return _rec(name, WARN, None, None, "STARTING_RANGE/RANGE_PIXEL_SIZE missing; unverified")
    ok = np.isfinite(sr) & (sr != 0)
    if not ok.any():
        return _rec(name, FAIL, None, None, "no valid slantRangeDistance pixels")
    if not ctx.geocoded:
        atr = {
            k: _attr(ctx.attrs, k)
            for k in ("STARTING_RANGE", "RANGE_PIXEL_SIZE", "LENGTH", "WIDTH")
        }
        exp = utils0.range_distance(atr, dimension=1, print_msg=False).astype(np.float64)
        diff = np.where(ok, np.abs(sr - exp[None, :]), 0.0)
        mx = float(diff.max())
        tol = _slant_range_tol(float(exp.max()))
        status = PASS if mx <= tol else FAIL
        return _rec(
            name,
            status,
            {"max_abs_dev_m": mx, "RANGE_PIXEL_SIZE": dr, "STARTING_RANGE": near},
            {"max_abs_dev_m": f"<= {tol:.4g} (float32 step at the largest range, at least 1 cm)"},
            "geometry slantRangeDistance vs utils0.range_distance(STARTING_RANGE, "
            "RANGE_PIXEL_SIZE)",
        )
    # The static layers cover a margin around the burst where Dolphin has no data (and the
    # range there is legitimately shorter than STARTING_RANGE). Only pixels that carry phase in
    # the first, middle and last checked pair must respect the burst's near range.
    data = np.zeros(sr.shape, dtype=bool)
    picks = {
        int(ctx.pairs_idx[0]),
        int(ctx.pairs_idx[len(ctx.pairs_idx) // 2]),
        int(ctx.pairs_idx[-1]),
    }
    for i in sorted(picks):
        unw = read_block(ctx.prod.unw[i], (0, 0, sr.shape[1], sr.shape[0]))
        data |= np.isfinite(unw) & (unw != 0)
    on_data = ok & data
    n_margin = int((ok & ~data).sum())
    if not on_data.any():
        on_data, n_margin = ok, 0
    smin, smax = float(sr[on_data].min()), float(sr[on_data].max())
    # No slant range in the scene can exceed STARTING_RANGE by more than the 3-D extent of the
    # grid (ground diagonal and height span). A coarse bound; the exact test is the per-pixel
    # orbit recomputation in geometry.source_reread.slantRangeDistance.
    length, width = (
        int(_fattr(ctx.attrs, "LENGTH") or sr.shape[0]),
        int(_fattr(ctx.attrs, "WIDTH") or sr.shape[1]),
    )
    dx, dy = _fattr(ctx.attrs, "X_STEP"), _fattr(ctx.attrs, "Y_STEP")
    hgt = ctx.geom("height")
    hspan = (
        float(np.nanmax(hgt) - np.nanmin(hgt))
        if hgt is not None and np.isfinite(hgt).any()
        else 0.0
    )
    upper = None
    if dx is not None and dy is not None:
        diag = float(np.hypot(width * abs(dx), length * abs(dy)))
        # A bounds-cropped Dolphin grid need not touch the burst's near range; the static layer
        # (which spans the whole burst) then sets the extent.
        from dolphin2mintpy.independent_bursts import recorded_bursts

        bursts = recorded_bursts(ctx.manifest)
        diag = max(diag, _static_diagonal(manifest_inputs(ctx.manifest), bursts))
        upper = near + diag + hspan + abs(dr)
    status = PASS if (smin >= near - abs(dr) and smax > smin) else FAIL
    if upper is not None and smax > upper:
        status = FAIL
    return _rec(
        name,
        status,
        {
            "slant_min": smin,
            "slant_max": smax,
            "STARTING_RANGE": near,
            "slant_max_bound": upper,
            "geometry_pixels_outside_data": n_margin,
        },
        {
            "slant_min": f">= STARTING_RANGE - {abs(dr)}",
            "slant_max": "<= STARTING_RANGE + grid diagonal + height span + one pixel",
        },
        "geocoded: slant range of pixels with phase must not start before STARTING_RANGE "
        "(per-pixel grid is not range-aligned) nor exceed it by more than the grid extent; "
        "geometry pixels without phase are the static layer margin and are not tested",
    )


def _check_orbit_direction(ctx) -> dict:
    """``ORBIT_DIRECTION`` must agree with ``HEADING`` (and with the source's pass direction).

    HEADING is the azimuth of the satellite velocity measured clockwise from north, wrapped to
    [-180, 180] (ISCE ``Orbit.getENUHeading``, ``arctan2(v_east, v_north)``, written by this
    package; MintPy documents -12 for ascending and -168 for descending in
    ``utils0.azimuth2heading_angle``). The velocity of an ascending pass has a northward
    component, a descending one a southward component, so the sign of ``cos(HEADING)`` decides:
    ``|HEADING| < 90`` is ascending, ``|HEADING| > 90`` descending (MintPy ``prep_hyp3.py`` uses
    the same rule). A heading further than 45 degrees from the north-south axis is not a
    near-polar orbit and is reported as WARN. The pass direction recorded from the source
    (``extras.acquisition.pass_direction``) must match as well.
    """
    name = "meta.orbit_direction"
    got = _attr(ctx.attrs, "ORBIT_DIRECTION")
    heading = _fattr(ctx.attrs, "HEADING")
    if got is None:
        return _rec(name, WARN, None, None, "ORBIT_DIRECTION missing in stack; unverified")
    word = str(got).strip().upper()
    if word not in ("ASCENDING", "DESCENDING"):
        return _rec(
            name, FAIL, got, "ASCENDING or DESCENDING", "ORBIT_DIRECTION is not a pass direction"
        )
    if heading is None:
        return _rec(name, WARN, {"ORBIT_DIRECTION": word}, None, "HEADING missing; unverified")
    north = float(np.cos(np.deg2rad(heading)))
    implied = "ASCENDING" if north > 0 else "DESCENDING"
    extras = (ctx.manifest or {}).get("extras") or {}
    src = (extras.get("acquisition") or {}).get("pass_direction")
    src_word = str(src).strip().upper() if src else None
    measured = {
        "ORBIT_DIRECTION": word,
        "HEADING": heading,
        "north_component_of_velocity": north,
        "direction_implied_by_heading": implied,
        "source_pass_direction": src_word,
    }
    expected = {
        "ORBIT_DIRECTION": "ASCENDING if |HEADING| < 90 else DESCENDING, and the source's value"
    }
    problems = []
    if implied != word:
        problems.append(f"HEADING {heading:.2f} implies {implied} (cos = {north:+.3f})")
    if src_word and src_word != word:
        problems.append(f"the source recorded {src_word} in the manifest")
    if problems:
        return _rec(name, FAIL, measured, expected, "; ".join(problems))
    if abs(north) < np.cos(np.deg2rad(45.0)):
        return _rec(
            name,
            WARN,
            measured,
            expected,
            f"HEADING {heading:.1f} is more than 45 degrees from the north-south axis; "
            "not a near-polar orbit",
        )
    return _rec(
        name,
        PASS,
        measured,
        expected,
        "sign of cos(HEADING) (velocity north component) and the manifest pass direction"
        if src_word
        else "sign of cos(HEADING) (velocity north component); no source pass direction recorded",
    )


# ---- independent perpendicular baseline (a sign flip or a scale error leaves the closure test
# intact, so the stored values are recomputed from the orbits)
#: No longer limits the check: every stored pair is recomputed (the cost is one orbit read per
#: date, and an error can sit on dates that a sample of pairs does not touch).
BPERP_SAMPLE_PAIRS = 10
#: |slope of stored vs recomputed - 1|. The slopes of the real stacks differ from 1 by at most
#: 1e-4 (ISCE2 against ISCE's burst mean, OPERA at the scene points), a 1 % scale error is a FAIL.
BPERP_SLOPE_TOL = 0.01
BPERP_ABS_TOL = 3.0  # m, max |stored - recomputed| below which a pair is never a failure
#: ISCE2: fraction of max |recomputed| allowed above BPERP_ABS_TOL. ISCE's value is its mean over
#: the burst grid and ours is one point; they differ by at most 0.15 % in the real stacks.
BPERP_ISCE2_REL_TOL = 0.01
#: OPERA scene points 5 km from the target: fraction of max |recomputed| (observed up to 0.3 %).
BPERP_REL_TOL = 0.05
#: OPERA, stored vs independent value at the same target (m). The two interpolations (cubic
#: Hermite against degree-7 Lagrange) differ by 0.5 to 4.3 mm in the real stacks; the floor is
#: about 4.6 times the largest. The difference does not scale with the baseline, so there is no
#: relative term.
BPERP_OPERA_ABS_TOL = 0.02


def _isce_tops_files(ctx):
    """``(isce_dir, reference xml)`` of the ISCE2 topsStack the manifest points to, or raise."""
    extras = (ctx.manifest or {}).get("extras") or {}
    iw = extras.get("isce2") or {}
    loader_in = (extras.get("loader") or {}).get("inputs") or {}
    isce_dir = iw.get("isce_dir") or loader_in.get("--isce-dir")
    meta = iw.get("meta_file") or loader_in.get("--meta-file")
    if not meta:  # older manifests: the path is in the provenance detail of the XML fields
        for fld in ((ctx.manifest or {}).get("fields") or {}).values():
            detail = fld.get("detail", "") if isinstance(fld, dict) else ""
            m = re.search(r"(?:read_isce_xml_metadata|extract_isce_metadata)\((.+)\)", str(detail))
            if m:
                meta = m.group(1)
                break
    if meta and Path(meta).is_file():
        return (Path(isce_dir) if isce_dir else Path(meta).parent.parent), Path(meta)
    if not isce_dir:
        raise FileNotFoundError(
            "manifest records neither the ISCE2 directory nor the reference XML"
        )
    cands = sorted((Path(isce_dir) / "reference").glob("IW*.xml"))
    if not cands:
        raise FileNotFoundError(f"no reference/IW*.xml under {isce_dir}")
    return Path(isce_dir), cands[0]


def _bperp_isce2_series(ctx, dates, ref_date):
    """Bperp of each date vs ``ref_date`` from the IW*.xml orbits at the scene centre.

    Returns ``({label: {date: bperp}}, description)``; orbit parsing, zero-Doppler solution and
    baseline are :mod:`dolphin2mintpy.independent_bperp` (not ``orbit.py``).
    """
    from dolphin2mintpy import independent_bperp as ib

    isce_dir, ref_xml = _isce_tops_files(ctx)
    inp = manifest_inputs(ctx.manifest)
    files = inp.get("geometry_files") or {}
    for base in ("lat", "lon", "hgt"):
        if base not in files:
            raise FileNotFoundError(f"manifest lists no '{base}' geometry file")
    length, width = int(_fattr(ctx.attrs, "LENGTH")), int(_fattr(ctx.attrs, "WIDTH"))
    rows = np.array([length // 2])
    cols = np.array([width // 2])
    yy, xx, _ = _isce_sample_index(ctx, inp, rows, cols)
    lat, lon, hgt = (float(_isce_pixels(files[b], yy, xx)[0]) for b in ("lat", "lon", "hgt"))
    if lat == 0.0 and lon == 0.0:
        raise ValueError("scene-centre latitude/longitude of the source geometry are 0 (no data)")
    target = ib.geodetic_to_ecef(lat, lon, hgt)
    orbits = {}
    for d in sorted({ref_date, *dates}):
        if d == ref_date:
            xml = ref_xml
        else:
            # the product of the date itself; coreg_secondarys/ carries the reference orbit
            xml = isce_dir / "secondarys" / d / ref_xml.name
            if not xml.is_file():
                raise FileNotFoundError(f"no secondarys/{d}/{ref_xml.name} under {isce_dir}")
        orbits[d] = ib.read_isce2_state_vectors(xml)
    series = ib.bperp_series(orbits, target, ref_date)
    return {"centre": series}, (
        f"IW xml orbits of {len(orbits)} dates, target lat {lat:.4f} lon {lon:.4f}"
    )


def _bperp_opera_series(ctx, dates, ref_date):
    """Bperp of each date vs ``ref_date`` from orbits re-read from the CSLC files.

    Computed by :mod:`dolphin2mintpy.independent_bperp` (Lagrange interpolation, bisection
    zero-Doppler, own baseline formula), at the manifest target and at four points 5 km east,
    west, north and south of it. Returns ``({label: {date: bperp}}, description)``.
    """
    from dolphin2mintpy import independent_bperp as ib

    extras = (ctx.manifest or {}).get("extras") or {}
    files = (extras.get("opera") or {}).get("cslc_files") or {}
    tgt = (extras.get("bperp_timeseries") or {}).get("target") or {}
    if not files:
        raise ValueError("manifest lacks opera.cslc_files")
    if not all(k in tgt for k in ("lat", "lon", "height_m")):
        raise ValueError("manifest lacks the Bperp target (bperp_timeseries.target)")
    orbits = {}
    for d in sorted({ref_date, *dates}):
        path = Path(files.get(d, ""))
        if not path.is_file():
            raise FileNotFoundError(f"CSLC of {d} not accessible: {path}")
        orbits[d] = ib.read_cslc_state_vectors(path)
    points = ib.scene_points(float(tgt["lat"]), float(tgt["lon"]), float(tgt["height_m"]))
    series = {k: ib.bperp_series(orbits, x, ref_date) for k, x in points.items()}
    return series, (
        f"orbits re-read from {len(orbits)} CSLC files, independent Lagrange/bisection solution "
        f"at the manifest target (lat {tgt['lat']:.4f}, lon {tgt['lon']:.4f}, "
        f"h {tgt['height_m']:.1f} m) and 4 points {ib.SCENE_OFFSET_M:.0f} m away"
    )


def _align_sign_jumps(series: dict, centre: dict) -> dict:
    """``series`` of a scene point with the sign that ``centre`` has where Bperp is close to 0.

    ``|B x r| / |r|`` keeps the along-track part of ``B`` (0.5 m in a Sentinel-1 example), so the
    signed value does not pass through zero: it jumps from ``-0.55`` to ``+0.55`` m within a few
    kilometres. A value closer to the centre value after a change of sign is on the other side of
    that jump. The centre value itself, where the test is strict, is not changed.
    """
    return {d: -b if abs(-b - centre[d]) < abs(b - centre[d]) else b for d, b in series.items()}


def _check_bperp_independent(ctx) -> dict:
    """Stored Bperp vs a recomputation from the orbits (sign and scale).

    Every stored pair is recomputed as ``b[sec] - b[ref]`` with
    ``b`` the Bperp of each date relative to the reference date, from the orbit of each date.
    The computation is :mod:`dolphin2mintpy.independent_bperp`: Lagrange interpolation of the
    state-vector positions, a bisection solution of the zero-Doppler time and its own
    perpendicular-baseline formula; it imports nothing from ``orbit.py`` or the loader. The
    sign convention is the ISCE2 topsStack one: ``Bperp = |B x r| / |r|`` with the sign of
    ``(r x B) . V_ref``, ``r = X - P_ref``, ``B = P_sec - P_ref``, so a secondary displaced
    from the reference towards ``normalize((P_ref - X) x V_ref)`` is positive.

    ISCE2 reads ``reference/IW*.xml`` and ``secondarys/<date>/IW*.xml`` (the ISCE
    ``baselines/*.txt`` the loader used are not read). The ISCE2 value is ISCE's mean over the
    burst grid and ours is one point, so they differ slightly: a pair fails only where
    they differ by more than ``max(BPERP_ABS_TOL, BPERP_ISCE2_REL_TOL * max|recomputed|)``, and
    the through-origin slope of stored on recomputed must be 1 +- ``BPERP_SLOPE_TOL`` (a sign
    flip gives -1, a scale error 0.5 or 2, a 3 % scale error 0.97).

    OPERA reads ``/metadata/orbit`` of the CSLC files. The loader computes Bperp at one point
    (the burst centre in the manifest), so the independent value at that point must agree to
    ``BPERP_OPERA_ABS_TOL``; the interpolation methods differ by millimetres. At four further
    points 5 km away the looser ``max(BPERP_ABS_TOL, BPERP_REL_TOL * max|recomputed|)`` and the
    slope criterion apply, with the sign jumps near zero removed (:func:`_align_sign_jumps`).
    """
    name = "meta.bperp_independent"
    if ctx.bperp is None or ctx.bperp.shape[0] != ctx.m or ctx.m == 0:
        return _rec(name, WARN, None, None, "bperp dataset missing or malformed; unverified")
    extras = (ctx.manifest or {}).get("extras") or {}
    if ctx.geocoded:
        ref_date = (extras.get("bperp_timeseries") or {}).get("reference_date")
        series_fn = _bperp_opera_series
    else:
        ref_date = (extras.get("isce2") or {}).get("baseline_reference_date")
        series_fn = _bperp_isce2_series
    if not ref_date:
        return _rec(name, WARN, None, None, "manifest lacks the Bperp reference date; unverified")
    pairs, stored = ctx.date_pairs, ctx.bperp
    dates = sorted({d for p in pairs for d in p} - {ref_date})
    try:
        all_series, how = series_fn(ctx, dates, ref_date)
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        ImportError,
    ) as e:
        return _rec(name, WARN, None, None, f"orbit source not accessible: {e}; unverified")
    all_series = {k: _align_sign_jumps(s, all_series["centre"]) for k, s in all_series.items()}
    redone_by_point = {k: np.array([s[b] - s[a] for a, b in pairs]) for k, s in all_series.items()}
    redone = redone_by_point["centre"]
    scale = float(np.max(np.abs(redone)))
    allowed = max(BPERP_ABS_TOL, (BPERP_REL_TOL if ctx.geocoded else BPERP_ISCE2_REL_TOL) * scale)
    den = float(redone @ redone)
    slope = float(stored @ redone) / den if den > 0 else float("nan")
    worst = float(np.abs(stored - redone).max())
    measured = {
        "n_pairs": len(pairs),
        "reference_date": ref_date,
        "slope_stored_on_recomputed": slope,
        "max_abs_diff_m": worst,
        "max_abs_recomputed_m": scale,
    }
    expected = {
        "slope": f"1 +- {BPERP_SLOPE_TOL}",
        "max_abs_diff_m": f"<= {allowed:.2f} (max({BPERP_ABS_TOL}, "
        f"{BPERP_REL_TOL if ctx.geocoded else BPERP_ISCE2_REL_TOL} x max |b|))",
    }
    detail = f"all {len(pairs)} stored pairs; {how}"
    tight_bad = False
    if ctx.geocoded:
        tight = BPERP_OPERA_ABS_TOL
        tight_bad = worst > tight
        expected["max_abs_diff_m"] = (
            f"<= {tight:.3f} at the manifest target; <= {allowed:.2f} at the 4 scene points "
            f"(max({BPERP_ABS_TOL}, {BPERP_REL_TOL} x max |b|))"
        )
        others = {k: v for k, v in redone_by_point.items() if k != "centre"}
        measured["max_abs_diff_scene_points_m"] = {
            k: float(np.abs(stored - v).max()) for k, v in others.items()
        }
        measured["max_abs_diff_centre_m"] = worst
        worst = max([worst, *measured["max_abs_diff_scene_points_m"].values()])
        measured["max_abs_diff_m"] = worst
        for v in others.values():
            d2 = float(v @ v)
            sl = float(stored @ v) / d2 if d2 > 0 else float("nan")
            if not np.isfinite(sl) or abs(sl - 1.0) > BPERP_SLOPE_TOL:
                slope = sl if abs(sl - 1.0) > abs(slope - 1.0) or not np.isfinite(slope) else slope
        measured["slope_stored_on_recomputed"] = slope
    if scale < 1.0:
        status = PASS if worst <= BPERP_ABS_TOL and not tight_bad else FAIL
        detail += "; baselines under 1 m, only the absolute difference is tested"
    else:
        slope_bad = not np.isfinite(slope) or abs(slope - 1.0) > BPERP_SLOPE_TOL
        status = FAIL if (slope_bad or worst > allowed or tight_bad) else PASS
        if status == FAIL and np.isfinite(slope) and slope < -0.5:
            detail += "; the stored Bperp has the opposite sign"
        elif status == FAIL and np.isfinite(slope) and abs(slope - 1.0) > BPERP_SLOPE_TOL:
            detail += f"; the stored Bperp is scaled by {slope:.2f}"
        elif tight_bad:
            detail += "; the stored Bperp differs from the independent value at the same target"
    return _rec(name, status, measured, expected, detail)


# ---- ISCE2 slant range recomputed from the reference XML (internally consistent but wrong
# values pass every self-consistency check, so the range geometry is read from the XML)
SOURCE_STARTING_RANGE_TOL = 0.01  # m
SOURCE_RANGE_PIXEL_RTOL = 1e-6


def _expected_range_axis(sr0: float, dr_full: float, sx: int, x0: int) -> tuple[float, float]:
    """``(STARTING_RANGE, RANGE_PIXEL_SIZE)`` of the looked grid from the full-resolution XML."""
    return sr0 + (x0 + sx // 2) * dr_full, dr_full * sx


def _check_slant_range_source(ctx) -> dict | list:
    """STARTING_RANGE and RANGE_PIXEL_SIZE recomputed from ``reference/IW*.xml`` (ISCE2).

    The full-resolution ``startingrange`` and ``rangepixelsize`` of the first burst are read here
    (not through the loader), then ``RANGE_PIXEL_SIZE = rangepixelsize x RLOOKS`` and
    ``STARTING_RANGE = startingrange + (x0 + RLOOKS // 2) x rangepixelsize``, with RLOOKS the
    Dolphin x stride (from ``dolphin_config.yaml``) and ``x0`` the crop offset in the manifest.
    Both stack attributes must match. ``meta.slant_range`` only tests that the attributes agree
    with the geometry dataset, so a wrong pair written consistently into both passes it.
    """
    name = "meta.slant_range_source"
    if ctx.geocoded:
        return _na(name, "geocoded stack: no ISCE2 reference XML")
    from dolphin2mintpy.independent_source import read_range_geometry

    near, dr = _fattr(ctx.attrs, "STARTING_RANGE"), _fattr(ctx.attrs, "RANGE_PIXEL_SIZE")
    if near is None or dr is None:
        return _rec(name, WARN, None, None, "STARTING_RANGE/RANGE_PIXEL_SIZE missing; unverified")
    strides = ctx.cfg.get("strides")
    off = manifest_inputs(ctx.manifest).get("src_offset_x0y0")
    if not strides or off is None:
        return _rec(
            name, WARN, None, None, "strides or crop offset unavailable; slant range unverified"
        )
    sx, x0 = int(strides[1]), int(off[0])
    try:
        _isce_dir, ref_xml = _isce_tops_files(ctx)
        sr0, dr_full = read_range_geometry(ref_xml)
    except (FileNotFoundError, OSError, ValueError) as e:
        return _rec(name, WARN, None, None, f"reference XML not accessible: {e}; unverified")
    exp_near, exp_dr = _expected_range_axis(sr0, dr_full, sx, x0)
    d_near, d_dr = abs(near - exp_near), abs(dr - exp_dr)
    ok = d_near <= SOURCE_STARTING_RANGE_TOL and d_dr <= SOURCE_RANGE_PIXEL_RTOL * exp_dr
    return _rec(
        name,
        PASS if ok else FAIL,
        {
            "STARTING_RANGE": near,
            "expected_STARTING_RANGE": exp_near,
            "diff_STARTING_RANGE_m": d_near,
            "RANGE_PIXEL_SIZE": dr,
            "expected_RANGE_PIXEL_SIZE": exp_dr,
            "diff_RANGE_PIXEL_SIZE_m": d_dr,
        },
        {
            "diff_STARTING_RANGE_m": f"<= {SOURCE_STARTING_RANGE_TOL}",
            "diff_RANGE_PIXEL_SIZE_m": f"<= {SOURCE_RANGE_PIXEL_RTOL} x expected",
        },
        f"{ref_xml.name}: startingrange {sr0!r}, rangepixelsize {dr_full!r}; RLOOKS {sx}, "
        f"crop offset x0 {x0}; STARTING_RANGE = startingrange + (x0 + RLOOKS // 2) x "
        "rangepixelsize",
    )


# ---- CENTER_LINE_UTC against the acquisition time of the source (MintPy reads it for the
# troposphere and tide steps; a wrong value passes every self-consistency check)
#: ISCE2 stores the whole second of the middle of the burst, so the stored value is up to 1 s
#: early (0.35 to 0.70 s in the real stacks); OPERA stores the middle exactly (0.000 s).
CENTER_LINE_UTC_TOL_ISCE2_S = 1.2
CENTER_LINE_UTC_TOL_OPERA_S = 0.5


def _parse_utc(text: str):
    """``YYYY-MM-DD[ T]HH:MM:SS[.f][Z]`` to a ``datetime`` (no loader code)."""
    import datetime as dt

    return dt.datetime.fromisoformat(str(text).strip().replace("Z", "").replace(" ", "T"))


def _tod(d) -> float:
    return d.hour * 3600.0 + d.minute * 60.0 + d.second + d.microsecond * 1e-6


def _isce2_sensing_mid_s(ref_xml) -> tuple[float, str]:
    """Time of day (s) of the middle of the first burst's sensing interval, parsed here.

    ``reference/IW*.xml`` lists ``burst1``, ``burst2``, ...; each has ``sensingstart`` and
    ``sensingstop`` properties. MintPy's ISCE reader takes the middle of the first burst.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(ref_xml).getroot()
    for comp in root.iter("component"):
        if comp.get("name") != "burst1":
            continue
        vals = {}
        for prop in comp.findall("property"):
            if prop.get("name") in ("sensingstart", "sensingstop"):
                v = prop.find("value")
                if v is not None and v.text:
                    vals[prop.get("name")] = _parse_utc(v.text)
        if len(vals) == 2:
            start, stop = vals["sensingstart"], vals["sensingstop"]
            mid = start + (stop - start) / 2
            return _tod(
                mid
            ), f"{Path(ref_xml).name} burst1 sensingstart {start}, sensingstop {stop}"
    raise ValueError(f"{Path(ref_xml).name}: no burst1 sensingstart/sensingstop")


def _opera_sensing_mid_s(ctx) -> tuple[float, str]:
    """Time of day (s) of the middle of ``sensing_start``/``sensing_stop`` of the reference CSLC."""
    import h5py

    extras = (ctx.manifest or {}).get("extras") or {}
    ref_date = (extras.get("bperp_timeseries") or {}).get("reference_date")
    files = (extras.get("opera") or {}).get("cslc_files") or {}
    if not ref_date or ref_date not in files:
        raise ValueError("manifest lacks the reference date or its CSLC file")
    path = Path(files[ref_date])
    if not path.is_file():
        raise FileNotFoundError(f"CSLC of {ref_date} not accessible: {path}")
    base = "/metadata/processing_information/input_burst_metadata/"

    def times(p):
        with h5py.File(p, "r") as f:

            def txt(key):
                v = f[base + key][()]
                return v.decode() if isinstance(v, bytes | np.bytes_) else str(v)

            return _parse_utc(txt("sensing_start")), _parse_utc(txt("sensing_stop"))

    from dolphin2mintpy.independent_bursts import recorded_bursts, sensing_middle

    bursts = recorded_bursts(ctx.manifest)
    if bursts:
        mid = sensing_middle([b["cslc_files"][ref_date] for b in bursts.values()], times)
        return _tod(mid), f"first start to last stop of {len(bursts)} bursts on {ref_date}"
    start, stop = times(path)
    mid = start + (stop - start) / 2
    return _tod(mid), f"{path.name} sensing_start {start}, sensing_stop {stop}"


def _check_center_line_utc(ctx) -> dict:
    """``CENTER_LINE_UTC`` vs the acquisition time re-read from the source.

    ISCE2: middle of the first burst of ``reference/IW*.xml`` (``sensingstart``/``sensingstop``),
    OPERA: middle of ``sensing_start``/``sensing_stop`` of the reference CSLC. Both are read
    here, not through the loader. The stored value is the time of day in seconds (ISCE2:
    whole seconds); the difference, wrapped at midnight, must be within
    ``CENTER_LINE_UTC_TOL_ISCE2_S`` (ISCE2) or ``CENTER_LINE_UTC_TOL_OPERA_S`` (OPERA). The
    start of the sensing interval instead of its middle is 1.55 s early and fails for OPERA.
    Without the source files the check is WARN (unverified).
    """
    name = "meta.center_line_utc"
    stored = _fattr(ctx.attrs, "CENTER_LINE_UTC")
    if stored is None:
        return _rec(name, WARN, None, None, "CENTER_LINE_UTC missing; unverified")
    try:
        if ctx.geocoded:
            exp, how = _opera_sensing_mid_s(ctx)
        else:
            _isce_dir, ref_xml = _isce_tops_files(ctx)
            exp, how = _isce2_sensing_mid_s(ref_xml)
    except (FileNotFoundError, OSError, ValueError, KeyError, ImportError) as e:
        return _rec(name, WARN, None, None, f"acquisition time not accessible: {e}; unverified")
    diff = (stored - exp + 43200.0) % 86400.0 - 43200.0
    tol = CENTER_LINE_UTC_TOL_OPERA_S if ctx.geocoded else CENTER_LINE_UTC_TOL_ISCE2_S
    return _rec(
        name,
        PASS if abs(diff) <= tol else FAIL,
        {"CENTER_LINE_UTC": stored, "source_mid_s": exp, "diff_s": diff},
        {"abs_diff_s": f"<= {tol}"},
        f"{how}; time of day of the middle of the sensing interval",
    )


# ---- OPERA AZIMUTH_PIXEL_SIZE: the ground size of one azimuth line, from the orbit speed
AZIMUTH_PIXEL_RTOL = 1e-3  # the loader's value is taken at the grid centre, ours at the burst
# centre; speed over radius changes by about 1e-5 over that distance


def _check_azimuth_pixel_size(ctx) -> dict:
    """OPERA ``AZIMUTH_PIXEL_SIZE`` vs ``|v| dt R / |r| x ALOOKS`` from the reference orbit.

    ``v`` and ``r`` are the velocity and position of the reference orbit at the zero-Doppler time
    of the manifest target (:mod:`dolphin2mintpy.independent_bperp`), ``dt`` the
    ``azimuth_time_interval`` of the reference CSLC, ``R`` the Earth radius and ``ALOOKS`` the
    Dolphin y stride. The attribute enters MintPy's resolution scaling; nothing else in the stack
    ties it to the source. For ISCE2 the pixel size comes from the XML and an error in it also
    changes ``NCORRLOOKS``, which ``meta.ncorrlooks`` tests.
    """
    name = "meta.azimuth_pixel_size"
    if not ctx.geocoded:
        return _na(name, "radar-coordinate stack: covered by meta.ncorrlooks")
    got = _fattr(ctx.attrs, "AZIMUTH_PIXEL_SIZE")
    if got is None:
        return _rec(name, FAIL, None, None, "AZIMUTH_PIXEL_SIZE missing in the stack")
    strides = _loader_strides(ctx)
    extras = (ctx.manifest or {}).get("extras") or {}
    files = (extras.get("opera") or {}).get("cslc_files") or {}
    ref = (extras.get("bperp_timeseries") or {}).get("reference_date")
    tgt = (extras.get("bperp_timeseries") or {}).get("target") or {}
    if strides is None or ref not in files or not all(k in tgt for k in ("lat", "lon", "height_m")):
        return _rec(name, WARN, None, None, "strides, reference CSLC or target unavailable")
    try:
        import h5py

        from dolphin2mintpy import independent_bperp as ib

        path = Path(files[ref])
        sv = ib.read_cslc_state_vectors(path)
        x = ib.geodetic_to_ecef(float(tgt["lat"]), float(tgt["lon"]), float(tgt["height_m"]))
        _t, p, v = ib.zero_doppler(sv, x)
        with h5py.File(path, "r") as f:
            dt_az = float(
                f["/metadata/processing_information/input_burst_metadata/azimuth_time_interval"][()]
            )
    except (FileNotFoundError, OSError, ValueError, KeyError, ImportError) as e:
        return _rec(name, WARN, None, None, f"reference CSLC not accessible: {e}; unverified")
    exp = float(np.linalg.norm(v)) * dt_az * EARTH_RADIUS / float(np.linalg.norm(p)) * strides[0]
    rel = abs(got - exp) / exp
    return _rec(
        name,
        PASS if rel <= AZIMUTH_PIXEL_RTOL else FAIL,
        {"AZIMUTH_PIXEL_SIZE": got, "expected": exp, "rel_diff": rel},
        {"rel_diff": f"<= {AZIMUTH_PIXEL_RTOL}"},
        f"|v| {float(np.linalg.norm(v)):.2f} m/s x {dt_az:.6g} s x R / |r| x ALOOKS {strides[0]} "
        f"from {path.name}",
    )


def _isce2_input_trace(ctx, inp):
    """Crop offset of the Dolphin inputs, traced here through their VRT chains.

    Returns ``(offset, proof, detail)``: ``offset`` is the common ``(x0, y0)`` (``ValueError`` if
    the inputs disagree) and ``proof`` says why it is certain, or is ``None``. Certain means
    every input chain ends in a raster of the full-resolution geometry grid, or the offset is
    ``(0, 0)`` and every input already has that size (there is no room to cut a window).
    """
    from dolphin2mintpy.independent_source import trace_crop_chain

    files = ctx.cfg.get("cslc_file_list") or []
    if not files:
        raise ValueError("dolphin_config.yaml lists no input files")
    work = Path(ctx.prod.work_dir) if getattr(ctx, "prod", None) else Path(ctx.dolphin_dir)
    roots = [work, work.parent]
    with contextlib.suppress(FileNotFoundError, OSError, ValueError):
        roots.append(_isce_tops_files(ctx)[0].parent)
    traces, missing = [], 0
    for f in files:
        p = Path(f)
        cands = [p] if p.is_absolute() else [*(r / p for r in roots), p]
        found = next((c for c in cands if c.exists()), None)
        if found is None:
            missing += 1
            continue
        traces.append(trace_crop_chain(found))
    if not traces:
        raise FileNotFoundError(f"none of the {len(files)} Dolphin input files could be opened")
    offsets = sorted({t.offset for t in traces})
    if len(offsets) > 1:
        raise ValueError(f"the Dolphin input VRTs disagree on the crop offset: {offsets}")
    offset = offsets[0]
    detail = f"{len(traces)} input chain(s) traced here"
    if missing:
        detail += f", {missing} input file(s) not found"
    files_g = inp.get("geometry_files") or {}
    full = None
    if inp.get("geometry_extension") == ".rdr.full" and "hgt" in files_g:
        with _raster_open(files_g["hgt"]) as ds:
            full = (ds.height, ds.width)
    if full is None:
        full = (
            tuple(
                (((ctx.manifest or {}).get("extras") or {}).get("isce2") or {})
                .get("geometry", {})
                .get("geometry_full_res_shape_LW", ())
            )
            or None
        )
    if full is None:
        return offset, None, detail + "; the full-resolution geometry size is unknown"
    if all(t.grid is not None and t.grid == tuple(full) for t in traces):
        return offset, f"every chain ends in a raster of the full grid {tuple(full)}", detail
    if offset == (0, 0) and all(t.size is not None and t.size == tuple(full) for t in traces):
        return offset, f"the inputs have the full-resolution size {tuple(full)}", detail
    return offset, None, detail + f"; the full-resolution geometry is {tuple(full)} (L, W)"


def _check_source_offset(ctx) -> dict:
    """Where the Dolphin grid sits inside the source grid, found again from the source files.

    The geometry layers are read at ``offset + stride // 2 + index x stride``, so a wrong
    offset written consistently into the manifest and into the layers passes every comparison
    that takes the offset from the manifest. This check derives it independently.

    * OPERA: the offset of the stack corner (``X_FIRST``, ``Y_FIRST``) inside the grid of the
      static file, from the coordinate vectors of that file.
    * ISCE2: the crop offset of the Dolphin input VRTs, traced through every VRT level. It is
      compared when it is certain (see :func:`_isce2_input_trace`); a trace that is not certain
      gives WARN, since a crop made by other means leaves no trace in the files.

    A difference is a FAIL.
    """
    name = "geometry.source_offset"
    inp = manifest_inputs(ctx.manifest)
    if not inp:
        return _rec(name, WARN, None, None, "manifest inputs missing; offset unverified")
    if ctx.geocoded:
        rec = inp.get("static_offset_xy")
        if not inp.get("static_file"):
            return _na(name, "the manifest records no static file")
        if rec is None:
            return _rec(name, WARN, None, None, "manifest lacks static_offset_xy; unverified")
        try:
            off = _independent_static_offset(ctx, inp)
            wrong = _burst_offset_differences(ctx)
        except (FileNotFoundError, OSError, ValueError, KeyError) as e:
            return _rec(name, WARN, None, None, f"static grid not readable: {e}; unverified")
        if wrong:
            what = "per burst: offset in the manifest, offset from the file"
            return _rec(name, FAIL, wrong, {"static_offset_xy": "equal"}, what)
        rec = tuple(int(v) for v in rec)
        ok = rec == tuple(off)
        return _rec(
            name,
            PASS if ok else FAIL,
            {"manifest_static_offset_xy": list(rec), "static_file_offset_xy": list(off)},
            {"static_offset_xy": "equal"},
            "stack corner against the coordinate vectors of the static file"
            + ("" if ok else f"; the manifest and the layers use {rec}, the files give {off}"),
        )
    rec = inp.get("src_offset_x0y0")
    if rec is None:
        return _rec(name, WARN, None, None, "manifest lacks src_offset_x0y0; unverified")
    rec = tuple(int(v) for v in rec)
    try:
        off, proof, detail = _isce2_input_trace(ctx, inp)
    except (FileNotFoundError, OSError, ValueError, KeyError) as e:
        status = FAIL if "disagree" in str(e) else WARN
        return _rec(name, status, {"manifest_src_offset_x0y0": list(rec)}, None, f"{e}")
    measured = {"manifest_src_offset_x0y0": list(rec), "traced_src_offset_x0y0": list(off)}
    if proof is None:
        return _rec(
            name,
            WARN,
            measured,
            None,
            f"the crop offset is not certain from the files ({detail}); unverified"
            + ("" if rec == off else f"; the trace gives {off}, the manifest {rec}"),
        )
    ok = rec == off
    return _rec(
        name,
        PASS if ok else FAIL,
        measured,
        {"src_offset_x0y0": "equal"},
        f"{detail}; certain because {proof}"
        + ("" if ok else f"; the manifest and the layers use {rec}, the inputs give {off}"),
    )


def _burst_offset_differences(ctx) -> dict:
    """``{burst: [manifest offset, offset from the file]}`` of the bursts where the two differ."""
    from dolphin2mintpy.independent_bursts import corner_offset, recorded_bursts

    x0, y0 = _fattr(ctx.attrs, "X_FIRST"), _fattr(ctx.attrs, "Y_FIRST")
    wrong = {}
    for burst, b in recorded_bursts(ctx.manifest).items():
        have = [int(v) for v in b["static_offset_xy"]]
        want = list(corner_offset(b["static_file"], x0, y0))
        if have != want:
            wrong[burst] = [have, want]
    return wrong


def _check_dem_georef(ctx) -> dict | list:
    """The DEM behind an OPERA ``height`` layer: half-pixel ISCE2 ``.vrt`` trap.

    Re-detected from the DEM file and its ISCE ``.xml``/``.hdr`` sidecar (see
    :mod:`dolphin2mintpy.sources.dem_georef`). PASS: no sidecar, georeference equal to the
    sidecar corner, or the half-pixel shift found and corrected by the loader. WARN: the shift
    is present and was not corrected (correction off, or a manifest without the DEM georeference
    record), the sidecar disagrees with the georeference in another way, or the DEM cannot be
    inspected.
    """
    name = "geometry.dem_georef"
    inp = manifest_inputs(ctx.manifest)
    dem = inp.get("dem_file")
    if not ctx.geocoded:
        return _na(name, "radar-coordinate stack: no DEM warped onto the grid")
    if ctx.manifest is None:
        return _rec(name, WARN, None, None, "metadata_manifest.json missing; unverified")
    if not dem:
        return _na(name, "the manifest records no DEM file")
    from dolphin2mintpy.sources.dem_georef import detect_dem_georef

    recorded = ((ctx.manifest.get("extras") or {}).get("opera") or {}).get("dem_georef")
    if not Path(dem).exists():
        return _rec(name, WARN, None, None, f"DEM {dem} not accessible; unverified")
    # report only: the correction flag is the loader's, this check never changes the stack
    g = detect_dem_georef(dem, enabled=True)
    measured = {
        "status": g.status,
        "sidecar": g.sidecar,
        "shift_m_east_north": list(g.shift_m) if g.shift_m else None,
        "manifest_applied": None if recorded is None else bool(recorded.get("applied")),
    }
    expected = {"half_pixel_shift": "absent, or corrected by the loader"}
    if g.status in ("no_sidecar", "consistent"):
        return _rec(name, PASS, measured, expected, g.message)
    if g.status == "half_pixel":
        if recorded is not None and recorded.get("applied"):
            return _rec(
                name,
                PASS,
                measured,
                expected,
                "half-pixel shift of the DEM georeference present and corrected by the loader; "
                + g.message,
            )
        why = (
            "the loader's correction was off"
            if recorded is not None
            else "the manifest has no DEM georeference record (loaded without the check)"
        )
        return _rec(
            name,
            WARN,
            measured,
            expected,
            f"height was warped from a DEM shifted by half a pixel ({why}). Reload with the "
            f"correction on and give the ISCE .xml or .vrt together with its sidecar files; a "
            f"GeoTIFF or VRT copied from the shifted .vrt keeps the shift and cannot be "
            f"detected. {g.message}",
        )
    return _rec(name, WARN, measured, expected, f"{g.status}: {g.message}")


def _check_xy_first(ctx) -> dict:
    name = "geo.x_first_y_first"
    if not ctx.geocoded:
        return _na(name, "radar-coordinate stack")
    if ctx.grid is None:
        return _rec(name, FAIL, None, None, f"Dolphin rasters unreadable: {ctx.grid_error}")
    gt = ctx.grid.geotransform
    exp = {"X_FIRST": gt[0], "X_STEP": gt[1], "Y_FIRST": gt[3], "Y_STEP": gt[5]}
    got, problems = {}, []
    for k, e in exp.items():
        v = _fattr(ctx.attrs, k)
        got[k] = v
        step = abs(gt[1]) if k.startswith("X") else abs(gt[5])
        if v is None or abs(v - e) > 1e-6 * max(step, 1e-12):
            problems.append(f"{k} {v} != GeoTIFF {e}")
    return _rec(
        name,
        FAIL if problems else PASS,
        got,
        exp,
        "; ".join(problems) or "pixel-corner origin and steps equal the Dolphin GeoTIFF",
    )


def _check_epsg_utm(ctx) -> dict:
    name = "geo.epsg_utm_zone"
    if not ctx.geocoded:
        return _na(name, "radar-coordinate stack")
    epsg = _fattr(ctx.attrs, "EPSG")
    epsg = int(epsg) if epsg is not None else None
    zone = _attr(ctx.attrs, "UTM_ZONE")
    raster = ctx.grid.epsg if ctx.grid is not None else None
    problems = []
    zone_epsg = None
    if zone is not None:
        z = str(zone).strip().upper()
        digits = "".join(c for c in z if c.isdigit())
        hemi = z[len(digits) :][:1] or "N"
        if digits and hemi in "NS":
            zone_epsg = (32600 if hemi == "N" else 32700) + int(digits)
        else:
            problems.append(f"cannot parse UTM_ZONE {zone!r}")
    if epsg is None:
        problems.append("EPSG missing")
    if raster is not None and epsg is not None and epsg != raster:
        problems.append(f"EPSG {epsg} != raster {raster}")
    if zone_epsg is not None and epsg is not None and zone_epsg != epsg:
        problems.append(f"UTM_ZONE {zone} implies EPSG {zone_epsg}, attr EPSG {epsg}")
    if zone is None and raster is not None and 32601 <= raster <= 32760:
        problems.append("UTM_ZONE missing for a UTM raster")
    return _rec(
        name,
        FAIL if problems else PASS,
        {"EPSG": epsg, "UTM_ZONE": zone, "raster_EPSG": raster, "zone_implied_EPSG": zone_epsg},
        {"EPSG": "== raster EPSG == EPSG implied by UTM_ZONE"},
        "; ".join(problems) or "EPSG, UTM_ZONE and raster CRS agree",
    )


def _centre_incidence(inc) -> tuple[float | None, str]:
    """MintPy's ``CENTER_INCIDENCE_ANGLE`` of an incidence array: the ``[L//2, W//2]`` pixel.

    An invalid centre (zero or NaN) falls back to the mean of the valid pixels; ``None`` when no
    pixel is valid.
    """
    good = np.isfinite(inc) & (inc != 0)
    if not good.any():
        return None, "no valid pixel"
    length, width = inc.shape
    if good[length // 2, width // 2]:
        return float(inc[length // 2, width // 2]), f"pixel [{length // 2}, {width // 2}]"
    return float(inc[good].mean()), "centre pixel invalid; mean of the valid pixels"


def _check_center_inc(ctx) -> list:
    name = "meta.center_incidence_angle"
    c = _fattr(ctx.attrs, "CENTER_INCIDENCE_ANGLE")
    inc = ctx.geom("incidenceAngle") if ctx.geom_path else None
    if inc is None:
        return [_rec(name, WARN, c, None, "incidenceAngle missing; unverified")]
    if c is None:
        return [_rec(name, WARN, None, None, "CENTER_INCIDENCE_ANGLE missing; unverified")]
    centre, how = _centre_incidence(inc)
    if centre is None:
        return [_rec(name, FAIL, c, None, "no valid incidenceAngle pixels")]
    diff = abs(c - centre)
    mean = float(inc[np.isfinite(inc) & (inc != 0)].mean())
    return [
        _rec(
            name,
            PASS if diff <= INCIDENCE_TOL else FAIL,
            {"CENTER_INCIDENCE_ANGLE": c, "geometry_centre": centre, "abs_diff_deg": diff},
            {"abs_diff_deg": f"<= {INCIDENCE_TOL}"},
            f"attribute vs incidenceAngle at the centre of the grid ({how}), the rule MintPy "
            "applies when it writes the attribute",
        ),
        _rec(
            "info.incidence_mean",
            INFO,
            {
                "geometry_mean": mean,
                "geometry_centre": centre,
                "mean_minus_centre_deg": mean - centre,
            },
            None,
            "mean incidenceAngle over the valid pixels, for reference; not compared with the "
            "attribute",
        ),
    ]


# ---- metadata that changes MintPy results when it is wrong (looks, platform, corners)
NCORRLOOKS_RTOL = 1e-6


def _manifest_field(ctx, key) -> dict | None:
    field_ = ((ctx.manifest or {}).get("fields") or {}).get(key)
    return field_ if isinstance(field_, dict) else None


def _loader_strides(ctx):
    """Strides ``(sy, sx)`` of the Dolphin run (``dolphin_config.yaml``), or None."""
    strides = ctx.cfg.get("strides")
    return (int(strides[0]), int(strides[1])) if strides else None


def _swath_key(ctx) -> str:
    """Subswath of the stack; of the primary burst when several bursts were merged."""
    extras = (ctx.manifest or {}).get("extras") or {}
    primary = re.search(r"iw\d$", str((extras.get("opera") or {}).get("primary_burst") or ""), re.I)
    if primary:
        return primary.group(0).upper()
    swaths = (extras.get("acquisition") or {}).get("subswaths")
    return str(swaths[0]).upper() if swaths else "IW2"


def _expected_ncorrlooks(ctx) -> tuple[float | None, str]:
    """``NCORRLOOKS`` the loader derives from the Dolphin config and the stack attributes.

    ISCE2: ``Nw / ((rangeRes / dr) * (azimuthRes / da))`` with ``Nw = (2 hy + 1) (2 hx + 1)``
    from ``phase_linking.half_window``, ``dr``, ``da`` the full-resolution pixel sizes
    (``RANGE_PIXEL_SIZE / RLOOKS``, ``AZIMUTH_PIXEL_SIZE / ALOOKS``) and the resolutions of the
    reference XML. OPERA: ``Nw dx dy / (rangeRes / sin(inc) az_res)`` with the CSLC pixel
    spacing ``dx = |X_STEP| / RLOOKS``, ``dy = |Y_STEP| / ALOOKS``, the swath resolutions of
    MintPy's sensor table and ``CENTER_INCIDENCE_ANGLE``. Without ``half_window`` the loader
    uses ``RLOOKS * ALOOKS`` (ISCE2) or the stride cell area (OPERA).
    """
    strides = _loader_strides(ctx)
    if strides is None:
        return None, "strides unavailable"
    sy, sx = strides
    hw = ctx.cfg.get("half_window")
    nw = (2 * int(hw[0]) + 1) * (2 * int(hw[1]) + 1) if hw else None
    if ctx.geocoded:
        from mintpy.objects import sensor

        inc = _fattr(ctx.attrs, "CENTER_INCIDENCE_ANGLE")
        xs, ys = _fattr(ctx.attrs, "X_STEP"), _fattr(ctx.attrs, "Y_STEP")
        if None in (inc, xs, ys) or not 0 < inc < 90:
            return None, "CENTER_INCIDENCE_ANGLE/X_STEP/Y_STEP unavailable"
        table = sensor.SENSOR_DICT["sen"]
        res = table.get(_swath_key(ctx)) or table["IW2"]
        cell = abs(xs) * abs(ys)
        area = cell / (sx * sy) * nw if nw else cell
        ground = res["range_resolution"] / np.sin(np.deg2rad(inc))
        how = "OPERA formula" if nw else "OPERA stride formula (half_window missing)"
        return area / (ground * res["azimuth_resolution"]), how
    dr, da = _fattr(ctx.attrs, "RANGE_PIXEL_SIZE"), _fattr(ctx.attrs, "AZIMUTH_PIXEL_SIZE")
    if dr is None or da is None:
        return None, "RANGE_PIXEL_SIZE/AZIMUTH_PIXEL_SIZE unavailable"
    try:
        from dolphin2mintpy.sources.isce_xml import nominal_resolution

        _dir, ref_xml = _isce_tops_files(ctx)
        resolution = nominal_resolution(ref_xml)
    except (FileNotFoundError, OSError, ValueError, KeyError) as e:
        return None, f"reference XML not accessible ({e})"
    if resolution is None:
        return None, f"swath of {ref_xml.name} not in MintPy's sensor table"
    rg_res, az_res = resolution
    dr, da = dr / sx, da / sy
    cells = nw if nw else sx * sy
    how = "ISCE2 formula" if nw else "ISCE2 stride formula (half_window missing)"
    return cells / ((rg_res / dr) * (az_res / da)), how


def _check_ncorrlooks(ctx) -> dict:
    """``NCORRLOOKS``: present, finite, > 1 and equal to the loader's derivation.

    MintPy reads the attribute in ``ifgram_inversion`` (the number of looks that sets the weight
    of every interferogram), in ``utils.attribute`` (multilook scaling) and in its SNAPHU
    wrapper. A missing attribute makes it fall back to ``ALOOKS * RLOOKS / 1.94``; a value of 1
    gives every pair the lowest weight.
    The check compares the attribute with the manifest and, unless the loader recorded a user
    override, with the value recomputed from the Dolphin configuration.
    """
    name = "meta.ncorrlooks"
    got = _fattr(ctx.attrs, "NCORRLOOKS")
    if got is None:
        return _rec(
            name,
            FAIL,
            None,
            "finite, > 1",
            "NCORRLOOKS missing in the stack; MintPy would estimate it as ALOOKS * RLOOKS / 1.94",
        )
    if not np.isfinite(got) or got <= 1.0:
        return _rec(name, FAIL, got, "finite, > 1", "NCORRLOOKS is not a finite value above 1")
    problems, notes = [], []
    fld = _manifest_field(ctx, "NCORRLOOKS")
    recorded = None
    if fld is not None:
        recorded = fld.get("value")
        if recorded is None or abs(got - float(recorded)) > NCORRLOOKS_RTOL * abs(float(recorded)):
            problems.append(f"the manifest recorded {recorded}")
        if fld.get("source") == "user":
            return _rec(
                name,
                FAIL if problems else PASS,
                {"NCORRLOOKS": got, "manifest": recorded},
                {"NCORRLOOKS": "== manifest"},
                "; ".join(
                    [*problems, "user override (--ncorrlooks); the derivation is not repeated"]
                ),
            )
    derived, how = _expected_ncorrlooks(ctx)
    if derived is not None:
        if abs(got - derived) > NCORRLOOKS_RTOL * abs(derived):
            problems.append(f"{how} gives {derived:.6g}")
        notes.append(f"recomputed with the {how}")
    else:
        notes.append(f"not recomputed: {how}")
    status = FAIL if problems else PASS
    if derived is None and fld is None:
        status = WARN
        notes.append("no manifest either; only plausibility tested")
    return _rec(
        name,
        status,
        {"NCORRLOOKS": got, "manifest": recorded, "recomputed": derived},
        {"NCORRLOOKS": "finite, > 1, == manifest == recomputed"},
        "; ".join(problems + notes),
    )


def _check_looks(ctx) -> dict:
    """``ALOOKS`` and ``RLOOKS`` present and equal to the Dolphin strides (y, x)."""
    name = "meta.looks"
    strides = _loader_strides(ctx)
    if strides is None:
        return _rec(name, WARN, None, None, "strides not in dolphin_config.yaml; unverified")
    got = (_fattr(ctx.attrs, "ALOOKS"), _fattr(ctx.attrs, "RLOOKS"))
    problems = []
    for label, value, want in (("ALOOKS", got[0], strides[0]), ("RLOOKS", got[1], strides[1])):
        if value is None:
            problems.append(f"{label} missing")
        elif value != want:
            problems.append(f"{label} {value:g} != stride {want}")
    return _rec(
        name,
        FAIL if problems else PASS,
        {"ALOOKS": got[0], "RLOOKS": got[1]},
        {"ALOOKS": strides[0], "RLOOKS": strides[1]},
        "; ".join(problems) or "ALOOKS and RLOOKS equal the Dolphin strides (y, x)",
    )


def _check_platform(ctx) -> dict:
    """``PLATFORM`` is MintPy's Sentinel-1 name (``sen``) and ``D2M_MISSION`` names Sentinel-1.

    MintPy reads ``PLATFORM`` in ``smallbaselineApp`` (``Envisat`` switches the local oscillator
    drift correction on), in ``sensor.get_unavco_mission_name`` and in ``view``. The loader reads
    Sentinel-1 products only, so any other sensor is a changed attribute. Other spellings of a
    Sentinel-1 name give the same MintPy result but are not the value the loader writes (WARN).
    The exact missions (``S1C,S1D``) are in ``D2M_MISSION`` and must name Sentinel-1 units and
    equal the manifest.
    """
    name = "meta.platform"
    from mintpy.objects import sensor

    got = _attr(ctx.attrs, "PLATFORM")
    if got is None or not str(got).strip():
        return _rec(name, FAIL, None, "a MintPy sensor name", "PLATFORM missing in the stack")
    std = sensor.standardize_sensor_name(str(got))
    problems, notes = [], []
    if is_sentinel1(got):
        std = "sen"  # includes S1C and S1D, which MintPy 1.6.4's table lacks
        if str(got) != "sen":
            notes.append(f"PLATFORM {got!r} is a Sentinel-1 name but the loader writes 'sen'")
    elif std not in sensor.SENSOR_NAME_VARIATION:
        problems.append(f"{got!r} is not in MintPy's sensor table")
    else:
        problems.append(f"{got!r} is sensor {std!r}; the loader reads Sentinel-1 only")
    fld = _manifest_field(ctx, "PLATFORM")
    if fld is not None and str(fld.get("value")) != str(got):
        problems.append(f"the manifest recorded {fld.get('value')!r}")
    mission = _attr(ctx.attrs, "D2M_MISSION")
    mfld = _manifest_field(ctx, "D2M_MISSION")
    if mission is None or not str(mission).strip():
        notes.append("D2M_MISSION missing: the exact missions are not recorded")
    else:
        units = [u.strip() for u in str(mission).split(",") if u.strip()]
        bad = [u for u in units if not is_sentinel1(u)]
        if not units or bad:
            problems.append(f"D2M_MISSION {mission!r} names {bad or 'no unit'}, not Sentinel-1")
        if mfld is not None and str(mfld.get("value")) != str(mission):
            problems.append(f"the manifest recorded D2M_MISSION {mfld.get('value')!r}")
    return _rec(
        name,
        FAIL if problems else WARN if notes else PASS,
        {"PLATFORM": got, "mintpy_sensor": std, "D2M_MISSION": mission},
        {
            "PLATFORM": "sen",
            "D2M_MISSION": "Sentinel-1 unit(s)",
            "manifest": fld.get("value") if fld else None,
        },
        "; ".join(problems + notes)
        or "PLATFORM is MintPy's Sentinel-1 name and D2M_MISSION names Sentinel-1 units",
    )


def _check_latlon_complete(ctx, accs) -> dict | list:
    """Radar ``latitude``/``longitude``: every pixel finite and non-zero (whole array).

    A block of zeros in either layer puts the geocoding of that block in the wrong place
    without any other change. The whole array is read (not a sample); zeros or NaN on pixels
    that carry phase are a FAIL, outside the phase footprint a WARN.
    """
    name = "geometry.latlon_complete"
    if ctx.geocoded:
        return _na(name, "geocoded stack: no latitude/longitude layers")
    if ctx.geom_path is None:
        return _rec(name, FAIL, None, None, "geometry file missing")
    lat, lon = ctx.geom("latitude"), ctx.geom("longitude")
    if lat is None or lon is None:
        return _rec(name, FAIL, None, None, "latitude/longitude missing in the radar geometry")
    bad = ~(np.isfinite(lat) & (lat != 0) & np.isfinite(lon) & (lon != 0))
    n_bad = int(bad.sum())
    measured = {
        "pixels": int(lat.size),
        "bad_pixels": n_bad,
        "finite_nonzero_fraction": float(1.0 - n_bad / lat.size),
    }
    expected = {"finite_nonzero_fraction": 1.0}
    if n_bad == 0:
        return _rec(name, PASS, measured, expected, "latitude and longitude are complete")
    phase = None if accs is None else accs.get("_any_valid_phase")
    if phase is not None and phase.shape == bad.shape:
        n_on_phase = int((bad & phase).sum())
        measured["bad_pixels_on_valid_phase"] = n_on_phase
        if n_on_phase == 0:
            return _rec(
                name, WARN, measured, expected, "zero or NaN latitude/longitude outside the phase"
            )
    return _rec(
        name,
        FAIL,
        measured,
        expected,
        f"{n_bad} pixel(s) with zero or non-finite latitude/longitude",
    )


def _check_corner_ref(ctx) -> dict:
    """``LAT_REF1..4`` / ``LON_REF1..4`` of a geocoded stack equal the grid corners.

    The corners are in the units of the grid (metres for UTM, ``Y_UNIT = meters``), ordered as
    :func:`dolphin2mintpy.independent_source.expected_corners` does (MintPy's ``prep_hyp3``
    convention; the loader's own table in ``geometry.py`` is not used);
    ``save_hdfeos5`` converts them to degrees with ``utm2latlon`` when ``Y_UNIT`` is not degrees.
    """
    name = "geo.corner_ref"
    if not ctx.geocoded:
        return _na(name, "radar-coordinate stack")
    keys = [f"{p}_REF{i}" for p in ("LAT", "LON") for i in range(1, 5)]
    got = {k: _fattr(ctx.attrs, k) for k in keys}
    if any(v is None for v in got.values()):
        return _rec(name, FAIL, got, None, "LAT_REF/LON_REF missing in the stack")
    x0, dx = _fattr(ctx.attrs, "X_FIRST"), _fattr(ctx.attrs, "X_STEP")
    y0, dy = _fattr(ctx.attrs, "Y_FIRST"), _fattr(ctx.attrs, "Y_STEP")
    length, width = _fattr(ctx.attrs, "LENGTH"), _fattr(ctx.attrs, "WIDTH")
    if None in (x0, dx, y0, dy, length, width):
        return _rec(name, WARN, got, None, "grid attributes missing; unverified")
    look = "left" if str(_attr(ctx.attrs, "ANTENNA_SIDE", "-1")).strip() == "1" else "right"
    direction = _attr(ctx.attrs, "ORBIT_DIRECTION", "ASCENDING")
    from dolphin2mintpy.independent_source import expected_corners

    lat_ref, lon_ref = expected_corners(
        x0,
        y0,
        dx,
        dy,
        int(length),
        int(width),
        str(direction).strip().upper().startswith("A"),
        look == "right",
    )
    unit = str(_attr(ctx.attrs, "Y_UNIT", "degrees")).lower()
    tol = 1e-6 * max(abs(dx), abs(dy))
    problems = []
    if unit.startswith("deg"):
        problems.append("Y_UNIT is degrees but the corners are expected in the grid units")
    for i in range(4):
        for key, want in ((f"LAT_REF{i + 1}", lat_ref[i]), (f"LON_REF{i + 1}", lon_ref[i])):
            if abs(got[key] - want) > tol:
                problems.append(f"{key} {got[key]} != grid corner {want}")
    return _rec(
        name,
        FAIL if problems else PASS,
        got,
        {"LAT_REF": lat_ref, "LON_REF": lon_ref},
        "; ".join(problems[:4])
        or f"corner coordinates equal the grid corners in the grid units (Y_UNIT {unit})",
    )


def _check_static_identity(ctx) -> dict | list:
    """OPERA static layer: burst id and track number match the stack.

    The static file named in the manifest is read again here and compared with the burst id and
    the relative orbit the stack records (case-insensitive burst id). The mission or platform is
    not compared: a STATIC product of one Sentinel-1 unit serves the CSLC files of the others. A
    static layer of another burst gives plausible but wrong angles on the same grid.
    """
    name = "geometry.static_identity"
    inp = manifest_inputs(ctx.manifest)
    static = inp.get("static_file")
    if not ctx.geocoded:
        return _na(name, "radar-coordinate stack: no OPERA static layer")
    if ctx.manifest is None:
        return _rec(name, WARN, None, None, "metadata_manifest.json missing; unverified")
    if not static:
        return _na(name, "the manifest records no static file")
    if not Path(static).is_file():
        return _rec(name, WARN, None, None, f"static file {static} not accessible; unverified")
    from dolphin2mintpy.sources.opera import read_static_identity

    ident = read_static_identity(static)
    opera_extras = ((ctx.manifest or {}).get("extras") or {}).get("opera") or {}
    track = _fattr(ctx.attrs, "relative_orbit")
    burst = opera_extras.get("burst_id")
    expected = {
        "burst_id": None if burst is None else str(burst).lower(),
        "track_number": None if track is None else int(track),
    }
    from dolphin2mintpy.independent_bursts import recorded_bursts

    problems, missing, unknown = [], [], []
    for other, b in recorded_bursts(ctx.manifest).items():
        if not Path(b["static_file"]).is_file():
            missing.append(f"readable static file of {other}")
            continue
        found = read_static_identity(b["static_file"])
        if found.get("burst_id") != other.lower():
            problems.append(f"burst_id {found.get('burst_id')!r} != burst {other!r}")
        if track is not None and found.get("track_number") not in (None, int(track)):
            problems.append(f"track_number of {other} {found['track_number']!r} != {int(track)}")
    for key, want in expected.items():
        have = ident.get(key)
        if want is None:
            unknown.append(key)
        elif have is None:
            missing.append(key)
        elif have != want:
            problems.append(f"{key} {have!r} != stack {want!r}")
    status = FAIL if problems else WARN if missing or unknown else PASS
    if problems:
        detail = "; ".join(problems)
    elif unknown:
        detail = f"the stack records no {', '.join(unknown)}; not compared"
    elif missing:
        detail = f"the static file carries no {', '.join(missing)}; not compared"
    else:
        detail = "burst id and track number equal the stack"
    return _rec(name, status, ident, expected, detail)


def _link_directory(target: Path, link: Path) -> str | None:
    """Make ``link`` show the contents of the directory ``target`` without copying its data.

    Tries a symbolic link, then (Windows, no privilege needed) a directory junction, then a
    directory of hard links. Returns the method used, or ``None`` when none works; file data is
    never copied. A symbolic link needs a privilege on Windows (``WinError 1314``), the junction
    does not; hard links need the same volume.
    """
    try:
        os.symlink(str(target), str(link), target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return "junction"
        except (ImportError, OSError, AttributeError):
            pass
    try:
        link.mkdir()
        for src in sorted(target.iterdir()):
            if src.is_file():
                os.link(src, link / src.name)
        return "hardlinks"
    except OSError:
        shutil.rmtree(link, ignore_errors=True)
        return None


def _unlink_directory(link: Path, method: str) -> None:
    """Remove what :func:`_link_directory` created, never the files of the target."""
    try:
        if method in ("symlink", "junction"):
            if os.path.islink(link):
                os.unlink(link)
            else:
                os.rmdir(link)  # a junction is removed like an empty directory
        else:
            shutil.rmtree(link, ignore_errors=True)
    except OSError:
        pass


def _check_loaded_dataset(ctx) -> dict:
    from mintpy.utils import utils as ut

    name = "mintpy.check_loaded_dataset"
    work = ctx.mintpy_dir
    tmp = None
    link, method = None, None
    try:
        cfg = work / "smallbaselineApp.cfg"
        if not cfg.is_file():
            # keep the validated directory read-only: stage inputs/ behind a temporary config
            tmp = tempfile.TemporaryDirectory(prefix="d2m_validate_", ignore_cleanup_errors=True)
            (Path(tmp.name) / "smallbaselineApp.cfg").write_text("mintpy.load.processor = auto\n")
            link = Path(tmp.name) / "inputs"
            method = _link_directory(_abs(work / "inputs"), link)
            if method is None:
                link = None
                return _rec(
                    name,
                    WARN,
                    None,
                    "no exception",
                    "unverified: the mintpy directory has no smallbaselineApp.cfg and inputs/ "
                    "could not be shown to MintPy by symbolic link, junction or hard links "
                    "(the data files are not copied); put a smallbaselineApp.cfg in the "
                    "directory to run this check",
                )
            work = Path(tmp.name)
        with contextlib.redirect_stdout(io.StringIO()):
            stack, geom, lookup, ion = ut.check_loaded_dataset(str(work), print_msg=False)
        return _rec(
            name,
            PASS,
            {
                "stack": Path(stack).name,
                "geometry": Path(geom).name,
                "lookup": Path(lookup).name if lookup else None,
            },
            "no exception",
            "mintpy.utils.utils.check_loaded_dataset"
            + (f" (staged config, none in mintpy_dir; inputs/ shown as {method})" if tmp else ""),
        )
    except Exception as e:  # noqa: BLE001 - any MintPy complaint is a FAIL
        return _rec(name, FAIL, f"{type(e).__name__}: {e}", "no exception", "")
    finally:
        if link is not None:
            _unlink_directory(link, method)
        if tmp is not None:
            try:
                tmp.cleanup()
            except OSError:  # an open HDF5 handle can keep a file locked on Windows
                pass


# --------------------------------------------------------------------------------------
# geometry re-read from the source, NaN check, unw/conncomp INFO
# --------------------------------------------------------------------------------------
def _read_manifest(mintpy_dir: Path) -> dict | None:
    for p in (mintpy_dir / MANIFEST_NAME, mintpy_dir / "inputs" / MANIFEST_NAME):
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                logger.warning("cannot read %s: %s", p, e)
                return None
    return None


def manifest_inputs(manifest: dict | None) -> dict:
    """Source input paths recorded by the loader, normalised to one dict.

    The loader may write them explicitly as a manifest key ``inputs`` (top level or inside
    ``extras``), with these optional keys:

    ``geometry_files`` {isce base name (hgt, lat, lon, los, shadowMask): path},
    ``geometry_extension`` (``.rdr.full`` or ``.rdr``),
    ``geometry_box_x0y0x1y1`` and ``geometry_xstep_ystep`` (only used for looked ``.rdr``),
    ``src_offset_x0y0`` (ISCE2), ``static_file``, ``dem_file``, ``static_offset_xy`` and
    ``strides_yx`` (OPERA).

    Missing keys are filled from the ``extras.isce2`` / ``extras.opera`` sections that the
    loader already writes.
    """
    if not manifest:
        return {}
    extras = manifest.get("extras") or {}
    inp = dict(manifest.get("inputs") or extras.get("inputs") or {})
    iw = extras.get("isce2") or {}
    geo = iw.get("geometry") or {}
    for key, val in (
        ("geometry_files", geo.get("files")),
        ("geometry_extension", geo.get("extension")),
        ("geometry_box_x0y0x1y1", geo.get("box_x0y0x1y1")),
        ("geometry_xstep_ystep", geo.get("xstep_ystep")),
        ("src_offset_x0y0", iw.get("src_offset_x0y0")),
    ):
        if val is not None:
            inp.setdefault(key, val)
    op = extras.get("opera") or {}
    for key in ("static_file", "dem_file", "static_offset_xy", "strides_yx", "dem_georef"):
        if op.get(key) is not None:
            inp.setdefault(key, op[key])
    return inp


def _raster_paths(path):
    """Candidates rasterio is asked to open: the file itself, then ``<file>.vrt``."""
    return [c for c in (str(path), f"{path}.vrt") if Path(c).is_file()]


def _raster_open(path):
    """Open an ISCE raw file or its VRT with rasterio (read-only)."""
    import warnings

    import rasterio

    last = None
    for cand in _raster_paths(path):
        try:
            with warnings.catch_warnings():  # ISCE rasters have no geotransform
                warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
                return rasterio.open(cand)
        except rasterio.errors.RasterioIOError as e:
            last = e
    raise FileNotFoundError(f"cannot open {path} with rasterio ({last})")


def _isce_pixels(path, rows, cols, band=1):
    from rasterio.windows import Window

    with _raster_open(path) as ds:
        return np.array(
            [
                float(ds.read(int(band), window=Window(int(x), int(y), 1, 1))[0, 0])
                for y, x in zip(rows, cols)
            ]
        )


def _isce_sample_index(ctx, inp, rows, cols):
    """Full-resolution (y, x) of the source sample behind each output pixel, plus a note."""
    ext = inp.get("geometry_extension")
    strides = inp.get("strides_yx")
    if strides is None:
        s = _attr(ctx.attrs, "DOLPHIN_STRIDES")
        strides = [int(float(v)) for v in str(s).split(",")] if s else None
    off = inp.get("src_offset_x0y0")
    if ext == ".rdr.full" and strides and off:
        sy, sx = (int(v) for v in strides)
        x0, y0 = (int(v) for v in off)
        return (
            y0 + sy // 2 + rows * sy,
            x0 + sx // 2 + cols * sx,
            f"centre sample of each Dolphin block: src_offset {tuple(off)} + stride//2 "
            f"{(sx // 2, sy // 2)}",
        )
    box, step = inp.get("geometry_box_x0y0x1y1"), inp.get("geometry_xstep_ystep")
    if box is None or step is None:
        raise ValueError("manifest has neither src_offset/strides nor geometry box/steps")
    return (
        box[1] + int(step[1]) // 2 + rows * step[1],
        box[0] + int(step[0]) // 2 + cols * step[0],
        f"box origin {tuple(box[:2])} + step//2 {(int(step[0]) // 2, int(step[1]) // 2)} and "
        f"steps {tuple(step)} from the manifest (MintPy readfile int(step/2)::step; extension "
        f"{ext})",
    )


_ISCE_FILE_BAND = {
    "height": ("hgt", 1),
    "latitude": ("lat", 1),
    "longitude": ("lon", 1),
    "incidenceAngle": ("los", 1),
    "azimuthAngle": ("los", 2),
    "shadowMask": ("shadowMask", 1),
}


def _source_isce2(ctx, inp, name, rows, cols):
    """Independent source values for geometry dataset ``name`` at ``rows, cols``."""
    files = inp.get("geometry_files") or {}
    yy, xx, note = _isce_sample_index(ctx, inp, rows, cols)
    base, band = _ISCE_FILE_BAND[name]
    if base not in files:
        raise FileNotFoundError(f"manifest lists no '{base}' geometry file")
    vals = _isce_pixels(files[base], yy, xx, band)
    if name == "shadowMask":
        vals = (vals != 0).astype(np.float64)
    return vals, f"{Path(files[base]).name} band {band}; {note}"


def _strides_yx(ctx, inp):
    """Dolphin strides ``(sy, sx)`` from ``dolphin_config.yaml``, else from the manifest."""
    strides = ctx.cfg.get("strides") if getattr(ctx, "cfg", None) else None
    return strides or inp.get("strides_yx")


def _independent_static_offset(ctx, inp):
    """Offset of the Dolphin grid inside the static grid, from the files, not the manifest.

    The corner of the stack (``X_FIRST``, ``Y_FIRST``) against the coordinate vectors of the
    static file (:func:`dolphin2mintpy.independent_source.static_grid_offset`).
    """
    from dolphin2mintpy.independent_source import static_grid_offset

    static = inp.get("static_file")
    if not static:
        raise ValueError("manifest lacks static_file")
    if not Path(static).is_file():
        raise FileNotFoundError(f"static file {static} not accessible")
    x0, y0 = _fattr(ctx.attrs, "X_FIRST"), _fattr(ctx.attrs, "Y_FIRST")
    if x0 is None or y0 is None:
        raise ValueError("stack lacks X_FIRST/Y_FIRST")
    return static_grid_offset(static, x0, y0)


def _opera_static_values(ctx, inp, rows, cols):
    """``({inc, az, shadow}, note)`` of the static layers at the Dolphin pixel centres.

    Angles are recomputed here from ``los_east``/``los_north`` (not imported from the loader).
    The position of the Dolphin grid in the static grid is derived from the coordinate vectors of
    the static file and the corner of the stack, not taken from the manifest.
    """
    import h5py

    strides = _strides_yx(ctx, inp)
    if not strides:
        raise ValueError("manifest lacks strides_yx")
    static = inp.get("static_file")
    sy, sx = (int(v) for v in strides)
    from dolphin2mintpy.independent_bursts import recorded_bursts, static_samples

    bursts = recorded_bursts(ctx.manifest)
    if bursts:
        from dolphin2mintpy.independent_source import sample_centre

        for b in bursts.values():
            if not Path(b["static_file"]).is_file():
                raise FileNotFoundError(f"static file {b['static_file']} not accessible")
        x = sample_centre(_fattr(ctx.attrs, "X_FIRST"), _fattr(ctx.attrs, "X_STEP"), sx, cols)
        y = sample_centre(_fattr(ctx.attrs, "Y_FIRST"), _fattr(ctx.attrs, "Y_STEP"), sy, rows)
        e, n, m, source = static_samples([b["static_file"] for b in bursts.values()], x, y)
        counts = [int((source == k).sum()) for k in range(len(bursts))]
        where = f"{len(bursts)} bursts, samples per burst {counts}, located by coordinates"
    else:
        off = _independent_static_offset(ctx, inp)
        ox, oy = (int(v) for v in off)
        r = oy + sy // 2 + rows * sy
        c = ox + sx // 2 + cols * sx
        e = np.empty(rows.size, dtype=np.float64)
        n = np.empty(rows.size, dtype=np.float64)
        m = np.empty(rows.size, dtype=np.int64)
        with h5py.File(static, "r") as f:
            de, dn, dm = f["data/los_east"], f["data/los_north"], f["data/layover_shadow_mask"]
            for k in np.lexsort((c, r)):  # row-major order for sequential access
                e[k], n[k], m[k] = de[r[k], c[k]], dn[r[k], c[k]], dm[r[k], c[k]]
        where = f"static offset {tuple(off)} (from the static file coordinates)"
    ok = np.isfinite(e) & np.isfinite(n) & ~((e == 0) & (n == 0)) & (m != 127)
    e0, n0 = np.where(ok, e, 0.0), np.where(ok, n, 0.0)
    up = np.sqrt(np.clip(1.0 - e0**2 - n0**2, 0.0, None))
    inc = np.where(ok, np.rad2deg(np.arccos(up)), 0.0)
    az = np.where(ok, np.rad2deg(np.arctan2(-e0, n0)), 0.0)
    shadow = np.isin(m, (1, 2, 3)).astype(np.float64)
    note = (
        f"{Path(static).name} los_east/los_north recomputed (up=sqrt(1-e^2-n^2), "
        f"az=atan2(-e,n)); centre sample, {where}, strides {(sy, sx)}"
    )
    return {"incidenceAngle": inc, "azimuthAngle": az, "shadowMask": shadow}, note


def _opera_dem_values(ctx, inp, rows, cols):
    """Height from an independent warp of the DEM onto the stack grid.

    The grid comes from the stack attributes (not from the Dolphin raster the loader used) and
    the transformer tolerance is set here, so the two paths share GDAL's bilinear kernel but not
    their inputs. Pixels are sampled at the phase sample position (see
    :mod:`dolphin2mintpy.geometry`), which is the block centre for odd strides.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.vrt import WarpedVRT

    dem = inp.get("dem_file")
    if not dem or not Path(dem).exists():
        raise FileNotFoundError(f"DEM {dem} not accessible")
    length, width = int(_fattr(ctx.attrs, "LENGTH")), int(_fattr(ctx.attrs, "WIDTH"))
    x0, dx = _fattr(ctx.attrs, "X_FIRST"), _fattr(ctx.attrs, "X_STEP")
    y0, dy = _fattr(ctx.attrs, "Y_FIRST"), _fattr(ctx.attrs, "Y_STEP")
    epsg = int(_fattr(ctx.attrs, "EPSG"))
    strides = _strides_yx(ctx, inp)
    if not strides:
        raise ValueError("manifest lacks strides_yx")
    from dolphin2mintpy.independent_source import dolphin_origin_for_samples

    x0 = dolphin_origin_for_samples(x0, dx, int(strides[1]))
    y0 = dolphin_origin_for_samples(y0, dy, int(strides[0]))
    from dolphin2mintpy.sources.dem_georef import detect_dem_georef, resolve_raster

    src_kw = {}
    recorded = inp.get("dem_georef") or {}
    if recorded.get("applied"):
        # the loader corrected the half-pixel ISCE2 .vrt shift: repeat it from the sidecar and
        # compare with the transform the manifest recorded
        affine = detect_dem_georef(dem, enabled=True).src_affine()
        rec_t = recorded.get("corrected_transform")
        if affine is not None and rec_t:
            if any(
                abs(a - b) > 1e-9 * max(abs(b), 1.0)
                for a, b in zip((affine.c, affine.f), (rec_t[0], rec_t[3]))
            ):
                raise RuntimeError(
                    "DEM sidecar no longer gives the corrected georeference recorded in the "
                    f"manifest ({(affine.c, affine.f)} vs {(rec_t[0], rec_t[3])})"
                )
        if affine is None and rec_t:
            from rasterio.transform import Affine

            affine = Affine(rec_t[1], 0.0, rec_t[0], 0.0, rec_t[5], rec_t[3])
        if affine is not None:
            src_kw["src_transform"] = affine
    with rasterio.open(str(resolve_raster(dem))) as src:
        with WarpedVRT(
            src,
            **src_kw,
            crs=f"EPSG:{epsg}",
            transform=Affine(dx, 0.0, x0, 0.0, dy, y0),
            width=width,
            height=length,
            resampling=Resampling.bilinear,
            nodata=float("nan"),
            dtype="float32",
            tolerance=DEM_WARP_TOLERANCE_PX,  # GDAL's default 0.125 px moves heights by metres
        ) as vrt:
            arr = vrt.read(1)
    return arr[rows, cols].astype(np.float64), f"independent WarpedVRT of {Path(dem).name}"


def _opera_slant_values(ctx, rows, cols, heights):
    """Slant range recomputed pixel by pixel from the reference-date orbit (OPERA).

    Each sampled pixel centre goes from UTM to geodetic to ECEF at its stored height ``heights``
    (non-finite -> 0, as in the loader), the zero-Doppler time on the orbit is solved for that point
    and the range is the distance to the satellite. No coarse grid is used. The orbit is read
    and solved by :mod:`dolphin2mintpy.independent_bperp` (Lagrange interpolation, bisection) and
    the pixel positions by :mod:`dolphin2mintpy.independent_source`, not by the loader's
    ``orbit.py`` or ``geometry.py``.
    """
    from pyproj import Transformer

    from dolphin2mintpy import independent_bperp as ib
    from dolphin2mintpy.independent_source import sample_centre

    extras = (ctx.manifest or {}).get("extras") or {}
    files = (extras.get("opera") or {}).get("cslc_files") or {}
    ref = (extras.get("bperp_timeseries") or {}).get("reference_date")
    if not files or ref not in files:
        raise ValueError("manifest lacks opera.cslc_files / bperp_timeseries.reference_date")
    path = Path(files[ref])
    if not path.is_file():
        raise FileNotFoundError(f"reference CSLC {path} not accessible")
    sv = ib.read_cslc_state_vectors(path)
    x0, dx = _fattr(ctx.attrs, "X_FIRST"), _fattr(ctx.attrs, "X_STEP")
    y0, dy = _fattr(ctx.attrs, "Y_FIRST"), _fattr(ctx.attrs, "Y_STEP")
    epsg = _fattr(ctx.attrs, "EPSG")
    if None in (x0, dx, y0, dy, epsg):
        raise ValueError("stack lacks X_FIRST/X_STEP/Y_FIRST/Y_STEP/EPSG")
    strides = _strides_yx(ctx, manifest_inputs(ctx.manifest))
    if not strides:
        raise ValueError("manifest lacks strides_yx")
    tr = Transformer.from_crs(int(epsg), 4326, always_xy=True)
    lon, lat = tr.transform(
        sample_centre(x0, dx, int(strides[1]), cols), sample_centre(y0, dy, int(strides[0]), rows)
    )
    h = np.where(np.isfinite(heights), heights, 0.0)
    out = np.empty(rows.size, dtype=np.float64)
    for k in range(rows.size):
        xyz = ib.geodetic_to_ecef(float(lat[k]), float(lon[k]), float(h[k]))
        _t, p_sat, _v = ib.zero_doppler(sv, xyz)
        out[k] = np.linalg.norm(p_sat - xyz)
    return out, f"zero-Doppler range recomputed from the orbit of {ref} ({path.name}), per pixel"


_SOURCE_DATASETS = (
    "height",
    "latitude",
    "longitude",
    "incidenceAngle",
    "azimuthAngle",
    "shadowMask",
    "slantRangeDistance",
)
_PHASE_SAMPLED = ("incidenceAngle", "azimuthAngle", "slantRangeDistance")


def _isce2_slant_values(ctx, inp, cols, width):
    """Slant range of the sampled columns from the ISCE2 reference XML, with its tolerance.

    ``range = startingrange + (x0 + sx // 2 + col x sx) x rangepixelsize`` from the full-resolution
    values of ``reference/IW*.xml`` (read here, not through the loader), the Dolphin x stride
    and the crop offset in the manifest. Compared with the layer itself, not with the attributes.
    """
    from dolphin2mintpy.independent_source import read_range_geometry

    strides = ctx.cfg.get("strides")
    off = inp.get("src_offset_x0y0")
    if not strides or off is None:
        raise ValueError("strides or crop offset unavailable")
    sx, x0 = int(strides[1]), int(off[0])
    _isce_dir, ref_xml = _isce_tops_files(ctx)
    sr0, dr_full = read_range_geometry(ref_xml)
    near, dr = _expected_range_axis(sr0, dr_full, sx, x0)
    vals = near + dr * np.asarray(cols, dtype=np.float64)
    tol = _slant_range_tol(near + dr * (width - 1))
    return (
        vals,
        f"{ref_xml.name}: startingrange {sr0!r} + (x0 {x0} + sx//2 + col x {sx}) x "
        f"rangepixelsize {dr_full!r}",
        tol,
    )


def _check_source_geometry(ctx, accs=None) -> list:
    """Re-read geometry from the source on seeded random valid pixels.

    For the angles and the slant range the sample also contains pixels that carry valid phase
    but whose stored geometry is 0, so a zero-filled block cannot hide behind a "non-zero
    pixels only" rule; a zero there is a FAIL.
    """
    base = "geometry.source_reread"
    if ctx.geom_path is None:
        return [_rec(base, FAIL, None, None, "geometry file missing")]
    inp = manifest_inputs(ctx.manifest)
    if not inp:
        why = "metadata_manifest.json missing" if ctx.manifest is None else "no input paths"
        return [
            _rec(
                base,
                WARN,
                None,
                None,
                f"{why}; geometry not compared with its source (unverified)",
            )
        ]
    out = []
    phase = None if accs is None else accs.get("_any_valid_phase")
    for name in _SOURCE_DATASETS:
        if name not in ctx.gnames:
            if ctx.geocoded and name in ("latitude", "longitude"):
                out.append(_na(f"{base}.{name}", "geocoded geometry has no latitude/longitude"))
            continue
        rec_name = f"{base}.{name}"
        arr = ctx.geom(name)
        if name == "shadowMask":
            valid = np.ones(arr.shape, dtype=bool)
        elif name == "height":
            valid = np.isfinite(arr)
        else:
            valid = np.isfinite(arr) & (arr != 0)
        rng = np.random.default_rng(SOURCE_SAMPLE_SEED)
        zrows = zcols = np.zeros(0, dtype=np.intp)
        if name in _PHASE_SAMPLED and phase is not None and phase.shape == arr.shape:
            zrows, zcols = np.nonzero(phase & ~valid)  # valid phase, stored geometry 0 / NaN
            if zrows.size > SLANT_ZERO_SAMPLE:
                zp = np.sort(rng.choice(zrows.size, SLANT_ZERO_SAMPLE, replace=False))
                zrows, zcols = zrows[zp], zcols[zp]
        rows, cols = np.nonzero(valid)
        if rows.size == 0 and zrows.size == 0:
            out.append(_rec(rec_name, FAIL, {"valid_pixels": 0}, None, "no valid pixels"))
            continue
        if rows.size > SOURCE_SAMPLE_SIZE:
            pick = np.sort(rng.choice(rows.size, SOURCE_SAMPLE_SIZE, replace=False))
            rows, cols = rows[pick], cols[pick]
        n_zero_sampled = int(zrows.size)
        if n_zero_sampled:
            rows, cols = np.concatenate([rows, zrows]), np.concatenate([cols, zcols])
        stored = arr[rows, cols]
        try:
            if ctx.geocoded:
                if name in ("latitude", "longitude"):
                    out.append(_na(rec_name, "OPERA geometry has no latitude/longitude source"))
                    continue
                if name == "height":
                    src, how = _opera_dem_values(ctx, inp, rows, cols)
                    tol = DEM_WARP_TOL
                elif name == "slantRangeDistance":
                    src, how = _opera_slant_values(ctx, rows, cols, ctx.geom("height")[rows, cols])
                    tol = SLANT_RECOMPUTE_TOL
                else:
                    vals, how = _opera_static_values(ctx, inp, rows, cols)
                    src = vals[name]
                    tol = 0.0 if name == "shadowMask" else SOURCE_ANGLE_TOL
            elif name == "slantRangeDistance":
                src, how, tol = _isce2_slant_values(ctx, inp, cols, arr.shape[1])
            else:
                src, how = _source_isce2(ctx, inp, name, rows, cols)
                tol = {"height": SOURCE_HEIGHT_TOL, "shadowMask": 0.0}.get(name, SOURCE_ANGLE_TOL)
        except (FileNotFoundError, OSError, ValueError, KeyError, RuntimeError, ImportError) as e:
            out.append(_rec(rec_name, WARN, None, None, f"source not accessible: {e}; unverified"))
            continue
        if name != "shadowMask" and not (ctx.geocoded and name in ("height", "slantRangeDistance")):
            # the stack stores float32: compare with the source rounded the same way
            src = src.astype(np.float32).astype(np.float64)
        if name == "azimuthAngle":
            diff = np.abs(ang_diff(src, stored))  # angles wrap at 360 degrees
        else:
            diff = np.abs(src - stored)
        diff = np.where(np.isnan(diff), np.inf, diff)
        bad = int((diff > tol).sum())
        measured = {
            "n_pixels": int(rows.size),
            "max_abs_diff": float(diff.max()),
            "n_over_tolerance": bad,
        }
        detail = f"seed {SOURCE_SAMPLE_SEED}; {how}"
        n_zero = 0
        if n_zero_sampled:
            tail = stored[-n_zero_sampled:]
            n_zero = int((~(np.isfinite(tail) & (tail != 0))).sum())
            measured["valid_phase_pixels_with_zero_geometry_sampled"] = n_zero
            if n_zero:
                detail += f"; {n_zero} sampled pixel(s) carry valid phase but {name} is 0 or NaN"
        out.append(
            _rec(
                rec_name,
                PASS if bad == 0 and n_zero == 0 else FAIL,
                measured,
                {"max_abs_diff": f"<= {tol}", "zero_geometry_under_valid_phase": 0},
                detail,
            )
        )
    return out


def _check_geometry_nan(ctx, accs) -> dict:
    name = "geometry.nan_on_valid_phase"
    if ctx.geom_path is None:
        return _rec(name, FAIL, None, None, "geometry file missing")
    valid = None if accs is None else accs.get("_any_valid_phase")
    if valid is None or not valid.any():
        return _rec(name, WARN, None, None, "no valid-phase pixels available; unverified")
    measured, problems = {}, []
    for ds in ("height", "incidenceAngle", "azimuthAngle"):
        a = ctx.geom(ds)
        if a is None:
            problems.append(f"{ds} missing")
            continue
        if a.shape != valid.shape:
            problems.append(f"{ds} shape {a.shape} != {valid.shape}")
            continue
        n_nan = int((~np.isfinite(a[valid])).sum())
        measured[ds] = {"nan": n_nan, "zero": int((a[valid] == 0).sum())}
        if n_nan:
            problems.append(f"{ds}: {n_nan} non-finite on valid-phase pixels")
        if ds != "height" and measured[ds]["zero"]:
            problems.append(f"{ds}: {measured[ds]['zero']} zero on valid-phase pixels")
    measured["valid_phase_pixels"] = int(valid.sum())
    return _rec(
        name,
        FAIL if problems else PASS,
        measured,
        {"nan": 0},
        "; ".join(problems)
        or "height, incidenceAngle, azimuthAngle finite (angles also non-zero) wherever the "
        "phase is valid in at least one checked pair",
    )


_GEOMETRY_FALLBACK_KEYS = ("src_offset_x0y0", "DEM_NAN_FRACTION", "BPERP_TARGET_HEIGHT")


def _check_manifest_fallbacks(ctx) -> dict:
    """WARN when the manifest records fallback values or loader warnings.

    The geometry re-read takes its offsets from the manifest, so a fallback offset cannot be
    confirmed by it; this check makes that visible instead of passing silently.
    """
    name = "manifest.fallbacks"
    man = ctx.manifest
    if man is None:
        return _rec(
            name, WARN, None, None, "metadata_manifest.json missing; fallbacks cannot be listed"
        )
    fallbacks = {
        k: {"value": v.get("value"), "detail": v.get("detail", "")}
        for k, v in (man.get("fields") or {}).items()
        if isinstance(v, dict) and v.get("source") == "fallback"
    }
    warnings = [str(w) for w in (man.get("warnings") or [])]
    untested = _manifest_field(ctx, "D2M_UNTESTED")
    if untested is not None:
        warnings.append(f"untested input accepted by the user: {untested.get('value')}")
    if not fallbacks and not warnings:
        return _rec(name, PASS, {"fallbacks": 0, "warnings": 0}, {"fallbacks": 0}, "")
    notes = []
    if "src_offset_x0y0" in fallbacks:
        notes.append(
            "the crop offset is a fallback: the geometry alignment with the Dolphin grid could "
            "not be confirmed, and the geometry re-read repeats the manifest offset"
        )
    geo = [k for k in fallbacks if k in _GEOMETRY_FALLBACK_KEYS]
    if geo and geo != ["src_offset_x0y0"]:
        notes.append("fallback(s) affecting geometry: " + ", ".join(geo))
    other = [k for k in fallbacks if k not in _GEOMETRY_FALLBACK_KEYS]
    if other:
        notes.append("other fallback value(s): " + ", ".join(other))
    if warnings and not fallbacks:
        notes.append("loader warnings recorded")
    return _rec(
        name,
        WARN,
        {"fallbacks": fallbacks, "warnings": warnings},
        {"fallbacks": 0},
        "; ".join(notes),
    )


#: Attributes the writer sets itself on every file (``write_ifgram_stack``/``write_geometry``
#: force ``FILE_TYPE`` and ``LENGTH``/``WIDTH`` from the written grid), besides the recorded ones.
_WRITER_ATTRS = frozenset({"FILE_TYPE", "LENGTH", "WIDTH"})

#: Manifest fields recorded with ``mintpy=False``: they are in ``metadata_manifest.json`` but the
#: loader does not write them into the HDF5 files. A test rebuilds this set from the sources.
_MANIFEST_ONLY_KEYS = frozenset(
    {
        "src_offset_x0y0",
        "full_range_pixel_size",
        "full_azimuth_pixel_size",
        "DEM_GEOREF",
        "DEM_VERTICAL_DATUM",
        "DEM_NAN_FRACTION",
        "SLANT_RANGE_METHOD",
        "BPERP_TARGET_HEIGHT",
        "STATIC_IDENTITY",
    }
)


def _dataset_attributes(path) -> dict:
    """``{dataset: {attribute: value}}`` for the datasets of an HDF5 file that carry attributes."""
    import h5py

    out: dict = {}
    if path is None:
        return out
    with h5py.File(path, "r") as f:

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and len(obj.attrs):
                out[name] = {k: _jsonable(v) for k, v in obj.attrs.items()}

        f.visititems(visit)
    return out


def _check_reference_attributes(ctx, name) -> dict:
    """``meta.unrecorded_attributes`` without a manifest: only ``REF_*`` can still be judged.

    The loader never writes a reference point, so those keys are unrecorded in any case.
    """
    found = sorted({k for attrs in (ctx.attrs, ctx.gattrs) for k in attrs if k.startswith("REF_")})
    why = "metadata_manifest.json missing or unreadable: the recorded attributes are unknown"
    if found:
        why = f"attribute(s) the loader never writes: {', '.join(found)}; {why}"
    return _rec(name, FAIL if found else WARN, {"reference_attributes": found}, None, why)


def _check_unrecorded_attributes(ctx) -> dict:
    """Attributes in the loaded files that the loader did not write.

    The loader writes the manifest fields that are exported to MintPy (all but
    ``_MANIFEST_ONLY_KEYS``), plus ``_WRITER_ATTRS``, as the root attributes of both files, and no
    dataset attributes. Anything else does not come from the loader. A root attribute that MintPy
    reads (``REF_*`` and the keys of ``MINTPY_CONSUMED_ATTRS``) changes a MintPy result without a
    change in the data, for example ``REF_Y``/``REF_X`` move the reference pixel: FAIL. Other
    unrecorded root attributes and any dataset attribute: WARN (MintPy merges dataset attributes
    into the file attributes when a dataset name is given; the effect is not judged here).
    """
    name = "meta.unrecorded_attributes"
    man = ctx.manifest
    if man is None:
        return _check_reference_attributes(ctx, name)
    recorded = (set(man.get("fields") or {}) - _MANIFEST_ONLY_KEYS) | _WRITER_ATTRS
    found = {}
    for label, attrs in (("ifgramStack.h5", ctx.attrs), ("geometry", ctx.gattrs)):
        extra = {k: v for k, v in attrs.items() if k not in recorded}
        if extra:
            found[label] = extra
    ds_found = {}
    for label, path in (("ifgramStack.h5", ctx.stack_path), ("geometry", ctx.geom_path)):
        extra = _dataset_attributes(path)
        if extra:
            ds_found[label] = extra
    expected = {"unrecorded": 0}
    if not found and not ds_found:
        return _rec(name, PASS, {"unrecorded": 0}, expected, "")
    consumed = sorted({k for ex in found.values() for k in ex if is_consumed(k)})
    other = sorted({k for ex in found.values() for k in ex if not is_consumed(k)})
    measured = {
        "attributes": {
            label: {k: _jsonable(v) for k, v in ex.items()} for label, ex in found.items()
        },
        "read_by_mintpy": {
            k: MINTPY_CONSUMED_ATTRS.get(k, "REF_ keys (reference point)") for k in consumed
        },
    }
    if ds_found:
        measured["dataset_attributes"] = ds_found
    parts = []
    if consumed:
        parts.append(
            "attribute(s) read by MintPy that the loader did not write: " + ", ".join(consumed)
        )
    if other:
        parts.append("other unrecorded attribute(s): " + ", ".join(other))
    if ds_found:
        parts.append(
            "dataset attribute(s), which the loader never writes: "
            + ", ".join(f"{lab}/{d}" for lab, dss in ds_found.items() for d in dss)
        )
    parts.append(
        "added after the load (by hand, by a script or by a MintPy step run in this directory)"
    )
    return _rec(name, FAIL if consumed else WARN, measured, expected, "; ".join(parts))


def _same_value(have, want) -> bool:
    """An HDF5 attribute against its manifest value: as numbers when both are, else as text."""
    if isinstance(want, list):
        want = ",".join(str(v) for v in want)
    try:
        a, b = float(have), float(want)
    except (TypeError, ValueError):
        return str(have) == str(want)
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0) or (math.isnan(a) and math.isnan(b))


def _check_manifest_values(ctx) -> dict:
    """Every attribute the loader wrote is still in both files with the recorded value.

    The loader writes the manifest fields that are exported to MintPy (all but
    ``_MANIFEST_ONLY_KEYS``) into ``ifgramStack.h5`` and the geometry file; only ``FILE_TYPE``
    differs between the two, and it is forced by the writer. MintPy adds attributes of its own
    (``REF_*``, ``mintpy.*``) but rewrites none of these.
    """
    name = "meta.manifest_values"
    man = ctx.manifest
    if man is None:
        return _rec(
            name, WARN, None, None, "metadata_manifest.json missing; values cannot be compared"
        )
    fields = man.get("fields") or {}
    keys = sorted(set(fields) - _MANIFEST_ONLY_KEYS - {"FILE_TYPE"})
    files = [("ifgramStack.h5", ctx.attrs)]
    if ctx.geom_path is not None:
        files.append(("geometry", ctx.gattrs))
    found, parts = {}, []
    for label, attrs in files:
        for k in keys:
            want = fields[k].get("value")
            if k not in attrs:
                parts.append(f"{label}: {k} missing")
            elif not _same_value(attrs[k], want):
                parts.append(f"{label}: {k} = {attrs[k]}, manifest {want}")
            else:
                continue
            found.setdefault(label, {})[k] = {"file": attrs.get(k), "manifest": want}
    return _rec(
        name,
        FAIL if parts else PASS,
        {"n_attributes": len(keys), "differences": found},
        {"differences": 0},
        "; ".join(parts) or "every recorded attribute has its manifest value",
    )


def _check_unw0_cc_positive(ctx, accs) -> dict:
    name = "info.unw_zero_conncomp_positive"
    per = (accs or {}).get("_unw0_cc_pos")
    if per is None:
        return _rec(name, WARN, None, None, "pixel pass did not run; unverified")
    total = int(sum(per.values()))
    return _rec(
        name,
        INFO,
        {"total": total, "per_pair": per},
        None,
        "pixels with unw == 0 but connectComponent > 0 (MintPy turns them into NaN); "
        "reported per pair, not a failure",
    )


def _check_pairs_complete(ctx) -> dict:
    files = ctx.cfg.get("cslc_file_list") or []
    return _rec("network.pairs_complete", *pairs_complete(ctx.dolphin_dir, files, ctx.date_pairs))


def _check_closure(ctx) -> dict:
    return _rec("unwrap.closure", *closure(ctx.stack_path, ctx.date_pairs))


def _check_dolphin_version(ctx) -> dict:
    recorded = _manifest_field(ctx, "DOLPHIN_VERSION") or {}
    version = recorded.get("value") or ctx.cfg.get("dolphin_version")
    return _rec("env.dolphin_version", *dolphin_version(version))


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def _safe(name, fn, *args):
    try:
        res = fn(*args)
    except Exception as e:  # noqa: BLE001 - a crashing check must not hide the others
        logger.debug("check %s crashed", name, exc_info=True)
        return [_rec(name, FAIL, f"{type(e).__name__}: {e}", None, "check raised an exception")]
    return res if isinstance(res, list) else [res]


def _open_context(dolphin_dir, mintpy_dir, sample_pairs, zeroed=None):
    import h5py

    # absolute paths from here on: relative ones would break the staged symlink in
    # _check_loaded_dataset (a link target is resolved relative to the link's directory)
    dolphin_dir, mintpy_dir = _abs(dolphin_dir), _abs(mintpy_dir)
    ctx = _Ctx(dolphin_dir, mintpy_dir, mintpy_dir / "inputs" / "ifgramStack.h5")
    if not ctx.stack_path.is_file():
        raise FileNotFoundError(f"{ctx.stack_path} not found")
    with h5py.File(ctx.stack_path, "r") as f:
        ctx.attrs = _all_attrs(f)
        for ds in _DATASETS:
            if ds in f:
                ctx.stack_ds[ds] = (f[ds].shape, f[ds].dtype)
        ctx.date_pairs = [(a.decode(), b.decode()) for a, b in f["date"][:]] if "date" in f else []
        ctx.bperp = np.asarray(f["bperp"][:], dtype=np.float64) if "bperp" in f else None
        ctx.drop = np.asarray(f["dropIfgram"][:], dtype=bool) if "dropIfgram" in f else None
    gname = "geometryGeo.h5" if ctx.geocoded else "geometryRadar.h5"
    gp = ctx.mintpy_dir / "inputs" / gname
    if gp.is_file():
        ctx.geom_path = gp
        with h5py.File(gp, "r") as f:
            ctx.gattrs = _all_attrs(f)
            ctx.gnames = [k for k in f if isinstance(f[k], h5py.Dataset)]
            ctx.gshape = {k: tuple(f[k].shape) for k in ctx.gnames}
    ctx.manifest = _read_manifest(ctx.mintpy_dir)
    if zeroed is None:
        # reuse the choice made at load time so validate reads the same files as the loader
        loader_info = ((ctx.manifest or {}).get("extras") or {}).get("loader") or {}
        zeroed = loader_info.get("zeroed_mode") or "auto"
    ctx.prod = find_products(ctx.dolphin_dir, zeroed=zeroed)
    ctx.cfg = read_dolphin_config(ctx.dolphin_dir)
    try:
        ctx.grid = check_same_grid([*ctx.prod.unw, *ctx.prod.conncomp, *ctx.prod.coh])
    except Exception as e:  # noqa: BLE001
        ctx.grid_error = str(e)
    m = ctx.m
    if sample_pairs and 0 < sample_pairs < m:
        ctx.pairs_idx = np.unique(np.linspace(0, m - 1, int(sample_pairs)).round().astype(int))
        ctx.sampled = True
    else:
        ctx.pairs_idx = np.arange(m)
    return ctx


def validate(
    dolphin_dir,
    mintpy_dir,
    report_path=None,
    sample_pairs=None,
    zeroed=None,
    progress=None,
    strict=False,
) -> dict:
    """Validate ``mintpy_dir/inputs`` against the Dolphin work directory it was loaded from.

    Parameters
    ----------
    dolphin_dir : str or Path
        Dolphin work directory (read-only).
    mintpy_dir : str or Path
        MintPy work directory containing ``inputs/ifgramStack.h5`` and ``inputs/geometry*.h5``
        (read-only; no file is written there).
    report_path : str or Path, optional
        Write the report as JSON here.
    sample_pairs : int, optional
        Restrict the pixel-level checks to this many evenly spaced pairs (all pairs if None
        or >= the number of pairs). Metadata checks always use all pairs.
    zeroed : {"auto", "prefer", "ignore"}, optional
        Which Dolphin rasters to read (see ``find_products``). Default: the mode the loader
        recorded in the manifest, else ``auto``.
    progress : callable, optional
        ``progress(done, total)``, called before each pair of the pixel-level pass is read
        (``done`` pairs finished out of ``total``), and once more with ``done == total`` at the end.
    strict : bool, optional
        Exit status 1 also when a check is ``WARN``; the summary then holds ``strict: true``.

    Returns
    -------
    dict
        ``{"summary": {"status", "n_pass", "n_warn", "n_fail", "n_info", "n_na", "exit_code"},
        "checks": [...], ...}``; each check is ``{name, status, measured, expected, detail}``. Use
        :func:`exit_code` for the CLI return value and :func:`format_report` for text.
    """
    dolphin_dir, mintpy_dir = _abs(expand(dolphin_dir)), _abs(expand(mintpy_dir))
    report_path = expand(report_path)
    checks: list = []
    info: dict = {"dolphin_dir": str(dolphin_dir), "mintpy_dir": str(mintpy_dir)}
    if importlib.util.find_spec("rasterio") is None:
        # every check reads the Dolphin GeoTIFFs through rasterio: one clear error, no cascade
        checks.append(
            _rec(
                "env.rasterio",
                FAIL,
                "rasterio not importable",
                "rasterio available",
                "validate needs rasterio to read the Dolphin rasters. Install it, for example "
                "'pip install rasterio', in the environment that runs "
                "dolphin2mintpy. No other check was run.",
            )
        )
        return _finish(info, checks, report_path, strict)
    try:
        ctx = _open_context(dolphin_dir, mintpy_dir, sample_pairs, zeroed)
        ctx.progress = progress
    except Exception as e:  # noqa: BLE001
        checks.append(_rec("inputs.open", FAIL, f"{type(e).__name__}: {e}", None, ""))
        return _finish(info, checks, report_path, strict)

    info.update(
        num_pairs=ctx.m,
        pairs_checked=int(len(ctx.pairs_idx)),
        sampled=ctx.sampled,
        geocoded=ctx.geocoded,
        stack_shape=list(ctx.stack_ds.get("unwrapPhase", ((),))[0]),
    )

    checks += _safe("stack.layout", _check_stack_layout, ctx)
    layout_ok = checks[-1]["status"] != FAIL and ctx.grid is not None
    accs = None
    if layout_ok and all(d in ctx.stack_ds for d in _DATASETS):
        try:
            accs = _pixel_pass(ctx)
        except Exception as e:  # noqa: BLE001
            logger.debug("pixel pass crashed", exc_info=True)
            checks.append(
                _rec("pixels.compare", FAIL, f"{type(e).__name__}: {e}", None, "pixel pass raised")
            )
        else:
            checks += _safe("matrix", _matrix_checks, ctx, accs)
            checks += _safe("nodata_mask", _mask_checks, ctx, accs)
            checks += _safe("mintpy.nonzero_mask_connComp", _nonzero_mask_check, ctx, accs)
            checks += _safe("info.unw_zero_conncomp_positive", _check_unw0_cc_positive, ctx, accs)
    else:
        checks.append(
            _rec(
                "pixels.compare",
                FAIL,
                None,
                None,
                "skipped: stack layout or Dolphin grid problem (see stack.layout)",
            )
        )
    for name, fn in (
        ("meta.wavelength", _check_wavelength),
        ("meta.ncorrlooks", _check_ncorrlooks),
        ("meta.looks", _check_looks),
        ("meta.platform", _check_platform),
        ("meta.date_order", _check_dates),
        ("meta.bperp_closure", _check_bperp),
        ("geometry.shapes", _check_geometry_files),
        ("geometry.height_range", _check_height_range),
        ("geometry.azimuth_ne_incidence", _check_az_ne_inc),
        ("meta.heading_vs_azimuth", _check_heading),
        ("meta.slant_range", _check_slant_range),
        ("geo.x_first_y_first", _check_xy_first),
        ("geo.epsg_utm_zone", _check_epsg_utm),
        ("geo.corner_ref", _check_corner_ref),
        ("meta.center_incidence_angle", _check_center_inc),
        ("meta.orbit_direction", _check_orbit_direction),
        ("meta.bperp_independent", _check_bperp_independent),
        ("meta.slant_range_source", _check_slant_range_source),
        ("meta.center_line_utc", _check_center_line_utc),
        ("geometry.source_offset", _check_source_offset),
        ("meta.azimuth_pixel_size", _check_azimuth_pixel_size),
    ):
        checks += _safe(name, fn, ctx)
    checks += _safe("geometry.source_reread", _check_source_geometry, ctx, accs)
    checks += _safe("geometry.static_identity", _check_static_identity, ctx)
    checks += _safe("geometry.dem_georef", _check_dem_georef, ctx)
    checks += _safe("geometry.latlon_complete", _check_latlon_complete, ctx, accs)
    checks += _safe("manifest.fallbacks", _check_manifest_fallbacks, ctx)
    checks += _safe("meta.unrecorded_attributes", _check_unrecorded_attributes, ctx)
    checks += _safe("meta.manifest_values", _check_manifest_values, ctx)
    checks += _safe("geometry.nan_on_valid_phase", _check_geometry_nan, ctx, accs)
    checks += _safe("mintpy.check_loaded_dataset", _check_loaded_dataset, ctx)
    checks += _safe("network.pairs_complete", _check_pairs_complete, ctx)
    checks += _safe("unwrap.closure", _check_closure, ctx)
    checks += _safe("env.dolphin_version", _check_dolphin_version, ctx)
    return _finish(info, checks, report_path, strict)


def _apply_strict(summary: dict) -> None:
    """``--strict``: a WARN also gives exit status 1."""
    summary["strict"] = True
    if summary["n_warn"]:
        summary["exit_code"] = 1


def _finish(info, checks, report_path, strict=False) -> dict:
    n = {s: sum(c["status"] == s for c in checks) for s in (PASS, WARN, FAIL, INFO, NA)}
    status = FAIL if n[FAIL] else WARN if n[WARN] else PASS
    report = {
        **info,
        "summary": {
            "status": status,
            "n_pass": n[PASS],
            "n_warn": n[WARN],
            "n_fail": n[FAIL],
            "n_info": n[INFO],
            "n_na": n[NA],
            "exit_code": 1 if n[FAIL] else 0,
        },
        "checks": checks,
    }
    if strict:
        _apply_strict(report["summary"])
    report = _jsonable(report)
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
    return report


def exit_code(report: dict) -> int:
    """1 if any check FAILed (with ``strict``, or is WARN), else 0."""
    return int(report["summary"]["exit_code"])


def format_report(report: dict) -> str:
    """Human-readable summary of a :func:`validate` report."""
    s = report["summary"]
    lines = [
        f"dolphin2mintpy validate: {s['status']}  "
        f"(PASS {s['n_pass']}, WARN {s['n_warn']}, FAIL {s['n_fail']}, "
        f"INFO {s.get('n_info', 0)}, N/A {s.get('n_na', 0)})",
        f"  dolphin: {report.get('dolphin_dir')}",
        f"  mintpy : {report.get('mintpy_dir')}",
    ]
    if s.get("strict") and s["n_warn"] and not s["n_fail"]:
        lines.append(f"  exit 1 : strict mode and {s['n_warn']} warning(s); no check failed")
    if "num_pairs" in report:
        lines.append(f"  pairs  : {report['num_pairs']} (pixel-checked {report['pairs_checked']})")
    lines.append("")
    for c in report["checks"]:
        lines.append(f"[{c['status']:4s}] {c['name']}")
        if c["status"] == NA:
            lines.append(f"       not applicable: {c['detail']}")
        elif c["status"] != PASS:
            lines.append(f"       measured: {json.dumps(c['measured'])}")
            lines.append(f"       expected: {json.dumps(c['expected'])}")
            if c["detail"]:
                lines.append(f"       detail  : {c['detail']}")
    return "\n".join(lines)
