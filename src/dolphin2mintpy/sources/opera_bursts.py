"""OPERA runs over several bursts: which files belong together, and one geometry for the grid.

Dolphin processes every burst on its own grid and then pastes the interferograms into one grid
(``dolphin.stitching.merge_images``: ``gdal_merge`` in burst order, a later burst replaces an
earlier one wherever it has data). The static layers are combined here in the same way: each burst
is read at the phase sample of the Dolphin pixels it covers, bursts are pasted in the order of their
ids, and only valid samples replace what is there. Neighbouring bursts of one track see a ground
point from the same orbit, so the layers agree where bursts overlap; the largest difference is
recorded, and a disagreement stops the load because it means a wrong STATIC file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: value of ``layover_shadow_mask`` where the burst has no data
MASK_NODATA = 127
#: largest median difference of ``los_east``/``los_north`` accepted between two bursts where they
#: overlap (about 0.1 degree of incidence at 35 degrees)
LOS_OVERLAP_TOL = 1.5e-3


@dataclass
class Patch:
    """Static layers of one burst on the part ``[r0:r0+L, c0:c0+W]`` of the Dolphin grid."""

    r0: int
    c0: int
    east: np.ndarray
    north: np.ndarray
    mask: np.ndarray


def group_by_burst(items) -> dict[str, dict[str, list[Path]]]:
    """``{burst: {date: [files]}}`` from ``(path, burst part of the name, date)`` items."""
    out: dict[str, dict[str, list[Path]]] = {}
    for path, burst, date in items:
        key = burst.lower().replace("-", "_")
        out.setdefault(key, {}).setdefault(date, []).append(path)
    return out


def burst_label(bursts, *, bare=False) -> str:
    """``burst id t137_...`` for one burst, ``burst ids a, b`` for several."""
    names = ", ".join(sorted(bursts))
    if bare:
        return names
    return f"burst id{'s' if len(bursts) > 1 else ''} {names}"


def static_files(static) -> list[Path]:
    """The STATIC files named by ``--static``: one file, or every ``*static*.h5`` of a directory."""
    path = Path(static)
    if not path.is_dir():
        return [path]
    found = sorted(
        p for p in path.glob("*.h5") if "static" in p.name.lower() and not p.name.startswith(".")
    )
    if not found:
        raise FileNotFoundError(f"--static {path}: no *STATIC*.h5 file in this directory")
    return found


def match_static_files(files, burst_infos, ref_date) -> dict[str, Path]:
    """``{burst: STATIC file}``, paired by the burst id inside each file.

    One burst with one file is passed on unmatched, so that the identity check can name the
    difference. A directory may hold STATIC files of other bursts; two files of the same burst,
    or a burst without a file, raise ``ValueError``.
    """
    bursts = sorted(burst_infos)
    if len(bursts) == 1 and len(files) == 1:
        return {bursts[0]: files[0]}
    from dolphin2mintpy.sources.opera import read_static_identity

    by_burst: dict[str, list[Path]] = {}
    for p in files:
        by_burst.setdefault(read_static_identity(p)["burst_id"], []).append(p)
    missing = [b for b in bursts if b not in by_burst]
    if missing:
        have = ", ".join(sorted(str(b) for b in by_burst))
        raise ValueError(
            f"the run covers {len(bursts)} burst(s) and has no STATIC file for "
            f"{', '.join(missing)} (found: {have}); give --static a directory with one "
            "CSLC-S1-STATIC file per burst"
        )
    twice = {b: [p.name for p in by_burst[b]] for b in bursts if len(by_burst[b]) > 1}
    if twice:
        raise ValueError(f"several STATIC files for one burst: {twice}; keep one per burst")
    return {b: by_burst[b][0] for b in bursts}


def check_between_bursts(burst_infos, ref_date, max_gap_s: float, wavelength_tol: float) -> None:
    """Raise ``ValueError`` unless the bursts belong to one pass over one track and one grid."""
    names = sorted(burst_infos)
    first = burst_infos[names[0]][ref_date]
    for b in names[1:]:
        info = burst_infos[b][ref_date]
        for key, what in (
            ("track", "track number"),
            ("pass_direction", "pass direction"),
            ("look_direction", "look direction"),
            ("epsg", "EPSG"),
            ("polarisation", "polarisation"),
            ("x_spacing", "x spacing"),
            ("y_spacing", "y spacing"),
        ):
            if info[key] != first[key]:
                raise ValueError(
                    f"{what} differs between bursts: {names[0]} has {first[key]!r}, "
                    f"{b} has {info[key]!r}"
                )
        if abs(info["wavelength"] - first["wavelength"]) > wavelength_tol:
            raise ValueError(f"wavelength differs between bursts {names[0]} and {b}")
    # one pass: on every date the bursts follow each other without a long gap
    for d in burst_infos[names[0]]:
        spans = sorted((v[d]["sensing_start"], v[d]["sensing_stop"]) for v in burst_infos.values())
        end = spans[0][1]
        for start, stop in spans[1:]:
            gap = (start - end).total_seconds()
            if gap > max_gap_s:
                raise ValueError(
                    f"{gap:.0f} s without data between the bursts on {d} (limit "
                    f"{max_gap_s:.0f} s): the files do not look like one pass"
                )
            end = max(end, stop)
        units = {v[d]["platform"] for v in burst_infos.values()}
        if len(units) > 1:
            raise ValueError(f"the bursts of {d} come from different satellites: {sorted(units)}")


def primary_burst(burst_infos, ref_date, geotransform, shape, epsg) -> str:
    """The burst whose CSLC grid centre is nearest to the centre of the Dolphin grid."""
    names = sorted(burst_infos)
    if len(names) == 1:
        return names[0]
    cx = geotransform[0] + geotransform[1] * shape[1] / 2.0
    cy = geotransform[3] + geotransform[5] * shape[0] / 2.0

    def distance(burst):
        i = burst_infos[burst][ref_date]
        return np.hypot(
            (i["x_first"] + i["x_last"]) / 2 - cx, (i["y_first"] + i["y_last"]) / 2 - cy
        )

    return min(names, key=distance)


def _covered(offset: int, stride: int, n_out: int, n_src: int) -> tuple[int, int]:
    """Output indices ``[a, b)`` whose phase sample lies inside the source."""
    first = offset + stride // 2
    a = min(n_out, max(0, -(first // stride)))
    b = min(n_out, (n_src - 1 - first) // stride + 1)
    return a, max(a, b)


def read_patch(datasets, offset, strides, out_shape) -> Patch | None:
    """Layers of one burst at the phase samples of the Dolphin pixels it covers (None if none)."""
    (ox, oy), (sy, sx) = offset, (int(s) for s in strides)
    n_rows, n_cols = datasets[0].shape
    r0, r1 = _covered(oy, sy, out_shape[0], n_rows)
    c0, c1 = _covered(ox, sx, out_shape[1], n_cols)
    if r0 == r1 or c0 == c1:
        return None
    rows = slice(oy + sy // 2 + r0 * sy, oy + sy // 2 + (r1 - 1) * sy + 1, sy)
    cols = slice(ox + sx // 2 + c0 * sx, ox + sx // 2 + (c1 - 1) * sx + 1, sx)
    return Patch(r0, c0, *(np.asarray(ds[rows, cols]) for ds in datasets))


def mosaic_static(patches: dict[str, Patch], out_shape):
    """Combine the bursts; returns ``((los_east, los_north, mask), overlap)``.

    Pixels no burst covers are NaN (mask 127). ``overlap`` lists, for every burst that covers
    pixels an earlier one already filled, their number and the median and largest difference of the
    line-of-sight components there. A median above :data:`LOS_OVERLAP_TOL` raises ``ValueError``.
    """
    first = next(iter(patches.values()))
    east = np.full(out_shape, np.nan, dtype=first.east.dtype)
    north = np.full(out_shape, np.nan, dtype=first.north.dtype)
    mask = np.full(out_shape, MASK_NODATA, dtype=first.mask.dtype)
    filled = np.zeros(out_shape, dtype=bool)
    overlap = {}
    for burst in sorted(patches):
        p = patches[burst]
        box = np.s_[p.r0 : p.r0 + p.east.shape[0], p.c0 : p.c0 + p.east.shape[1]]
        ok = np.isfinite(p.east) & np.isfinite(p.north) & ~((p.east == 0) & (p.north == 0))
        ok &= p.mask != MASK_NODATA
        both = ok & filled[box]
        if both.any():
            diff = np.maximum(
                np.abs(p.east[both].astype(float) - east[box][both]),
                np.abs(p.north[both].astype(float) - north[box][both]),
            )
            overlap[burst] = {
                "pixels": int(both.sum()),
                "median_abs_los_diff": float(np.median(diff)),
                "max_abs_los_diff": float(diff.max()),
            }
            if overlap[burst]["median_abs_los_diff"] > LOS_OVERLAP_TOL:
                raise ValueError(
                    f"the STATIC layers of burst {burst} and of the bursts before it disagree "
                    "where they overlap (median line-of-sight difference "
                    f"{overlap[burst]['median_abs_los_diff']:.4f}); check that every STATIC "
                    "file belongs to its burst"
                )
        for full, part in ((east, p.east), (north, p.north), (mask, p.mask)):
            full[box][ok] = part[ok]
        filled[box] |= ok
    return (east, north, mask), overlap
