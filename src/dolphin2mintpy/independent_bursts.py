"""What ``validate`` needs to know about OPERA runs over several bursts.

Written separately from :mod:`dolphin2mintpy.sources.opera_bursts` and importing nothing from the
loader: every sampled pixel is located in each burst from the coordinate vectors of the STATIC file,
and the value is taken from the last burst, in the order of the burst ids, that has data there. This
is the rule of ``gdal_merge``, which Dolphin uses to paste the bursts together.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np


def recorded_bursts(manifest: dict | None) -> dict[str, dict]:
    """``{burst id: {"cslc_files", "static_file", "static_offset_xy"}}``; empty for one burst."""
    extras = (manifest or {}).get("extras") or {}
    return dict(sorted(((extras.get("opera") or {}).get("bursts") or {}).items()))


def sensing_middle(files, read_times):
    """Middle of the time from the first start to the last stop over the bursts of one date.

    ``read_times`` returns ``(start, stop)`` of one file as datetimes.
    """
    spans = [read_times(Path(f)) for f in files]
    start = min(s for s, _ in spans)
    stop = max(e for _, e in spans)
    return start + timedelta(seconds=(stop - start).total_seconds() / 2.0)


def static_samples(static_files, x, y):
    """``(los_east, los_north, mask, burst index)`` at the points ``x``, ``y`` of the grid.

    ``static_files`` is in the order the bursts were pasted. A point must fall on a sample of
    the burst grid (within 1e-3 of the spacing), otherwise ``ValueError``. The burst index is -1
    where no burst has data; the values there are NaN and 127.
    """
    import h5py

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    east, north = np.full(x.size, np.nan), np.full(x.size, np.nan)
    mask, source = np.full(x.size, 127, dtype=np.int64), np.full(x.size, -1, dtype=np.int64)
    for k, path in enumerate(static_files):
        with h5py.File(path, "r") as f:
            xc = np.asarray(f["/data/x_coordinates"][()], dtype=np.float64)
            yc = np.asarray(f["/data/y_coordinates"][()], dtype=np.float64)
            col_f = (x - xc[0]) / (xc[-1] - xc[0]) * (xc.size - 1)
            row_f = (y - yc[0]) / (yc[-1] - yc[0]) * (yc.size - 1)
            col, row = np.rint(col_f).astype(np.int64), np.rint(row_f).astype(np.int64)
            inside = (col >= 0) & (col < xc.size) & (row >= 0) & (row < yc.size)
            if not inside.any():
                continue
            off = max(
                np.abs(col_f - col)[inside].max(initial=0.0),
                np.abs(row_f - row)[inside].max(initial=0.0),
            )
            if off > 1e-3:
                raise ValueError(
                    f"{Path(path).name}: the stack samples lie {off:.3f} pixels off its grid"
                )
            idx = np.flatnonzero(inside)
            idx = idx[np.lexsort((col[idx], row[idx]))]  # row-major order for sequential access
            de, dn = f["/data/los_east"], f["/data/los_north"]
            dm = f["/data/layover_shadow_mask"]
            for i in idx:
                e, n, m = float(de[row[i], col[i]]), float(dn[row[i], col[i]]), dm[row[i], col[i]]
                if np.isfinite(e) and np.isfinite(n) and (e != 0 or n != 0) and m != 127:
                    east[i], north[i], mask[i], source[i] = e, n, int(m), k
    return east, north, mask, source


def corner_offset(static_file, x_first: float, y_first: float, tol: float = 1e-6):
    """``(ox, oy)`` of the stack corner in the grid of one burst; negative if it starts before."""
    from dolphin2mintpy.independent_source import static_grid_offset

    return static_grid_offset(static_file, x_first, y_first, tol)
