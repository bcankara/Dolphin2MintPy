"""Direct writers for MintPy ``inputs/ifgramStack.h5`` and ``inputs/geometry*.h5``.

The HDF5 layout is created with ``mintpy.utils.writefile.layout_hdf5`` (the pattern used by
MintPy's ``prep_aria``/``prep_nisar``); pixel data is then written in row blocks with h5py so
that memory stays bounded. Raster values are not altered except by the documented nodata
mapping: conncomp 65535 -> 0, NaN -> 0 for unw/coh, float16 -> float32.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from dolphin2mintpy.constants import DOLPHIN_CCL_NODATA, INT16_MAX, MINTPY_CCL_NODATA
from dolphin2mintpy.dolphin_io import grid_info, read_block

logger = logging.getLogger(__name__)

__all__ = ["write_geometry", "write_ifgram_stack"]

DEFAULT_BLOCK_ROWS = 512


def _meta_dict(meta) -> dict:
    """Accept a plain dict or a MetaRecorder-like object (``as_mintpy_attrs``)."""
    if hasattr(meta, "as_mintpy_attrs"):
        return dict(meta.as_mintpy_attrs())
    return dict(meta)


def _date_array(date12_list) -> np.ndarray:
    pairs = [d.split("_") for d in date12_list]
    return np.array(pairs, dtype=np.dtype("S8"))


def _box_shape(box):
    x0, y0, x1, y1 = box
    return y1 - y0, x1 - x0


def write_ifgram_stack(
    out_h5,
    products,
    meta,
    box=None,
    *,
    bperp,
    block_rows: int = DEFAULT_BLOCK_ROWS,
) -> dict:
    """Write ``ifgramStack.h5`` from Dolphin products.

    Parameters
    ----------
    out_h5 : str or Path
        Output file (overwritten; parent directory is created).
    products : dolphin_io.Products
        Parallel lists ``date12``, ``unw``, ``conncomp``, ``coh``.
    meta : dict or MetaRecorder
        MintPy attributes. ``LENGTH`` and ``WIDTH`` must match the written grid.
        ``FILE_TYPE`` is forced to ``ifgramStack``.
    box : tuple of int, optional
        ``(x0, y0, x1, y1)`` pixel window of the Dolphin rasters; default whole raster.
    bperp : array-like of float, shape (M,)
        Perpendicular baseline per pair (required; no silent zeros).
    block_rows : int
        Rows per I/O block (default 512).

    Returns
    -------
    dict
        Nodata/NaN counters for the manifest, keyed by dataset name plus ``num_pairs``,
        ``shape`` (``(L, W)``) and ``pixels_per_pair``.

    Notes
    -----
    * unwrapPhase: values kept; NaN (and a non-zero file nodata) -> 0, counted. A file whose
      NoData is NaN is handled the same way and its NaN pixels are counted as nodata.
    * coherence: float32 (float16 promoted by the reader); NaN -> 0.
    * connectComponent: source NoData (file value, default 65535, or NaN) -> 0, then max label
      must be <= 32767 before the cast to int16 (``ValueError`` otherwise, partial output
      removed). Non-integer labels raise ``ValueError``.
    * ``block_rows < 1`` raises ``ValueError``.
    """
    from mintpy.utils import writefile

    out_h5 = Path(out_h5)
    if int(block_rows) < 1:
        raise ValueError(f"block_rows must be >= 1, got {block_rows}")
    block_rows = int(block_rows)
    m = len(products.date12)
    if m == 0:
        raise ValueError("No interferograms to write")
    if bperp is None:
        raise ValueError("bperp is required (one value per pair)")
    bperp = np.asarray(bperp, dtype=np.float32).reshape(-1)
    if bperp.shape[0] != m:
        raise ValueError(f"bperp has {bperp.shape[0]} values, expected {m}")
    if not np.all(np.isfinite(bperp)):
        raise ValueError("bperp contains non-finite values")

    first = grid_info(products.unw[0])
    if box is None:
        box = (0, 0, first.width, first.length)
    box = tuple(int(v) for v in box)
    length, width = _box_shape(box)
    if length <= 0 or width <= 0:
        raise ValueError(f"Invalid box {box}")

    attrs = _meta_dict(meta)
    if int(attrs.get("LENGTH", length)) != length or int(attrs.get("WIDTH", width)) != width:
        raise ValueError(
            f"meta LENGTH/WIDTH {attrs.get('LENGTH')}/{attrs.get('WIDTH')} "
            f"do not match written grid {length}/{width}"
        )
    attrs["LENGTH"], attrs["WIDTH"] = str(length), str(width)
    attrs["FILE_TYPE"] = "ifgramStack"

    # per-file nodata of the sources (file value; conncomp default 65535; None = NaN nodata)
    cc_nodata = []
    for p in products.conncomp:
        nd = grid_info(p).nodata
        if nd is None:
            cc_nodata.append(DOLPHIN_CCL_NODATA)
        elif np.isnan(nd):
            cc_nodata.append(None)
        else:
            cc_nodata.append(int(nd))
    unw_nodata = [grid_info(p).nodata for p in products.unw]
    coh_nodata = [grid_info(p).nodata for p in products.coh]

    ds_name_dict = {
        "date": [np.dtype("S8"), (m, 2), _date_array(products.date12)],
        "bperp": [np.float32, (m,), bperp],
        "dropIfgram": [np.bool_, (m,), np.ones(m, dtype=np.bool_)],
        "unwrapPhase": [np.float32, (m, length, width), None],
        "coherence": [np.float32, (m, length, width), None],
        "connectComponent": [np.int16, (m, length, width), None],
    }
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    if out_h5.exists():
        out_h5.unlink()
    writefile.layout_hdf5(str(out_h5), ds_name_dict, metadata=attrs, print_msg=False)

    import h5py

    counters = {
        "num_pairs": m,
        "shape": (length, width),
        "pixels_per_pair": length * width,
        "unwrapPhase": {"nan_to_zero": 0, "nodata_to_zero": 0, "zero_pixels": 0},
        "coherence": {"nan_to_zero": 0, "nodata_to_zero": 0, "zero_pixels": 0},
        "connectComponent": {
            "source_nodata": sorted({"NaN" if v is None else v for v in cc_nodata}, key=str),
            "nodata_to_zero": 0,
            "source_zero_valid": 0,
            "max_label": 0,
            "zero_pixels": 0,
        },
    }
    x0, y0, x1, _ = box
    try:
        with h5py.File(out_h5, "a") as f:
            for i in range(m):
                for r0 in range(0, length, block_rows):
                    r1 = min(r0 + block_rows, length)
                    sub = (x0, y0 + r0, x1, y0 + r1)

                    unw = _clean_float(
                        read_block(products.unw[i], sub), unw_nodata[i], counters["unwrapPhase"]
                    )
                    f["unwrapPhase"][i, r0:r1, :] = unw

                    coh = _clean_float(
                        read_block(products.coh[i], sub), coh_nodata[i], counters["coherence"]
                    )
                    f["coherence"][i, r0:r1, :] = coh

                    cc = _map_conncomp(
                        read_block(products.conncomp[i], sub),
                        cc_nodata[i],
                        counters["connectComponent"],
                        products.conncomp[i],
                    )
                    f["connectComponent"][i, r0:r1, :] = cc
    except Exception:
        # do not leave a half-written stack behind
        if out_h5.exists():
            os.remove(out_h5)
        raise
    return counters


def _clean_float(arr: np.ndarray, nodata, counter: dict) -> np.ndarray:
    """float32 copy with NaN (and non-zero finite file nodata) mapped to 0; update counters.

    NaN pixels count as ``nodata_to_zero`` when the file's NoData is NaN, else as
    ``nan_to_zero``.
    """
    arr = np.asarray(arr, dtype=np.float32)
    nan = np.isnan(arr)
    n_nan = int(nan.sum())
    if n_nan:
        arr = np.where(nan, np.float32(0), arr)
        key = "nodata_to_zero" if nodata is not None and np.isnan(nodata) else "nan_to_zero"
        counter[key] += n_nan
    if nodata is not None and np.isfinite(nodata) and nodata != 0:
        nd = arr == np.float32(nodata)
        n_nd = int(nd.sum())
        if n_nd:
            arr = np.where(nd, np.float32(0), arr)
            counter["nodata_to_zero"] += n_nd
    counter["zero_pixels"] += int((arr == 0).sum())
    return arr


def _map_conncomp(arr: np.ndarray, nodata, counter: dict, path) -> np.ndarray:
    """Map the source NoData to 0, check the int16 range, and cast.

    ``nodata`` is an int, or ``None`` when the file declares NaN as NoData (float rasters:
    NaN -> 0; integer rasters cannot hold NaN, so the Dolphin default 65535 applies).
    """
    arr = np.asarray(arr)
    if arr.dtype.kind == "f":
        nan = np.isnan(arr)
        finite = arr[~nan]
        if finite.size and (not np.all(np.isfinite(finite)) or np.any(finite != np.rint(finite))):
            raise ValueError(f"connectComponent labels are not integers in {path}")
        is_nd = nan
        arr = np.where(nan, 0, arr).astype(np.int64)
        if nodata is not None:
            is_nd = is_nd | (arr == nodata)
    else:
        arr = arr.astype(np.int64)
        is_nd = arr == (DOLPHIN_CCL_NODATA if nodata is None else nodata)
    counter["nodata_to_zero"] += int(is_nd.sum())
    arr = np.where(is_nd, MINTPY_CCL_NODATA, arr)
    counter["source_zero_valid"] += int((arr == 0).sum()) - int(is_nd.sum())
    if arr.size:
        mx = int(arr.max())
        mn = int(arr.min())
        if mx > INT16_MAX or mn < 0:
            raise ValueError(
                f"connectComponent labels out of int16 range [0, {INT16_MAX}] "
                f"(min {mn}, max {mx}) after nodata {nodata} -> 0 in {path}"
            )
        counter["max_label"] = max(counter["max_label"], mx)
    counter["zero_pixels"] += int((arr == 0).sum())
    return arr.astype(np.int16)


def write_geometry(out_h5, geom: dict, meta) -> Path:
    """Write ``geometryRadar.h5`` / ``geometryGeo.h5``.

    Parameters
    ----------
    out_h5 : str or Path
        Output file; the name must match the stack type (``geometryGeo.h5`` if ``Y_FIRST``
        is in ``meta``, else ``geometryRadar.h5``), which is enforced.
    geom : dict of str -> np.ndarray
        2D arrays of shape ``(LENGTH, WIDTH)``. Names ending in ``Mask`` (``shadowMask``,
        ``waterMask``) are stored as bool, all others as float32.
    meta : dict or MetaRecorder
        MintPy attributes; ``FILE_TYPE`` is forced to ``geometry``.

    Returns
    -------
    Path
        The written file.
    """
    from mintpy.utils import writefile

    out_h5 = Path(out_h5)
    attrs = _meta_dict(meta)
    if "LENGTH" not in attrs or "WIDTH" not in attrs:
        raise ValueError("meta needs LENGTH and WIDTH")
    shape = (int(attrs["LENGTH"]), int(attrs["WIDTH"]))
    geocoded = "Y_FIRST" in attrs
    expect = "geometryGeo.h5" if geocoded else "geometryRadar.h5"
    if out_h5.name != expect:
        raise ValueError(f"Output name must be {expect} for this metadata, got {out_h5.name}")
    attrs["FILE_TYPE"] = "geometry"

    ds = {}
    for name, arr in geom.items():
        arr = np.asarray(arr)
        if arr.shape != shape:
            raise ValueError(f"geometry '{name}' has shape {arr.shape}, expected {shape}")
        if name.lower().endswith("mask"):
            ds[name] = arr.astype(np.bool_)
        else:
            ds[name] = arr.astype(np.float32)
    if "height" not in ds:
        raise ValueError("geometry must contain 'height' (required by MintPy check_loaded_dataset)")
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    writefile.write(ds, str(out_h5), metadata=attrs, print_msg=False)
    return out_h5
