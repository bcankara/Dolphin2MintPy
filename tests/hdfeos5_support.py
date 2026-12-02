"""Run MintPy's own ``save_hdfeos5`` on a stack written by ``dolphin2mintpy load``.

``save_hdfeos5`` needs a time-series file and three quality layers besides the geometry. They are
written here as zero-valued products that carry the attributes of the loaded stack, so that the
metadata step (``prep_metadata``, ``metadata_mintpy2unavco``, ``get_output_filename``) and the
HDF-EOS5 writer run on exactly the attributes the loader produced; no attribute is added.
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np


def _attrs(path) -> dict:
    with h5py.File(path, "r") as f:
        return {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in f.attrs.items()}


def run_save_hdfeos5(work_dir, out_dir) -> dict:
    """Write ``<out_dir>/*.he5`` with ``mintpy.save_hdfeos5`` and return what it produced.

    Returns ``{"file": Path, "attrs": dict, "name": str}``; raises whatever MintPy raises.
    """
    from mintpy import save_hdfeos5
    from mintpy.utils import writefile

    work, out = Path(work_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stack = work / "inputs" / "ifgramStack.h5"
    geom = next(p for p in (work / "inputs").glob("geometry*.h5"))
    meta = _attrs(stack)
    with h5py.File(stack, "r") as f:
        dates = sorted({d.decode() for pair in f["date"][()] for d in pair})
    length, width = int(meta["LENGTH"]), int(meta["WIDTH"])
    ts_meta = {**meta, "FILE_TYPE": "timeseries", "REF_DATE": dates[0]}
    ts = out / "timeseries.h5"
    writefile.write(
        {
            "timeseries": np.zeros((len(dates), length, width), np.float32),
            "date": np.array(dates, dtype=np.bytes_),
            "bperp": np.zeros(len(dates), np.float32),
        },
        out_file=str(ts),
        metadata=ts_meta,
        print_msg=False,
    )
    layers = {}
    for name, dtype, key in (
        ("temporalCoherence.h5", np.float32, "temporalCoherence"),
        ("avgSpatialCoh.h5", np.float32, "coherence"),
        ("maskTempCoh.h5", np.bool_, "mask"),
    ):
        path = out / name
        writefile.write(
            {key: np.ones((length, width), dtype)},
            out_file=str(path),
            metadata={**meta, "FILE_TYPE": key},
            print_msg=False,
        )
        layers[name] = str(path)
    cwd = Path.cwd()
    import os

    os.chdir(out)  # save_hdfeos5 writes the .he5 into the working directory
    try:
        save_hdfeos5.save_hdfeos5(
            Namespace(
                template_file=None,
                ts_file=str(ts),
                tcoh_file=layers["temporalCoherence.h5"],
                scoh_file=layers["avgSpatialCoh.h5"],
                mask_file=layers["maskTempCoh.h5"],
                geom_file=str(geom),
                suffix=None,
                update=False,
                subset=False,
            )
        )
    finally:
        os.chdir(cwd)
    produced = sorted(out.glob("*.he5"))
    assert len(produced) == 1, produced
    return {"file": produced[0], "attrs": _attrs(produced[0]), "name": produced[0].name}
