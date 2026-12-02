"""End to end: synthetic stack -> load -> validate (all PASS) -> real MintPy steps.

MintPy's ``smallbaselineApp`` is run as a subprocess (``load_data``, ``reference_point``,
``invert_network``, troposphere off) on the loader output in a temporary directory.
"""

from __future__ import annotations

import os
import subprocess
import sys

import h5py
import numpy as np
import pytest
import synth
from test_isce2 import DR, SR0, make_meta

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import loader  # noqa: E402
from dolphin2mintpy.config import generate_config  # noqa: E402
from dolphin2mintpy.validate import validate  # noqa: E402


def run_step(cfg, workdir, step):
    env = dict(os.environ, MPLBACKEND="Agg")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "mintpy.cli.smallbaselineApp",
            str(cfg),
            "--dostep",
            step,
            "--work-dir",
            str(workdir),
        ],
        cwd=workdir,
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )


def most_coherent_valid_pixel(stack):
    """(y, x) of the highest mean-coherence pixel with valid phase and component in all ifgrams."""
    with h5py.File(stack) as f:
        unw = f["unwrapPhase"][:]
        coh = f["coherence"][:]
        cc = f["connectComponent"][:]
    valid = (np.isfinite(unw) & (unw != 0) & (cc > 0)).all(axis=0)
    mean_coh = np.where(valid, coh.mean(axis=0), -1.0)
    y, x = np.unravel_index(np.argmax(mean_coh), mean_coh.shape)
    assert mean_coh[y, x] > 0
    return int(y), int(x)


@pytest.mark.parametrize("kind", ["radar", "geo"])
def test_load_validate_and_mintpy_steps(kind, tmp_path):
    inp, out = tmp_path / "in", tmp_path / "mintpy"
    if kind == "radar":
        syn, iso = synth.build_radar_case(inp)
        synth.write_isce_iw_xmls(iso.isce_dir, syn, iso.truth, SR0, DR)
        res = loader.load(
            syn.work_dir,
            "isce2",
            out,
            isce_dir=iso.isce_dir,
            isce_meta=make_meta(),
        )
    else:
        syn, op = synth.build_geo_case(inp)
        dem, _ = synth.write_dem(inp / "dem.tif", op)
        res = loader.load(
            syn.work_dir,
            "opera",
            out,
            cslc_dir=op.cslc_dir,
            static_file=op.static_file,
            dem_file=dem,
            dem_datum="ellipsoid",
        )

    report = validate(syn.work_dir, out)
    assert report["summary"]["status"] == "PASS", [
        (c["name"], c["status"])
        for c in report["checks"]
        if c["status"] not in ("PASS", "INFO", "N/A")
    ]
    s = report["summary"]
    assert s["n_warn"] == 0 and s["n_fail"] == 0
    assert s["n_pass"] + s["n_info"] + s["n_na"] == len(report["checks"])

    cfg = generate_config(out)
    # MintPy's automatic reference selection draws a random pixel above minCoherence; a noisy
    # reference lowers temporal coherence everywhere and can leave fewer than 100 reliable pixels.
    # Fix the reference at the most coherent pixel that is valid in every interferogram.
    ref_y, ref_x = most_coherent_valid_pixel(res["stack"])
    with open(cfg, "a") as f:
        f.write(f"mintpy.reference.yx = {ref_y}, {ref_x}" + chr(10))

    stack_before = res["stack"].stat().st_mtime_ns
    for step in ("load_data", "reference_point", "invert_network"):
        proc = run_step(cfg, out, step)
        assert proc.returncode == 0, f"{step}\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        assert "Normal end of smallbaselineApp processing" in proc.stdout
        if step == "load_data":  # found the inputs and did not rewrite them
            assert res["stack"].stat().st_mtime_ns == stack_before
    with h5py.File(res["stack"]) as f:
        assert f.attrs["D2M_SOURCE"] == ("isce2" if kind == "radar" else "opera")
        assert "REF_Y" in f.attrs  # reference_point wrote the reference into the stack

    n_dates = len(syn.dates)
    length, width = syn.out_shape
    with h5py.File(out / "timeseries.h5") as f:
        ts = f["timeseries"][:]
        assert ts.shape == (n_dates, length, width)
        assert np.isfinite(ts).any()
        assert np.isfinite(ts[1:]).all(axis=0).any()  # some pixel inverted on every epoch
    with h5py.File(out / "numInvIfgram.h5") as f:
        assert f["mask"][:].max() > 0
