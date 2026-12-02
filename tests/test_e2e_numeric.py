"""Numeric end to end: a known linear LOS velocity survives load -> MintPy -> velocity.

The unwrapped phase of a synthetic OPERA-like stack is replaced by the exact phase of a
linear displacement field with a known velocity (about -20 mm/yr, varying in space) and no
noise. After ``loader.load`` and MintPy's ``load_data``, ``reference_point``,
``invert_network`` and ``velocity`` steps, the velocity MintPy writes has to equal the truth
(relative to the reference pixel MintPy chose) within 0.1 mm/yr.

What a pass proves together:

* the sign convention (MintPy's ``ifgram_inversion`` converts phase to range with
  ``-WAVELENGTH / (4 pi)``; the truth is generated with the inverse factor),
* the ``WAVELENGTH`` attribute written by the loader (a wrong value scales the velocity),
* the date order of each pair (a swapped reference/secondary flips the sign).

Limits: the truth is expressed in MintPy's own phase convention, so this does not test that
Dolphin's phase sign agrees with MintPy's; that is a property of the Dolphin product.
"""

from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest
import synth

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import loader  # noqa: E402
from dolphin2mintpy.config import generate_config  # noqa: E402

TOLERANCE_MM_YR = 0.1
N_DATES = 10  # 108 days, all in 2024: MintPy's year fraction is exactly days / 365.25


def truth_velocity_mm_yr(shape):
    """Spatially varying LOS velocity (mm/yr), about -20 at the centre."""
    ii, jj = np.mgrid[0 : shape[0], 0 : shape[1]]
    return -20.0 + 0.30 * (jj - shape[1] / 2) - 0.20 * (ii - shape[0] / 2)


def write_linear_unw(syn, velocity_mm_yr):
    """Overwrite every ``*.unw.tif`` with the phase of ``d(t) = v * t`` (no noise).

    ``d`` is the displacement in MintPy's sense (the value of ``timeseries.h5``), phase is
    ``d * (-4 pi / wavelength)`` and the pair phase is ``phase(secondary) - phase(reference)``.
    Nodata pixels stay 0 as written by the synthetic generator.
    """
    t0 = dt.datetime.strptime(syn.dates[0], "%Y%m%d")
    years = {d: (dt.datetime.strptime(d, "%Y%m%d") - t0).days / 365.25 for d in syn.dates}
    k = -4.0 * np.pi / syn.wavelength / 1000.0  # rad per mm
    for pair in syn.date12:
        ref, sec = pair.split("_")
        unw = (k * velocity_mm_yr * (years[sec] - years[ref])).astype(np.float32)
        unw[syn.nodata[pair]] = 0.0
        synth._write_tif(
            syn.work_dir / "unwrapped" / f"{pair}.unw.tif",
            unw,
            syn.geotransform,
            syn.epsg,
            0.0,
            "GDT_Float32",
        )
        syn.unw[pair] = unw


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


def test_known_linear_velocity_is_recovered(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "mintpy"
    syn, op = synth.build_geo_case(inp, n_dates=N_DATES, full_shape=(90, 120))
    truth = truth_velocity_mm_yr(syn.out_shape)
    write_linear_unw(syn, truth)
    dem, _ = synth.write_dem(inp / "dem.tif", op)
    loader.load(
        syn.work_dir,
        "opera",
        out,
        cslc_dir=op.cslc_dir,
        static_file=op.static_file,
        dem_file=dem,
        dem_datum="ellipsoid",
    )

    cfg = generate_config(out)
    with open(cfg, "a") as f:
        # synthetic coherence is random in 0.05-0.99; the default 0.85 may find no pixel
        f.write("mintpy.reference.minCoherence = 0.2\n")
        # a DEM-error fit would absorb part of the (noise free) signal into Bperp terms
        f.write("mintpy.topographicResidual = no\n")

    for step in ("load_data", "reference_point", "invert_network", "velocity"):
        proc = run_step(cfg, out, step)
        assert proc.returncode == 0, f"{step}\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"

    with h5py.File(out / "velocity.h5") as f:
        vel_mm_yr = f["velocity"][:] * 1000.0
        unit = f.attrs.get("UNIT", "m/year")
    assert str(unit).startswith("m")
    with h5py.File(out / "inputs" / "ifgramStack.h5") as f:
        ref_y, ref_x = int(f.attrs["REF_Y"]), int(f.attrs["REF_X"])

    # valid on every pair: pixels with a hole in some pair are inverted from fewer pairs
    valid = ~np.any([syn.nodata[p] for p in syn.date12], axis=0)
    valid &= np.isfinite(vel_mm_yr) & (vel_mm_yr != 0)
    assert valid.sum() > 100, f"only {valid.sum()} comparable pixels"

    expected = truth - truth[ref_y, ref_x]  # MintPy velocity is relative to the reference pixel
    err = np.abs(vel_mm_yr - expected)[valid]
    assert err.max() < TOLERANCE_MM_YR, f"max |error| {err.max():.4f} mm/yr"

    # the absolute value at the reference pixel is the one place the truth is read directly
    absolute = vel_mm_yr + truth[ref_y, ref_x]
    assert abs(np.median(absolute[valid]) - np.median(truth[valid])) < TOLERANCE_MM_YR
    assert np.median(truth[valid]) < -15  # the field is a subsidence-sign field around -20
