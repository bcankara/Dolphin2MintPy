"""Build a small synthetic OPERA-like Dolphin stack with a known LOS velocity.

The grid generator is ``tests/synth.py`` (imported from the repository checkout). The unwrapped
phase is then replaced by the exact phase of ``d(t) = v * t`` with ``v`` about -20 mm/yr and no
noise, so that MintPy's velocity can be compared with a known truth.

Usage::

    python make_demo.py build DEMO_DIR          # write DEMO_DIR/{dolphin,cslc,static,dem.tif}
    python make_demo.py check DEMO_DIR MINTPY_DIR   # compare MintPy velocity.h5 with the truth
    python make_demo.py summary REPORT.json DEMO_DIR MINTPY_DIR OUT.json
                                                # expected_validation.json from a finished run

Run it in an environment with rasterio, h5py, pyproj and pyyaml (the one used for dolphin2mintpy).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))

import synth  # noqa: E402

N_DATES = 10  # 12-day steps from 2024-01-08, all within 2024
FULL_SHAPE = (90, 120)  # OPERA CSLC grid; the Dolphin output is 30 x 40 (strides 3, 3)
TOLERANCE_MM_YR = 0.1


def truth_velocity_mm_yr(shape):
    """Spatially varying LOS velocity in MintPy's sense (mm/yr), about -20 at the centre."""
    ii, jj = np.mgrid[0 : shape[0], 0 : shape[1]]
    return -20.0 + 0.30 * (jj - shape[1] / 2) - 0.20 * (ii - shape[0] / 2)


def write_linear_unw(syn, velocity_mm_yr):
    """Replace each ``*.unw.tif`` by the phase of a linear displacement (no noise).

    Phase is ``d * (-4 pi / wavelength)``, the inverse of the factor MintPy uses in
    ``ifgram_inversion`` (``phase2range = -wavelength / (4 pi)``); pair phase is
    ``phase(secondary) - phase(reference)``. Nodata pixels stay 0.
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


def build(demo_dir):
    demo_dir = Path(demo_dir)
    syn, opera = synth.build_geo_case(demo_dir, n_dates=N_DATES, full_shape=FULL_SHAPE)
    write_linear_unw(syn, truth_velocity_mm_yr(syn.out_shape))
    synth.write_dem(demo_dir / "dem.tif", opera)
    print(f"Demo stack written to {demo_dir}")
    print(f"  {len(syn.dates)} dates, {len(syn.date12)} pairs, grid {syn.out_shape}")
    print(f"  static layers: {opera.static_file}")


def velocity_error(mintpy_dir):
    """``(max |velocity - truth| in mm/yr, number of pairs, reference pixel, compared pixels)``."""
    import h5py

    mintpy_dir = Path(mintpy_dir)
    shape = (FULL_SHAPE[0] // 3, FULL_SHAPE[1] // 3)
    truth = truth_velocity_mm_yr(shape)
    with h5py.File(mintpy_dir / "velocity.h5") as f:
        vel = f["velocity"][:] * 1000.0
    with h5py.File(mintpy_dir / "inputs" / "ifgramStack.h5") as f:
        ry, rx = int(f.attrs["REF_Y"]), int(f.attrs["REF_X"])
        pairs = f["date"].shape[0]
    expected = truth - truth[ry, rx]
    ok = np.isfinite(vel) & (vel != 0)
    err = np.abs(vel - expected)[ok]
    return float(err.max()), pairs, (ry, rx), int(ok.sum())


def check(demo_dir, mintpy_dir):
    """Compare ``velocity.h5`` with the truth relative to MintPy's reference pixel."""
    worst, pairs, (ry, rx), n_ok = velocity_error(mintpy_dir)
    print(f"pairs in stack: {pairs}; reference pixel (y, x): ({ry}, {rx})")
    print(f"compared pixels: {n_ok}; max |velocity - truth|: {worst:.2e} mm/yr")
    if worst >= TOLERANCE_MM_YR:
        print(f"FAIL: above {TOLERANCE_MM_YR} mm/yr")
        return 1
    print(f"OK: within {TOLERANCE_MM_YR} mm/yr")
    return 0


def summarize(report_path, mintpy_dir, out_path):
    """Write ``expected_validation.json`` from the ``validate --report`` file of a finished run.

    The check list and the counts come from the report itself and the velocity error from the
    MintPy ``velocity.h5`` of the same run; nothing is typed in.
    """
    import json

    report = json.loads(Path(report_path).read_text())
    worst = velocity_error(mintpy_dir)[0]
    expected = {
        "description": (
            "Summary of dolphin2mintpy validate on the synthetic OPERA-like demo "
            "(examples/demo/run_demo.sh). Written by make_demo.py summary from the report of "
            "that run; paths omitted."
        ),
        "num_pairs": report["num_pairs"],
        "geocoded": report["geocoded"],
        "stack_shape": report["stack_shape"],
        "summary": report["summary"],
        "checks": {c["name"]: c["status"] for c in report["checks"]},
        "velocity": {
            "truth_mm_per_yr_at_centre": -20.0,
            "tolerance_mm_per_yr": TOLERANCE_MM_YR,
            "max_abs_error_mm_per_yr_observed": f"{worst:.2e}",
        },
    }
    Path(out_path).write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the synthetic inputs")
    b.add_argument("demo_dir")
    c = sub.add_parser("check", help="compare the MintPy velocity with the truth")
    c.add_argument("demo_dir")
    c.add_argument("mintpy_dir")
    s = sub.add_parser("summary", help="write expected_validation.json from a finished run")
    s.add_argument("report")
    s.add_argument("demo_dir")
    s.add_argument("mintpy_dir")
    s.add_argument("out")
    a = p.parse_args()
    if a.cmd == "build":
        build(a.demo_dir)
        return 0
    if a.cmd == "summary":
        return summarize(a.report, a.mintpy_dir, a.out)
    return check(a.demo_dir, a.mintpy_dir)


if __name__ == "__main__":
    sys.exit(main())
