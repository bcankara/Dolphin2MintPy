"""independent_bperp: orbit interpolation, zero-Doppler time, Bperp sign, and the validate check.

The module computes the perpendicular baseline without ``orbit.py``. Tests: exact polynomial
reproduction, a circular orbit with a known zero-Doppler time, the stated sign convention, the
millimetre agreement with the loader's ``orbit.py``, and end-to-end mutants of ``orbit.py`` that
the loader writes into the stack and ``validate`` must find.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np
import pytest

from dolphin2mintpy import independent_bperp as ib

W = 2 * np.pi / 5900.0  # rad/s, low Earth orbit
R = 7_070_000.0


def circular(offset_along=0.0, radial=0.0, n=20, dt=10.0, t_zero=95.0):
    """Circular orbit in the x-y plane through (R, 0, 0) at ``t_zero`` flying towards +y."""
    t = np.arange(n) * dt
    ang = W * (t - t_zero + offset_along / (R * W))
    r = R + radial
    p = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n)], axis=1)
    v = np.stack([-r * W * np.sin(ang), r * W * np.cos(ang), np.zeros(n)], axis=1)
    return ib.StateVectors(t, p, v)


def test_lagrange_reproduces_a_degree_seven_polynomial_and_its_derivative():
    ts = np.linspace(0.0, 70.0, 8)
    coef = np.array([1.0, -2e-3, 3e-5, -4e-7, 5e-9, -6e-11, 7e-13, -8e-15])
    poly = np.polynomial.Polynomial(coef)
    ps = np.stack([poly(ts), 2 * poly(ts), -poly(ts)], axis=1)
    pos, vel = ib._lagrange(ts, ps, 33.3)
    assert pos == pytest.approx([poly(33.3), 2 * poly(33.3), -poly(33.3)], rel=1e-10)
    d = poly.deriv()(33.3)
    assert vel == pytest.approx([d, 2 * d, -d], rel=1e-8)


def test_zero_doppler_time_of_a_known_point():
    sv = circular()
    target = np.array([R - 800_000.0, 0.0, 0.0])  # below the satellite at t = 95 s
    t, p, v = ib.zero_doppler(sv, target)
    assert t == pytest.approx(95.0, abs=1e-6)
    assert (p - target) @ v / np.linalg.norm(v) == pytest.approx(0.0, abs=1e-3)  # along-track m
    assert p == pytest.approx([R, 0.0, 0.0], abs=1e-2)


def test_zero_doppler_outside_the_span_raises():
    sv = circular()
    with pytest.raises(ValueError, match="outside the orbit span"):
        ib.zero_doppler(sv, np.array([R - 800_000.0, 3.0e6, 0.0]))  # 25 degrees ahead


def test_bperp_sign_convention_radial_and_cross_track():
    """A secondary displaced towards normalize((P_ref - X) x V_ref) has Bperp > 0."""
    target = np.array([R - 800_000.0, 0.0, 0.0])
    ref = circular()
    _, p_ref, v_ref = ib.zero_doppler(ref, target)
    direction = np.cross(p_ref - target, v_ref)
    direction /= np.linalg.norm(direction)  # +z here
    assert abs(direction[2]) == pytest.approx(1.0, abs=1e-9)
    for shift in (150.0, -80.0):
        sec_pos = ref.p + shift * direction
        sec = ib.StateVectors(ref.t, sec_pos, ref.v)
        b = ib.bperp_series({"a": ref, "b": sec}, target, "a")["b"]
        # the cross-track offset is not exactly perpendicular to the line of sight
        r = target - p_ref
        expect = shift * np.linalg.norm(np.cross(direction, r)) / np.linalg.norm(r)
        assert b == pytest.approx(expect, rel=1e-6)
        assert np.sign(b) == np.sign(shift)


def test_baseline_independent_of_along_track_offset_of_the_secondary():
    """Each orbit is taken at its own zero-Doppler time, so an along-track shift changes nothing."""
    target = np.array([R - 800_000.0, 0.0, 0.0])
    ref = circular()
    sec = circular(radial=0.0, offset_along=40_000.0)
    sec = ib.StateVectors(sec.t, sec.p + np.array([0.0, 0.0, 120.0]), sec.v)
    b = ib.bperp_series({"a": ref, "b": sec}, target, "a")["b"]
    assert abs(b) == pytest.approx(120.0, rel=2e-3)


def test_agrees_with_the_loader_orbit_module_to_millimetres():
    """orbit.py (cubic Hermite, Newton) and this module (Lagrange 8, bisection) agree."""
    from dolphin2mintpy.orbit import Orbit, bperp_timeseries

    target = np.array([R - 800_000.0, 0.0, 0.0])
    ref = circular()
    sec = ib.StateVectors(
        ref.t, ref.p + np.array([0.0, 0.0, 150.0]) + np.array([0, 30.0, 0]), ref.v
    )
    mine = ib.bperp_series({"a": ref, "b": sec}, target, "a")["b"]
    theirs = bperp_timeseries(
        {
            "a": Orbit(ref.t, ref.p, ref.v),
            "b": Orbit(sec.t, sec.p, sec.v),
        },
        target,
        ref_date="a",
    )["b"]
    assert mine == pytest.approx(theirs, abs=2e-3)


def test_scene_points_are_five_kilometres_apart():
    pts = ib.scene_points(36.0, -120.0, 20.0)
    assert set(pts) == {"centre", "east", "west", "north", "south"}
    for k in ("east", "west", "north", "south"):
        assert np.linalg.norm(pts[k] - pts["centre"]) == pytest.approx(ib.SCENE_OFFSET_M)


def test_the_module_imports_nothing_from_orbit_or_the_loader():
    text = Path(inspect.getsourcefile(ib)).read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"^\s*(from|import)\s+dolphin2mintpy", code, re.M)
    assert not re.search(r"\borbit\.py\b.*import|import .*\borbit\b", code)


# --------------------------------------------------------------------------- end-to-end mutants
pytest.importorskip("mintpy")
import synth  # noqa: E402
from test_loader import load_geo  # noqa: E402

from dolphin2mintpy import orbit as orbit_mod  # noqa: E402
from dolphin2mintpy.validate import validate  # noqa: E402


@pytest.fixture(scope="module")
def geo(tmp_path_factory):
    root = tmp_path_factory.mktemp("ib_geo")
    syn, op = synth.build_geo_case(root)
    dem, _ = synth.write_dem(root / "dem.tif", op)
    return {"syn": syn, "op": op, "dem": dem, "root": root}


def _bperp_check(geo, out):
    report = validate(geo["syn"].work_dir, out)
    return next(c for c in report["checks"] if c["name"] == "meta.bperp_independent")


def test_clean_opera_load_passes_the_independent_check(geo, tmp_path):
    load_geo(geo, tmp_path / "m")
    c = _bperp_check(geo, tmp_path / "m")
    assert c["status"] == "PASS", c
    assert c["measured"]["max_abs_diff_centre_m"] < 0.02


def test_sign_bug_in_orbit_module_is_found(geo, tmp_path, monkeypatch):
    """The sign of Bperp in orbit.py is flipped before the stack is written."""
    real = orbit_mod.perpendicular_baseline

    def flipped(p_ref, v_ref, p_sec, target):
        b, bpar = real(p_ref, v_ref, p_sec, target)
        return -b, bpar

    monkeypatch.setattr(orbit_mod, "perpendicular_baseline", flipped)
    load_geo(geo, tmp_path / "m")
    monkeypatch.undo()
    c = _bperp_check(geo, tmp_path / "m")
    assert c["status"] == "FAIL" and "opposite sign" in c["detail"], c


def test_scale_bug_in_orbit_module_is_found(geo, tmp_path, monkeypatch):
    real = orbit_mod.perpendicular_baseline

    def halved(p_ref, v_ref, p_sec, target):
        b, bpar = real(p_ref, v_ref, p_sec, target)
        return 0.5 * b, bpar

    monkeypatch.setattr(orbit_mod, "perpendicular_baseline", halved)
    load_geo(geo, tmp_path / "m")
    monkeypatch.undo()
    assert _bperp_check(geo, tmp_path / "m")["status"] == "FAIL"


def test_small_interpolation_bug_in_orbit_module_is_found(geo, tmp_path, monkeypatch):
    """A 2 % error in the secondary baseline (below every loose bound) fails the tight check."""
    real = orbit_mod.perpendicular_baseline

    def off(p_ref, v_ref, p_sec, target):
        b, bpar = real(p_ref, v_ref, p_sec, target)
        return 1.02 * b, bpar

    monkeypatch.setattr(orbit_mod, "perpendicular_baseline", off)
    load_geo(geo, tmp_path / "m")
    monkeypatch.undo()
    assert _bperp_check(geo, tmp_path / "m")["status"] == "FAIL"
