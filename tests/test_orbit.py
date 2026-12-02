"""Tests for dolphin2mintpy.orbit: Hermite interpolation, zero-Doppler time, Bperp sign/size."""

import numpy as np
import pytest

from dolphin2mintpy import orbit as ob

R_ORB = 7_070_000.0
SPEED = 7500.0


def circular_orbit(t_grid, v_hat, p0_hat, shift=(0.0, 0.0, 0.0), t_ref=55.0):
    """Circular orbit in the plane (p0_hat, v_hat); position = p0 at ``t_ref``."""
    w = SPEED / R_ORB
    ang = w * (t_grid - t_ref)
    pos = (
        R_ORB * (np.outer(np.cos(ang), p0_hat) + np.outer(np.sin(ang), v_hat))
        + np.asarray(shift)[None, :]
    )
    vel = SPEED * (-np.outer(np.sin(ang), p0_hat) + np.outer(np.cos(ang), v_hat))
    return ob.Orbit(t_grid, pos, vel)


@pytest.fixture
def geom():
    """Reference orbit, target at zero-Doppler t=55 s, and the LOS / perpendicular unit vectors."""
    t = 10.0 * np.arange(12)
    p0_hat = np.array([0.6, -0.64, 0.48])
    p0_hat /= np.linalg.norm(p0_hat)
    v_hat = np.cross(p0_hat, np.array([0.0, 0.0, 1.0]))
    v_hat /= np.linalg.norm(v_hat)
    ref = circular_orbit(t, v_hat, p0_hat)
    p = R_ORB * p0_hat
    # target 850 km from the satellite along a direction perpendicular to the velocity
    side = np.cross(v_hat, p0_hat)
    u = -np.cos(0.6) * p0_hat + np.sin(0.6) * side
    u /= np.linalg.norm(u)
    x = p + 850e3 * u
    los = (x - p) / np.linalg.norm(x - p)
    perp = np.cross(p - x, v_hat)
    perp /= np.linalg.norm(perp)
    return {"t": t, "p0_hat": p0_hat, "v_hat": v_hat, "ref": ref, "x": x, "los": los, "perp": perp}


class TestHermite:
    def test_exact_for_cubic_polynomials(self):
        t = np.array([0.0, 10.0, 20.0, 30.0])
        c = np.array([[1.0, 2.0, 3.0], [0.1, -0.2, 0.3], [1e-3, 2e-3, -1e-3], [1e-5, -1e-5, 2e-5]])

        def poly(tq, d=0):
            if d == 0:
                return sum(c[k] * tq**k for k in range(4))
            if d == 1:
                return sum(k * c[k] * tq ** (k - 1) for k in range(1, 4))
            return sum(k * (k - 1) * c[k] * tq ** (k - 2) for k in range(2, 4))

        orb = ob.Orbit(t, np.array([poly(x) for x in t]), np.array([poly(x, 1) for x in t]))
        for tq in (0.0, 3.3, 10.0, 17.77, 29.999, 30.0):
            p, v, a = orb.state(tq)
            np.testing.assert_allclose(p, poly(tq), rtol=1e-12, atol=1e-9)
            np.testing.assert_allclose(v, poly(tq, 1), rtol=1e-10, atol=1e-9)
            np.testing.assert_allclose(a, poly(tq, 2), rtol=1e-8, atol=1e-9)

    def test_reproduces_samples(self, geom):
        orb = geom["ref"]
        for i in (0, 4, 11):
            p, v, _ = orb.state(orb.time[i])
            np.testing.assert_allclose(p, orb.position[i], atol=1e-6)
            np.testing.assert_allclose(v, orb.velocity[i], atol=1e-9)

    def test_circular_orbit_midpoint_error_below_millimetre(self, geom):
        orb = geom["ref"]
        for tq in (5.0, 55.0, 77.7):
            p, v, _ = orb.state(tq)
            exact = circular_orbit(np.array([0.0, tq]), geom["v_hat"], geom["p0_hat"])
            np.testing.assert_allclose(p, exact.position[1], atol=1e-3)
            np.testing.assert_allclose(v, exact.velocity[1], atol=1e-3)
            assert abs(np.linalg.norm(v) - SPEED) < 1e-3

    def test_outside_span_raises(self, geom):
        with pytest.raises(ValueError, match="outside the orbit span"):
            geom["ref"].state(-1.0)
        with pytest.raises(ValueError, match="outside the orbit span"):
            geom["ref"].state(111.0)

    def test_validation(self):
        t = np.array([0.0, 10.0])
        z = np.zeros((2, 3))
        with pytest.raises(ValueError, match="increasing"):
            ob.Orbit(np.array([5.0, 5.0]), z, z)
        with pytest.raises(ValueError, match="inconsistent"):
            ob.Orbit(t, np.zeros((3, 3)), z)
        with pytest.raises(ValueError, match="at least two"):
            ob.Orbit(np.array([0.0]), np.zeros((1, 3)), np.zeros((1, 3)))
        bad = z.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            ob.Orbit(t, bad, z)


class TestZeroDoppler:
    def test_known_time(self, geom):
        orb = geom["ref"]
        t = orb.zero_doppler_time(geom["x"])
        assert t == pytest.approx(55.0, abs=1e-6)
        p, v, _ = orb.state(t)
        assert abs((p - geom["x"]) @ v) < 1e-3  # m^2/s, i.e. << 1 mm along track

    @pytest.mark.parametrize("t0", [3.0, 55.0, 108.0])
    def test_independent_of_start(self, geom, t0):
        assert geom["ref"].zero_doppler_time(geom["x"], t0=t0) == pytest.approx(55.0, abs=1e-6)

    def test_time_shifts_when_target_rotates_about_orbit_normal(self, geom):
        """Rotating the target about the orbit normal by w*dt moves the zero-Doppler time by dt."""
        w = SPEED / R_ORB
        k = np.cross(geom["p0_hat"], geom["v_hat"])
        ang = w * 1.0
        x = geom["x"]
        xr = x * np.cos(ang) + np.cross(k, x) * np.sin(ang) + k * (k @ x) * (1 - np.cos(ang))
        assert geom["ref"].zero_doppler_time(xr) == pytest.approx(56.0, abs=1e-5)


class TestBperp:
    @pytest.mark.parametrize("b_perp, b_par", [(40.0, 0.0), (-120.0, 25.0), (3.0, -80.0)])
    def test_analytic_two_orbit_case(self, geom, b_perp, b_par):
        """Secondary = reference translated by b_perp * perp + b_par * los (both normal to V)."""
        shift = b_perp * geom["perp"] + b_par * geom["los"]
        sec = circular_orbit(geom["t"], geom["v_hat"], geom["p0_hat"], shift=shift)
        _, p_ref, v_ref = geom["ref"].state_at_zero_doppler(geom["x"])
        _, p_sec, _ = sec.state_at_zero_doppler(geom["x"])
        bp, bpar = ob.perpendicular_baseline(p_ref, v_ref, p_sec, geom["x"])
        assert bp == pytest.approx(b_perp, abs=1e-4)
        assert bpar == pytest.approx(b_par, abs=1e-4)

    def test_matches_isce2_topsstack_formula_on_random_geometry(self):
        """Independent re-implementation of computeBaseline.py (law of cosines + sign)."""
        rng = np.random.default_rng(3)
        for _ in range(20):
            m = rng.normal(size=3)
            m = m / np.linalg.norm(m) * R_ORB
            vel = np.cross(m, rng.normal(size=3))
            vel = vel / np.linalg.norm(vel) * SPEED
            s = m + rng.normal(scale=200.0, size=3)
            d = rng.normal(size=3)
            x = m - 850e3 * (d / np.linalg.norm(d)) * 0.9 - 0.1 * m / R_ORB * 850e3
            rng_m = np.linalg.norm(x - m)
            slvrng = np.linalg.norm(x - s)
            aa = np.linalg.norm(s - m)
            costheta = (rng_m**2 + aa**2 - slvrng**2) / (2.0 * rng_m * aa)
            perp = aa * np.sqrt(1 - costheta**2)
            direction = np.sign(np.dot(np.cross(x - m, s - m), vel))
            bp, bpar = ob.perpendicular_baseline(m, vel, s, x)
            assert bp == pytest.approx(direction * perp, rel=1e-9, abs=1e-6)
            assert bpar == pytest.approx(aa * costheta, rel=1e-9, abs=1e-6)

    def test_sign_rule_positive_toward_p_ref_minus_x_cross_v(self, geom):
        _, p_ref, v_ref = geom["ref"].state_at_zero_doppler(geom["x"])
        direction = np.cross(p_ref - geom["x"], v_ref)
        direction /= np.linalg.norm(direction)
        bp, _ = ob.perpendicular_baseline(p_ref, v_ref, p_ref + 10.0 * direction, geom["x"])
        assert bp == pytest.approx(10.0, abs=1e-6)
        bp, _ = ob.perpendicular_baseline(p_ref, v_ref, p_ref - 10.0 * direction, geom["x"])
        assert bp == pytest.approx(-10.0, abs=1e-6)

    def test_timeseries_closure_and_reference(self, geom):
        offsets = {"20240101": 0.0, "20240113": 31.5, "20240125": -17.25, "20240206": 64.0}
        orbits = {
            d: circular_orbit(geom["t"], geom["v_hat"], geom["p0_hat"], shift=o * geom["perp"])
            for d, o in offsets.items()
        }
        ts = ob.bperp_timeseries(orbits, geom["x"])
        assert ts["20240101"] == 0.0
        for d, o in offsets.items():
            assert ts[d] == pytest.approx(o, abs=1e-4)
        # closure: b(1,3) = b(1,2) + b(2,3) by construction of the series
        b12 = ts["20240113"] - ts["20240101"]
        b23 = ts["20240125"] - ts["20240113"]
        b13 = ts["20240125"] - ts["20240101"]
        assert b12 + b23 == pytest.approx(b13, abs=1e-12)

    def test_timeseries_other_reference(self, geom):
        orbits = {
            "a": circular_orbit(geom["t"], geom["v_hat"], geom["p0_hat"]),
            "b": circular_orbit(
                geom["t"], geom["v_hat"], geom["p0_hat"], shift=20.0 * geom["perp"]
            ),
        }
        assert ob.bperp_timeseries(orbits, geom["x"], ref_date="b")["a"] == pytest.approx(
            -20.0, abs=1e-4
        )
        with pytest.raises(ValueError, match="not in orbits"):
            ob.bperp_timeseries(orbits, geom["x"], ref_date="zzz")


class TestFrames:
    def test_llh_to_ecef_known_points(self):
        np.testing.assert_allclose(ob.llh_to_ecef(0, 0, 0), [ob.WGS84_A, 0, 0], atol=1e-6)
        pole = ob.llh_to_ecef(90, 0, 0)
        assert pole[2] == pytest.approx(ob.WGS84_A * (1 - ob.WGS84_F), abs=1e-6)
        np.testing.assert_allclose(
            ob.llh_to_ecef(0, 90, 100.0), [0, ob.WGS84_A + 100.0, 0], atol=1e-6
        )

    def test_heading_from_velocity(self):
        east, north, up = ob.enu_basis(36.0, -120.0)
        for hd in (-10.0, 12.0, -170.0, 168.0):
            v = 7500 * (np.sin(np.deg2rad(hd)) * east + np.cos(np.deg2rad(hd)) * north)
            assert ob.heading_from_velocity(v, 36.0, -120.0) == pytest.approx(hd, abs=1e-9)
        assert abs(east @ north) < 1e-15 and abs(up @ north) < 1e-15

    def test_llh_to_ecef_vectorised_matches_scalar(self):
        lat = np.array([[10.0, 36.0], [-45.0, 80.0]])
        lon = np.array([[0.0, -120.0], [170.0, 30.0]])
        h = np.array([[0.0, 100.0], [500.0, -20.0]])
        xyz = ob.llh_to_ecef(lat, lon, h)
        assert xyz.shape == (2, 2, 3)
        for i in range(2):
            for j in range(2):
                np.testing.assert_allclose(
                    xyz[i, j], ob.llh_to_ecef(lat[i, j], lon[i, j], h[i, j]), atol=1e-9
                )

    @pytest.mark.parametrize(
        "lat, lon, h",
        [(0.0, 0.0, 0.0), (36.5, -120.2, 85.0), (-62.0, 150.0, 7.0e5), (89.0, 10.0, 300.0)],
    )
    def test_ecef_to_llh_round_trip(self, lat, lon, h):
        got = ob.ecef_to_llh(ob.llh_to_ecef(lat, lon, h))
        assert got[0] == pytest.approx(lat, abs=1e-9)
        assert got[1] == pytest.approx(lon, abs=1e-9)
        assert got[2] == pytest.approx(h, abs=1e-4)

    def test_ecef_to_llh_known_point(self):
        lat, lon, h = ob.ecef_to_llh([ob.WGS84_A + 100.0, 0.0, 0.0])
        assert (lat, lon) == pytest.approx((0.0, 0.0), abs=1e-12) and h == pytest.approx(100.0)

    def test_heading_depends_on_where_it_is_evaluated(self):
        """Same ECEF velocity, two locations 8 degrees of longitude apart: the ENU heading
        differs by about dlon * sin(lat) (meridian convergence)."""
        east, north, _ = ob.enu_basis(36.0, -120.0)
        v = 7500 * (np.sin(np.deg2rad(-10.0)) * east + np.cos(np.deg2rad(-10.0)) * north)
        h0 = ob.heading_from_velocity(v, 36.0, -120.0)
        h1 = ob.heading_from_velocity(v, 36.0, -112.0)
        assert h0 == pytest.approx(-10.0, abs=1e-9)
        assert h1 - h0 == pytest.approx(8.0 * np.sin(np.deg2rad(36.0)), abs=0.2)


class TestSpanCheck:
    def test_zero_doppler_outside_span_raises(self, geom):
        short = circular_orbit(geom["t"][:5], geom["v_hat"], geom["p0_hat"])  # t = 0..40 s
        with pytest.raises(ValueError, match="outside the orbit span"):
            short.zero_doppler_time(geom["x"])  # solution at 55 s
        before = circular_orbit(geom["t"][6:], geom["v_hat"], geom["p0_hat"])  # t = 60..110 s
        with pytest.raises(ValueError, match="outside the orbit span"):
            before.zero_doppler_time(geom["x"])

    def test_zero_doppler_at_the_span_edge_is_accepted(self, geom):
        edge = circular_orbit(geom["t"][:7], geom["v_hat"], geom["p0_hat"])  # t = 0..60 s
        assert edge.zero_doppler_time(geom["x"]) == pytest.approx(55.0, abs=1e-6)

    def test_bperp_timeseries_names_the_failing_date(self, geom):
        short = circular_orbit(geom["t"][:5], geom["v_hat"], geom["p0_hat"])
        orbits = {"20240101": geom["ref"], "20240113": short}
        with pytest.raises(ValueError, match="date 20240113.*outside the orbit span"):
            ob.bperp_timeseries(orbits, geom["x"])
        with pytest.raises(ValueError, match="reference date 20240101"):
            ob.bperp_timeseries({"20240101": short, "20240113": geom["ref"]}, geom["x"])
