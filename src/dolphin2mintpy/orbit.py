"""Orbit geometry from state vectors: Hermite interpolation, zero-Doppler time, Bperp.

Pure numpy; no I/O. All positions are Earth-fixed (ECEF) metres and velocities Earth-fixed
m/s, as stored in OPERA CSLC ``/metadata/orbit``.

The perpendicular-baseline definition and sign follow ISCE2 topsStack ``computeBaseline.py``
(``share/isce2/topsStack/computeBaseline.py``)::

    Bpar  = |B| cos(theta)          # = B . (X - P_ref)/|X - P_ref|  (law of cosines)
    Bperp = sign * |B| sin(theta)   # = sign * |B x los|
    sign  = sign( ((X - P_ref) x (P_sec - P_ref)) . V_ref )

with ``X`` the target, ``P_ref``/``P_sec`` the satellite positions at the zero-Doppler time of
``X`` and ``V_ref`` the reference velocity. Hence a secondary orbit displaced from the
reference toward ``normalize((P_ref - X) x V_ref)`` has a positive Bperp.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
#: Largest along-track residual (m) accepted as a zero-Doppler solution.
_ZD_RESIDUAL_M = 1e-3

#: WGS-84 first eccentricity squared as tabulated in ISCE2 ``AstronomicalHandbook.py:276``
#: (``ae2(6378137.000, 0.0066943799901)``); differs from ``f * (2 - f)`` at the 1e-14 level.
ISCE_WGS84_E2 = 0.0066943799901

__all__ = [
    "ISCE_WGS84_E2",
    "Orbit",
    "ecef_to_llh_vermeille",
    "hermite4_state",
    "radius_of_curvature",
    "bperp_timeseries",
    "ecef_to_llh",
    "enu_basis",
    "heading_from_velocity",
    "llh_to_ecef",
    "perpendicular_baseline",
]


def llh_to_ecef(lat_deg, lon_deg, height=0.0) -> np.ndarray:
    """WGS84 geodetic coordinates (deg, deg, m above the ellipsoid) to ECEF metres.

    Scalars give a ``(3,)`` array; array inputs (broadcast together) give ``(..., 3)``.
    """
    e2 = WGS84_F * (2.0 - WGS84_F)
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    h = np.asarray(height, dtype=float)
    n = WGS84_A / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    return np.stack(
        [
            (n + h) * np.cos(lat) * np.cos(lon),
            (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1.0 - e2) + h) * np.sin(lat),
        ],
        axis=-1,
    )


def ecef_to_llh(xyz) -> tuple[float, float, float]:
    """ECEF metres to WGS84 ``(lat_deg, lon_deg, height_m)`` (fixed-point iteration)."""
    x, y, z = (float(v) for v in np.asarray(xyz, dtype=float).reshape(3))
    e2 = WGS84_F * (2.0 - WGS84_F)
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - e2))
    for _ in range(20):
        n = WGS84_A / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        lat_new = np.arctan2(z + e2 * n * np.sin(lat), p)
        done = abs(lat_new - lat) < 1e-14
        lat = lat_new
        if done:
            break
    n = WGS84_A / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    h = p * np.cos(lat) + z * np.sin(lat) - WGS84_A**2 / n
    return float(np.rad2deg(lat)), float(np.rad2deg(lon)), float(h)


def enu_basis(lat_deg, lon_deg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """East, north and up unit vectors (ECEF components) at a geodetic location."""
    lat, lon = np.deg2rad(float(lat_deg)), np.deg2rad(float(lon_deg))
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return east, north, up


def heading_from_velocity(velocity, lat_deg, lon_deg) -> float:
    """Platform heading in degrees, clockwise from north, in ``(-180, 180]``.

    This is MintPy's ``HEADING`` convention (about -10 ascending, -170 descending for S1).
    """
    east, north, _ = enu_basis(lat_deg, lon_deg)
    v = np.asarray(velocity, dtype=float)
    return float(np.rad2deg(np.arctan2(v @ east, v @ north)))


@dataclass(frozen=True)
class Orbit:
    """State vectors of one acquisition.

    Attributes
    ----------
    time : (N,) array
        Strictly increasing sample times in seconds (any epoch; only differences matter).
    position : (N, 3) array
        ECEF positions in metres.
    velocity : (N, 3) array
        ECEF velocities in m/s.
    """

    time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray

    def __post_init__(self):
        t = np.asarray(self.time, dtype=float)
        p = np.asarray(self.position, dtype=float)
        v = np.asarray(self.velocity, dtype=float)
        if t.ndim != 1 or t.size < 2:
            raise ValueError("Orbit needs at least two state vectors")
        if p.shape != (t.size, 3) or v.shape != (t.size, 3):
            raise ValueError(
                f"Orbit shapes inconsistent: time {t.shape}, position {p.shape}, velocity {v.shape}"
            )
        if not np.all(np.diff(t) > 0):
            raise ValueError("Orbit times must be strictly increasing")
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(v))):
            raise ValueError("Orbit contains non-finite state vectors")
        object.__setattr__(self, "time", t)
        object.__setattr__(self, "position", p)
        object.__setattr__(self, "velocity", v)

    # ------------------------------------------------------------------ interpolation
    def state(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cubic Hermite interpolation between the two samples bracketing ``t``.

        Position and velocity of both samples are used. Returns ``(position, velocity,
        acceleration)``; velocity and acceleration are the first and second time derivatives
        of the interpolating polynomial (its derivative equals the tabulated velocity at the
        samples). Raises ``ValueError`` if ``t`` lies outside the tabulated span.
        """
        t = float(t)
        tt = self.time
        eps = 1e-9
        if t < tt[0] - eps or t > tt[-1] + eps:
            raise ValueError(f"time {t:.6f} s outside the orbit span [{tt[0]:.3f}, {tt[-1]:.3f}] s")
        i = int(np.clip(np.searchsorted(tt, t, side="right") - 1, 0, tt.size - 2))
        h = tt[i + 1] - tt[i]
        s = (t - tt[i]) / h
        p0, p1 = self.position[i], self.position[i + 1]
        m0, m1 = self.velocity[i] * h, self.velocity[i + 1] * h  # tangents in s units
        s2, s3 = s * s, s * s * s
        h00, h10, h01, h11 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2
        d00, d10, d01, d11 = 6 * s2 - 6 * s, 3 * s2 - 4 * s + 1, -6 * s2 + 6 * s, 3 * s2 - 2 * s
        a00, a10, a01, a11 = 12 * s - 6, 6 * s - 4, -12 * s + 6, 6 * s - 2
        pos = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
        vel = (d00 * p0 + d10 * m0 + d01 * p1 + d11 * m1) / h
        acc = (a00 * p0 + a10 * m0 + a01 * p1 + a11 * m1) / h**2
        return pos, vel, acc

    # ------------------------------------------------------------------ zero Doppler
    def zero_doppler_time(
        self, target, t0: float | None = None, tol: float = 1e-9, maxiter: int = 50
    ) -> float:
        """Time at which ``(P(t) - X) . V(t) = 0`` (Newton iteration).

        Parameters
        ----------
        target : (3,) array
            ECEF position ``X`` of the ground point.
        t0 : float, optional
            Starting time; default is the sample closest to the target.
        tol : float
            Convergence tolerance on the time step in seconds.

        Raises
        ------
        ValueError
            If the zero-Doppler solution lies outside the orbit time span (the iteration is
            then stuck at the span edge with a non-zero along-track residual).
        """
        x = np.asarray(target, dtype=float)
        if t0 is None:
            t0 = float(self.time[np.argmin(np.linalg.norm(self.position - x, axis=1))])
        t = float(t0)
        for _ in range(maxiter):
            p, v, a = self.state(t)
            d = p - x
            f = d @ v
            df = v @ v + d @ a
            dt = -f / df
            t_new = float(np.clip(t + dt, self.time[0], self.time[-1]))
            if abs(t_new - t) < tol:
                p, v, _ = self.state(t_new)
                residual = abs((p - x) @ v) / float(np.linalg.norm(v))  # along-track metres
                if residual > _ZD_RESIDUAL_M:
                    raise ValueError(
                        f"zero-Doppler time of the target lies outside the orbit span "
                        f"[{self.time[0]:.3f}, {self.time[-1]:.3f}] s (along-track residual "
                        f"{residual:.1f} m at the span edge)"
                    )
                return t_new
            t = t_new
        raise RuntimeError(f"zero-Doppler Newton iteration did not converge in {maxiter} steps")

    def state_at_zero_doppler(self, target) -> tuple[float, np.ndarray, np.ndarray]:
        """``(t_zd, position, velocity)`` at the zero-Doppler time of ``target``."""
        t = self.zero_doppler_time(target)
        p, v, _ = self.state(t)
        return t, p, v

    def mean_radius(self) -> float:
        """Mean geocentric distance of the tabulated positions (m)."""
        return float(np.mean(np.linalg.norm(self.position, axis=1)))


def perpendicular_baseline(p_ref, v_ref, p_sec, target) -> tuple[float, float]:
    """Signed perpendicular and parallel baseline of ``p_sec`` w.r.t. ``p_ref``.

    Parameters
    ----------
    p_ref, v_ref : (3,) arrays
        Reference position and velocity at the zero-Doppler time of ``target``.
    p_sec : (3,) array
        Secondary position at its own zero-Doppler time of ``target``.
    target : (3,) array
        ECEF position of the ground point.

    Returns
    -------
    bperp, bpar : float
        ``bperp`` carries the ISCE2 topsStack sign (see the module docstring).
    """
    p_ref, v_ref, p_sec, x = (np.asarray(a, dtype=float) for a in (p_ref, v_ref, p_sec, target))
    b = p_sec - p_ref
    rng_vec = x - p_ref
    los = rng_vec / np.linalg.norm(rng_vec)
    bpar = float(b @ los)
    b2 = float(b @ b)
    perp = float(np.sqrt(max(b2 - bpar * bpar, 0.0)))
    sign = float(np.sign(np.cross(rng_vec, b) @ v_ref))
    return sign * perp, bpar


def bperp_timeseries(
    orbits: Mapping[str, Orbit], target, ref_date: str | None = None
) -> dict[str, float]:
    """Bperp of every date relative to one reference date (metres).

    Each orbit is evaluated at its own zero-Doppler time of ``target``. The reference date
    (default: the first key in sorted order) gets 0. Pairwise baselines are differences of this
    series, so that ``b(1,3) = b(1,2) + b(2,3)`` holds exactly, as for ISCE2 ``baselines/``.
    """
    dates = sorted(orbits)
    if not dates:
        raise ValueError("no orbits given")
    ref = dates[0] if ref_date is None else ref_date
    if ref not in orbits:
        raise ValueError(f"reference date {ref} not in orbits")
    out = {}
    try:
        _, p_ref, v_ref = orbits[ref].state_at_zero_doppler(target)
    except ValueError as exc:
        raise ValueError(f"reference date {ref}: {exc}") from exc
    for d in dates:
        if d == ref:
            out[d] = 0.0
            continue
        try:
            _, p_sec, _ = orbits[d].state_at_zero_doppler(target)
        except ValueError as exc:
            raise ValueError(f"date {d}: {exc}") from exc
        out[d], _ = perpendicular_baseline(p_ref, v_ref, p_sec, target)
    return out


# --------------------------------------------------------------------------------------
# ISCE2-equivalent helpers (used by ``sources.isce_xml``)
# --------------------------------------------------------------------------------------
def hermite4_state(times, positions, velocities, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity from four-point Hermite interpolation (position + velocity data).

    ISCE2 ``Orbit._hermiteOrbitInterpolation`` (``isceobj/Orbit/Orbit.py:539``) passes four
    state vectors (two before, two after ``t``) to ``orbitHermite.so``; this is the classical
    Hermite polynomial of degree 7 through them::

        H_i = (1 - 2 (t - t_i) L_i'(t_i)) L_i(t)^2,   K_i = (t - t_i) L_i(t)^2
        x(t) = sum_i H_i x_i + K_i v_i,               v(t) = x'(t)

    with ``L_i`` the Lagrange basis on ``times``. ``times`` is ``(4,)`` seconds, ``positions``
    and ``velocities`` are ``(4, 3)``.
    """
    ts = np.asarray(times, dtype=float)
    xs = np.asarray(positions, dtype=float)
    vs = np.asarray(velocities, dtype=float)
    if ts.shape != (4,) or xs.shape != (4, 3) or vs.shape != (4, 3):
        raise ValueError("hermite4_state needs exactly four state vectors")
    pos = np.zeros(3)
    vel = np.zeros(3)
    for i in range(4):
        others = [j for j in range(4) if j != i]
        li = 1.0
        dli = 0.0  # L_i'(t)
        for j in others:
            li *= (t - ts[j]) / (ts[i] - ts[j])
        for j in others:
            term = 1.0 / (ts[i] - ts[j])
            for k in others:
                if k != j:
                    term *= (t - ts[k]) / (ts[i] - ts[k])
            dli += term
        dli_ti = sum(1.0 / (ts[i] - ts[j]) for j in others)  # L_i'(t_i)
        dt = t - ts[i]
        h = (1.0 - 2.0 * dt * dli_ti) * li * li
        k_ = dt * li * li
        dh = -2.0 * dli_ti * li * li + (1.0 - 2.0 * dt * dli_ti) * 2.0 * li * dli
        dk = li * li + dt * 2.0 * li * dli
        pos += h * xs[i] + k_ * vs[i]
        vel += dh * xs[i] + dk * vs[i]
    return pos, vel


def ecef_to_llh_vermeille(xyz, a: float = WGS84_A, e2: float = ISCE_WGS84_E2):
    """ECEF metres to ``(lat_deg, lon_deg, height_m)``, Vermeille (2002) closed form.

    Same formula and constants as ISCE2 ``Ellipsoid.xyz_to_llh`` (``isceobj/Planet/
    Ellipsoid.py:192-232``).
    """
    x, y, z = (float(v) for v in np.asarray(xyz, dtype=float).reshape(3))
    a2 = a * a
    e4 = e2 * e2
    xy2 = x * x + y * y
    p = xy2 / a2
    q = (1.0 - e2) * z * z / a2
    r = (p + q - e4) / 6.0
    s = e4 * p * q / (4.0 * r**3)
    t = (1.0 + s + np.sqrt(s * (2.0 + s))) ** (1.0 / 3.0)
    u = r * (1.0 + t + 1.0 / t)
    v = np.sqrt(u * u + e4 * q)
    w = e2 * (u + v - q) / (2.0 * v)
    k = np.sqrt(u + v + w * w) - w
    d = k * np.sqrt(xy2) / (k + e2)
    lat = np.arctan2(z, d)
    lon = np.arctan2(y, x)
    h = (k + e2 - 1.0) * np.sqrt(d * d + z * z) / k
    return float(np.rad2deg(lat)), float(np.rad2deg(lon)), float(h)


def radius_of_curvature(
    lat_deg: float,
    heading_deg: float = 0.0,
    height: float = 0.0,
    a: float = WGS84_A,
    e2: float = ISCE_WGS84_E2,
) -> float:
    """Ellipsoid radius of curvature in the direction ``heading_deg`` plus ``height`` (m).

    ISCE2 ``Ellipsoid.radiusOfCurvature`` (``isceobj/Planet/Ellipsoid.py:440-460``) with the
    east radius ``a / sqrt(1 - e2 sin^2 lat)`` (``:420``) and the north radius
    ``a (1 - e2) / (1 - e2 sin^2 lat)^1.5`` (``:430``)::

        R = Re Rn / (Re cos^2(hdg) + Rn sin^2(hdg)) + height
    """
    s2 = np.sin(np.deg2rad(lat_deg)) ** 2
    reast = a / np.sqrt(1.0 - e2 * s2)
    rnorth = a * (1.0 - e2) / (1.0 - e2 * s2) ** 1.5
    hdg = np.deg2rad(heading_deg)
    rdir = reast * rnorth / (reast * np.cos(hdg) ** 2 + rnorth * np.sin(hdg) ** 2)
    return float(rdir + height)
