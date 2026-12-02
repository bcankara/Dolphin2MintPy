"""Perpendicular baseline for ``validate``, computed without ``orbit.py`` or the loader.

``validate`` compares the stored ``bperp`` with the values this module computes from the orbit
state vectors alone. It shares no code with :mod:`dolphin2mintpy.orbit` (the module the loader
uses to write ``bperp``), so an error in that module's interpolation, zero-Doppler solution or
sign cannot pass the comparison. Only numpy and h5py are used.

Method
------
* **Orbit interpolation.** Lagrange polynomial of degree 7 through the 8 state-vector
  positions nearest the time of interest (the loader uses a cubic Hermite polynomial through two
  samples). The velocity is the analytic derivative of the position polynomial; the tabulated
  velocities are not used.
* **Zero-Doppler time.** For a ground point ``X`` the time at which ``(P(t) - X) . V(t) = 0``.
  The sign change of this function between two tabulated times is located and the root is
  found by bisection inside that interval (the loader uses a Newton iteration).
* **Baseline.** With ``P_ref``, ``V_ref`` the reference state and ``P_sec`` the secondary
  position, both at their own zero-Doppler time of ``X``::

      B     = P_sec - P_ref
      r     = X - P_ref
      |B_perp| = |B x r| / |r|          (the part of B perpendicular to the line of sight)
      sign  = sign((r x B) . V_ref)
      Bperp = sign * |B_perp|

  This is the ISCE2 topsStack ``computeBaseline.py`` convention (``Bperp = |B| sin(theta)``
  with the sign of ``((X - P_ref) x (P_sec - P_ref)) . V_ref``). A secondary orbit displaced
  from the reference towards ``normalize((P_ref - X) x V_ref)`` has a positive Bperp; a
  secondary displaced the other way has a negative one.
* **Scene points.** ``scene_points`` returns the burst-centre target and four points 5 km east,
  west, north and south of it, so that the result is not tied to a single point.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "StateVectors",
    "bperp_series",
    "geodetic_to_ecef",
    "read_cslc_state_vectors",
    "read_isce2_state_vectors",
    "scene_points",
    "zero_doppler",
]

_A = 6378137.0
_F = 1.0 / 298.257223563
_WINDOW = 8  # state vectors per Lagrange polynomial (degree 7)
SCENE_OFFSET_M = 5000.0


class StateVectors:
    """Times (s), ECEF positions (N, 3) and velocities (N, 3) of one acquisition."""

    def __init__(self, t, p, v=None):
        self.t = np.asarray(t, dtype=np.float64).reshape(-1)
        self.p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        self.v = None if v is None else np.asarray(v, dtype=np.float64).reshape(-1, 3)
        if self.t.size < 2 or self.p.shape[0] != self.t.size:
            raise ValueError("state vectors: need at least two samples and one position each")
        if not np.all(np.diff(self.t) > 0):
            raise ValueError("state vector times are not strictly increasing")
        if not np.all(np.isfinite(self.p)):
            raise ValueError("state vectors contain non-finite positions")

    @classmethod
    def from_orbit(cls, orbit):
        """From any object with ``time``, ``position`` and ``velocity`` arrays."""
        return cls(orbit.time, orbit.position, getattr(orbit, "velocity", None))


def geodetic_to_ecef(lat_deg: float, lon_deg: float, height_m: float = 0.0) -> np.ndarray:
    """WGS84 latitude, longitude (degrees) and ellipsoidal height (m) to ECEF metres."""
    e2 = _F * (2.0 - _F)
    la, lo = np.radians(float(lat_deg)), np.radians(float(lon_deg))
    n = _A / np.sqrt(1.0 - e2 * np.sin(la) ** 2)
    return np.array(
        [
            (n + height_m) * np.cos(la) * np.cos(lo),
            (n + height_m) * np.cos(la) * np.sin(lo),
            (n * (1.0 - e2) + height_m) * np.sin(la),
        ]
    )


def read_cslc_state_vectors(path) -> StateVectors:
    """State vectors of one OPERA CSLC-S1 file, read from ``/metadata/orbit``."""
    import h5py

    with h5py.File(path, "r") as f:
        g = f["/metadata/orbit"]
        t = np.asarray(g["time"][()], dtype=np.float64)
        p = np.stack([np.asarray(g[f"position_{c}"][()], dtype=np.float64) for c in "xyz"], axis=1)
    return StateVectors(t, p)


def read_isce2_state_vectors(path) -> StateVectors:
    """State vectors of the first burst of an ISCE2 topsStack product XML (``IW*.xml``)."""
    import datetime as dt
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    for comp in root.iter("component"):
        if comp.get("name") != "burst1":
            continue
        for sv in comp.iter("component"):
            if sv.get("name") != "state_vectors":
                continue
            rows = []
            for c in sv.findall("component"):
                vals = {prop.get("name"): prop.findtext("value") for prop in c.findall("property")}
                if not {"time", "position", "velocity"} <= vals.keys():
                    continue
                when = dt.datetime.fromisoformat(vals["time"].strip().replace(" ", "T"))
                rows.append((when, eval_vec(vals["position"]), eval_vec(vals["velocity"])))
            rows.sort(key=lambda r: r[0])
            if len(rows) < 2:
                break
            t0 = rows[0][0]
            return StateVectors(
                [(r[0] - t0).total_seconds() for r in rows],
                [r[1] for r in rows],
                [r[2] for r in rows],
            )
    raise ValueError(f"{path}: no burst1 orbit state vectors")


def eval_vec(text: str) -> list[float]:
    """``'[x, y, z]'`` to three floats."""
    parts = text.strip().strip("[]()").split(",")
    if len(parts) != 3:
        raise ValueError(f"cannot read a 3-vector from {text!r}")
    return [float(v) for v in parts]


def _window_start(n: int, i: int, width: int = _WINDOW) -> int:
    """First index of the ``width`` samples centred on the interval ``[i, i + 1]``."""
    return int(min(max(i - (width // 2 - 1), 0), max(n - width, 0)))


def _lagrange(ts, ps, t):
    """Position and derivative at ``t`` of the Lagrange polynomial through ``(ts, ps)``."""
    n = ts.size
    pos = np.zeros(3)
    vel = np.zeros(3)
    for i in range(n):
        num = 1.0
        for j in range(n):
            if j != i:
                num *= (t - ts[j]) / (ts[i] - ts[j])
        dnum = 0.0
        for j in range(n):
            if j == i:
                continue
            term = 1.0 / (ts[i] - ts[j])
            for k in range(n):
                if k != i and k != j:
                    term *= (t - ts[k]) / (ts[i] - ts[k])
            dnum += term
        pos += num * ps[i]
        vel += dnum * ps[i]
    return pos, vel


def _state(sv: StateVectors, t: float, i: int):
    """Position and velocity at ``t`` inside the tabulated interval ``i`` (polynomial window)."""
    a = _window_start(sv.t.size, i)
    b = min(a + _WINDOW, sv.t.size)
    t0 = sv.t[a]
    return _lagrange(sv.t[a:b] - t0, sv.p[a:b], t - t0)


def zero_doppler(sv: StateVectors, target) -> tuple[float, np.ndarray, np.ndarray]:
    """``(t, P, V)`` at the zero-Doppler time of ``target``; ``ValueError`` outside the span.

    Of the tabulated intervals in which ``(P - X) . V`` changes sign, the one whose end points
    are closest to the target is taken, and the root is bisected to 1e-9 s.
    """
    x = np.asarray(target, dtype=np.float64).reshape(3)
    n = sv.t.size
    f = np.empty(n)
    for k in range(n):
        i = min(k, n - 2)
        p, v = _state(sv, sv.t[k], i)
        f[k] = (p - x) @ v
    brackets = [i for i in range(n - 1) if f[i] == 0.0 or f[i] * f[i + 1] < 0.0]
    if not brackets:
        raise ValueError(
            f"zero-Doppler time of the target is outside the orbit span "
            f"[{sv.t[0]:.3f}, {sv.t[-1]:.3f}] s"
        )
    dist = np.linalg.norm(sv.p - x, axis=1)
    i = min(brackets, key=lambda b: min(dist[b], dist[b + 1]))
    lo, hi = float(sv.t[i]), float(sv.t[i + 1])

    def g(t):
        p, v = _state(sv, t, i)
        return (p - x) @ v

    glo = g(lo)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if (gm > 0.0) == (glo > 0.0):
            lo, glo = mid, gm
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    t = 0.5 * (lo + hi)
    p, v = _state(sv, t, i)
    return t, p, v


def bperp_series(orbits: dict, target, ref_date: str) -> dict[str, float]:
    """Bperp (m) of every date relative to ``ref_date`` at ``target`` (ECEF metres)."""
    x = np.asarray(target, dtype=np.float64).reshape(3)
    if ref_date not in orbits:
        raise ValueError(f"reference date {ref_date} has no orbit")
    try:
        _, p_ref, v_ref = zero_doppler(orbits[ref_date], x)
    except ValueError as exc:
        raise ValueError(f"reference date {ref_date}: {exc}") from exc
    r = x - p_ref
    out = {}
    for d in sorted(orbits):
        if d == ref_date:
            out[d] = 0.0
            continue
        try:
            _, p_sec, _ = zero_doppler(orbits[d], x)
        except ValueError as exc:
            raise ValueError(f"date {d}: {exc}") from exc
        b = p_sec - p_ref
        perp = float(np.linalg.norm(np.cross(b, r)) / np.linalg.norm(r))
        sign = 1.0 if float(np.cross(r, b) @ v_ref) >= 0.0 else -1.0
        out[d] = sign * perp
    return out


def scene_points(lat_deg: float, lon_deg: float, height_m: float) -> dict[str, np.ndarray]:
    """ECEF targets: the centre and four points ``SCENE_OFFSET_M`` east, west, north, south."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    c = geodetic_to_ecef(lat_deg, lon_deg, height_m)
    s = SCENE_OFFSET_M
    return {
        "centre": c,
        "east": c + s * east,
        "west": c - s * east,
        "north": c + s * north,
        "south": c - s * north,
    }
