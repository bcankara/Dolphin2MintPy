"""Geometry helpers shared by the source modules and the validator.

This module imports only numpy at module level (MintPy inside :func:`heading_residual`), so
``sources`` and ``validate`` can both use it without importing each other:

* :func:`ang_diff` wraps angle differences;
* :func:`convergence_deg` and :func:`heading_residual` implement the ``HEADING`` versus
  ``azimuthAngle`` consistency rule (meridian convergence correction);
* :func:`sample_shift` and :func:`strided_sample_transform` define where a strided Dolphin pixel
  samples the full-resolution grid (see the stride convention below);
* :func:`corner_refs` gives the ``LAT_REF1..4`` / ``LON_REF1..4`` corner order of MintPy.

Stride convention
-----------------
Dolphin writes a strided raster with the corner of the input grid and a pixel size of
``stride * spacing`` (``dolphin/io/_core.py``, ``write_arr`` with ``strides``), so the label of
output pixel ``j`` is the centre of the full-resolution block ``[j*s, (j+1)*s)``, i.e. the
position ``(j + 0.5) * s`` in full-resolution pixel units measured from the corner. The phase
itself is the full-resolution sample ``j*s + s//2`` (``phase_link/_core.py``: the output pixel
``j`` corresponds to input pixel ``s//2 + j*s``). For an odd stride the two coincide
(``s//2 + 0.5 == s/2``); for an even stride the sample lies half a full-resolution pixel after
the label.

dolphin2mintpy reads every geometry layer at the position of the phase sample, for any stride:

* static layers (OPERA): the pixel ``s//2 + j*s`` of the static grid;
* DEM: bilinear interpolation at the centre of that pixel;
* slant range: evaluated at the centre of that pixel;
* ISCE2 geometry: ``readfile`` multilook, which starts at ``int(step/2)``.

``X_FIRST``/``Y_FIRST`` stay the Dolphin label (the corner). For an even stride the sample is
therefore half a full-resolution pixel (``spacing / 2``, towards increasing row and column
index) away from the position implied by the label; :func:`sample_shift` gives that distance
and the manifest records it (``extras.opera.stride_sampling``).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "HEIGHT_MAX",
    "HEIGHT_MIN",
    "check_height_range",
    "SAT_HEIGHT_DEFAULT",
    "SENTINEL1_NAMES",
    "is_sentinel1",
    "ang_diff",
    "convergence_deg",
    "corner_refs",
    "heading_residual",
    "sample_shift",
    "strided_sample_transform",
]

#: Sentinel-1 orbit height above the reference sphere (m), used when ``HEIGHT`` is missing.
SAT_HEIGHT_DEFAULT = 693_000.0

#: MintPy default Earth radius, repeated here so that this module needs no other import.
_EARTH_RADIUS = 6_371_008.8


#: Sentinel-1 names after removing ``-`` and ``_`` and lower-casing. MintPy 1.6.4's sensor table
#: (``SENSOR_NAME_VARIATION['sen']``) lists ``sen``, ``s1``, ``s1a``, ``s1b``, ``sent1`` and the
#: ``sentinel1[ab]`` spellings; Sentinel-1C and 1D (OPERA ``mission_id`` ``S1C``/``S1D``) are not in
#: it and are added here.
SENTINEL1_NAMES = frozenset(
    {"sen", "s1", "sent1", "sentinel1"}
    | {f"s1{c}" for c in "abcd"}
    | {f"sentinel1{c}" for c in "abcd"}
)


#: Heights outside this range are not terrain: land lies between the Dead Sea shore and Everest.
HEIGHT_MIN, HEIGHT_MAX = -500.0, 9000.0


def check_height_range(height, what: str, remedy: str) -> None:
    """``ValueError`` when the finite values of ``height`` leave ``HEIGHT_MIN..HEIGHT_MAX``."""
    finite = height[np.isfinite(height)]
    if finite.size and (finite.min() < HEIGHT_MIN or finite.max() > HEIGHT_MAX):
        raise ValueError(
            f"{what}: heights from {finite.min():.1f} to {finite.max():.1f} m are outside "
            f"{HEIGHT_MIN:.0f}..{HEIGHT_MAX:.0f} m, most likely because the DEM has voids (for "
            f"example -32768 or -9999) without a NoData tag. {remedy}"
        )


def is_sentinel1(name) -> bool:
    """True for a Sentinel-1 platform name (``S1A``, ``S1C``, ``Sentinel-1B``, ``sen``, ...)."""
    if name is None:
        return False
    return str(name).replace("-", "").replace("_", "").strip().lower() in SENTINEL1_NAMES


def ang_diff(a, b):
    """Signed difference ``a - b`` wrapped to [-180, 180) degrees."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------------------
# HEADING versus azimuthAngle
# --------------------------------------------------------------------------------------
def convergence_deg(inc, az, lat, lon, earth_radius=_EARTH_RADIUS, sat_height=SAT_HEIGHT_DEFAULT):
    """Meridian convergence (deg) between a target and the satellite nadir point.

    Spherical model. ``look = asin(R sin(inc) / (R + H))``, ground arc ``gamma = inc - look``;
    the nadir point lies ``gamma * R`` from the target along the horizontal LOS (compass
    bearing ``-azimuthAngle``). Returns ``(lon_target - lon_nadir) * sin(mean latitude)`` per
    element, so that ``heading_from_azimuth == HEADING + convergence`` for a consistent stack.

    Parameters
    ----------
    inc, az : array_like
        MintPy incidence and azimuth angles in degrees.
    lat, lon : array_like
        Target latitude and longitude in degrees.
    earth_radius, sat_height : float
        Sphere radius and satellite height above it, in metres.
    """
    inc_r = np.deg2rad(np.asarray(inc, dtype=np.float64))
    look = np.arcsin(np.clip(earth_radius * np.sin(inc_r) / (earth_radius + sat_height), -1, 1))
    delta = inc_r - look  # arc in radians of the sphere (gamma); distance = gamma * R
    theta = np.deg2rad(-np.asarray(az, dtype=np.float64))
    phi1 = np.deg2rad(np.asarray(lat, dtype=np.float64))
    phi2 = np.arcsin(np.sin(phi1) * np.cos(delta) + np.cos(phi1) * np.sin(delta) * np.cos(theta))
    dlam = np.arctan2(
        np.sin(theta) * np.sin(delta) * np.cos(phi1), np.cos(delta) - np.sin(phi1) * np.sin(phi2)
    )  # lon_nadir - lon_target
    return np.rad2deg(-dlam * np.sin((phi1 + phi2) / 2.0))


def heading_residual(
    mean_az,
    inc,
    az,
    lat,
    lon,
    heading,
    look_direction="right",
    radius=_EARTH_RADIUS,
    sat_height=SAT_HEIGHT_DEFAULT,
) -> dict:
    """``|heading_from_azimuth - (HEADING + meridian convergence)|`` in degrees.

    ``inc``, ``az``, ``lat``, ``lon`` are 1-D values at valid pixels, ``mean_az`` the mean
    azimuthAngle used for the heading. Shared by the ISCE2 loader and ``validate`` so both apply
    one rule. Returns ``heading_from_mean_azimuth``, ``meridian_convergence_deg`` and
    ``abs_diff_deg``.
    """
    from mintpy.utils import utils0

    head_az = float(utils0.azimuth2heading_angle(mean_az, look_direction=look_direction))
    conv = float(np.mean(convergence_deg(inc, az, lat, lon, radius, sat_height)))
    diff = abs(float(ang_diff(head_az, heading + conv)))
    return {
        "heading_from_mean_azimuth": head_az,
        "meridian_convergence_deg": conv,
        "abs_diff_deg": diff,
    }


# --------------------------------------------------------------------------------------
# strided sampling
# --------------------------------------------------------------------------------------
def sample_shift(stride: int) -> float:
    """Distance, in full-resolution pixels, of the phase sample from the Dolphin pixel label.

    ``stride//2 + 0.5 - stride/2``: exactly ``0.0`` for an odd stride, ``0.5`` for an even one.
    """
    s = int(stride)
    return s // 2 + 0.5 - s / 2.0


def strided_sample_transform(geotransform, strides):
    """Geotransform whose pixel centres are the full-resolution samples of the strided grid.

    ``geotransform`` is the Dolphin one (corner origin, pixel size ``stride * spacing``);
    ``strides`` is ``(sy, sx)``. The result keeps the pixel size and moves the origin by
    :func:`sample_shift` full-resolution pixels in each axis, so that pixel ``(i, j)`` is centred
    on the centre of full-resolution pixel ``(i*sy + sy//2, j*sx + sx//2)`` counted from the
    corner. For odd strides the shift is exactly zero and the input is returned unchanged
    (as a tuple of floats).
    """
    sy, sx = (int(v) for v in strides)
    x0, dx, rx, y0, ry, dy = (float(v) for v in geotransform)
    shift_x, shift_y = sample_shift(sx), sample_shift(sy)
    if shift_x:
        x0 = x0 + shift_x * (dx / sx)
    if shift_y:
        y0 = y0 + shift_y * (dy / sy)
    return (x0, dx, rx, y0, ry, dy)


# --------------------------------------------------------------------------------------
# LAT_REF / LON_REF
# --------------------------------------------------------------------------------------
def corner_refs(
    x_first, y_first, x_step, y_step, length, width, orbit_direction="ASCENDING", look="right"
):
    """``LAT_REF1..4`` / ``LON_REF1..4`` of a geocoded grid, in the grid's own units.

    MintPy's convention for a geocoded product (``prep_hyp3.py``): the corner coordinates are
    those of the grid, in metres for a UTM grid (``Y_UNIT = meters``); ``save_hdfeos5``
    converts them with ``utm2latlon`` when ``Y_UNIT`` is not degrees. The corners are ordered as
    in the radar geometry: 1 first line / near range, 2 first line / far range, 3 last line /
    near range, 4 last line / far range. An ascending pass has its first line in the south, a
    descending pass in the north; a right-looking sensor sees the near range on the side
    opposite to the look direction (west for an ascending right-looking pass).

    Returns
    -------
    lat_ref, lon_ref : list of 4 floats
        Northing/latitude and easting/longitude of corners 1 to 4.
    """
    north = float(y_first)
    south = float(y_first) + float(y_step) * int(length)
    west = float(x_first)
    east = float(x_first) + float(x_step) * int(width)
    if float(y_step) > 0:  # south-up grid: row 0 is the southern edge
        north, south = south, north
    if float(x_step) < 0:
        west, east = east, west
    ascending = str(orbit_direction).strip().upper().startswith("A")
    right = str(look).strip().lower() == "right"
    first, last = (south, north) if ascending else (north, south)
    near, far = (west, east) if ascending == right else (east, west)
    return [first, first, last, last], [near, far, near, far]
