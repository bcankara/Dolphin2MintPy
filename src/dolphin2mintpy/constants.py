"""Physical and Dolphin-product constants used by the loader, writer and validator."""

# Physical constants
SPEED_OF_LIGHT = 299_792_458.0  # m/s

# MintPy default Earth radius (mintpy.constants.EARTH_RADIUS)
EARTH_RADIUS = 6_371_008.8  # m

# Dolphin product nodata conventions (dolphin/unwrap/_constants.py)
DOLPHIN_CCL_NODATA = 65535  # uint16 connected-component nodata
DOLPHIN_UNW_NODATA = 0.0  # unwrapped phase nodata (also coherence nodata)

# Dolphin versions (lowest, highest) the package has been run with on real data
DOLPHIN_TESTED_VERSIONS = ("0.42.8", "0.42.8")

# MintPy convention: connectComponent value 0 means "invalid"
MINTPY_CCL_NODATA = 0
# Largest connected-component label that fits int16
INT16_MAX = 32767

# Keys that this package adds on top of the MintPy standard attributes
D2M_EXTRA_KEYS = (
    "D2M_VERSION",
    "D2M_SOURCE",
    "DOLPHIN_STRIDES",
    "DOLPHIN_VERSION",
    "DOLPHIN_WORK_DIR",
    "D2M_UNTESTED",
)


class OutputsExistError(FileExistsError):
    """Existing outputs would be replaced and ``overwrite`` was not requested (exit status 3)."""
