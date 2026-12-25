"""
dolphin2mintpy: direct loader from Dolphin InSAR outputs to MintPy HDF5 inputs.

It writes ``inputs/ifgramStack.h5`` and ``inputs/geometry{Radar,Geo}.h5`` directly with
MintPy's own helpers and records the provenance of every metadata field.
"""

__version__ = "1.1.0.dev0"
__author__ = "Burak Can Kara"

from dolphin2mintpy.config import generate_config
from dolphin2mintpy.dolphin_io import (
    Grid,
    Products,
    check_same_grid,
    find_products,
    grid_info,
    read_block,
    read_dolphin_config,
)
from dolphin2mintpy.loader import load
from dolphin2mintpy.manifest import MetaRecorder

__all__ = [
    "__version__",
    "Grid",
    "MetaRecorder",
    "Products",
    "check_same_grid",
    "find_products",
    "generate_config",
    "grid_info",
    "load",
    "read_block",
    "read_dolphin_config",
]
