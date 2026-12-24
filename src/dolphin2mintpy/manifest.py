"""Metadata provenance: every attribute written to MintPy carries its source.

``MetaRecorder`` collects ``{value, source, detail}`` per key. ``as_mintpy_attrs`` yields the
stringified MintPy keys for the HDF5 root attributes; ``to_json`` writes
``metadata_manifest.json``. Fields whose source is ``fallback`` produce a warning.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import platform
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

#: Allowed provenance sources.
SOURCES = (
    "isce2_xml",
    "opera_cslc",
    "opera_static",
    "orbit",
    "dolphin_config",
    "raster",
    "derived",
    "user",
    "fallback",
)

__all__ = [
    "SOURCES",
    "MetaRecorder",
    "build_acquisition",
    "collect_environment",
    "git_commit",
    "git_state",
]


def _jsonable(value):
    """Convert numpy scalars/arrays and Paths into JSON-serialisable Python objects."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


UNTESTED_KEY = "D2M_UNTESTED"


def gate_untested(rec, findings, allow: bool) -> None:
    """Refuse input outside the tested envelope, or record that the user accepted it.

    ``findings`` is a list of short descriptions (unrecognised polarisation, platform, ...). With
    none, nothing happens. Without ``allow`` a ``ValueError`` names every finding and the
    ``--allow-untested`` option. With ``allow`` the findings are recorded in the HDF5 attribute
    ``D2M_UNTESTED`` (source ``user``), in ``extras.untested`` and as a logged warning.
    """
    if not findings:
        return
    text = "; ".join(findings)
    if not allow:
        raise ValueError(
            f"input outside the tested envelope: {text}. Results for such input have not been "
            "checked; pass --allow-untested (allow_untested=True) to load it anyway"
        )
    rec.set(
        UNTESTED_KEY,
        text,
        "user",
        "--allow-untested: the user accepted input outside the tested envelope",
    )
    rec.extras["untested"] = {"accepted_by_user": True, "findings": list(findings)}
    logger.warning("untested input accepted by the user (--allow-untested): %s", text)


class MetaRecorder:
    """Ordered key -> (value, source, detail) store.

    ``extras`` holds free-form manifest sections that are not MintPy attributes (for example
    ``bperp_timeseries`` or the nodata counters returned by the writer).
    """

    def __init__(self):
        self._items: dict[str, dict] = {}
        self._warnings: list[str] = []
        self.extras: dict[str, object] = {}

    # ------------------------------------------------------------------ recording
    def set(self, key: str, value, source: str, detail: str = "", mintpy: bool = True) -> None:
        """Record ``key = value`` with its provenance.

        Parameters
        ----------
        key : str
            Attribute name, e.g. ``WAVELENGTH``.
        value : any
            Stored as given (stringified only on export to MintPy).
        source : str
            One of :data:`SOURCES`; otherwise ``ValueError``.
        detail : str
            Free-text note (file, formula, reason).
        mintpy : bool
            If False the entry appears in the manifest but is not exported as a MintPy
            attribute (informational keys).
        """
        if source not in SOURCES:
            raise ValueError(f"Unknown metadata source {source!r}; allowed: {', '.join(SOURCES)}")
        if source == "fallback":
            msg = f"metadata '{key}' = {value!r} uses a FALLBACK value ({detail or 'no detail'})"
            logger.warning(msg)
            self._warnings.append(msg)
        elif key in self._items and self._items[key]["source"] == "fallback":
            # a later real source supersedes an earlier fallback: drop its warning
            self._warnings = [w for w in self._warnings if not w.startswith(f"metadata '{key}'")]
        self._items[key] = {"value": value, "source": source, "detail": detail, "mintpy": mintpy}

    def update(self, mapping: dict, source: str, detail: str = "") -> None:
        """Record several keys from one source."""
        for k, v in mapping.items():
            self.set(k, v, source, detail)

    # ------------------------------------------------------------------ access
    def get(self, key: str, default=None):
        """Recorded value of ``key`` (or ``default``)."""
        item = self._items.get(key)
        return default if item is None else item["value"]

    def source(self, key: str) -> str | None:
        item = self._items.get(key)
        return None if item is None else item["source"]

    def __contains__(self, key) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def keys(self):
        return list(self._items.keys())

    @property
    def warnings(self) -> list[str]:
        """One message per key currently recorded with source ``fallback``."""
        return list(self._warnings)

    # ------------------------------------------------------------------ export
    def as_mintpy_attrs(self) -> dict[str, str]:
        """Stringified attributes for the HDF5 root (only MintPy-exported keys)."""
        out = {}
        for k, item in self._items.items():
            if not item["mintpy"]:
                continue
            out[k] = _stringify(item["value"])
        return out

    def to_dict(self) -> dict:
        entries = {
            k: {"value": _jsonable(it["value"]), "source": it["source"], "detail": it["detail"]}
            for k, it in self._items.items()
        }
        return {
            "fields": entries,
            "warnings": self.warnings,
            "extras": _jsonable(self.extras),
        }

    def to_json(self, path) -> Path:
        """Write the manifest (``metadata_manifest.json``) and return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return path


def _stringify(value) -> str:
    """str() for HDF5 attributes; tuples/lists as space-free comma lists, floats with repr."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (tuple, list)):
        return ",".join(_stringify(v) for v in value)
    return str(value)


# --------------------------------------------------------------------------------------
# reproducibility sections of the manifest
# --------------------------------------------------------------------------------------
def _module_version(module: str, dist: str | None = None) -> str | None:
    """Version of an installed package without importing it when metadata is available.

    ``None`` if the package is not installed.
    """
    if importlib.util.find_spec(module.split(".")[0]) is None:
        return None
    for name in (dist, module):
        if not name:
            continue
        try:
            return importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    try:
        mod = importlib.import_module(module)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:  # noqa: BLE001 - a broken optional install must not stop the load
        return "unknown"


def git_state(package_dir=None) -> tuple[str, bool | None]:
    """``(commit, dirty)`` of the git checkout this package runs from.

    ``commit`` is the full ``HEAD`` hash; ``dirty`` is True when the working tree has
    uncommitted changes or untracked files (``git status --porcelain`` is not empty). Outside
    a checkout, for an installed package, or if git fails, the result is ``("unknown", None)``.
    """
    here = Path(package_dir or Path(__file__).resolve().parent).resolve()
    root = next((p for p in (here, *here.parents) if (p / ".git").exists()), None)
    # the repository must be this package's checkout (<root>/src/<package>), not merely one that
    # an installed copy happens to lie in, such as a user project with a .venv
    if root is None or (root / "src" / here.name).resolve() != here:
        return "unknown", None

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return "unknown", None
    return (commit, dirty) if commit else ("unknown", None)


def git_commit(package_dir=None) -> str:
    """Commit of the checkout as text: the hash, ``<hash>-dirty`` for a modified tree.

    ``unknown`` outside a git checkout. See :func:`git_state`.
    """
    commit, dirty = git_state(package_dir)
    return f"{commit}-dirty" if dirty else commit


def collect_environment() -> dict:
    """Software environment for the manifest ``environment`` section.

    Keys: ``python``, ``numpy``, ``h5py``, ``rasterio``, ``gdal`` (the GDAL library bundled with
    or linked by rasterio, ``None`` if rasterio is absent), ``mintpy``,
    ``pyyaml``,
    ``dolphin2mintpy``, ``git_commit`` (hash, ``unknown`` outside a checkout), ``git_dirty``
    (True if the working tree was modified, ``None`` if unknown) and ``platform``.
    """
    from dolphin2mintpy import __version__

    gdal_version = None
    try:
        import rasterio

        gdal_version = str(rasterio.__gdal_version__)
    except (ImportError, AttributeError):
        pass
    commit, dirty = git_state()
    return {
        "python": sys.version.split()[0],
        "numpy": _module_version("numpy"),
        "h5py": _module_version("h5py"),
        "rasterio": _module_version("rasterio"),
        "gdal": gdal_version,
        "mintpy": _module_version("mintpy"),
        "pyyaml": _module_version("yaml", "PyYAML"),
        "dolphin2mintpy": __version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "platform": platform.platform(),
    }


def build_acquisition(rec: MetaRecorder, products, cfg: dict, source: str) -> dict:
    """Acquisition and processing-network facts for the manifest ``acquisition`` section.

    Values a source module already stored in ``rec.extras['acquisition']`` are kept; the rest
    is filled from the recorded MintPy attributes, the products and the Dolphin config.
    Missing facts are ``None`` (never guessed).

    Keys: ``relative_orbit``, ``subswaths``, ``pass_direction``, ``platform``,
    ``reference_date``, ``dates``, ``num_pairs``, ``half_window``, ``strides``,
    ``network_type``, ``max_bandwidth``.
    """
    acq = dict(rec.extras.get("acquisition") or {})

    def fill(key, value):
        if acq.get(key) is None:
            acq[key] = value

    swath = rec.get("beam_swath")
    fill("relative_orbit", rec.get("relative_orbit"))
    fill("subswaths", [f"IW{swath}"] if swath is not None else None)
    fill("pass_direction", rec.get("ORBIT_DIRECTION"))
    fill("platform", rec.get("PLATFORM"))

    ref = (rec.extras.get("bperp_timeseries") or {}).get("reference_date")
    ref = ref or (rec.extras.get("isce2") or {}).get("baseline_reference_date")
    fill("reference_date", ref)
    acq["dates"] = list(products.dates)
    acq["num_pairs"] = products.num_pairs
    hw = cfg.get("half_window")
    acq["half_window"] = list(hw) if hw is not None else None
    acq["strides"] = list(cfg["strides"])
    net = cfg.get("network") or {}
    acq["network_type"] = net.get("network_type")
    acq["max_bandwidth"] = net.get("max_bandwidth")
    acq["source"] = source
    return acq
