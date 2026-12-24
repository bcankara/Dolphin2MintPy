"""``validate`` checks on the stack as a whole; imports nothing from the loader.

Every function returns ``(status, measured, expected, detail)``.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

__all__ = ["pairs_complete"]

#: A burst id in an OPERA file name, the form Dolphin groups its inputs by.
_BURST_RE = re.compile(r"t\d{3}[-_]\d{6}[-_]iw[1-3]", re.IGNORECASE)
_DETAIL_PAIRS = 10  # pairs named in a detail text


class _NotDerivableError(Exception):
    """The expected pair list cannot be derived; the message says why."""


def _names(pairs) -> str:
    text = ", ".join(pairs[:_DETAIL_PAIRS])
    return text + (", ..." if len(pairs) > _DETAIL_PAIRS else "")


def _dates_by_burst(files) -> list[list[str]]:
    """Sorted unique acquisition dates of each burst (one group without burst ids)."""
    if not files:
        raise _NotDerivableError("dolphin_config.yaml has no cslc_file_list")
    if any("compressed" in f.lower() for f in files):
        raise _NotDerivableError("compressed SLC inputs: Dolphin forms their network another way")
    names = [Path(f).name for f in files]
    bursts = [_BURST_RE.search(n) for n in names]
    keys = [b.group(0).lower() for b in bursts] if all(bursts) else [""] * len(names)
    groups: dict[str, set] = {}
    for key, name in zip(keys, names):
        found = re.search(r"\d{8}", name)
        try:
            dt.datetime.strptime(found.group(0) if found else "", "%Y%m%d")
        except ValueError:
            raise _NotDerivableError(f"no readable date in the input file name {name}") from None
        groups.setdefault(key, set()).add(found.group(0))
    return [sorted(v) for v in groups.values()]


def _network_of(dates, ref_idx, bandwidth, max_days, indexes) -> set:
    """Pairs of one date list: the union of the options, as ``dolphin.interferogram.Network``."""
    n = len(dates)
    day = [dt.datetime.strptime(d, "%Y%m%d") for d in dates]
    pairs = set()
    try:
        for i, j in indexes or []:
            pairs.add((dates[i], dates[j]))
        if ref_idx is not None:
            pairs.update((dates[ref_idx], d) for d in dates)
    except IndexError:
        raise _NotDerivableError(f"a network index is outside the {n} input dates") from None
    for i in range(n):
        for j in range(i + 1, n):
            if bandwidth is not None and j - i <= bandwidth:
                pairs.add((dates[i], dates[j]))
            if max_days is not None and (day[j] - day[i]).days <= max_days:
                pairs.add((dates[i], dates[j]))
    return {"_".join(sorted(p)) for p in pairs if p[0] != p[1]}


def _expected_pairs(dolphin_dir, cslc_files) -> set:
    import yaml

    path = Path(dolphin_dir) / "dolphin_config.yaml"
    if not path.is_file():
        raise _NotDerivableError("no dolphin_config.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    net = cfg.get("interferogram_network")
    if not isinstance(net, dict):
        raise _NotDerivableError("dolphin_config.yaml has no interferogram_network section")
    if (cfg.get("unwrap_options") or {}).get("unwrap_method") == "spurt":
        raise _NotDerivableError("unwrap_method spurt makes its own unwrapped network")
    date_fmt = (cfg.get("input_options") or {}).get("cslc_date_fmt") or "%Y%m%d"
    if date_fmt != "%Y%m%d":
        raise _NotDerivableError(f"cslc_date_fmt {date_fmt!r} is not read by this check")
    keys = ("reference_idx", "max_bandwidth", "max_temporal_baseline", "indexes")
    ref_idx, bandwidth, max_days, indexes = (net.get(k) for k in keys)
    if all(v is None for v in (ref_idx, bandwidth, max_days, indexes)):
        bandwidth = 3  # Dolphin uses a nearest-3 network when no option is set
    if bandwidth is None and (cfg.get("output_options") or {}).get("extra_reference_date"):
        raise _NotDerivableError("extra_reference_date changes the network")
    pairs = set()
    for dates in _dates_by_burst(cslc_files):
        pairs |= _network_of(dates, ref_idx, bandwidth, max_days, indexes)
    if not pairs:
        raise _NotDerivableError("the configuration gives no pair")
    return pairs


def pairs_complete(dolphin_dir, cslc_files, date_pairs):
    """Compare the pairs of the stack with those ``dolphin_config.yaml`` asks Dolphin for."""
    try:
        expected = _expected_pairs(dolphin_dir, cslc_files)
    except _NotDerivableError as e:
        return "N/A", None, None, str(e)
    stack = {f"{a}_{b}" for a, b in date_pairs}
    missing, extra = sorted(expected - stack), sorted(stack - expected)
    measured = {"expected_pairs": len(expected), "stack_pairs": len(stack), "missing": missing}
    notes = []
    if missing:
        notes.append(f"{len(missing)} expected pair(s) not in the stack: {_names(missing)}")
    if extra:
        notes.append(
            f"INFO: {len(extra)} pair(s) in the stack that the configuration does not imply: "
            f"{_names(extra)}"
        )
    status = "WARN" if missing else "PASS"
    return status, measured, {"missing": []}, "; ".join(notes)
