"""``network.pairs_complete``, ``unwrap.closure`` and ``env.dolphin_version``."""

import json
import shutil

import h5py
import numpy as np
import pytest
import yaml
from test_validate import build_mintpy_dir

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")

from dolphin2mintpy import stack_checks  # noqa: E402
from dolphin2mintpy import validate as val  # noqa: E402


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return build_mintpy_dir(tmp_path_factory.mktemp("stack_checks"), "radar")


def _by_name(rep):
    return {c["name"]: c for c in rep["checks"]}


def _with_config(syn, tmp_path, **sections):
    """A copy of the Dolphin directory whose config has these sections."""
    d = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, d)
    cfg = yaml.safe_load((d / "dolphin_config.yaml").read_text())
    cfg.update(sections)
    (d / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg))
    return d


def _pairs_check(syn, work, dolphin_dir):
    return _by_name(val.validate(dolphin_dir, work))["network.pairs_complete"]


# --------------------------------------------------------------------- network.pairs_complete
def test_pairs_complete_passes_on_the_configured_network(clean, tmp_path):
    syn, work = clean
    d = _with_config(syn, tmp_path, interferogram_network={"max_bandwidth": 2})
    c = _pairs_check(syn, work, d)
    assert c["status"] == "PASS", c
    assert c["measured"]["expected_pairs"] == len(syn.date12) and c["detail"] == ""


def test_pairs_complete_warns_on_a_pair_missing_from_the_stack(clean, tmp_path):
    syn, work = clean
    d = _with_config(syn, tmp_path, interferogram_network={"max_bandwidth": 3})
    c = _pairs_check(syn, work, d)
    wanted = [f"{syn.dates[0]}_{syn.dates[3]}", f"{syn.dates[1]}_{syn.dates[4]}"]
    assert c["status"] == "WARN" and c["measured"]["missing"] == wanted, c
    assert wanted[0] in c["detail"]


def test_pairs_complete_names_extra_pairs_without_warning(clean, tmp_path):
    syn, work = clean
    d = _with_config(syn, tmp_path, interferogram_network={"max_bandwidth": 1})
    c = _pairs_check(syn, work, d)
    assert c["status"] == "PASS" and "INFO: 3 pair(s)" in c["detail"], c


@pytest.mark.parametrize(
    ("sections", "why"),
    [
        ({}, "no interferogram_network"),
        (
            {"interferogram_network": {"max_bandwidth": 2}, "cslc_file_list": []},
            "no cslc_file_list",
        ),
        (
            {
                "interferogram_network": {"max_bandwidth": 2},
                "cslc_file_list": ["compressed_20240101_20240108_20240120.tif"],
            },
            "compressed",
        ),
        (
            {"interferogram_network": {"max_bandwidth": 2}, "cslc_file_list": ["a.slc.vrt"]},
            "no readable date",
        ),
        ({"interferogram_network": {"reference_idx": 99}}, "outside"),
    ],
)
def test_pairs_complete_is_na_when_the_list_cannot_be_derived(clean, tmp_path, sections, why):
    syn, work = clean
    c = _pairs_check(syn, work, _with_config(syn, tmp_path, **sections))
    assert c["status"] == "N/A" and why in c["detail"], c


DATES = ["20240101", "20240113", "20240125", "20240218"]


def _expected(tmp_path, net, files):
    (tmp_path / "dolphin_config.yaml").write_text(yaml.safe_dump({"interferogram_network": net}))
    return stack_checks._expected_pairs(tmp_path, files)


def _idx(*pairs):
    return {f"{DATES[i]}_{DATES[j]}" for i, j in pairs}


@pytest.mark.parametrize(
    ("net", "pairs"),
    [
        ({"max_bandwidth": 1}, [(0, 1), (1, 2), (2, 3)]),
        ({"max_temporal_baseline": 24}, [(0, 1), (0, 2), (1, 2), (2, 3)]),
        ({"reference_idx": 1}, [(0, 1), (1, 2), (1, 3)]),
        ({"reference_idx": -1}, [(0, 3), (1, 3), (2, 3)]),
        ({"indexes": [[0, -1]]}, [(0, 3)]),
        ({"indexes": [[0, 3]], "max_bandwidth": 1}, [(0, 1), (1, 2), (2, 3), (0, 3)]),
        ({"max_bandwidth": None}, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
    ],
)
def test_the_network_options_add_up(tmp_path, net, pairs):
    files = [f"/slc/{d}.slc.full.vrt" for d in DATES]
    assert _expected(tmp_path, net, files) == _idx(*pairs)


def test_bursts_are_grouped_and_the_first_date_of_a_name_counts(tmp_path):
    name = "OPERA_L2_CSLC-S1_T137-{}-IW2_{}T015935Z_20250101T000000Z_S1A_VV_v1.1.h5"
    files = [name.format("292329", d) for d in DATES]
    files += [name.format("292330", d) for d in DATES if d != DATES[1]]
    got = _expected(tmp_path, {"max_bandwidth": 1}, files)
    assert got == _idx((0, 1), (1, 2), (2, 3), (0, 2))


# ----------------------------------------------------------------------------- unwrap.closure
def _stack(path, pairs, layers):
    with h5py.File(path, "w") as f:
        f.create_dataset("unwrapPhase", data=np.asarray(layers, "f4"), chunks=(2, 8, 5))
    return path, [tuple(p.split("_")) for p in pairs]


PAIRS = ["20240101_20240113", "20240101_20240125", "20240113_20240125"]


def test_closure_is_info_and_zero_on_a_consistent_stack(clean):
    syn, work = clean
    c = _by_name(val.validate(syn.work_dir, work))["unwrap.closure"]
    assert c["status"] == "INFO", c
    assert c["measured"]["worst_share"] == 0.0 and c["measured"]["triplets_checked"] >= 1


def test_closure_counts_cycles_leaves_zeros_out_and_ignores_the_constant(tmp_path):
    ab, bc = np.full((20, 10), 1.0), np.full((20, 10), 2.0)
    ac = ab + bc + 2 * np.pi * 3  # one constant for the whole triplet
    ac[:5] += 2 * np.pi  # a quarter of the pixels is one cycle off
    ab[10:], ac[10:] = 0.0, 7.0  # zeros in one pair: left out
    path, pairs = _stack(tmp_path / "s.h5", PAIRS, [ab, ac, bc])
    status, measured, _, detail = stack_checks.closure(path, pairs)
    assert status == "INFO" and measured["pixel_samples"] == 100
    assert measured["median_share"] == measured["worst_share"] == 0.5
    assert measured["worst_triplet"] == "20240101_20240113_20240125"
    assert measured["triplets_with_constant_cycles"] == 1 and "50.00%" in detail


def test_closure_checks_at_most_twenty_triplets(tmp_path):
    dates = [f"202401{d:02d}" for d in range(1, 31)]
    pairs = [f"{dates[i]}_{dates[j]}" for i in range(30) for j in (i + 1, i + 2) if j < 30]
    path, date_pairs = _stack(tmp_path / "s.h5", pairs, np.ones((len(pairs), 9, 7)))
    measured = stack_checks.closure(path, date_pairs)[1]
    assert measured["triplets_in_stack"] == 28 and measured["triplets_checked"] == 20


@pytest.mark.parametrize(
    ("pairs", "value", "why"),
    [(PAIRS[::2], 1.0, "no closed triplet"), (PAIRS, 0.0, "no sampled pixel")],
)
def test_closure_is_na_without_a_triplet_or_a_valid_pixel(tmp_path, pairs, value, why):
    path, date_pairs = _stack(tmp_path / "s.h5", pairs, np.full((len(pairs), 9, 7), value))
    status, measured, _, detail = stack_checks.closure(path, date_pairs)
    assert status == "N/A" and measured is None and why in detail


# ------------------------------------------------------------------------ env.dolphin_version
def test_a_tested_dolphin_version_is_info(clean):
    syn, work = clean
    rep = val.validate(syn.work_dir, work)
    c = _by_name(rep)["env.dolphin_version"]
    assert c["status"] == "INFO" and c["measured"] == {"version": "0.42.8", "tested": True}, c
    assert "not tested" not in c["detail"]


@pytest.mark.parametrize("version", ["1.0.0", "0.42.7", "0.42.8.post1.dev3", "unknown"])
def test_an_untested_dolphin_version_is_still_info_and_never_blocks(clean, tmp_path, version):
    syn, work = clean
    out = tmp_path / "mintpy"
    shutil.copytree(work, out)
    path = out / "metadata_manifest.json"
    man = json.loads(path.read_text()) if path.is_file() else {"fields": {}}
    man["fields"]["DOLPHIN_VERSION"] = {"value": version, "source": "dolphin_config"}
    path.write_text(json.dumps(man))
    rep = val.validate(syn.work_dir, out, strict=True)
    c = _by_name(rep)["env.dolphin_version"]
    assert c["status"] == "INFO" and c["measured"]["version"] == version
    assert "not tested with this version" in c["detail"]


def test_an_unknown_dolphin_version_is_na(clean, tmp_path):
    syn, work = clean
    d = tmp_path / "dolphin"
    shutil.copytree(syn.work_dir, d)
    (d / "dolphin.log").unlink()
    cfg = yaml.safe_load((d / "dolphin_config.yaml").read_text())
    cfg["log_file"] = None
    (d / "dolphin_config.yaml").write_text(yaml.safe_dump(cfg))
    out = tmp_path / "mintpy"
    shutil.copytree(work, out)
    path = out / "metadata_manifest.json"
    if path.is_file():
        man = json.loads(path.read_text())
        man["fields"].pop("DOLPHIN_VERSION", None)
        path.write_text(json.dumps(man))
    c = _by_name(val.validate(d, out))["env.dolphin_version"]
    assert c["status"] == "N/A" and "not recorded" in c["detail"], c
