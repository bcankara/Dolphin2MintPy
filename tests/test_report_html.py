"""Static HTML validation report and the table models behind it."""

from __future__ import annotations

import json
import re

import pytest

from dolphin2mintpy import report_html as rh

REPORT = {
    "dolphin_dir": "/data/dolphin",
    "mintpy_dir": "/data/<mintpy>",
    "num_pairs": 7,
    "pairs_checked": 3,
    "geocoded": True,
    "stack_shape": [20, 30],
    "summary": {"status": "FAIL", "n_pass": 1, "n_warn": 1, "n_fail": 1, "n_info": 1,
                "exit_code": 1},  # fmt: skip
    "checks": [
        {"name": "a.pass", "status": "PASS", "measured": 1, "expected": 1, "detail": "fine"},
        {"name": "b.fail", "status": "FAIL", "measured": 2, "expected": 1,
         "detail": "bad <b>x</b>"},
        {"name": "c.warn", "status": "WARN", "measured": 3, "expected": None, "detail": ""},
        {"name": "d.info", "status": "INFO", "measured": {"n": 5}, "expected": None,
         "detail": "counted"},
    ],
}  # fmt: skip
MANIFEST = {
    "fields": {
        "WAVELENGTH": {"value": 0.0555, "source": "dolphin_config", "detail": ""},
        "HEIGHT": {"value": 693000.0, "source": "fallback", "detail": "default"},
        "NOTE": {"value": "<script>alert(1)</script>", "source": "user", "detail": ""},
    }
}


def test_report_rows_orders_fail_first_and_hides_pass_detail():
    rep = {
        "checks": [
            {"name": "a", "status": "PASS", "measured": 1, "expected": 1, "detail": "x"},
            {"name": "b", "status": "FAIL", "measured": 2, "expected": 1, "detail": "bad"},
            {"name": "c", "status": "WARN", "measured": 3, "expected": 1, "detail": ""},
        ]
    }
    assert rh.report_rows(rep) == [("b", "FAIL", "bad"), ("c", "WARN", "measured 3"),
                                   ("a", "PASS", "")]  # fmt: skip


def test_report_summary_text():
    assert rh.report_summary(REPORT) == "PASS 1   WARN 1   FAIL 1   INFO 1   N/A 0"


def test_manifest_rows_put_fallback_first_and_accept_a_path(tmp_path):
    rows = rh.manifest_rows(MANIFEST)
    assert rows[0] == ("HEIGHT", "693000.0", "fallback", True)
    assert [r[0] for r in rows] == ["HEIGHT", "WAVELENGTH", "NOTE"]
    path = tmp_path / "m.json"
    path.write_text(json.dumps(MANIFEST))
    assert rh.manifest_rows(path) == rows
    short = rh.manifest_rows({"fields": {"K": {"value": "x" * 200, "source": "s"}}})[0][1]
    assert len(short) == 72 and short.endswith("...")


def test_html_is_self_contained_and_has_the_three_sections():
    page = rh.render_html(REPORT, MANIFEST)
    assert page.startswith("<!DOCTYPE html>")
    assert "<script" not in page.lower() and "javascript:" not in page.lower()
    assert not re.search(r"""(src|href)=["']https?://""", page)  # no external resource
    assert "<style>" in page and "@import" not in page
    for heading in ("<h2>Summary</h2>", "<h2>Checks</h2>", "<h2>Metadata manifest</h2>"):
        assert heading in page
    for text in ("/data/dolphin", "7 (pixel-checked 3)", "20 x 30", "geocoded"):
        assert text in page
    counts = re.findall(r'<div class="count (\w+)"><b>(\d+)</b>(\w+)</div>', page)
    assert counts == [("pass", "1", "PASS"), ("warn", "1", "WARN"), ("fail", "1", "FAIL"),
                      ("info", "1", "INFO")]  # fmt: skip


def test_html_escapes_values_and_orders_checks_by_status():
    page = rh.render_html(REPORT, MANIFEST)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "/data/&lt;mintpy&gt;" in page and "bad &lt;b&gt;x&lt;/b&gt;" in page
    order = [page.index(n) for n in ("b.fail", "c.warn", "d.info", "a.pass")]
    assert order == sorted(order)
    assert "measured 2; expected 1" in page  # failing check shows the numbers
    assert 'class="st FAIL"' in page and 'class="st PASS"' in page


def test_html_marks_fallback_fields():
    page = rh.render_html(REPORT, MANIFEST)
    assert "3 fields; 1 use a fallback value (highlighted)" in page
    assert page.count('<tr class="fallback">') == 1
    assert page.index("HEIGHT") < page.index("WAVELENGTH")
    clean = rh.render_html(REPORT, {"fields": {"A": {"value": 1, "source": "raster"}}})
    assert (
        "0 use a fallback value" in clean and 'class="fallback"' not in clean.split("</style>")[1]
    )


def test_html_without_manifest_says_so():
    page = rh.render_html(REPORT, None)
    assert "metadata_manifest.json was not found" in page and "<th>Field</th>" not in page


def test_logo_is_embedded_unless_disabled():
    uri = rh.logo_data_uri()
    assert uri and uri.startswith("data:image/png;base64,")
    with_logo = rh.render_html(REPORT, MANIFEST)
    assert uri in with_logo and 'alt="Dolphin2MintPy logo"' in with_logo
    assert "data:image" not in rh.render_html(REPORT, MANIFEST, logo=False)


def test_html_survives_a_missing_logo_resource(monkeypatch, tmp_path):
    monkeypatch.setattr(rh, "RESOURCE_DIR", tmp_path)
    assert rh.logo_data_uri() is None
    assert "<img" not in rh.render_html(REPORT, MANIFEST)


def test_write_html_accepts_manifest_dict_path_or_nothing(tmp_path):
    path = rh.write_html(tmp_path / "sub" / "r.html", REPORT, MANIFEST, logo=False)
    assert path.is_file() and "WAVELENGTH" in path.read_text(encoding="utf-8")
    man = tmp_path / "metadata_manifest.json"
    man.write_text(json.dumps(MANIFEST))
    assert "WAVELENGTH" in rh.write_html(tmp_path / "b.html", REPORT, man, logo=False).read_text(
        encoding="utf-8"
    )
    missing = rh.write_html(tmp_path / "c.html", REPORT, tmp_path / "none.json", logo=False)
    assert "was not found" in missing.read_text(encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    assert "was not found" in rh.write_html(tmp_path / "d.html", REPORT, bad, logo=False).read_text(
        encoding="utf-8"
    )
    assert "was not found" in rh.write_html(tmp_path / "e.html", REPORT, logo=False).read_text(
        encoding="utf-8"
    )


def test_html_is_ascii_safe_for_plain_names():
    page = rh.render_html(REPORT, MANIFEST, logo=False)
    assert page.encode("ascii")  # nothing outside ASCII is added by the template


@pytest.mark.parametrize("status", ["PASS", "WARN", "FAIL"])
def test_each_status_renders(status):
    rep = {**REPORT, "summary": {**REPORT["summary"], "status": status}}
    assert f"<dd>{status}</dd>" in rh.render_html(rep, None, logo=False)


def test_check_names_are_not_broken_inside_a_word():
    page = rh.render_html(REPORT, MANIFEST)
    assert re.search(r"td\.chk \{[^}]*white-space:nowrap", page)
    assert '<div class="scroll"><table>' in page  # a narrow screen scrolls instead of breaking
    assert re.search(r'<td class="chk">[\w.]+</td>', page)
