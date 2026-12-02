"""Table models and a static HTML page for a validation report.

``validate --html REPORT.html`` writes one self-contained file: inline CSS, no script, no
external resource. It shows the summary counts, the table of checks and the metadata manifest
(field, value, source). The logo is embedded from the package resources unless ``logo=False``.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

__all__ = [
    "logo_data_uri",
    "manifest_rows",
    "render_html",
    "report_rows",
    "report_summary",
    "write_html",
]

RESOURCE_DIR = Path(__file__).resolve().parent / "resources"
_ORDER = {"FAIL": 0, "WARN": 1, "INFO": 2, "PASS": 3, "N/A": 4}


# --------------------------------------------------------------------------------------
# table models (also used by the full-screen interface)
# --------------------------------------------------------------------------------------
def _short(value, limit: int = 72) -> str:
    text = json.dumps(value) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[: limit - 3] + "..."


def report_rows(report: dict) -> list[tuple[str, str, str]]:
    """Rows ``(check name, status, detail)``: FAIL first, then WARN, INFO, PASS and N/A."""
    rows = []
    for c in report.get("checks", []):
        detail = ""
        if c.get("status") != "PASS":
            detail = c.get("detail") or f"measured {_short(c.get('measured'))}"
        rows.append((c["name"], c["status"], detail))
    return sorted(rows, key=lambda r: _ORDER.get(r[1], 9))  # stable: keeps report order


def report_summary(report: dict) -> str:
    """``PASS n   WARN n   FAIL n   INFO n   N/A n``."""
    s = report["summary"]
    return (
        f"PASS {s['n_pass']}   WARN {s['n_warn']}   FAIL {s['n_fail']}   "
        f"INFO {s.get('n_info', 0)}   N/A {s.get('n_na', 0)}"
    )


def manifest_rows(manifest) -> list[tuple[str, str, str, bool]]:
    """Rows ``(field, value, source, is_fallback)`` from a manifest dict or JSON path.

    Fallback fields come first so that they are not missed.
    """
    if not isinstance(manifest, dict):
        with open(manifest, encoding="utf-8") as f:
            manifest = json.load(f)
    rows = []
    for key, item in (manifest.get("fields") or {}).items():
        rows.append(
            (
                key,
                _short(item.get("value")),
                item.get("source", ""),
                item.get("source") == "fallback",
            )
        )
    return sorted(rows, key=lambda r: not r[3])


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------
_CSS = """
:root { --fg:#1f2933; --muted:#616e7c; --line:#d9dee3; --bg:#ffffff; --band:#f5f7f9;
  --accent:#0b6e8a; --pass:#1b7f4b; --warn:#a15c00; --fail:#b42318; --info:#52606d;
  --na:#7b8794; }
* { box-sizing: border-box; }
body { margin:0; padding:2rem 1rem 4rem; background:var(--bg); color:var(--fg);
  font:15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:60rem; margin:0 auto; }
header { display:flex; align-items:center; gap:1rem; border-bottom:2px solid var(--accent);
  padding-bottom:1rem; margin-bottom:1.5rem; }
header img { width:56px; height:56px; }
h1 { font-size:1.4rem; margin:0; }
h2 { font-size:1.1rem; margin:2rem 0 .5rem; color:var(--accent); }
.sub { color:var(--muted); font-size:.9rem; }
.counts { display:flex; flex-wrap:wrap; gap:.75rem; margin:1rem 0; }
.count { border:1px solid var(--line); border-radius:6px; padding:.5rem 1rem; min-width:6rem; }
.count b { display:block; font-size:1.5rem; line-height:1.2; }
.count.pass b { color:var(--pass); } .count.warn b { color:var(--warn); }
.count.fail b { color:var(--fail); } .count.info b { color:var(--info); }
.count.na b { color:var(--na); }
table { width:100%; border-collapse:collapse; font-size:.9rem; }
th, td { text-align:left; padding:.35rem .6rem; border-bottom:1px solid var(--line);
  vertical-align:top; }
th { background:var(--band); font-weight:600; }
td.mono, td.name { font-family:ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size:.85rem; word-break:break-word; }
.st { font-weight:600; white-space:nowrap; }
.scroll { overflow-x:auto; }
td.chk { font-family:ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size:.85rem; white-space:nowrap; }
.st.PASS { color:var(--pass); } .st.WARN { color:var(--warn); }
.st.FAIL { color:var(--fail); } .st.INFO { color:var(--info); } .st.NA { color:var(--na); }
tr.fallback td { background:#fff6e5; }
dl { display:grid; grid-template-columns:max-content 1fr; gap:.2rem 1rem; margin:0;
  font-size:.9rem; }
dt { color:var(--muted); } dd { margin:0; word-break:break-all; }
footer { margin-top:3rem; color:var(--muted); font-size:.8rem; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e4e7eb; --muted:#9aa5b1; --line:#3e4c59; --bg:#14181c; --band:#1f2933;
    --accent:#5cc0d8; --pass:#4fd08c; --warn:#f0b24a; --fail:#ff7b72; --info:#9aa5b1;
    --na:#7b8794; }
  tr.fallback td { background:#3a2e12; }
}
"""


def logo_data_uri() -> str | None:
    """``data:`` URI of the packaged logo, or None when the resource is missing."""
    path = RESOURCE_DIR / "logo.png"
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _e(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _measured(c: dict) -> str:
    if c.get("status") == "PASS":
        return ""
    parts = []
    if c.get("measured") is not None:
        parts.append(f"measured {_short(c['measured'], 200)}")
    if c.get("expected") is not None:
        parts.append(f"expected {_short(c['expected'], 200)}")
    return "; ".join(parts)


def render_html(report: dict, manifest: dict | None = None, *, logo: bool = True) -> str:
    """The report as a self-contained HTML document (text).

    Parameters
    ----------
    report : dict
        Result of :func:`dolphin2mintpy.validate.validate`.
    manifest : dict, optional
        Parsed ``metadata_manifest.json``; its ``fields`` become the metadata table. Without
        it the page says that no manifest was found.
    logo : bool
        Embed the packaged logo (about 430 kB as base64).
    """
    from dolphin2mintpy import __version__

    s = report["summary"]
    uri = logo_data_uri() if logo else None
    img = f'<img src="{uri}" alt="Dolphin2MintPy logo">' if uri else ""
    meta = [
        ("Status", s["status"]),
        ("Dolphin directory", report.get("dolphin_dir")),
        ("MintPy directory", report.get("mintpy_dir")),
    ]
    if "num_pairs" in report:
        meta.append(
            ("Pairs", f"{report['num_pairs']} (pixel-checked {report.get('pairs_checked')})")
        )
    if report.get("stack_shape"):
        meta.append(("Stack shape", " x ".join(str(v) for v in report["stack_shape"])))
    if report.get("geocoded") is not None:
        meta.append(("Geometry", "geocoded" if report["geocoded"] else "radar"))
    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Dolphin2MintPy validation report</title>",
        f"<style>{_CSS}</style></head><body><main>",
        f"<header>{img}<div><h1>Validation report</h1>",
        f'<div class="sub">dolphin2mintpy {_e(__version__)}</div></div></header>',
        "<section><h2>Summary</h2>",
        '<div class="counts">',
    ]
    for key, label, cls in (
        ("n_pass", "PASS", "pass"),
        ("n_warn", "WARN", "warn"),
        ("n_fail", "FAIL", "fail"),
        ("n_info", "INFO", "info"),
        ("n_na", "N/A", "na"),
    ):
        out.append(f'<div class="count {cls}"><b>{_e(s.get(key, 0))}</b>{label}</div>')
    out.append("</div><dl>")
    for k, v in meta:
        out.append(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>")
    out.append("</dl></section>")

    out.append('<section><h2>Checks</h2><div class="scroll"><table><thead><tr>')
    out.append("<th>Check</th><th>Status</th><th>Detail</th></tr></thead><tbody>")
    ordered = sorted(report.get("checks", []), key=lambda c: _ORDER.get(c["status"], 9))
    for c in ordered:
        text = "; ".join(p for p in (c.get("detail") or "", _measured(c)) if p)
        out.append(
            f'<tr><td class="chk">{_e(c["name"])}</td>'
            f'<td class="st {_e(c["status"].replace("/", ""))}">{_e(c["status"])}</td>'
            f"<td>{_e(text)}</td></tr>"
        )
    out.append("</tbody></table></div></section>")

    out.append("<section><h2>Metadata manifest</h2>")
    if manifest is None:
        out.append('<p class="sub">metadata_manifest.json was not found next to inputs/.</p>')
    else:
        rows = manifest_rows(manifest)
        n_fb = sum(1 for r in rows if r[3])
        out.append(
            f'<p class="sub">{len(rows)} fields; {n_fb} use a fallback value'
            f"{' (highlighted)' if n_fb else ''}.</p>"
        )
        out.append("<table><thead><tr><th>Field</th><th>Value</th><th>Source</th></tr></thead>")
        out.append("<tbody>")
        for field, value, source, fallback in rows:
            cls = ' class="fallback"' if fallback else ""
            out.append(
                f'<tr{cls}><td class="name">{_e(field)}</td><td class="mono">{_e(value)}</td>'
                f"<td>{_e(source)}</td></tr>"
            )
        out.append("</tbody></table>")
    out.append("</section>")
    out.append(
        "<footer>Written by dolphin2mintpy. The input of this tool is always a Dolphin run; "
        "the sources listed above say where each metadata value came from.</footer>"
    )
    out.append("</main></body></html>")
    return "\n".join(out)


def write_html(path, report: dict, manifest=None, *, logo: bool = True) -> Path:
    """Write the HTML report. ``manifest`` is a dict, a path to the JSON, or None."""
    if manifest is not None and not isinstance(manifest, dict):
        try:
            with open(manifest, encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, ValueError):
            manifest = None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report, manifest, logo=logo), encoding="utf-8")
    return path
