"""Screens of the menu entries 3 and 4: validate an existing output, show its metadata."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, ProgressBar, Static

from dolphin2mintpy.tui.discover import is_mintpy_output
from dolphin2mintpy.tui.start import TitleBar
from dolphin2mintpy.tui.widgets import STATUS_COLOUR, Note, colour


def manifest_path(out_dir) -> Path:
    return Path(out_dir) / "metadata_manifest.json"


def output_problem(out_dir) -> str | None:
    """Why ``out_dir`` is not a MintPy output written by dolphin2mintpy, or None."""
    out = Path(out_dir)
    if not out.is_dir():
        return f"{out} is not a folder"
    if not is_mintpy_output(out):
        return f"{out} has no inputs/ folder and no metadata_manifest.json"
    return None


def dolphin_dir_of(out_dir) -> Path | None:
    """The Dolphin folder recorded in the manifest of an output, if it still exists."""
    try:
        with open(manifest_path(out_dir), encoding="utf-8") as f:
            entry = (json.load(f).get("fields") or {}).get("DOLPHIN_WORK_DIR") or {}
    except (OSError, ValueError):
        return None
    value = entry.get("value")
    if isinstance(value, str) and Path(value).is_dir():
        return Path(value)
    return None


class ManifestScreen(Screen):
    """The metadata manifest of an output as a table; fallback values come first."""

    is_menu = True
    BINDINGS = [Binding("escape", "close", "Back")]

    def __init__(self, out_dir):
        super().__init__()
        self.out_dir = Path(out_dir)
        self.row_count = 0

    def compose(self) -> ComposeResult:
        yield TitleBar("Metadata of an output")
        with Vertical(id="page"):
            yield Static(str(self.out_dir), classes="heading first")
            yield Static("", id="manifest_line")
            yield DataTable(id="manifest", show_cursor=True, cursor_type="row")
            with Horizontal(id="page_buttons"):
                yield Button("Back", id="page_back")
        yield Footer()

    def on_mount(self) -> None:
        from dolphin2mintpy.report_html import manifest_rows

        table = self.query_one("#manifest", DataTable)
        table.add_columns("Field", "Value", "Source")
        line = self.query_one("#manifest_line", Static)
        try:
            rows = manifest_rows(manifest_path(self.out_dir))
        except (OSError, ValueError) as exc:
            line.update(Text(f"Cannot read the manifest: {exc}", style=colour(self.app, "error")))
            table.focus()
            return
        warn = colour(self.app, "warning")
        for field, value, source, fallback in rows:
            shown = value if len(value) <= 70 else value[:67] + "..."
            table.add_row(
                Text(field),
                Text(shown),
                Text(source, style=f"bold {warn}" if fallback else colour(self.app, "muted")),
            )
        self.row_count = len(rows)
        fallback_count = sum(1 for r in rows if r[3])
        text = Text(f"{len(rows)} fields. ")
        if fallback_count:
            text.append(
                f"{fallback_count} use a fallback value (listed first).", style=f"bold {warn}"
            )
        else:
            text.append("No field uses a fallback value.", style=colour(self.app, "success"))
        line.update(text)
        table.focus()

    @on(Button.Pressed, "#page_back")
    def action_close(self) -> None:
        self.app.pop_screen()


class CheckScreen(Screen):
    """Validate an existing output: progress, then the table of checks."""

    is_menu = True
    BINDINGS = [
        Binding("escape", "close", "Back"),
        Binding("h", "html", "HTML report"),
    ]

    def __init__(self, dolphin_dir, out_dir, zeroed=None):
        super().__init__()
        self.dolphin_dir = Path(dolphin_dir)
        self.out_dir = Path(out_dir)
        self.zeroed = zeroed
        self.report: dict | None = None
        self.error: str | None = None
        self.finished = False

    def compose(self) -> ComposeResult:
        yield TitleBar("Validate an existing output")
        with Vertical(id="page"):
            yield Static(f"Dolphin run    {self.dolphin_dir}", classes="hint")
            yield Static(f"MintPy output  {self.out_dir}", classes="hint")
            yield Static("Starting", id="check_label")
            yield ProgressBar(id="check_progress", show_eta=False, show_percentage=True)
            yield Static("", id="check_verdict")
            yield DataTable(id="check_results", show_cursor=False)
            yield Note(id="check_note")
            with Horizontal(id="page_buttons"):
                yield Button("HTML report", id="check_html", disabled=True)
                yield Button("Back", id="check_back", disabled=True)
        yield Footer()

    def check_action(self, action: str, parameters) -> bool | None:
        if action == "close":
            return self.finished
        if action == "html":
            return self.finished and self.report is not None
        return True

    def on_mount(self) -> None:
        self.query_one("#check_results", DataTable).add_columns("Status", "Check", "Detail")
        self.query_one("#check_progress", ProgressBar).update(total=None)
        self.app.phase = "running"
        threading.Thread(target=self._work, daemon=True, name="d2m-check").start()

    def _work(self) -> None:
        from dolphin2mintpy import validate as validate_mod
        from dolphin2mintpy.cli import exception_message

        def show(done, total):
            self.app._post(self._progress, done, total)

        try:
            self.app._post(self._label, "Validating")
            report = validate_mod.validate(
                self.dolphin_dir, self.out_dir, zeroed=self.zeroed, progress=show
            )
            self.app._post(self._done, report, None)
        except Exception as exc:  # noqa: BLE001 - shown as a message
            self.app._post(self._done, None, exception_message(exc))

    def _label(self, text: str) -> None:
        self.query_one("#check_label", Static).update(text)

    def _progress(self, done: int, total: int) -> None:
        self._label(f"Validating: pairs checked {done} / {total}")
        self.query_one("#check_progress", ProgressBar).update(total=max(total, 1), progress=done)

    def _done(self, report, error) -> None:
        from dolphin2mintpy.report_html import report_rows, report_summary

        self.app.phase = "idle"
        self.finished = True
        self.report, self.error = report, error
        bar = self.query_one("#check_progress", ProgressBar)
        verdict = self.query_one("#check_verdict", Static)
        self.query_one("#check_back", Button).disabled = False
        if error:
            bar.update(total=1, progress=0)
            self._label("Stopped")
            verdict.update(Text(f"ERROR: {error}", style=f"bold {colour(self.app, 'error')}"))
            self.refresh_bindings()
            self.query_one("#check_back").focus()
            return
        bar.update(total=1, progress=1)
        self._label("Finished")
        summary = report["summary"]
        self.app.status = 1 if summary.get("exit_code") else 0
        name = STATUS_COLOUR.get(summary["status"], "")
        text = Text()
        text.append(
            f"Validation: {summary['status']}",
            style=f"bold {colour(self.app, name)}" if name else "bold",
        )
        text.append(f"   {report_summary(report)}")
        verdict.update(text)
        table = self.query_one("#check_results", DataTable)
        for check, status, detail in report_rows(report):
            style_name = STATUS_COLOUR.get(status, "")
            style = f"bold {colour(self.app, style_name)}" if style_name else "bold"
            shown = detail if len(detail) <= 90 else detail[:87] + "..."
            table.add_row(Text(status, style=style), Text(check), Text(shown))
        self.query_one("#check_html", Button).disabled = False
        table.show_cursor = True
        table.focus()
        self.refresh_bindings()

    @on(Button.Pressed, "#check_html")
    def action_html(self) -> None:
        if self.report is None:
            return
        from dolphin2mintpy.report_html import write_html

        target = self.out_dir / "validation_report.html"
        note = self.query_one("#check_note", Note)
        try:
            write_html(target, self.report, manifest_path(self.out_dir))
        except OSError as exc:
            note.set(str(exc), "error")
            return
        note.set(f"HTML report written: {target}", "ok")

    @on(Button.Pressed, "#check_back")
    def action_close(self) -> None:
        if self.finished:
            self.app.pop_screen()
