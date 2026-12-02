"""Small widgets: step bar, status note, directory tree with Dolphin tags, field row."""

from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, DirectoryTree, Input, Static

from dolphin2mintpy import detect
from dolphin2mintpy.tui.discover import is_dolphin_run, is_mintpy_output

STEP_NAMES = ("Run", "Side data", "Output", "Options", "Run & check")

#: status level -> theme colour name (status colours are used for status only)
LEVEL_COLOUR = {"ok": "success", "warn": "warning", "error": "error", "info": "muted", "": ""}


#: status of a validation check -> theme colour name
STATUS_COLOUR = {
    "PASS": "success",
    "WARN": "warning",
    "FAIL": "error",
    "INFO": "muted",
    "N/A": "muted",
}


def colour(app, name: str) -> str:
    """Hex colour of a theme colour name (``success``, ``warning``, ``error``, ``muted``...)."""
    theme = app.current_theme
    if name == "muted":
        return theme.variables.get("muted", "#888888")
    return getattr(theme, name, None) or "#888888"


class StepBar(Static):
    """``1 Run  2 Side data ...`` with the current step highlighted."""

    def __init__(self, **kwargs):
        super().__init__("", **kwargs)
        self.current = 1

    def set_step(self, step: int) -> None:
        self.current = step
        self.refresh_bar()

    def refresh_bar(self) -> None:
        accent = colour(self.app, "accent")
        on_accent = self.app.current_theme.variables.get("on-accent", "#0A1620")
        text = Text()
        for i, name in enumerate(STEP_NAMES, 1):
            label = f" {i} {name} "
            if i == self.current:
                text.append(label, style=f"bold {on_accent} on {accent}")
            elif i < self.current:
                text.append(label, style="white")
            else:
                text.append(label, style="#A9CBE3")
            text.append(" ")
        self.update(text)


class SummaryPane(VerticalScroll):
    """Left column of step 5; the summary table is drawn again when its width changes."""

    def on_resize(self, event) -> None:
        redraw = getattr(self.app, "_draw_summary_table", None)
        if redraw is not None:
            self.app.call_after_refresh(redraw)


class Note(Static):
    """A line of status text. ``text`` and ``level`` (ok / warn / error / info) are readable."""

    def __init__(self, text: str = "", level: str = "info", **kwargs):
        super().__init__("", **kwargs)
        self.text = text
        self.level = level

    def on_mount(self) -> None:
        self.set(self.text, self.level)

    def set(self, text: str, level: str = "info") -> None:
        self.text, self.level = text, level
        out = Text()
        name = LEVEL_COLOUR.get(level, "")
        style = f"bold {colour(self.app, name)}" if name else ""
        tag = {"ok": "OK", "warn": "Check", "error": "Problem"}.get(level)
        if tag:
            out.append(tag, style=style)
            if text:
                out.append("  ")
        out.append(text, style=colour(self.app, name) if level in ("warn", "error") else "")
        if level == "info":
            out.stylize(colour(self.app, "muted"))
        self.update(out)


#: kind of folder a tree can tag -> (test, label shown next to the folder)
TAGS = {
    "dolphin": (is_dolphin_run, " Dolphin run "),
    "mintpy": (is_mintpy_output, " MintPy output "),
}


class RunTree(DirectoryTree):
    """Directory tree that tags special folders and can hide files and dot-folders.

    ``tag`` is ``"dolphin"`` (folders that hold a Dolphin run), ``"mintpy"`` (MintPy outputs of
    dolphin2mintpy) or ``None``.
    """

    def __init__(self, path, *, dirs_only: bool = True, tag: str | None = "dolphin", **kwargs):
        super().__init__(path, **kwargs)
        self.dirs_only = dirs_only
        self.tag = tag
        self._tags: dict[Path, bool] = {}

    def filter_paths(self, paths):
        keep = []
        for p in paths:
            if p.name.startswith("."):
                continue
            try:
                if self.dirs_only and not p.is_dir():
                    continue
            except OSError:
                continue
            keep.append(p)
        return keep

    def tagged(self, path: Path) -> bool:
        if self.tag is None:
            return False
        if path not in self._tags:
            self._tags[path] = TAGS[self.tag][0](path)
        return self._tags[path]

    def render_label(self, node, base_style, style):
        label = super().render_label(node, base_style, style)
        data = node.data
        if data is not None and self.tagged(Path(data.path)):
            on = self.app.current_theme.variables.get("on-accent", "#0A1620")
            label = label.copy()
            label.append("  ")
            label.append(TAGS[self.tag][1], style=f"bold {on} on {colour(self.app, 'accent')}")
        return label

    def forget_tags(self) -> None:
        self._tags.clear()


class FieldRow(Vertical):
    """One side-data field: label, input, Browse button, status note."""

    def __init__(self, name: str, help_text: str = "", **kwargs):
        super().__init__(classes="field", **kwargs)
        self.field = name
        self.help_text = help_text

    def compose(self) -> ComposeResult:
        label, kind, required, _src = detect.FIELDS[self.field]
        suffix = "" if required else " (optional)"
        line = Text()
        line.append(f"{label}{suffix}", style="bold")
        if self.help_text:
            line.append(f"   {self.help_text}", style=colour(self.app, "muted"))
        yield Static(line, classes="label")
        with Horizontal(classes="field_row"):
            yield Input(id=f"in_{self.field}", placeholder="path")
            yield Button("Browse", id=f"br_{self.field}", classes="small")
        yield Note(id=f"st_{self.field}", classes="note")
