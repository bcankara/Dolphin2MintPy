"""Modal screens: folder/file picker and yes/no question."""

from __future__ import annotations

import os
from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

from dolphin2mintpy.tui.widgets import TAGS, Note, RunTree


def nearest_folder(text: str) -> Path:
    """The deepest existing folder of a typed path (the current directory if none exists)."""
    if (text or "").strip():
        path = Path(os.path.expanduser(text.strip()))
        for candidate in (path, *path.parents):
            try:
                if candidate.is_dir():
                    return candidate
            except OSError:
                continue
    return Path.cwd()


class PickerScreen(ModalScreen):
    """Pick a folder (``files=False``) or a file (``files=True``). Dismisses with the path.

    ``tag`` marks the folders that can be chosen in the tree: ``"dolphin"`` (Dolphin runs) or
    ``"mintpy"`` (MintPy outputs); ``None`` marks nothing.
    """

    # a terminal under 30 rows (the SSH default is 24) gets the picker at full size
    VERTICAL_BREAKPOINTS = [(0, "-short"), (30, "-tall")]

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("backspace", "parent", "Parent folder", show=False),
    ]

    def __init__(self, title: str, start: str = "", *, files: bool = False, tag: str | None = None):
        super().__init__()
        self._title = title
        self.files = files
        self.tag = None if files else tag
        self.root = nearest_folder(start)
        self.chosen: Path | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Label(self._title, id="picker_title")
            yield Static(self._hint(), id="picker_hint", classes="hint")
            with Horizontal(id="picker_row"):
                yield Input(str(self.root), id="picker_input")
                yield Button("Parent", id="picker_parent", classes="small")
            yield RunTree(self.root, dirs_only=not self.files, tag=self.tag, id="picker_tree")
            yield Note(id="picker_note")
            with Horizontal(id="picker_buttons"):
                yield Button("Cancel", id="picker_cancel")
                yield Button("Select", id="picker_select", classes="accent", disabled=True)

    def _hint(self) -> str:
        if self.files:
            return "Enter on a file selects it. Backspace goes up."
        if self.tag == "mintpy":
            return 'Folders marked "MintPy output" hold inputs/. Select, or Backspace to go up.'
        if self.tag == "dolphin":
            return 'Folders marked "Dolphin run" hold dolphin_config.yaml. Backspace goes up.'
        return "Highlight a folder and press Select. Backspace goes up."

    def on_mount(self) -> None:
        self.query_one("#picker_tree").focus()
        self._show(self.root)
        self._highlight(self.root)

    def _show(self, path: Path) -> None:
        """Put the path in the box with the cursor at its end, so the last folder shows."""
        box = self.query_one("#picker_input", Input)
        box.value = str(path)
        box.cursor_position = len(box.value)

    def _highlight(self, path: Path) -> None:
        self.chosen = None
        ok = path.is_file() if self.files else path.is_dir()
        note = self.query_one("#picker_note", Note)
        if ok:
            self.chosen = path
            tree = self.query_one("#picker_tree", RunTree)
            if tree.tagged(path):
                note.set(f"{TAGS[self.tag][1].strip()}: {path}", "ok")
            else:
                note.set(str(path), "info")
        else:
            note.set("Highlight a file" if self.files else "Not a folder", "info")
        self.query_one("#picker_select", Button).disabled = not ok

    @on(RunTree.NodeHighlighted)
    def _node_highlighted(self, event) -> None:
        if event.node.data is not None:
            path = Path(event.node.data.path)
            self._highlight(path)
            self._show(path)

    @on(RunTree.FileSelected)
    def _file_selected(self, event) -> None:
        if self.files:
            self.dismiss(str(event.path))

    @on(Input.Submitted, "#picker_input")
    def _typed(self, event) -> None:
        path = Path(os.path.expanduser(event.value.strip() or "."))
        if path.is_file() and self.files:
            self.dismiss(str(path))
        elif path.is_dir():
            self._reroot(path)

    def _reroot(self, path: Path) -> None:
        tree = self.query_one("#picker_tree", RunTree)
        tree.path = path
        tree.forget_tags()
        self.root = path
        self._highlight(path)
        self._show(path)

    @on(Button.Pressed, "#picker_parent")
    def action_parent(self) -> None:
        if isinstance(self.focused, Input):
            return
        self._reroot(self.root.parent)

    @on(Button.Pressed, "#picker_select")
    def _select(self) -> None:
        if self.chosen is not None:
            self.dismiss(str(self.chosen))

    @on(Button.Pressed, "#picker_cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmScreen(ModalScreen):
    """Yes/no question. Dismisses with True or False."""

    BINDINGS = [Binding("escape", "no", "No")]

    def __init__(self, message: str, yes: str = "Yes", no: str = "No"):
        super().__init__()
        self.message, self.yes_label, self.no_label = message, yes, no

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm"):
            yield Static(self.message, id="confirm_text")
            with Horizontal(id="confirm_buttons"):
                yield Button(self.no_label, id="confirm_no")
                yield Button(self.yes_label, id="confirm_yes", classes="accent")

    def on_mount(self) -> None:
        self.query_one("#confirm_no").focus()

    @on(Button.Pressed, "#confirm_yes")
    def _yes(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#confirm_no")
    def action_no(self) -> None:
        self.dismiss(False)
