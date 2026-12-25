"""The full-screen interface: five steps, a live log and a results table.

Everything is drawn in the terminal (Textual), so it works over SSH and on a cluster login
node. The steps call the same functions as the command line: :mod:`dolphin2mintpy.detect` for the
summary and the field checks, :func:`dolphin2mintpy.loader.load` and
:func:`dolphin2mintpy.validate.validate` for the work, and :mod:`dolphin2mintpy.runconfig` for the
run file.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    ContentSwitcher,
    DataTable,
    Footer,
    Input,
    Label,
    OptionList,
    ProgressBar,
    RichLog,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
)
from textual.widgets.option_list import Option

from dolphin2mintpy import detect, runconfig
from dolphin2mintpy.constants import OutputsExistError
from dolphin2mintpy.tui import model, theme
from dolphin2mintpy.tui.discover import find_runs, is_dolphin_run
from dolphin2mintpy.tui.screens import ConfirmScreen, PickerScreen
from dolphin2mintpy.tui.start import AboutScreen, MenuScreen, StartScreen
from dolphin2mintpy.tui.widgets import (
    STATUS_COLOUR,
    STEP_NAMES,
    FieldRow,
    Note,
    RunTree,
    StepBar,
    SummaryPane,
    colour,
)

EXIT_OK, EXIT_VALIDATE_FAIL, EXIT_USER_ERROR, EXIT_EXISTS, EXIT_INTERRUPTED = 0, 1, 2, 3, 130
LAST_STEP = len(STEP_NAMES)
NARROW_SUMMARY = 56  # a summary pane narrower than this stacks long values under their labels
SHORT_ROWS = 38  # fewer rows than this: compact layout (flat buttons, no gaps)
WIDE_TABLE = 90  # a results table at least this wide gets a column of its own for the detail
NEXT_PLACEHOLDER = "Run the load first; the MintPy command to run next appears here."


def _clock() -> str:
    return time.strftime("%H:%M:%S")


class _LogHandler(logging.Handler):
    """Hands every log record of dolphin2mintpy to a callback (called from the worker thread)."""

    def __init__(self, callback):
        super().__init__(level=logging.INFO)
        self.callback = callback

    def emit(self, record):
        try:
            self.callback(record.getMessage(), record.levelno)
        except Exception:  # noqa: BLE001 - a log line must never stop the run
            pass


class Dolphin2MintPyApp(App):
    """Guided load and validation of a Dolphin run."""

    CSS = theme.CSS
    TITLE = "Dolphin2MintPy"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("ctrl+n", "next", "Next"),
        Binding("backspace", "parent", "Parent folder"),
        Binding("c", "copy_command", "Copy command"),
        Binding("f2", "toggle_theme", "Theme"),
        Binding("q", "request_quit", "Quit", show=False),
        Binding("ctrl+q", "request_quit", "Quit"),
        Binding("ctrl+c", "interrupt", "Interrupt", show=False, priority=True),
    ]

    def __init__(self, start_dir=None, *, show_start: bool = False, splash_seconds=None):
        super().__init__()
        self.show_start = show_start  # start screen and main menu before the five steps
        self.splash_seconds = splash_seconds
        self._pending: dict | None = None  # run file waiting for the run to be read
        self.register_theme(theme.DARK)
        self.register_theme(theme.LIGHT)
        self.theme = "dolphin"
        self.start_dir = Path(start_dir) if start_dir else Path.cwd()
        self.step = 1
        self.cand: Path | None = None  # folder shown in step 1
        self.cand_pre: dict | None = None
        self.summary_state = "empty"  # empty / not_dir / not_run / reading / run
        self.dolphin_dir: Path | None = None  # folder committed by Next
        self.pre: dict | None = None
        self.runs: list[Path] = []
        self.discovery = None
        self.zeroed = "auto"
        self.dem_georef_fix = True  # not a screen option; kept from a run file that sets it
        self.sample_pairs = None  # not a screen option; kept from a run file that sets it
        self.strict = None  # likewise
        self._auto: dict[str, str] = {}
        self._filled_for: tuple | None = None
        self._out_for: str | None = None
        self.phase = "idle"  # idle / running / done / failed / saved
        self.status = EXIT_OK
        self.report: dict | None = None
        self.result_rows: list[tuple[str, str, str]] = []
        self.load_result: dict | None = None
        self.next_lines: list[str] = []
        self.last_message = ""
        self.summary_rows: list[tuple[str, str]] = []
        self.nav_message = ""
        self.result_message = ""
        self.log_lines: list[str] = []
        self._tree_root: Path | None = None
        self.folder_head = ""
        self._settings_for_run: dict | None = None

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        from dolphin2mintpy import __version__

        with Vertical(id="top"):
            yield Static(f"Dolphin2MintPy {__version__}", id="title")
            yield StepBar(id="stepbar")
        with ContentSwitcher(initial="step1", id="switcher"):
            yield from self._compose_step1()
            yield from self._compose_step2()
            yield from self._compose_step3()
            yield from self._compose_step4()
            yield from self._compose_step5()
        with Horizontal(id="nav"):
            yield Button("Back", id="back")
            yield Static("", id="nav_msg")
            yield Button("Next", id="next", classes="accent")
        yield Footer()

    def _compose_step1(self):
        with Horizontal(id="step1", classes="step"):
            with Vertical(id="left1", classes="col"):
                yield Static("", id="folder_head", classes="heading first")
                with Horizontal(id="dir_row"):
                    yield Input(id="dir_input", placeholder="type a path, Enter opens it")
                    yield Button("Parent", id="parent", classes="small")
                with TabbedContent(id="step1_tabs", initial="tab_tree"):
                    with TabPane("All folders", id="tab_tree"):
                        yield RunTree(self.start_dir, id="tree")
                    with TabPane("Runs found", id="tab_runs"):
                        yield OptionList(id="runs_list")
                yield Note(id="scan_note")
            with Vertical(classes="col"):
                yield Static("Selected folder", classes="heading first")
                yield Static("", id="summary", classes="panel")
                with Vertical(id="source_row"):
                    yield Static("Input type: where geometry and orbit come from", classes="hint")
                    yield Select(
                        model.SOURCE_CHOICES,
                        id="source_select",
                        prompt="Choose the input type",
                        allow_blank=True,
                    )

    def _compose_step2(self):
        with VerticalScroll(id="step2", classes="step"):
            yield Static("", id="s2_intro", classes="hint")
            for source in (detect.ISCE2, detect.OPERA):
                with Vertical(id=f"grp_{source}", classes="group"):
                    for name in model.fields_of(source):
                        yield FieldRow(name, model.FIELD_HELP[name])

    def _compose_step3(self):
        with Vertical(id="step3", classes="step"):
            yield Static("MintPy output directory", classes="heading first")
            yield Static(
                "inputs/ and metadata_manifest.json are written here. The folder is created "
                "if it does not exist.",
                classes="hint",
            )
            with Horizontal(classes="field_row"):
                yield Input(id="out_input", placeholder="path")
                yield Button("Browse", id="br_out", classes="small")
            yield Note(id="out_note")
            with Horizontal(id="overwrite_row", classes="switch_row"):
                yield Switch(id="overwrite", value=False)
                yield Label("Replace the existing outputs once the new ones are complete")

    def _compose_step4(self):
        with VerticalScroll(id="step4", classes="step"):
            yield Static("Zeroed Dolphin products", classes="heading first")
            yield Select(model.ZEROED_CHOICES, id="zeroed", allow_blank=False, value="auto")
            with Vertical(id="grp_opts_opera", classes="group"):
                yield Static(
                    "Vertical datum of the DEM (recorded in the manifest)", classes="heading"
                )
                yield Select(model.DATUM_CHOICES, id="datum", allow_blank=False, value="unknown")
                with Horizontal(classes="switch_row"):
                    yield Switch(id="partial", value=False)
                    yield Label(
                        "Continue if the DEM leaves more than 5 % of the grid without height"
                    )
            yield Static("NCORRLOOKS (optional)", classes="heading")
            yield Static("Empty: derived from the Dolphin half window", classes="hint")
            yield Input(id="ncorr", placeholder="number greater than 0")
            yield Note(id="ncorr_note")
            with Vertical(id="grp_opts_isce2", classes="group"):
                yield Static(
                    "Crop offset of the Dolphin input, x0,y0 (optional)", classes="heading"
                )
                yield Static("Empty: detected from the ISCE2 inputs", classes="hint")
                yield Input(id="offset", placeholder="x0,y0")
                yield Note(id="offset_note")

    def _compose_step5(self):
        with Horizontal(id="step5", classes="step"):
            with Vertical(id="left5", classes="col"):
                yield Static("Summary", classes="heading first")
                with SummaryPane(id="summary_scroll"):
                    yield Static("", id="summary_table")
                yield Static("Run file (for Save and Both)", id="run_file_head", classes="heading")
                yield Input(id="run_path", placeholder="run file for Save and Both")
                with Vertical(id="run_buttons"):
                    yield Button("Run load + validate", id="btn_run", classes="accent")
                    yield Button("Save run.yaml", id="btn_save")
                    yield Button("Both", id="btn_both")
                yield Note(id="run_note")
            with Vertical(id="right5", classes="col"):
                yield Static("Not started", id="progress_label")
                yield ProgressBar(id="progress", show_eta=False, show_percentage=True)
                yield Static("", id="result_line")
                with TabbedContent(id="tabs", initial="tab_log"):
                    with TabPane("Log", id="tab_log"):
                        yield RichLog(id="log", wrap=True, markup=False, highlight=False)
                    with TabPane("Results", id="tab_results"):
                        yield DataTable(id="results", show_cursor=False)
                    with TabPane("Next step", id="tab_next"):
                        with VerticalScroll(id="next_scroll"):
                            yield Static(NEXT_PLACEHOLDER, id="next_cmd")
                        # outside the scroll area: a long command must not push the buttons off
                        with Horizontal(id="after_buttons"):
                            yield Button("HTML report", id="btn_html")
                            yield Button("MintPy config", id="btn_cfg")
                            yield Button("Copy", id="btn_copy")

    # ------------------------------------------------------------------ start
    def on_mount(self) -> None:
        self._fit_height()
        self.query_one("#stepbar", StepBar).set_step(1)
        self.query_one("#log", RichLog).write(Text("Output of the run appears here."))
        self.query_one("#progress", ProgressBar).update(total=1, progress=0)
        self.query_one("#run_path", Input).value = str(Path.cwd() / "run.yaml")
        self.query_one("#results", DataTable).add_columns("Status", "Check", "Detail")
        self.query_one("#dir_input", Input).tooltip = str(self.start_dir)
        for note in self.query(Note):
            note.set("", "info")
        self._open_folder(self.start_dir)
        self.query_one("#tree").focus()
        if self.show_start:
            self.push_screen(StartScreen(self.splash_seconds))

    # ------------------------------------------------------------------ helpers
    @property
    def base_screen(self):
        """The screen of the five steps; the menu and the result screens are stacked on it."""
        return self.screen_stack[0]

    def query_one(self, *args, **kwargs):
        """Queries of the five steps always go to their own screen, also while a menu is shown."""
        return self.base_screen.query_one(*args, **kwargs)

    def query(self, *args, **kwargs):
        return self.base_screen.query(*args, **kwargs)

    @property
    def source(self) -> str | None:
        value = self.query_one("#source_select", Select).value
        return value if isinstance(value, str) else None

    def _input(self, widget_id: str) -> str:
        return self.query_one(f"#{widget_id}", Input).value

    def _set_text(self, widget_id: str, value: str) -> None:
        """Fill a box; the cursor goes to the end so that a long path shows its last folders."""
        box = self.query_one(f"#{widget_id}", Input)
        box.value = value
        box.cursor_position = len(value)

    def _post(self, callback, *args) -> None:
        """Call ``callback`` on the app thread from a worker thread; ignored after quit."""
        if not self.is_running:
            return
        try:
            self.call_from_thread(callback, *args)
        except Exception:  # noqa: BLE001 - the app is closing
            pass

    # ------------------------------------------------------------------ step 1
    def _open_folder(self, path: Path) -> None:
        """Make ``path`` the root of the tree, scan it for runs and select it."""
        tree = self.query_one("#tree", RunTree)
        tree.path = path
        tree.forget_tags()
        self._set_text("dir_input", str(path))
        self._draw_folder_head(path)
        self.query_one("#scan_note", Note).set("Scanning...", "info")
        self._scan(path)
        self._set_candidate(path)

    def _draw_folder_head(self, root=None) -> None:
        """``Folder`` and the root of the tree: the tree lists the folders of this one."""
        if root is not None:
            self._tree_root = Path(root)
        text = Text("Folder", style=f"bold {colour(self, 'accent')}")
        if self._tree_root is not None:
            width = self.query_one("#left1").size.width
            room = max((width - 2 if width else 40) - len("Folder  tree: "), 12)
            text.append("   tree: ", style=colour(self, "muted"))
            text.append(model.shorten(str(self._tree_root), room))
        self.folder_head = text.plain
        self.query_one("#folder_head", Static).update(text)

    @work(thread=True, exclusive=True, group="scan")
    def _scan(self, root: Path) -> None:
        found = find_runs(root)
        self._post(self._show_runs, found)

    def _show_runs(self, found) -> None:
        self.discovery = found
        self.runs = list(found.runs)
        listing = self.query_one("#runs_list", OptionList)
        listing.clear_options()
        self.query_one("#step1_tabs", TabbedContent).get_tab(
            "tab_runs"
        ).label = f"Runs found ({len(found.runs)})"
        for run in self.runs:
            try:
                rel = run.relative_to(found.root)
                shown = str(rel) if str(rel) != "." else f"{run.name}  (this folder)"
            except ValueError:
                shown = str(run)
            listing.add_option(Option(shown))
        parts = []
        if self.runs:
            parts.append(f"{len(self.runs)} found: see the Runs found tab")
        else:
            parts.append(f"None found in {found.folders_seen} folders (3 levels deep)")
        if found.stopped_early:
            parts.append("scan stopped after 2 s, open a deeper folder to search further")
        if found.skipped_large:
            parts.append(f"{found.skipped_large} very large folders skipped")
        self.query_one("#scan_note", Note).set("; ".join(parts), "ok" if self.runs else "info")
        if self.summary_state == "not_run":
            self._render_summary()

    def _set_candidate(self, path: Path) -> None:
        self.cand = path
        self.cand_pre = None
        self.query_one("#dir_input", Input).tooltip = str(path)
        if not path.is_dir():
            self.summary_state = "not_dir"
        elif not is_dolphin_run(path):
            self.summary_state = "not_run"
        else:
            self.summary_state = "reading"
            self._preflight(path)
        self._render_summary()
        self._refresh_nav()

    @work(thread=True, exclusive=True, group="preflight")
    def _preflight(self, path: Path) -> None:
        pre = detect.preflight(str(path), zeroed=self.zeroed)
        self._post(self._preflight_done, path, pre)

    def _preflight_done(self, path: Path, pre: dict) -> None:
        if path != self.cand:
            return
        self.cand_pre = pre
        self.summary_state = "run"
        select = self.query_one("#source_select", Select)
        if pre["source"] and select.value != pre["source"]:
            select.value = pre["source"]
        elif not pre["source"] and isinstance(select.value, str):
            select.clear()
        self._render_summary()
        self._refresh_nav()
        self._continue_pending(path)

    def _on_accent(self) -> str:
        return self.current_theme.variables.get("on-accent", "#0A1620")

    def _render_summary(self) -> None:
        box = self.query_one("#summary", Static)
        path = self.cand
        state = self.summary_state
        accent = colour(self, "accent")
        muted = colour(self, "muted")
        out: list = []
        if path is not None:
            out.append(Text(path.name or str(path), style=f"bold {accent}"))
            out.append(Text(str(path), style=muted))
            out.append(Text(""))
        if state == "not_dir":
            out.append(Text("Not a folder", style=f"bold {colour(self, 'error')}"))
        elif state == "not_run":
            out.append(Text("Not a Dolphin run", style=f"bold {colour(self, 'warning')}"))
            out.append(Text("There is no dolphin_config.yaml in this folder.", style=muted))
            out.append(Text(""))
            if self.runs:
                hint = (
                    "Open the Runs found tab to pick a detected run, "
                    "or browse to its folder in All folders."
                )
            else:
                hint = (
                    "Open the folder that holds the Dolphin run (the one with dolphin_config.yaml)."
                )
            out.append(Text(hint, style=muted))
        elif state == "reading":
            out.append(Text("Reading the run...", style=muted))
        elif state == "run" and self.cand_pre is not None:
            pre = self.cand_pre
            out.append(Text(" Dolphin run ", style=f"bold {self._on_accent()} on {accent}"))
            out.append(Text(""))
            table = Table.grid(padding=(0, 2))
            table.add_column(style=muted, no_wrap=True)
            table.add_column(overflow="fold")
            if pre["source"]:
                table.add_row("Input type", f"{pre['source']} ({pre['source_reason']})")
            elif pre["source_reason"]:
                table.add_row("Input type", f"not detected ({pre['source_reason']})")
            for label, value in pre["rows"]:
                table.add_row(label, str(value))
            out.append(table)
            if pre["error"] and not pre["ok"]:
                out.append(Text(""))
                level = "warning" if self._usable(pre) else "error"
                out.append(Text(pre["error"], style=colour(self, level)))
        else:
            out.append(Text("Select a folder", style=muted))
        box.update(Group(*out))

    @staticmethod
    def _usable(pre: dict) -> bool:
        """A run that can be taken to step 2 although the summary is incomplete."""
        if pre["ok"]:
            return True
        if pre["source"] and "zeroed" in (pre["error"] or "").lower():
            return True
        return pre["source"] is None and bool(pre["rows"])

    @on(RunTree.NodeHighlighted, "#tree")
    def _tree_highlight(self, event) -> None:
        data = event.node.data
        if data is None:
            return
        path = Path(data.path)
        if path != self.cand:
            self._set_text("dir_input", str(path))
            self._set_candidate(path)

    @on(Input.Changed, "#dir_input")
    def _dir_typed(self, event) -> None:
        text = event.value.strip()
        if not text or (self.cand is not None and text == str(self.cand)):
            return
        self._set_candidate(Path(text).expanduser())

    @on(Input.Submitted, "#dir_input")
    def _dir_submitted(self, event) -> None:
        path = Path(event.value.strip()).expanduser()
        if path.is_dir():
            self._open_folder(path.absolute())
            self.query_one("#tree").focus()

    @on(OptionList.OptionSelected, "#runs_list")
    def _run_chosen(self, event) -> None:
        run = self.runs[event.option_index]
        self._set_text("dir_input", str(run))
        self._set_candidate(run)

    @on(Select.Changed, "#source_select")
    def _source_changed(self, event) -> None:
        self._refresh_nav()

    def action_parent(self) -> None:
        if self.step != 1 or isinstance(self.focused, Input):
            return
        tree = self.query_one("#tree", RunTree)
        self._open_folder(Path(tree.path).absolute().parent)

    @on(Button.Pressed, "#parent")
    def _parent_pressed(self) -> None:
        tree = self.query_one("#tree", RunTree)
        self._open_folder(Path(tree.path).absolute().parent)

    # ------------------------------------------------------------------ navigation
    def check_action(self, action: str, parameters) -> bool | None:
        if getattr(self.screen, "is_menu", False):  # the menu and result screens
            return action not in ("parent", "copy_command", "next", "back", "toggle_theme")
        if action == "parent":
            return self.step == 1
        if action == "copy_command":
            return self.step == LAST_STEP and bool(self.next_lines)
        if action == "next":
            return self.step < LAST_STEP
        if action == "back":
            if self.step == 1:
                return self.show_start
            return self.phase != "running"
        return True

    def _can_next(self) -> tuple[bool, str]:
        step = self.step
        if step == 1:
            if self.summary_state == "reading":
                return False, "Reading the run..."
            if self.summary_state != "run" or self.cand_pre is None:
                return False, "Select a folder that holds dolphin_config.yaml"
            if not self._usable(self.cand_pre):
                return False, self.cand_pre["error"] or "This folder cannot be used"
            if self.source is None:
                return False, "Choose the input type on the right"
            return True, "Next: side data"
        if step == 2:
            for name in model.fields_of(self.source):
                chk = detect.check_path(name, self._input(f"in_{name}"))
                if chk.blocking:
                    shown = (
                        chk.message if self._input(f"in_{name}").strip() else "not set, use Browse"
                    )
                    return False, f"{detect.FIELDS[name][0]}: {shown}"
            return True, "Next: output directory"
        if step == 3:
            problem = model.output_problem(self._input("out_input"), self._settings())
            return (False, problem) if problem else (True, "Next: options")
        if step == 4:
            problem = model.number_problem(self._input("ncorr"))
            if problem:
                return False, f"NCORRLOOKS: {problem}"
            if self.source == detect.ISCE2 and self._offset_problem():
                return False, f"Crop offset: {self._offset_problem()}"
            return True, "Next: summary"
        return True, ""

    def _refresh_nav(self) -> None:
        ok, message = self._can_next()
        self.nav_message = message
        nav = self.query_one("#nav_msg", Static)
        nav.update(message)
        nav.set_class(not ok, "blocked")
        next_button = self.query_one("#next", Button)
        next_button.display = self.step < LAST_STEP
        next_button.disabled = not ok
        back = self.query_one("#back", Button)
        back.label = "Menu" if self.step == 1 else "Back"
        back.disabled = (self.step == 1 and not self.show_start) or self.phase == "running"
        self.refresh_bindings()

    def action_next(self) -> None:
        if self.step < LAST_STEP and self._can_next()[0]:
            self._go(self.step + 1)

    def action_back(self) -> None:
        if self.phase == "running":
            return
        if self.step > 1:
            self._go(self.step - 1)
        elif self.show_start and not getattr(self.screen, "is_menu", False):
            self.push_screen(MenuScreen())

    @on(Button.Pressed, "#next")
    def _next_pressed(self) -> None:
        self.action_next()

    @on(Button.Pressed, "#back")
    def _back_pressed(self) -> None:
        self.action_back()

    def _go(self, step: int) -> None:
        if step > self.step:
            self._leave(self.step)
        self.step = step
        self.query_one("#switcher", ContentSwitcher).current = f"step{step}"
        self.query_one("#stepbar", StepBar).set_step(step)
        enter = {
            2: self._enter_side,
            3: self._enter_output,
            4: self._enter_options,
            5: self._enter_run,
        }
        if step in enter:
            enter[step]()
        self._refresh_nav()
        self.call_after_refresh(self._focus_step)

    def _focus_step(self) -> None:
        """Put the keyboard focus on the first thing the step asks for."""
        if self.step == 1:
            target = "#tree"
        elif self.step == 2:
            names = model.fields_of(self.source)
            blocked = [n for n in names if detect.check_path(n, self._input(f"in_{n}")).blocking]
            target = f"#in_{(blocked or names)[0]}"
        else:
            target = {3: "#out_input", 4: "#zeroed", 5: "#btn_run"}[self.step]
        try:
            self.query_one(target).focus()
        except Exception:  # noqa: BLE001 - the widget is not shown (for example while quitting)
            pass

    def _leave(self, step: int) -> None:
        if step == 1:
            if self.cand != self.dolphin_dir:
                self._reset_downstream()
            self.dolphin_dir = self.cand
            self.pre = self.cand_pre

    def _reset_downstream(self) -> None:
        self._auto.clear()
        self._filled_for = None
        self._out_for = None
        for name in detect.FIELDS:
            if name != "src_offset":
                self._set_text(f"in_{name}", "")
        self._set_text("out_input", "")
        self.phase = "idle"
        self._set_run_button()

    # ------------------------------------------------------------------ step 2
    def _enter_side(self) -> None:
        source = self.source
        self.query_one(f"#grp_{detect.ISCE2}").display = source == detect.ISCE2
        self.query_one(f"#grp_{detect.OPERA}").display = source == detect.OPERA
        intro = self.query_one("#s2_intro", Static)
        if source == detect.ISCE2:
            intro.update(
                "ISCE2 inputs. Dolphin does not store the radar geometry or the orbit; they "
                "come from the topsStack run."
            )
        else:
            intro.update(
                "OPERA inputs. Dolphin does not store the geometry, the orbit or the DEM; they "
                "come from the CSLC-S1 files, the STATIC file and a height raster."
            )
        key = (self.dolphin_dir, source)
        if self._filled_for != key:
            self._auto.clear()
            for name in model.fields_of(source):
                self._set_text(f"in_{name}", "")
            self._filled_for = key
            self._autofill(source)
        for name in model.fields_of(source):
            self._refresh_field(name)

    def _autofill(self, source: str) -> None:
        pre = self.pre or {}
        sugg = dict(pre.get("suggestions") or {}) if pre.get("source") == source else {}
        for name in model.fields_of(source):
            if sugg.get(name):
                self._put(name, sugg[name])
        if source == detect.ISCE2 and sugg.get("isce_dir"):
            self._derive_isce(sugg["isce_dir"])
        if source == detect.OPERA:
            self._derive_opera(sugg.get("cslc_dir", ""))

    def _put(self, name: str, value: str) -> None:
        """Fill a field unless the user typed in it; an empty value clears a suggestion."""
        widget = self.query_one(f"#in_{name}", Input)
        if widget.value.strip() == "" or self._auto.get(name) == widget.value:
            widget.value = value
            if value:
                self._auto[name] = value
            else:
                self._auto.pop(name, None)

    def _derive_isce(self, isce_dir: str) -> None:
        found = detect.isce_defaults(isce_dir) if Path(isce_dir).expanduser().is_dir() else {}
        for name in ("meta_file", "geom_dir", "baseline_dir"):
            self._put(name, found.get(name, ""))

    def _derive_opera(self, cslc_dir: str) -> None:
        if not cslc_dir.strip() or not Path(cslc_dir).expanduser().is_dir():
            return
        ctx = {"cslc_dir": cslc_dir, "dolphin_dir": str(self.dolphin_dir or "")}
        for name in ("static", "dem"):
            found = detect.candidates(name, ctx)
            if len(found) == 1:
                self._put(name, found[0])
            elif name == "static" and len({str(Path(p).parent) for p in found}) == 1:
                self._put(name, str(Path(found[0]).parent))  # several bursts: the folder

    def _field_message(self, name: str, chk) -> str:
        """Text for a field that is not usable; an empty field says what the run expected."""
        if self._input(f"in_{name}").strip():
            return chk.message
        expected = (self.pre or {}).get("expected", {}).get(name)
        if expected and not Path(expected).exists():
            return (
                f"The run read its input from {model.shorten(expected, 60)}, which does "
                "not exist. Press Browse and choose where it is."
            )
        if name == "static":
            return "No STATIC file was found next to the CSLC files. Press Browse and choose it."
        if name == "dem":
            return "Dolphin does not store the DEM. Press Browse and choose a height raster."
        return f"{chk.message}. Press Browse and choose it."

    def _refresh_field(self, name: str) -> None:
        value = self._input(f"in_{name}")
        chk = detect.check_path(name, value)
        note = self.query_one(f"#st_{name}", Note)
        suggested = self._auto.get(name) == value and bool(value)
        if chk.level == detect.OK:
            note.set("found" + ("; suggested from the run, check it" if suggested else ""), "ok")
        elif chk.level == detect.WARN:
            note.set(chk.message, "warn")
        elif chk.level == detect.ERROR:
            note.set(self._field_message(name, chk), "error")
        else:
            note.set("Empty: the default search is used", "info")

    @on(Input.Changed)
    def _field_changed(self, event) -> None:
        widget_id = event.input.id or ""
        if widget_id.startswith("in_"):
            name = widget_id[3:]
            if self._auto.get(name) != event.value:
                self._auto.pop(name, None)
            if name == "isce_dir":
                self._derive_isce(event.value)
            elif name == "cslc_dir":
                self._derive_opera(event.value)
            if self.source and name in model.fields_of(self.source):
                for each in model.fields_of(self.source):
                    self._refresh_field(each)
        elif widget_id == "out_input":
            self._refresh_output()
        elif widget_id in ("ncorr", "offset"):
            self._refresh_options()
        self._refresh_nav()

    @on(Button.Pressed)
    def _browse(self, event) -> None:
        button_id = event.button.id or ""
        if not button_id.startswith("br_"):
            return
        name = button_id[3:]
        if name == "out":
            self._pick("Select the output directory", "out_input", files=False)
            return
        kind = detect.FIELDS[name][1]
        self._pick(f"Select: {detect.FIELDS[name][0]}", f"in_{name}", files=kind == "file")

    def _pick(self, title: str, widget_id: str, *, files: bool) -> None:
        def done(path) -> None:
            if path:
                self._set_text(widget_id, path)

        self.push_screen(PickerScreen(title, self._input(widget_id), files=files), done)

    # ------------------------------------------------------------------ step 3
    def _enter_output(self) -> None:
        if self._out_for != str(self.dolphin_dir):
            self._set_text("out_input", str(Path(self.dolphin_dir).parent / "mintpy"))
            self._out_for = str(self.dolphin_dir)
        self._refresh_output()

    def _refresh_output(self) -> None:
        note = self.query_one("#out_note", Note)
        row = self.query_one("#overwrite_row")
        text = self._input("out_input")
        problem = model.output_problem(text, self._settings())
        row.display = False
        if problem:
            note.set(problem, "error")
            return
        existing = detect.existing_outputs(model.absolute(text))
        if existing:
            names = ", ".join(p.name for p in existing)
            note.set(
                f"Outputs already exist here ({names}). Load will ask before replacing them.",
                "warn",
            )
            row.display = True
        else:
            note.set("ok to write here", "ok")

    # ------------------------------------------------------------------ step 4
    def _enter_options(self) -> None:
        source = self.source
        self.query_one("#grp_opts_opera").display = source == detect.OPERA
        self.query_one("#grp_opts_isce2").display = source == detect.ISCE2
        self._refresh_options()

    def _offset_problem(self) -> str | None:
        text = self._input("offset")
        if not text.strip():
            return None
        chk = detect.check_path("src_offset", text)
        return chk.message if chk.blocking else None

    def _refresh_options(self) -> None:
        problem = model.number_problem(self._input("ncorr"))
        self.query_one("#ncorr_note", Note).set(problem or "", "error" if problem else "info")
        offset = self._offset_problem()
        self.query_one("#offset_note", Note).set(offset or "", "error" if offset else "info")

    @on(Select.Changed, "#zeroed")
    def _zeroed_changed(self, event) -> None:
        if isinstance(event.value, str):
            self.zeroed = event.value

    # ------------------------------------------------------------------ settings
    def _settings(self) -> dict:
        s: dict = {
            "dolphin_dir": str(self.dolphin_dir) if self.dolphin_dir else "",
            "source": self.source,
            "zeroed": self.zeroed,
            "overwrite": bool(self.query_one("#overwrite", Switch).value)
            and bool(self.query_one("#overwrite_row").display),
        }
        if self.source:
            for name in model.fields_of(self.source):
                text = self._input(f"in_{name}").strip()
                if text:
                    s[name] = model.absolute(text)
        out = self._input("out_input").strip()
        if out:
            s["out"] = model.absolute(out)
        if self.source == detect.OPERA:
            datum = self.query_one("#datum", Select).value
            s["dem_datum"] = datum if isinstance(datum, str) else "unknown"
            s["allow_partial_dem"] = bool(self.query_one("#partial", Switch).value)
            if not self.dem_georef_fix:
                s["dem_georef_fix"] = False
        if self.sample_pairs is not None:
            s["sample_pairs"] = self.sample_pairs
        if self.strict is not None:
            s["strict"] = self.strict
        ncorr = self._input("ncorr").strip()
        if ncorr and not model.number_problem(ncorr):
            s["ncorrlooks"] = float(ncorr)
        if self.source == detect.ISCE2 and self._input("offset").strip():
            if not self._offset_problem():
                from dolphin2mintpy.offsets import parse_offset

                s["src_offset"] = parse_offset(self._input("offset"))
        return s

    # ------------------------------------------------------------------ step 5
    def _enter_run(self) -> None:
        settings = self._settings()
        settings.setdefault("out", "")
        self.summary_rows = model.summary_rows(settings)
        self._draw_summary_table()
        self.call_after_refresh(self._draw_summary_table)  # again once the width is known
        if self.phase in ("done", "failed", "saved"):
            self._reset_run_view()
        self.query_one("#run_note", Note).set("", "info")

    def _draw_summary_table(self) -> None:
        """Label and value side by side; in a narrow pane a long value goes under its label.

        A long path always keeps its end, which names the folder.
        """
        muted = colour(self, "muted")
        width = self.query_one("#summary_scroll").size.width - 2  # the scroll bar
        if width <= 0:  # the step is not laid out yet
            width = 60
        if width >= NARROW_SUMMARY:
            table = Table.grid(padding=(0, 2))
            table.add_column(style=muted, no_wrap=True, min_width=20)
            table.add_column(no_wrap=True)
            for label, value in self.summary_rows:
                table.add_row(label, model.shorten(value, max(width - 24, 12)))
            self.query_one("#summary_table", Static).update(table)
            return
        text = Text(no_wrap=True, overflow="ellipsis")
        for label, value in self.summary_rows:
            if len(label) + 2 + len(value) <= width:
                text.append(f"{label}  ", style=muted)
                text.append(f"{value}\n")
            else:
                text.append(f"{label}\n", style=muted)
                text.append(f" {model.shorten(value, max(width - 1, 12))}\n")
        text.rstrip()
        self.query_one("#summary_table", Static).update(text)

    def _fit_height(self) -> None:
        """A terminal under SHORT_ROWS rows (SSH default 24) gets flat buttons and no gaps."""
        self.base_screen.set_class(self.size.height < SHORT_ROWS, "-short")

    def on_resize(self, event) -> None:
        self._fit_height()
        self.call_after_refresh(self._draw_folder_head)
        if self.result_rows:
            self.call_after_refresh(self._fill_results)
        if self.summary_rows and self.step == LAST_STEP:
            self.call_after_refresh(self._draw_summary_table)

    def _clear_next_tab(self) -> None:
        self.query_one("#next_cmd", Static).update(NEXT_PLACEHOLDER)
        self.query_one("#after_buttons").remove_class("shown")

    def _set_run_button(self) -> None:
        """The big button runs the load; once a run is done it leads away from the screen."""
        button = self.query_one("#btn_run", Button)
        if self.phase == "done":
            button.label = "Back to menu" if self.show_start else "Open results"
        else:
            button.label = "Run load + validate"

    def _show_tab(self, name: str) -> None:
        self.query_one("#tabs", TabbedContent).active = name

    def _reset_run_view(self) -> None:
        self.phase = "idle"
        self.report = None
        self.result_rows = []
        self.next_lines = []
        self.query_one("#results", DataTable).clear()
        self._show_tab("tab_log")
        self._clear_next_tab()
        self.query_one("#result_line", Static).update("")
        self.result_message = ""
        self._set_run_button()
        self.query_one("#progress_label", Static).update("Not started")
        self.query_one("#progress", ProgressBar).update(total=1, progress=0)

    @on(Button.Pressed, "#btn_run")
    def _pressed_run(self) -> None:
        if self.phase == "done":  # the run is finished: the button does not start another
            if self.show_start:
                self.push_screen(MenuScreen())
            else:
                self._show_tab("tab_results")
                self.query_one("#results").focus()
            return
        self._flow("run")

    @on(Button.Pressed, "#btn_save")
    def _pressed_save(self) -> None:
        self._flow("save")

    @on(Button.Pressed, "#btn_both")
    def _pressed_both(self) -> None:
        self._flow("both")

    @work(exclusive=True, group="flow")
    async def _flow(self, action: str) -> None:
        if self.phase == "running":
            return
        note = self.query_one("#run_note", Note)
        settings = self._settings()
        if action in ("save", "both"):
            path = Path(model.absolute(self._input("run_path") or "run.yaml"))
            if path.is_dir():
                note.set("That is a directory; enter a file name", "error")
                return
            if path.exists():
                replace = await self.push_screen_wait(
                    ConfirmScreen(f"{path} exists. Replace it?", yes="Replace", no="Keep")
                )
                if not replace:
                    note.set("Run file not written", "info")
                    return
            try:
                runconfig.write_run_file(path, settings, overwrite=True, detected=self.pre)
            except OSError as exc:
                note.set(str(exc), "error")
                self.status = EXIT_USER_ERROR
                return
            self.last_message = f"Run file written: {path}"
            note.set(f"{path} written. Later: dolphin2mintpy load {path}", "ok")
            if action == "save":
                self.phase = "saved"
                self.status = EXIT_OK
                return
        problem = runconfig.check_load_settings(settings)
        if problem:
            note.set(problem, "error")
            self.status = EXIT_USER_ERROR
            return
        if detect.existing_outputs(settings["out"]) and not settings.get("overwrite"):
            replace = await self.push_screen_wait(
                ConfirmScreen(
                    f"Outputs already exist in {settings['out']}.\n"
                    "Replace them once the new outputs are complete?",
                    yes="Replace",
                    no="Cancel",
                )
            )
            if not replace:
                note.set("Cancelled: the existing outputs were kept", "info")
                return
            settings["overwrite"] = True
        await self._run_in_thread(settings)

    async def _run_in_thread(self, settings: dict) -> None:
        self._begin_run()
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()

        def finish(outcome) -> None:
            def deliver() -> None:
                if not future.done():
                    future.set_result(outcome)

            try:
                loop.call_soon_threadsafe(deliver)
            except RuntimeError:  # the loop is closed: the app has quit
                pass

        thread = threading.Thread(
            target=self._thread_main, args=(settings, finish), daemon=True, name="d2m-run"
        )
        thread.start()
        outcome = await future
        self._end_run(settings, outcome)

    def _thread_main(self, settings: dict, finish) -> None:
        from dolphin2mintpy import loader
        from dolphin2mintpy import validate as validate_mod
        from dolphin2mintpy.cli import exception_message

        logger = logging.getLogger("dolphin2mintpy")
        handler = _LogHandler(lambda text, level: self._post(self._log_line, text, level))
        old_level, old_propagate = logger.level, logger.propagate
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
        outcome: dict = {"load": None, "report": None, "error": None, "code": EXIT_OK}
        try:
            self._post(self._set_stage, "Writing MintPy inputs", None)
            outcome["load"] = loader.load(**runconfig.load_kwargs(settings))
            self._post(self._load_done, outcome["load"])
            self._post(self._set_stage, "Validating", None)

            def show(done, total):
                self._post(
                    self._set_stage, f"Validating: pairs checked {done} / {total}", (done, total)
                )

            outcome["report"] = validate_mod.validate(
                settings["dolphin_dir"],
                settings["out"],
                sample_pairs=settings.get("sample_pairs"),
                zeroed=settings.get("zeroed"),
                progress=show,
                strict=bool(settings.get("strict")),
            )
        except Exception as exc:  # noqa: BLE001 - shown as a message
            outcome["error"] = exception_message(exc)
            outcome["code"] = EXIT_EXISTS if isinstance(exc, OutputsExistError) else EXIT_USER_ERROR
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            logger.propagate = old_propagate
            finish(outcome)

    # -- run progress, on the app thread
    def _begin_run(self) -> None:
        self.phase = "running"
        self.report = None
        self.load_result = None
        self.log_lines = []
        self.query_one("#results", DataTable).clear()
        self._show_tab("tab_log")
        self._clear_next_tab()
        self.query_one("#result_line", Static).update("")
        self.result_message = ""
        self._set_run_button()
        self.query_one("#log", RichLog).clear()
        self.query_one("#progress", ProgressBar).update(total=None)
        for widget_id in ("btn_run", "btn_save", "btn_both", "run_path"):
            self.query_one(f"#{widget_id}").disabled = True
        self.query_one("#run_note", Note).set("Running. Press q to stop and quit.", "info")
        self._refresh_nav()

    def _set_stage(self, text: str, counts) -> None:
        self.query_one("#progress_label", Static).update(text)
        if counts is not None:
            done, total = counts
            self.query_one("#progress", ProgressBar).update(total=max(total, 1), progress=done)

    def _log_line(self, text: str, level: int) -> None:
        line = f"{_clock()}  {text}"
        self.log_lines.append(line)
        style = colour(self, "warning") if level >= logging.WARNING else ""
        self.query_one("#log", RichLog).write(Text(line, style=style))

    def _load_done(self, res: dict) -> None:
        self.load_result = res
        self._log_line(
            f"Load finished: {res['num_pairs']} pairs, grid {res['shape'][0]} x {res['shape'][1]}, "
            f"{res['seconds']:.1f} s",
            logging.INFO,
        )
        for warning in res.get("warnings", []):
            self._log_line(f"WARNING: {warning}", logging.WARNING)

    def _end_run(self, settings: dict, outcome: dict) -> None:
        from dolphin2mintpy.report_html import report_rows, report_summary

        for widget_id in ("btn_run", "btn_save", "btn_both", "run_path"):
            self.query_one(f"#{widget_id}").disabled = False
        bar = self.query_one("#progress", ProgressBar)
        line = self.query_one("#result_line", Static)
        self._settings_for_run = settings
        if outcome["error"]:
            self.phase = "failed"
            self.status = outcome["code"]
            bar.update(total=1, progress=0)
            self.query_one("#progress_label", Static).update("Stopped")
            self.result_message = f"ERROR: {outcome['error']}"
            line.update(Text(self.result_message, style=f"bold {colour(self, 'error')}"))
            self.query_one("#run_note", Note).set(
                "The run stopped. Press Esc to change a setting.", "warn"
            )
            self._refresh_nav()
            return
        bar.update(total=1, progress=1)
        self.phase = "done"
        self.report = outcome["report"]
        summary = self.report["summary"]
        self.status = EXIT_VALIDATE_FAIL if summary.get("exit_code") else EXIT_OK
        self.result_rows = report_rows(self.report)
        self.query_one("#progress_label", Static).update("Finished")
        verdict = self._verdict_text(summary["status"], report_summary(self.report))
        self.result_message = verdict.plain
        line.update(verdict)
        self._fill_results()
        self._show_tab("tab_results")
        self._show_next_command()
        self.query_one("#after_buttons").add_class("shown")
        self._set_run_button()
        self.query_one("#run_note", Note).set("", "info")
        self._refresh_nav()
        self.query_one("#results").focus()

    def _verdict_text(self, verdict: str, counts: str) -> Text:
        name = STATUS_COLOUR.get(verdict, "")
        text = Text()
        text.append(
            f"Validation: {verdict}", style=f"bold {colour(self, name)}" if name else "bold"
        )
        text.append(f"   {counts}")
        return text

    def _fill_results(self) -> None:
        """Fill the table. Wide: Status, Check, Detail. Narrow: the detail under the check name.

        Both wrap their text, so nothing is cut off and nothing needs sideways scrolling.
        """
        table = self.query_one("#results", DataTable)
        table.clear(columns=True)
        width = self.query_one("#tabs").size.width or 60  # the table itself may be hidden
        muted = colour(self, "muted")
        wide = width >= WIDE_TABLE
        usable = width - 4 - 6 - 2 * (3 if wide else 2)  # border and scrollbar, status, padding
        check_w = min(max((len(c) for c, _s, _d in self.result_rows), default=5), 30)
        table.add_column("Status", width=6)
        if wide:
            table.add_column("Check", width=check_w)
            table.add_column("Detail", width=max(usable - check_w, 16))
        else:
            table.add_column("Check and detail", width=max(usable, 16))
        for check, status, detail in self.result_rows:
            name = STATUS_COLOUR.get(status, "")
            style = f"bold {colour(self, name)}" if name else "bold"
            cells = [Text(status, style=style)]
            if wide:
                cells += [Text(check, no_wrap=True, overflow="ellipsis"), Text(detail)]
            else:
                text = Text(check, overflow="fold")
                if detail:
                    text.append("\n" + detail, style=muted)
                cells.append(text)
            table.add_row(*cells, height=None)

    def _show_next_command(self) -> None:
        out = Path(self._settings_for_run["out"])
        cfg = out / "smallbaselineApp.cfg"
        run = f"smallbaselineApp.py {cfg} --work-dir {out}"
        if cfg.exists():
            self.next_lines = [run]
        else:
            self.next_lines = [f"dolphin2mintpy mintpy-config --mintpy-dir {out}", run]
        text = Text()
        text.append("Next step in MintPy\n", style=f"bold {colour(self, 'accent')}")
        text.append("\n".join(self.next_lines))
        text.append("\nPress c to copy it.", style=colour(self, "muted"))
        self.query_one("#next_cmd", Static).update(text)
        self.query_one("#btn_cfg", Button).disabled = cfg.exists()
        self.refresh_bindings()

    @on(Button.Pressed, "#btn_html")
    def _write_html(self) -> None:
        from dolphin2mintpy.report_html import write_html

        out = Path(self._settings_for_run["out"])
        target = out / "validation_report.html"
        try:
            write_html(target, self.report, out / "metadata_manifest.json")
        except OSError as exc:
            self.query_one("#run_note", Note).set(str(exc), "error")
            return
        self.last_message = f"HTML report written: {target}"
        self.query_one("#run_note", Note).set(self.last_message, "ok")

    @on(Button.Pressed, "#btn_cfg")
    def _write_cfg(self) -> None:
        from dolphin2mintpy.config import generate_config

        out = Path(self._settings_for_run["out"])
        try:
            generate_config(out, None, overwrite=False)
        except Exception as exc:  # noqa: BLE001
            self.query_one("#run_note", Note).set(str(exc), "error")
            return
        self.last_message = f"Config written: {out / 'smallbaselineApp.cfg'}"
        self.query_one("#run_note", Note).set(self.last_message, "ok")
        self._show_next_command()

    @on(Button.Pressed, "#btn_copy")
    def action_copy_command(self) -> None:
        if not self.next_lines:
            return
        self.copy_to_clipboard(" && ".join(self.next_lines))
        self.query_one("#run_note", Note).set(
            "Copied to the clipboard if your terminal allows it; otherwise select the text", "info"
        )

    # ------------------------------------------------------------------ main menu
    def _menu(self):
        screen = self.screen
        return screen if isinstance(screen, MenuScreen) else None

    def menu_choice(self, key: str) -> None:
        """Run an entry of the main menu."""
        if key == "new":
            self.pop_screen()
        elif key == "runfile":
            self.push_screen(
                PickerScreen("Select a run file (run.yaml)", str(self.start_dir), files=True),
                self._run_file_picked,
            )
        elif key == "validate":
            self.push_screen(
                PickerScreen(
                    "Select the MintPy output folder to validate",
                    str(self.start_dir),
                    tag="mintpy",
                ),
                self._validate_out_picked,
            )
        elif key == "metadata":
            self.push_screen(
                PickerScreen(
                    "Select the MintPy output folder to show", str(self.start_dir), tag="mintpy"
                ),
                self._metadata_out_picked,
            )
        elif key == "about":
            self.push_screen(AboutScreen())
        elif key == "quit":
            self.action_request_quit()

    def _menu_note(self, text: str, level: str = "info") -> None:
        menu = self._menu()
        if menu is not None:
            menu.note(text, level)

    def _run_file_picked(self, path) -> None:
        if not path:
            return
        try:
            settings = runconfig.read_run_file(path)
        except (OSError, ValueError) as exc:
            self._menu_note(str(exc), "error")
            return
        self.pop_screen()  # the menu
        self.open_run_file(settings)

    def _validate_out_picked(self, path) -> None:
        from dolphin2mintpy.tui.checks import CheckScreen, dolphin_dir_of, output_problem

        if not path:
            return
        problem = output_problem(path)
        if problem:
            self._menu_note(problem, "error")
            return
        dolphin = dolphin_dir_of(path)
        if dolphin is not None:
            self.push_screen(CheckScreen(dolphin, path))
            return

        def have_dolphin(chosen) -> None:
            if chosen:
                self.push_screen(CheckScreen(chosen, path))

        self._menu_note("The manifest names no Dolphin folder that exists; choose it.", "warn")
        self.push_screen(
            PickerScreen(
                "Select the Dolphin run folder of this output",
                str(Path(path).parent),
                tag="dolphin",
            ),
            have_dolphin,
        )

    def _metadata_out_picked(self, path) -> None:
        from dolphin2mintpy.tui.checks import ManifestScreen, manifest_path, output_problem

        if not path:
            return
        problem = output_problem(path)
        if problem:
            self._menu_note(problem, "error")
        elif not manifest_path(path).is_file():
            self._menu_note(f"{manifest_path(path)} not found", "error")
        else:
            self.push_screen(ManifestScreen(path))

    # -- a run file fills the five steps
    def open_run_file(self, settings: dict) -> None:
        """Open the run of a run file and fill every step from it; stops where it cannot go on."""
        dolphin = settings.get("dolphin_dir")
        self._go_to_step_1()
        if dolphin and Path(dolphin).is_dir():
            self._pending = settings
            self._open_folder(Path(dolphin))
            if not is_dolphin_run(Path(dolphin)):
                self._pending = None
        else:
            self._pending = None
            self.nav_message = "The run file names no existing Dolphin folder"
            self.query_one("#nav_msg", Static).update(self.nav_message)

    def _go_to_step_1(self) -> None:
        self.step = 1
        self.query_one("#switcher", ContentSwitcher).current = "step1"
        self.query_one("#stepbar", StepBar).set_step(1)
        self._refresh_nav()

    def _continue_pending(self, path: Path) -> None:
        """The run named by a run file has been read: go through the steps with its values."""
        settings = self._pending
        if not settings or path != Path(settings["dolphin_dir"]):
            return
        self._pending = None
        pre = self.cand_pre or {}
        source = settings.get("source") or pre.get("source")
        if source not in (detect.ISCE2, detect.OPERA):
            return
        self.query_one("#source_select", Select).value = source
        if not self._can_next()[0]:
            return
        self._go(2)
        for name in model.fields_of(source):
            if settings.get(name):
                self._auto.pop(name, None)
                self._set_text(f"in_{name}", str(settings[name]))
        for name in model.fields_of(source):
            self._refresh_field(name)
        if not self._can_next()[0]:
            return
        self._go(3)
        if settings.get("out"):
            self._set_text("out_input", str(settings["out"]))
        self._refresh_output()
        if settings.get("overwrite") and self.query_one("#overwrite_row").display:
            self.query_one("#overwrite", Switch).value = True
        if not self._can_next()[0]:
            return
        self._go(4)
        self.sample_pairs = settings.get("sample_pairs")
        self.strict = settings.get("strict")
        zeroed = settings.get("zeroed")
        if zeroed in ("auto", "prefer", "ignore"):
            self.zeroed = zeroed
            self.query_one("#zeroed", Select).value = zeroed
        if source == detect.OPERA:
            if settings.get("dem_datum") in ("unknown", "ellipsoid", "geoid"):
                self.query_one("#datum", Select).value = settings["dem_datum"]
            self.query_one("#partial", Switch).value = bool(settings.get("allow_partial_dem"))
            self.dem_georef_fix = settings.get("dem_georef_fix") is not False
        if settings.get("ncorrlooks") is not None:
            self._set_text("ncorr", f"{settings['ncorrlooks']:g}")
        if source == detect.ISCE2 and settings.get("src_offset"):
            self._set_text("offset", "{},{}".format(*settings["src_offset"]))
        self._refresh_options()
        if not self._can_next()[0]:
            return
        self._go(5)

    # ------------------------------------------------------------------ theme, quit
    def action_toggle_theme(self) -> None:
        self.theme = "dolphin-light" if self.theme == "dolphin" else "dolphin"
        self._restyle()

    def _restyle(self) -> None:
        """Redraw the parts of the five steps whose colours are baked into their text."""
        self.query_one("#stepbar", StepBar).refresh_bar()
        for note in self.query(Note):
            note.set(note.text, note.level)
        tree = self.query_one("#tree", RunTree)
        tree.forget_tags()
        tree.refresh()
        self._render_summary()
        if self.result_rows and self.report:
            from dolphin2mintpy.report_html import report_summary

            self._fill_results()
            self.query_one("#result_line", Static).update(
                self._verdict_text(self.report["summary"]["status"], report_summary(self.report))
            )

    def has_entries(self) -> bool:
        """True when a step holds something the user entered and that is not yet used.

        A finished load and a saved run file have used their entries, so leaving then loses
        nothing. Step 1 alone (only the opened folder) is not an entry.
        """
        if self.phase in ("done", "saved"):
            return False
        return self.dolphin_dir is not None or self.step > 1

    def action_request_quit(self) -> None:
        if isinstance(self.screen, ConfirmScreen):  # a question is open: q does not stack another
            return
        if self.phase == "running":
            message, yes, no = (
                "A run is in progress. Quit now and stop it? Outputs may be incomplete.",
                "Quit",
                "Keep running",
            )
            code = EXIT_INTERRUPTED
        elif self.has_entries():
            message, yes, no = (
                "Quit now? The entries of the steps are not saved. Use Save run.yaml "
                "in step 5 to keep them.",
                "Quit",
                "Stay",
            )
            code = self.status
        else:
            self.exit(return_code=self.status)
            return

        def answer(quit_now) -> None:
            if quit_now:
                self.exit(return_code=code)

        self.push_screen(ConfirmScreen(message, yes=yes, no=no), answer)

    def action_interrupt(self) -> None:
        self.exit(return_code=EXIT_INTERRUPTED)
