"""Start screen (the dolphin), main menu and About box."""

from __future__ import annotations

from rich.align import Align
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, Footer, OptionList, Static
from textual.widgets.option_list import Option

from dolphin2mintpy.tui import art, theme
from dolphin2mintpy.tui.widgets import Note, colour

DESCRIPTION = "Write MintPy input files directly from a Dolphin InSAR run."
AUTHOR = "Burak Can Kara, Amasya University"
URL = "https://github.com/bcankara/Dolphin2MintPy"
LICENSE_LINE = "MIT License"

#: main menu: (key, number shown, title, one-line help)
MENU = (
    ("new", "1", "New load", "guided, five steps"),
    ("runfile", "2", "Load from run.yaml", "pick a run file"),
    ("validate", "3", "Validate an existing output", "checks of a load"),
    ("metadata", "4", "Show metadata of an output", "the manifest as a table"),
    ("about", "5", "About", "version, author, licence"),
    ("quit", "Q", "Quit", ""),
)


#: rows of the menu screen besides the dolphin: title bar 3, footer 1, then the box with its
#: padding (10), the hint line with its gap (2) and the gap under the dolphin (1) when roomy;
#: only the box without padding (8) when compact
ROOMY_BELOW = 4 + 10 + 2 + 1
COMPACT_BELOW = 4 + 8

#: quadrant block character of a cell, indexed by the bits upper-left 1, upper-right 2,
#: lower-left 4, lower-right 8
_QUADRANTS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"


def _trimmed(rows) -> list[str]:
    rows = list(rows)
    while rows and set(rows[-1]) <= {"."}:
        rows.pop()
    if len(rows) % 2:
        rows.append("." * len(rows[0]))
    return rows


def art_text(rows, blue: str = theme.BLUE, turquoise: str = theme.TURQUOISE) -> Text:
    """Draw a pixel map (see :mod:`dolphin2mintpy.tui.art`) with quadrant block characters.

    A text cell holds 2 x 2 pixels. It is drawn in one colour, that of the majority of its
    pixels; the pixels of the other colour (only on the edge between the two) are left out.
    """
    colour_of = {"B": blue, "T": turquoise}
    rows = _trimmed(rows)
    text = Text(no_wrap=True)
    for y in range(0, len(rows), 2):
        for x in range(0, len(rows[y]), 2):
            cell = (rows[y][x], rows[y][x + 1], rows[y + 1][x], rows[y + 1][x + 1])
            ink = [c for c in cell if c != "."]
            if not ink:
                text.append(" ")
                continue
            main = max("BT", key=ink.count)
            bits = sum(1 << i for i, c in enumerate(cell) if c == main)
            text.append(_QUADRANTS[bits], style=colour_of[main])
        if y + 2 < len(rows):
            text.append("\n")
    return text


def text_rows(rows) -> int:
    """Number of text rows the pixel map takes (trailing empty rows are not drawn)."""
    return len(_trimmed(rows)) // 2


def text_columns(rows) -> int:
    return len(rows[0]) // 2


def pick_art(width: int, height: int, lines_below: int, *, sizes=(art.LARGE, art.SMALL)):
    """The first of ``sizes`` (largest first) that fits the terminal, or None when none does."""
    for rows in sizes:
        if text_columns(rows) <= width - 2 and text_rows(rows) + lines_below <= height:
            return rows
    return None


def title_line(blue: str = theme.BLUE, turquoise: str = theme.TURQUOISE) -> Text:
    """One coloured line for terminals that have no room for the dolphin."""
    text = Text(justify="center", no_wrap=True)
    text.append("Dolphin2", style=f"bold {blue}")
    text.append("Mint", style=f"bold {turquoise}")
    text.append("Py", style=f"bold {blue}")
    return text


class TitleBar(Vertical):
    """The blue title bar shared by the menu and the result screens."""

    def __init__(self, subtitle: str, **kwargs):
        super().__init__(id="top", **kwargs)
        self.subtitle = subtitle

    def compose(self) -> ComposeResult:
        from dolphin2mintpy import __version__

        yield Static(f"Dolphin2MintPy {__version__}", id="title")
        yield Static(self.subtitle, id="subtitle")


class StartScreen(Screen):
    """The dolphin over its rings, the name and the credits. Any key or a click goes on."""

    is_menu = True  # the keys of the five-step interface do not apply here
    SECONDS = 3.0

    def __init__(self, seconds: float | None = None):
        super().__init__()
        self.seconds = self.SECONDS if seconds is None else seconds
        self._left = False

    def compose(self) -> ComposeResult:
        with Vertical(id="splash"):
            yield Static("", id="splash_art")
            yield Static("", id="splash_text")

    def on_mount(self) -> None:
        from dolphin2mintpy import __version__

        info = Text(justify="center")
        info.append("Dolphin2MintPy ", style="bold")
        info.append(__version__, style=f"bold {colour(self.app, 'accent')}")
        info.append(f"\n{DESCRIPTION}\n\n")
        info.append(f"{AUTHOR}\n")
        info.append(f"{URL}\n", style=colour(self.app, "accent"))
        info.append(f"{LICENSE_LINE}\n\n")
        info.append("Press any key to continue", style=colour(self.app, "muted"))
        rows = pick_art(self.size.width, self.size.height, 9)
        art_box = self.query_one("#splash_art", Static)
        if rows is None:
            art_box.display = False
        else:
            art_box.update(Align.center(art_text(rows)))
        self.query_one("#splash_text", Static).update(info)
        if self.seconds > 0:
            self.set_timer(self.seconds, self._leave)

    def on_key(self, event) -> None:
        event.stop()
        self._leave()

    def on_click(self, event) -> None:
        self._leave()

    def _leave(self) -> None:
        if self._left or not self.is_attached:
            return
        self._left = True
        self.app.switch_screen(MenuScreen())


class MenuScreen(Screen):
    """Main menu: a centred list; the number keys and Enter choose."""

    is_menu = True
    BINDINGS = [Binding(num.lower(), f"choose('{key}')", show=False) for key, num, *_ in MENU]

    def compose(self) -> ComposeResult:
        yield TitleBar("Main menu")
        with Vertical(id="menu"), Vertical(id="menu_col"):
            yield Static("", id="menu_art")
            with Vertical(id="menu_box"):
                yield OptionList(*self._options(), id="menu_list")
                yield Note(id="menu_note")
            yield Static(
                "Up and Down and Enter, or press the number. The mouse works too.",
                id="menu_hint",
            )
        yield Footer()

    def _options(self) -> list[Option]:
        accent = colour(self.app, "accent")
        muted = colour(self.app, "muted")
        options = []
        for key, num, title, help_text in MENU:
            line = Text()
            line.append(f" {num} ", style=f"bold {accent}")
            line.append(f" {title}")
            if help_text:
                line.append(f"   {help_text}", style=muted)
            options.append(Option(line, id=key))
        return options

    def on_mount(self) -> None:
        self.query_one("#menu_note", Note).display = False
        self._layout()
        listing = self.query_one("#menu_list", OptionList)
        listing.highlighted = 0
        listing.focus()

    def on_resize(self, event) -> None:
        self._layout()

    def _layout(self) -> None:
        """Dolphin size and spacing follow the terminal: roomy, compact, or a one-line title."""
        width, height = self.size.width, self.size.height
        rows = pick_art(width, height, ROOMY_BELOW, sizes=(art.SMALL,))
        compact = rows is None
        if compact:  # a box without padding, no hint line, no gap under the dolphin
            rows = pick_art(width, height, COMPACT_BELOW, sizes=(art.SMALL, art.TINY))
        self.set_class(compact, "-compact")
        box = self.query_one("#menu_art", Static)
        if rows is not None:
            box.update(Align.center(art_text(rows)))
            box.display = True
        elif height >= COMPACT_BELOW + 1:  # one row is left: a coloured title
            box.update(Align.center(title_line()))
            box.display = True
        else:
            box.display = False

    def note(self, text: str, level: str = "info") -> None:
        note = self.query_one("#menu_note", Note)
        note.set(text, level)
        note.display = bool(text)

    def action_choose(self, key: str) -> None:
        self.app.menu_choice(key)

    @on(OptionList.OptionSelected, "#menu_list")
    def _chosen(self, event) -> None:
        self.app.menu_choice(event.option.id)


class AboutScreen(ModalScreen):
    """Version, author and licence."""

    BINDINGS = [Binding("escape", "close", "Close"), Binding("enter", "close", "Close")]

    def compose(self) -> ComposeResult:
        from importlib import metadata

        import textual

        from dolphin2mintpy import __version__

        accent = colour(self.app, "accent")
        muted = colour(self.app, "muted")
        text = Text()
        text.append(f"Dolphin2MintPy {__version__}\n", style="bold")
        text.append(f"{DESCRIPTION}\n\n")
        text.append("The input is always a Dolphin run. ISCE2 or OPERA CSLC-S1 files\n")
        text.append("supply the geometry, the orbit and the DEM; Dolphin supplies the phase.\n\n")
        text.append(f"{AUTHOR}\n")
        text.append(f"{URL}\n", style=accent)
        text.append(f"{LICENSE_LINE}\n\n")
        try:
            mintpy_version = metadata.version("mintpy")
        except metadata.PackageNotFoundError:
            mintpy_version = "not installed"
        text.append(f"Textual {textual.__version__}   MintPy {mintpy_version}", style=muted)
        with Vertical(id="about"):
            yield Static(text, id="about_text")
            with Horizontal(id="about_buttons"):
                yield Button("Close", id="about_close", classes="accent")

    def on_mount(self) -> None:
        self.query_one("#about_close").focus()

    @on(Button.Pressed, "#about_close")
    def action_close(self) -> None:
        self.dismiss(None)
