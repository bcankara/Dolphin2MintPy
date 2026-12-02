"""Shared helpers of the full-screen interface tests: bounded waiting on real time.

The interface answers key presses, clicks and background workers asynchronously. A test waits for
the state it expects with :func:`until` instead of sleeping for a fixed time and asserting
afterwards. The bound is the wall clock (``time.monotonic``), so a loaded machine only makes the
wait longer, never the assertion earlier.
"""

from __future__ import annotations

import inspect
import re
import time

POLL = 0.03
TIMEOUT = 120.0
HOLD = 0.3


def describe(condition) -> str:
    """The text of the condition for a failure message (the lambda's source when available)."""
    try:
        source = inspect.getsource(condition).strip()
    except (OSError, TypeError):
        return getattr(condition, "__name__", repr(condition))
    return " ".join(source.split())


async def until(pilot, condition, timeout: float = TIMEOUT, message=None) -> None:
    """Poll ``condition()`` until it is true; raise AssertionError after ``timeout`` seconds.

    ``message`` is a string or a callable returning a string, added to the failure text.
    """
    deadline = time.monotonic() + timeout
    while True:
        if condition():
            return
        if time.monotonic() >= deadline:
            extra = message() if callable(message) else message
            text = f"timed out after {timeout:g} s waiting for: {describe(condition)}"
            raise AssertionError(f"{text} ({extra})" if extra else text)
        await pilot.pause(POLL)


async def holds(pilot, condition, duration: float = HOLD, message=None) -> None:
    """Check that ``condition()`` is true now and stays true for ``duration`` seconds.

    Used for "nothing changes" checks: the interface gets a bounded real-time window to do the
    wrong thing before the assertion passes.
    """
    deadline = time.monotonic() + duration
    while True:
        if not condition():
            extra = message() if callable(message) else message
            text = f"did not hold: {describe(condition)}"
            raise AssertionError(f"{text} ({extra})" if extra else text)
        if time.monotonic() >= deadline:
            return
        await pilot.pause(POLL)


async def flush(pilot) -> None:
    """Let the messages already queued be handled (no timer involved)."""
    await pilot.pause()


def screen_text(app) -> str:
    """The words on the screen (the SVG export with its markup removed)."""
    svg = app.export_screenshot(title="")
    text = re.sub(r"<[^>]+>", "", svg)
    return text.replace("&#160;", " ").replace("&amp;", "&")


def shows(app, *needles: str) -> bool:
    """Every needle is on the screen."""
    text = screen_text(app)
    return all(n in text for n in needles)


async def click(pilot, app, selector: str, timeout: float = TIMEOUT) -> None:
    """Click a widget of the open screen once it is laid out and enabled."""

    def ready() -> bool:
        found = app.screen.query(selector)
        if not found:
            return False
        widget = found.first()
        return widget.region.height > 0 and not getattr(widget, "disabled", False)

    await until(pilot, ready, timeout, message=f"{selector} to be shown and enabled")
    await pilot.click(selector)


async def open_menu(pilot, app) -> None:
    """Leave the start screen with a key press and wait for the main menu."""
    from textual.widgets import OptionList

    from dolphin2mintpy.tui.start import MenuScreen, StartScreen

    await until(pilot, lambda: isinstance(app.screen, StartScreen))
    await pilot.press("space")
    await until(
        pilot,
        lambda: (
            isinstance(app.screen, MenuScreen)
            and app.screen.query_one("#menu_list", OptionList).highlighted is not None
        ),
    )


async def choose_entry(pilot, app, key: str, screen_type=None) -> None:
    """Press the number of a menu entry and wait for the screen it opens (a picker by default)."""
    if screen_type is None:
        from dolphin2mintpy.tui.screens import PickerScreen

        screen_type = PickerScreen
    await pilot.press(key)
    await until(pilot, lambda: isinstance(app.screen, screen_type))
