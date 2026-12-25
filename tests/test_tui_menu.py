"""Start screen, main menu, run file, validate, metadata and About of the full-screen interface."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import synth
from tui_helpers import choose_entry, holds, open_menu, screen_text, shows, until

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")
pytest.importorskip("textual")

from textual.widgets import DataTable, Input, OptionList  # noqa: E402

from dolphin2mintpy import __version__, loader, runconfig  # noqa: E402
from dolphin2mintpy.tui import art  # noqa: E402
from dolphin2mintpy.tui.app import Dolphin2MintPyApp  # noqa: E402
from dolphin2mintpy.tui.checks import (  # noqa: E402
    CheckScreen,
    ManifestScreen,
    dolphin_dir_of,
    output_problem,
)
from dolphin2mintpy.tui.screens import PickerScreen  # noqa: E402
from dolphin2mintpy.tui.start import (  # noqa: E402
    MENU,
    AboutScreen,
    MenuScreen,
    StartScreen,
    art_text,
    pick_art,
)
from dolphin2mintpy.tui.widgets import Note  # noqa: E402

SIZE = (124, 40)


def drive(coro):
    return asyncio.run(coro)


def started(area_root, **kw):
    return Dolphin2MintPyApp(area_root, show_start=True, splash_seconds=kw.get("seconds", 600))


@pytest.fixture(scope="module")
def area(tmp_path_factory):
    root = tmp_path_factory.mktemp("tui_menu")
    syn_o, op = synth.build_geo_case(root / "valley_opera")
    dem, _ = synth.write_dem(root / "valley_opera" / "dem.tif", op)
    syn_i, isce = synth.build_radar_case(root / "delta_isce2")
    return {"root": root, "opera": syn_o, "dem": dem, "isce": syn_i}


@pytest.fixture(scope="module")
def loaded(area, tmp_path_factory):
    """A finished OPERA load, as the menu entries 3 and 4 expect to find it."""
    out = tmp_path_factory.mktemp("tui_menu_out") / "mintpy"
    settings, _pre = runconfig.build_settings(area["opera"].work_dir, out)
    settings["dem"] = str(area["dem"])
    assert runconfig.check_load_settings(settings) is None
    loader.load(**runconfig.load_kwargs(settings))
    return out


async def pick(pilot, app, target: Path, *, file: bool):
    """Type a path in the open picker and choose it; return when the picker has closed."""
    picker = app.screen
    assert isinstance(picker, PickerScreen) and picker.files == file
    box = picker.query_one("#picker_input", Input)
    box.focus()
    box.value = str(target)
    await pilot.press("enter")
    if file:  # Enter on a typed file selects it
        await until(pilot, lambda: app.screen is not picker)
    else:  # Enter on a typed folder opens it in the picker, Select chooses it
        await until(pilot, lambda: picker.chosen == target)
        await pilot.click("#picker_select")
        await until(pilot, lambda: app.screen is not picker)


def menu_note(app):
    return app.screen.query_one("#menu_note", Note)


async def note_shows(pilot, app, level, text):
    """The menu is the open screen and its note has the level and the text."""
    await until(
        pilot,
        lambda: (
            isinstance(app.screen, MenuScreen)
            and menu_note(app).level == level
            and text in menu_note(app).text
        ),
        message=lambda: (
            f"{menu_note(app).level}: {menu_note(app).text}"
            if isinstance(app.screen, MenuScreen)
            else type(app.screen).__name__
        ),
    )


def check_done(app) -> bool:
    """The validation screen is open and its checks have finished."""
    return isinstance(app.screen, CheckScreen) and app.screen.finished


# --------------------------------------------------------------------------------------
# the dolphin
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [art.LARGE, art.SMALL])
def test_the_dolphin_is_drawn_in_the_logo_colours_and_fits_80_columns(rows):
    text = art_text(rows)
    lines = text.plain.split("\n")
    assert max(len(line) for line in lines) <= 78
    assert len({len(line) for line in lines}) == 1
    styles = {str(span.style) for span in text.spans}
    assert styles == {"#1B6CA8", "#3FB6A8"}  # dolphin blue and ripple turquoise, nothing else
    # the dolphin is above the rings: the first drawn rows are blue, the last ones turquoise
    assert str(text.spans[0].style) == "#1B6CA8" and str(text.spans[-1].style) == "#3FB6A8"
    assert text.plain.strip() and set(text.plain) - {" ", "\n"} <= set("▘▝▀▖▌▞▛▗▚▐▜▄▙▟█")


def test_pick_art_takes_the_largest_dolphin_that_fits():
    assert pick_art(124, 40, 9) is art.LARGE
    assert pick_art(80, 24, 9) is art.SMALL
    assert pick_art(80, 12, 9) is None
    assert pick_art(40, 40, 9) is None


def test_the_start_screen_shows_the_dolphin_and_the_credits_then_any_key_opens_the_menu(area):
    async def go():
        app = started(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await until(
                pilot, lambda: isinstance(app.screen, StartScreen) and shows(app, "MIT License")
            )
            text = screen_text(app)
            for line in (
                f"Dolphin2MintPy {__version__}",
                "Write MintPy input files directly from a Dolphin InSAR run.",
                "Burak Can Kara, Amasya University",
                "https://github.com/bcankara/Dolphin2MintPy",
                "MIT License",
            ):
                assert line in text, line
            assert "█" in text  # the drawing is there
            await pilot.press("space")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))

    drive(go())


def test_the_start_screen_sets_a_timer_that_opens_the_menu_and_a_click_opens_it_too(
    area, monkeypatch
):
    timers = []
    real = StartScreen.set_timer

    def record(self, interval, callback, *args, **kwargs):
        if getattr(callback, "__name__", "") == "_leave":
            timers.append((interval, callback))
        return real(self, interval, callback, *args, **kwargs)

    monkeypatch.setattr(StartScreen, "set_timer", record)

    async def go():
        app = started(area["root"], seconds=600)  # the timer cannot fire during the test
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: isinstance(app.screen, StartScreen) and timers)
            assert [interval for interval, _ in timers] == [600]
            assert isinstance(app.screen, StartScreen)
            app.call_later(timers[0][1])  # what the timer runs, inside the app's own loop
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))
        app = started(area["root"], seconds=600)
        async with app.run_test(size=SIZE) as pilot:
            await until(
                pilot, lambda: isinstance(app.screen, StartScreen) and shows(app, "MIT License")
            )
            await pilot.click("#splash_text")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))

    drive(go())


def test_the_start_screen_fits_a_small_terminal(area):
    async def go():
        app = started(area["root"])
        async with app.run_test(size=(80, 24)) as pilot:
            await until(pilot, lambda: shows(app, "Press any key to continue", "MIT License"))
        app = started(area["root"])
        async with app.run_test(size=(60, 14)) as pilot:  # no room for the drawing
            await until(pilot, lambda: shows(app, "Press any key to continue"))

    drive(go())


def test_the_wizard_without_a_start_screen_opens_on_step_1(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.step == 1 and app.discovery is not None)
            await holds(pilot, lambda: not isinstance(app.screen, (StartScreen, MenuScreen)))
            assert app.step == 1

    drive(go())


# --------------------------------------------------------------------------------------
# the menu
# --------------------------------------------------------------------------------------
def test_the_menu_lists_the_entries_and_the_number_keys_choose(area):
    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            listing = app.screen.query_one("#menu_list", OptionList)
            assert [o.id for o in listing.options] == [m[0] for m in MENU]
            titles = (
                "New load",
                "Load from run.yaml",
                "Validate an existing output",
                "Show metadata of an output",
                "About",
                "Quit",
            )
            await until(pilot, lambda: shows(app, *titles))
            await choose_entry(pilot, app, "5", AboutScreen)
            await until(
                pilot, lambda: shows(app, "Burak Can Kara, Amasya University", "MIT License")
            )
            await pilot.press("escape")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))

    drive(go())


def test_new_load_opens_step_1_and_escape_returns_to_the_menu(area):
    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await pilot.press("1")
            await until(pilot, lambda: app.screen is app.base_screen and app.step == 1)
            await until(pilot, lambda: app.discovery is not None and app.summary_state != "reading")
            # the scan that ran behind the menu has filled the list of runs
            assert len(app.runs) == 2
            await until(pilot, lambda: app.query_one("#back").label.plain == "Menu")
            await pilot.press("escape")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))
            await pilot.press("enter")  # the first entry a second time: the wizard keeps its place
            await until(pilot, lambda: app.screen is app.base_screen)
            assert app.step == 1

    drive(go())


def test_the_menu_button_of_step_1_opens_the_menu(area):
    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await pilot.press("1")
            await until(pilot, lambda: app.screen is app.base_screen)
            await until(pilot, lambda: app.query_one("#back").region.height > 0)
            await pilot.click("#back")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))

    drive(go())


def test_q_and_ctrl_c_leave_from_the_menu(area):
    async def go(key):
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await pilot.press(key)
            await until(pilot, lambda: app.return_code is not None)
        return app.return_code

    assert drive(go("q")) == 0
    assert drive(go("ctrl+c")) == 130


def test_quit_entry_leaves(area):
    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await pilot.press("up")  # wraps to the last entry
            await until(pilot, lambda: app.screen.query_one("#menu_list").highlighted == 5)
            await pilot.press("enter")
            await until(pilot, lambda: app.return_code is not None)
        return app.return_code

    assert drive(go()) == 0


# --------------------------------------------------------------------------------------
# load from a run file
# --------------------------------------------------------------------------------------
def make_run_file(path: Path, work_dir, out, **extra) -> Path:
    settings, pre = runconfig.build_settings(work_dir, out)
    settings.update(extra)
    runconfig.write_run_file(path, settings, detected=pre)
    return path


def test_a_run_file_fills_all_steps_and_the_run_works_for_opera(area, tmp_path):
    out = tmp_path / "from_file"
    runfile = make_run_file(
        tmp_path / "run.yaml",
        area["opera"].work_dir,
        out,
        dem=str(area["dem"]),
        dem_datum="ellipsoid",
    )

    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "2")
            await pick(pilot, app, runfile, file=True)
            await until(pilot, lambda: app.step == 5, timeout=60)
            assert app.screen is app.base_screen
            summary = dict(app.summary_rows)
            assert summary["Input type"] == "opera"
            assert summary["Output directory"] == str(out)
            assert summary["DEM datum"] == "ellipsoid"
            assert summary["DEM raster"] == str(area["dem"])
            await until(pilot, lambda: app.query_one("#btn_run").region.height > 0)
            await pilot.click("#btn_run")
            await until(pilot, lambda: app.phase in ("done", "failed"), timeout=120)
            assert app.phase == "done", app.result_message
            assert (out / "inputs" / "ifgramStack.h5").is_file()

    drive(go())
    assert "ellipsoid" in (out / "metadata_manifest.json").read_text()


def test_a_run_file_of_an_isce2_run_carries_its_options(area, tmp_path):
    out = tmp_path / "isce_from_file"
    runfile = make_run_file(
        tmp_path / "run_isce.yaml",
        area["isce"].work_dir,
        out,
        zeroed="ignore",
        ncorrlooks=7.0,
    )

    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "2")
            await pick(pilot, app, runfile, file=True)
            await until(pilot, lambda: app.step == 5, timeout=60)
            summary = dict(app.summary_rows)
            assert summary["Input type"] == "isce2"
            assert app.zeroed == "ignore" and app._settings()["ncorrlooks"] == 7.0
            assert summary["Output directory"] == str(out)

    drive(go())


def test_an_invalid_run_file_is_reported_on_the_menu(area, tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("source: opera\nno_such_key: 1\n", encoding="utf-8")

    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "2")
            await pick(pilot, app, bad, file=True)
            await note_shows(pilot, app, "error", "no_such_key")

    drive(go())


def test_a_run_file_that_names_no_run_stops_on_step_1(area, tmp_path):
    runfile = tmp_path / "missing_run.yaml"
    runfile.write_text(f"dolphin_dir: {tmp_path / 'missing'}\nsource: opera\n", encoding="utf-8")

    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "2")
            await pick(pilot, app, runfile, file=True)
            await until(
                pilot,
                lambda: (
                    app.screen is app.base_screen
                    and app.step == 1
                    and "no existing Dolphin folder" in app.nav_message
                ),
                message=lambda: f"nav_message: {app.nav_message!r}",
            )

    drive(go())


def test_escape_in_the_picker_keeps_the_menu(area):
    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "2")
            await pilot.press("escape")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))

    drive(go())


# --------------------------------------------------------------------------------------
# validate and metadata of an existing output
# --------------------------------------------------------------------------------------
def test_output_helpers(loaded, area, tmp_path):
    assert output_problem(loaded) is None
    assert "not a folder" in output_problem(tmp_path / "nothing")
    assert "no inputs/" in output_problem(tmp_path)
    assert dolphin_dir_of(loaded) == area["opera"].work_dir.resolve()
    assert dolphin_dir_of(tmp_path) is None


def test_validate_an_existing_output_shows_the_checks(area, loaded):
    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "3")
            await pick(pilot, app, loaded, file=False)
            await until(pilot, lambda: check_done(app), timeout=120)
            screen = app.screen
            assert screen.error is None and screen.report["summary"]["status"] == "PASS"
            table = screen.query_one("#check_results", DataTable)
            assert table.row_count > 5
            await until(pilot, lambda: shows(app, "Validation: PASS", "Finished"))
            assert app.phase == "idle" and app.status == 0
            await pilot.press("h")
            await until(pilot, lambda: (loaded / "validation_report.html").is_file())
            await pilot.press("escape")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))

    drive(go())
    (loaded / "validation_report.html").unlink(missing_ok=True)


def test_validate_reports_a_fail_and_sets_the_exit_status(area, loaded, tmp_path):
    from unittest.mock import patch

    from dolphin2mintpy import validate as validate_mod

    real = validate_mod.validate

    def failing(*a, **k):
        report = real(*a, **k)
        report["summary"]["status"] = "FAIL"
        report["summary"]["exit_code"] = 1
        report["summary"]["n_fail"] = 1
        return report

    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            with patch.object(validate_mod, "validate", failing):
                await open_menu(pilot, app)
                await choose_entry(pilot, app, "3")
                await pick(pilot, app, loaded, file=False)
                await until(pilot, lambda: check_done(app), timeout=120)
            assert app.status == 1
            await until(pilot, lambda: shows(app, "Validation: FAIL"))
            await pilot.press("escape")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))
            await pilot.press("q")
            await until(pilot, lambda: app.return_code is not None)
        return app.return_code

    assert drive(go()) == 1


def test_validate_asks_for_the_dolphin_folder_when_the_manifest_has_none(area, loaded, tmp_path):
    import json
    import shutil

    copy = tmp_path / "moved_output"
    shutil.copytree(loaded, copy)
    manifest = copy / "metadata_manifest.json"
    data = json.loads(manifest.read_text())
    data["fields"]["DOLPHIN_WORK_DIR"]["value"] = str(tmp_path / "missing_dolphin")
    manifest.write_text(json.dumps(data))

    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "3")
            await pick(pilot, app, copy, file=False)
            # the Dolphin folder is asked for in a second picker
            await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            await pick(pilot, app, area["opera"].work_dir, file=False)
            await until(pilot, lambda: check_done(app), timeout=120)
            assert app.screen.error is None

    drive(go())


def test_validate_and_metadata_refuse_a_folder_that_is_no_output(area, tmp_path):
    async def go(key):
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, key)
            await pick(pilot, app, tmp_path, file=False)
            await note_shows(pilot, app, "error", "no inputs/")

    drive(go("3"))
    drive(go("4"))


def test_metadata_shows_the_manifest_with_fallback_fields_first(area, loaded):
    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "4")
            await pick(pilot, app, loaded, file=False)
            await until(
                pilot,
                lambda: isinstance(app.screen, ManifestScreen) and app.screen.row_count > 10,
            )
            table = app.screen.query_one("#manifest", DataTable)
            await until(pilot, lambda: table.row_count == app.screen.row_count)
            await until(pilot, lambda: shows(app, "Field", "Source", "fields."))
            first = [str(c) for c in table.get_row_at(0)]
            assert first[2] != ""
            await pilot.press("escape")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))

    drive(go())


def test_quitting_during_a_validation_asks_first(area, loaded):
    import threading
    from unittest.mock import patch

    from dolphin2mintpy import validate as validate_mod
    from dolphin2mintpy.tui.screens import ConfirmScreen

    release = threading.Event()
    real = validate_mod.validate

    def slow(*a, **k):
        release.wait(60)
        return real(*a, **k)

    async def go():
        app = started(area["root"], seconds=0)
        async with app.run_test(size=SIZE) as pilot:
            with patch.object(validate_mod, "validate", slow):
                await open_menu(pilot, app)
                await choose_entry(pilot, app, "3")
                await pick(pilot, app, loaded, file=False)
                await until(pilot, lambda: isinstance(app.screen, CheckScreen))
                await until(pilot, lambda: app.phase == "running")
                await pilot.press("q")
                await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
                await pilot.press("escape")  # keep running
                await until(pilot, lambda: isinstance(app.screen, CheckScreen))
                release.set()
                await until(pilot, lambda: check_done(app), timeout=120)
            assert app.phase == "idle"

    try:
        drive(go())
    finally:
        release.set()
