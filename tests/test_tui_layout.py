"""Layout of the full-screen interface at the SSH default size (80x24) and at 124x40.

The folders that exist stay visible, the steps stay readable and the colours of the logo are
used. These tests measure what the pilot lays out, not only what the widgets hold: a widget that
is pushed off the screen or squeezed to nothing fails them.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
import synth
from tui_helpers import (
    choose_entry,
    click,
    flush,
    holds,
    open_menu,
    screen_text,
    until,
)

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")
pytest.importorskip("textual")

from test_tui import (  # noqa: E402
    area,  # noqa: F401  (fixture)
    choose_run,
    drive,
    fake_load_result,
    prepare,
    settle,
    to_step,
)
from textual.widgets import DataTable, Input, OptionList, Static  # noqa: E402

from dolphin2mintpy.tui import art  # noqa: E402
from dolphin2mintpy.tui.app import Dolphin2MintPyApp  # noqa: E402
from dolphin2mintpy.tui.screens import ConfirmScreen, PickerScreen  # noqa: E402
from dolphin2mintpy.tui.start import MenuScreen, text_rows  # noqa: E402
from dolphin2mintpy.tui.widgets import Note, RunTree  # noqa: E402

SMALL = (80, 24)
BIG = (124, 40)
BOTH = pytest.mark.parametrize("size", [SMALL, BIG], ids=["80x24", "124x40"])


def inside(widget, screen) -> bool:
    """The widget has a size and lies wholly within the screen."""
    region, size = widget.region, screen.size
    return (
        region.width > 0
        and region.height > 0
        and region.x >= 0
        and region.y >= 0
        and region.right <= size.width
        and region.bottom <= size.height
    )


def many_checks_report(count: int = 12) -> dict:
    checks = [
        {"name": f"check.number_{i}", "status": "PASS", "detail": "", "measured": None}
        for i in range(count)
    ]
    return {
        "summary": {
            "status": "PASS",
            "exit_code": 0,
            "n_pass": count,
            "n_warn": 0,
            "n_fail": 0,
            "n_info": 0,
        },
        "checks": checks,
    }


# --------------------------------------------------------------------------------------
# step 1: the folder tree is always visible
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(("size", "rows"), [(SMALL, 6), (BIG, 15)], ids=["80x24", "124x40"])
def test_the_folder_tree_of_step_1_is_tall_enough(area, size, rows):  # noqa: F811
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=size) as pilot:
            await settle(pilot, app)
            tree = app.query_one("#tree", RunTree)
            await until(
                pilot,
                lambda: (
                    tree.region.height >= rows
                    and inside(tree, app.screen)
                    and inside(app.query_one("#parent"), app.screen)
                    and inside(app.query_one("#next"), app.screen)
                ),
                message=lambda: str(tree.region),
            )
            assert tree.region.height >= rows, tree.region
            assert inside(tree, app.screen)
            assert inside(app.query_one("#parent"), app.screen)
            assert inside(app.query_one("#next"), app.screen)
            # the folders of the opened area are listed in it
            tree.root.expand()
            await until(pilot, lambda: len(tree.root.children) >= 3)
            names = {Path(c.data.path).name for c in tree.root.children if c.data}
            assert {"notes", "valley_opera", "delta_isce2"} <= names

    drive(go())


def test_the_runs_found_are_one_tab_away_and_counted(area):  # noqa: F811
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SMALL) as pilot:
            await settle(pilot, app)
            assert app.query_one("#step1_tabs").active == "tab_tree"
            label = str(app.query_one("#step1_tabs").get_tab("tab_runs").label)
            assert "Runs found (2)" in label
            app.query_one("#step1_tabs").active = "tab_runs"
            listing = app.query_one("#runs_list", OptionList)
            await until(pilot, lambda: listing.option_count == 2 and listing.region.height >= 6)

    drive(go())


def test_step_1_names_the_tree_root_and_the_folder_box_matches_the_selection(area):  # noqa: F811
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SMALL) as pilot:
            await settle(pilot, app)
            assert app.folder_head.startswith("Folder   tree: ")
            assert app.folder_head.endswith(area["root"].name)  # the end of the path is shown
            await choose_run(pilot, app, area["opera"].work_dir)
            box = app.query_one("#dir_input", Input)
            assert box.value == str(area["opera"].work_dir)
            assert box.tooltip == str(area["opera"].work_dir)  # the full path, never cut
            # the name of the selected folder leads the summary, its full path follows
            assert app.cand == area["opera"].work_dir
            words = screen_text(app)
            assert "Selected folder" in words and str(area["opera"].work_dir.name) in words

    drive(go())


# --------------------------------------------------------------------------------------
# the picker
# --------------------------------------------------------------------------------------
@BOTH
def test_the_picker_shows_the_parent_button_and_has_no_gap(area, size):  # noqa: F811
    async def go():
        app = Dolphin2MintPyApp(area["root"], show_start=True, splash_seconds=600)
        async with app.run_test(size=size) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "3")  # validate: a MintPy output folder is asked for
            screen = app.screen
            row = screen.query_one("#picker_row")
            parent = screen.query_one("#picker_parent")
            tree = screen.query_one("#picker_tree")
            await until(
                pilot,
                lambda: (
                    row.region.height == 3
                    and inside(parent, screen)
                    and inside(screen.query_one("#picker_select"), screen)
                    and screen.query_one("#picker_input").region.width > 20
                    and tree.region.height >= 6
                ),
                message=lambda: f"row {row.region}, tree {tree.region}",
            )
            assert row.region.height == 3
            assert inside(parent, screen), parent.region
            assert inside(screen.query_one("#picker_select"), screen)
            assert screen.query_one("#picker_input").region.width > 20
            assert tree.region.y - row.region.bottom <= 1  # no empty gap under the input row
            assert tree.region.height >= 6
            # the Parent button works
            before = screen.root
            await click(pilot, app, "#picker_parent")
            await until(pilot, lambda: screen.root == before.parent)

    drive(go())


def test_the_picker_labels_mintpy_outputs_and_dolphin_runs(area, tmp_path):  # noqa: F811
    (tmp_path / "an_output" / "inputs").mkdir(parents=True)
    (tmp_path / "a_run").mkdir()
    (tmp_path / "a_run" / "dolphin_config.yaml").write_text("x: 1\n")
    (tmp_path / "plain").mkdir()

    async def labels(app, pilot):
        tree = app.screen.query_one("#picker_tree", RunTree)
        tree.root.expand()
        await until(pilot, lambda: len(tree.root.children) >= 3)
        from rich.style import Style

        return {
            Path(c.data.path).name: tree.render_label(c, Style(), Style()).plain
            for c in tree.root.children
            if c.data
        }

    async def go():
        app = Dolphin2MintPyApp(tmp_path, show_start=True, splash_seconds=600)
        async with app.run_test(size=SMALL) as pilot:
            await open_menu(pilot, app)
            await choose_entry(pilot, app, "3")  # Validate: MintPy output folders
            assert app.screen.tag == "mintpy"
            shown = await labels(app, pilot)
            assert "MintPy output" in shown["an_output"]
            assert "MintPy output" not in shown["plain"] + shown["a_run"]
            assert "MintPy output" in str(app.screen.query_one("#picker_hint").render())
            await pilot.press("escape")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))
            await choose_entry(pilot, app, "4")  # Metadata: MintPy output folders too
            assert app.screen.tag == "mintpy"
            await pilot.press("escape")
            await until(pilot, lambda: isinstance(app.screen, MenuScreen))
            await choose_entry(pilot, app, "2")  # a run file: files, no folder tags
            assert app.screen.files and app.screen.tag is None

    drive(go())


def test_the_dolphin_run_picker_of_the_validate_flow_marks_dolphin_runs(area, tmp_path):  # noqa: F811
    out = tmp_path / "area_out"
    (out / "inputs").mkdir(parents=True)
    (out / "metadata_manifest.json").write_text("{}")

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SMALL) as pilot:
            await settle(pilot, app)
            picker = PickerScreen(
                "Select the Dolphin run folder of this output", str(area["root"]), tag="dolphin"
            )
            app.call_later(app.push_screen, picker)  # from inside the app's own loop
            await until(pilot, lambda: app.screen is picker and picker.query("#picker_tree"))
            tree = app.screen.query_one("#picker_tree", RunTree)
            assert tree.tag == "dolphin"
            await until(pilot, lambda: tree.tagged(area["opera"].work_dir))
            assert not tree.tagged(out)

    drive(go())


# --------------------------------------------------------------------------------------
# step 5: the results table keeps its rows
# --------------------------------------------------------------------------------------
@BOTH
def test_step_5_results_show_at_least_three_rows_and_the_next_step_has_a_tab(area, size, tmp_path):  # noqa: F811
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=size) as pilot:
            # a long output path (as under macOS's temporary directory) wraps the command
            long_out = tmp_path / ("a_long_output_directory_name_" * 3) / "mintpy_out"
            await prepare(pilot, app, area["opera"].work_dir, long_out)
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()),
                patch("dolphin2mintpy.validate.validate", return_value=many_checks_report()),
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            assert app.phase == "done", app.result_message
            table = app.query_one("#results", DataTable)
            await until(
                pilot,
                lambda: (
                    app.query_one("#tabs").active == "tab_results"
                    and table.row_count == 12
                    and table.region.height > 0
                ),
            )
            await flush(pilot)
            assert app.query_one("#tabs").active == "tab_results"
            visible_rows = table.region.height - 2 - 1  # the frame and the header line
            assert visible_rows >= 3, table.region
            assert table.row_count == 12
            assert table.max_scroll_x == 0  # nothing is cut off at the side
            # the MintPy command lives in its own tab, with its buttons
            app.query_one("#tabs").active = "tab_next"
            await until(
                pilot,
                lambda: (
                    inside(app.query_one("#next_scroll"), app.screen)
                    and "smallbaselineApp.py" in str(app.query_one("#next_cmd", Static).render())
                    and inside(app.query_one("#btn_html"), app.screen)
                    and inside(app.query_one("#btn_copy"), app.screen)
                ),
            )

    drive(go())


def test_the_detail_of_a_check_wraps_under_its_name(area, tmp_path):  # noqa: F811
    report = many_checks_report(3)
    report["checks"][1].update(status="WARN", detail="a long detail " * 12)

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SMALL) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, tmp_path / "mp")
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()),
                patch("dolphin2mintpy.validate.validate", return_value=report),
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            table = app.query_one("#results", DataTable)
            await until(pilot, lambda: table.row_count == 3 and table.region.height > 0)
            await flush(pilot)
            cell = table.get_row_at(
                app.result_rows.index(("check.number_1", "WARN", "a long detail " * 12))
            )[1]
            assert "a long detail" in cell.plain  # whole text kept, no ellipsis
            assert "..." not in cell.plain
            assert table.max_scroll_x == 0

    drive(go())


def test_after_a_finished_run_the_big_button_leaves_instead_of_running_again(area, tmp_path):  # noqa: F811
    async def go(show_start):
        app = Dolphin2MintPyApp(area["root"], show_start=show_start, splash_seconds=600)
        async with app.run_test(size=SMALL) as pilot:
            if show_start:
                await open_menu(pilot, app)
                await pilot.press("1")
                await until(pilot, lambda: app.screen is app.base_screen)
            await prepare(pilot, app, area["opera"].work_dir, tmp_path / f"mp{show_start}")
            button = app.query_one("#btn_run")
            assert str(button.label) == "Run load + validate"
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()) as load,
                patch("dolphin2mintpy.validate.validate", return_value=many_checks_report(3)),
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase in ("done", "failed"))
                finished = "Back to menu" if show_start else "Open results"
                await until(pilot, lambda: str(button.label) == finished)
                await click(pilot, app, "#btn_run")
                await holds(pilot, lambda: load.call_count == 1)  # it does not run again
            if show_start:
                await until(pilot, lambda: isinstance(app.screen, MenuScreen))

    drive(go(False))
    drive(go(True))


# --------------------------------------------------------------------------------------
# missing side data, and quitting
# --------------------------------------------------------------------------------------
def test_missing_side_data_says_what_the_run_expected(tmp_path):
    syn, op = synth.build_geo_case(tmp_path / "moved")
    shutil.rmtree(op.cslc_dir)  # the CSLC files the run read are missing
    expected = str(op.cslc_dir)

    async def go():
        app = Dolphin2MintPyApp(tmp_path)
        async with app.run_test(size=SMALL) as pilot:
            await choose_run(pilot, app, syn.work_dir)
            assert app.cand_pre["expected"]["cslc_dir"] == expected
            await to_step(pilot, app, 2)
            note = app.query_one("#st_cslc_dir", Note)
            await until(
                pilot,
                lambda: (
                    note.level == "error"
                    and "does not exist" in note.text
                    and "Browse" in note.text
                    and "Browse" in app.query_one("#st_dem", Note).text
                    and app.query_one("#next").disabled
                    and "CSLC-S1 directory" in app.nav_message
                    and "Browse" in app.nav_message
                ),
                message=lambda: f"{note.level}: {note.text!r}; {app.nav_message!r}",
            )
            assert note.level == "error"
            assert "does not exist" in note.text and "Browse" in note.text
            assert op.cslc_dir.name in note.text  # the path the run used
            assert "Browse" in app.query_one("#st_dem", Note).text
            assert app.query_one("#next").disabled
            assert "CSLC-S1 directory" in app.nav_message and "Browse" in app.nav_message

    drive(go())


def test_q_asks_when_a_step_holds_entries_and_stay_keeps_them(area):  # noqa: F811
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SMALL) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 3)
            app.query_one("#out_input", Input).value = "/somewhere/else"
            app.set_focus(None)  # not in a text box: q is a command here
            await flush(pilot)
            await pilot.press("q")
            await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            await pilot.press("q")  # a second q does not stack another question
            await holds(pilot, lambda: len(app.screen_stack) == 2)
            await click(pilot, app, "#confirm_no")  # Stay
            await until(pilot, lambda: not isinstance(app.screen, ConfirmScreen))
            await holds(
                pilot,
                lambda: (
                    app.return_code is None
                    and app.step == 3
                    and app._input("out_input") == "/somewhere/else"
                ),
            )
            app.set_focus(None)  # focus returns to the text box after the question
            await flush(pilot)
            await pilot.press("q")
            await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            await click(pilot, app, "#confirm_yes")
            await until(pilot, lambda: app.return_code is not None)
        assert app.return_code == 0

    drive(go())


def test_q_on_step_1_alone_leaves_at_once(area):  # noqa: F811
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SMALL) as pilot:
            await settle(pilot, app)
            app.query_one("#tree").focus()
            await until(pilot, lambda: app.query_one("#tree").has_focus)
            await pilot.press("q")
            await until(pilot, lambda: app.return_code is not None)
        return app.return_code

    assert drive(go()) == 0


# --------------------------------------------------------------------------------------
# the dolphin
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [art.SMALL, art.TINY], ids=["small", "tiny"])
def test_the_rings_of_the_small_dolphins_read_as_concentric_rings(rows):
    """The centre column crosses the rings: outer ring, inner ring, inner ring, outer ring."""
    ring_rows = [r for r in rows if "T" in r]
    middle = len(rows[0]) // 2
    column = "".join(r[middle] for r in ring_rows)
    runs = [part for part in column.replace("B", ".").split(".") if part]
    assert len(runs) >= 4, column
    # every ring row has ring pixels on both sides of the centre (a closed outline)
    for r in ring_rows:
        assert "T" in r[:middle] and "T" in r[middle:], r


def test_the_menu_shows_the_dolphin_at_80x24_and_a_title_line_when_short(area):  # noqa: F811
    async def go(size, expected):
        app = Dolphin2MintPyApp(area["root"], show_start=True, splash_seconds=600)
        async with app.run_test(size=size) as pilot:
            await open_menu(pilot, app)
            box = app.screen.query_one("#menu_art")
            options = app.screen.query_one("#menu_list")
            await until(
                pilot,
                lambda: inside(options, app.screen) and expected(box.display, box.region.height),
                message=lambda: f"art display={box.display} height={box.region.height}",
            )

    # compact dolphin, menu complete
    drive(go(SMALL, lambda shown, h: (shown, h) == (True, text_rows(art.TINY))))
    drive(go(BIG, lambda shown, h: (shown, h) == (True, text_rows(art.SMALL))))
    # no room for a dolphin: one coloured line, then nothing
    drive(go((80, 13), lambda shown, h: (shown, h) == (True, 1)))
    drive(go((80, 12), lambda shown, h: shown is False))
