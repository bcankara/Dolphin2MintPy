"""Full-screen interface: Textual's pilot drives every step on the synthetic Dolphin runs."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
import synth
from tui_helpers import click, flush, holds, until

pytest.importorskip("rasterio")
pytest.importorskip("mintpy")
pytest.importorskip("textual")

from textual.widgets import DataTable, Input, OptionList, Select  # noqa: E402

from dolphin2mintpy import runconfig  # noqa: E402
from dolphin2mintpy.tui import run_tui  # noqa: E402
from dolphin2mintpy.tui.app import Dolphin2MintPyApp  # noqa: E402
from dolphin2mintpy.tui.discover import find_runs, is_dolphin_run  # noqa: E402
from dolphin2mintpy.tui.screens import ConfirmScreen, PickerScreen  # noqa: E402
from dolphin2mintpy.tui.widgets import Note, RunTree  # noqa: E402

SIZE = (124, 40)


def drive(coro):
    return asyncio.run(coro)


async def settle(pilot, app):
    """The scan of the runs is done and the selected folder has been read."""
    await until(pilot, lambda: app.discovery is not None and app.summary_state != "reading")
    await flush(pilot)


async def choose_run(pilot, app, run_dir):
    await settle(pilot, app)
    index = [str(r) for r in app.runs].index(str(run_dir))
    app.query_one("#step1_tabs").active = "tab_runs"
    listing = app.query_one("#runs_list", OptionList)
    await until(pilot, lambda: listing.region.height > 0)
    listing.focus()
    await until(pilot, lambda: listing.has_focus)
    listing.highlighted = index
    await pilot.press("enter")
    await until(pilot, lambda: app.cand == Path(run_dir) and app.summary_state == "run")
    await until(pilot, lambda: not app.query_one("#next").disabled, message=lambda: app.nav_message)
    await flush(pilot)


async def to_step(pilot, app, n):
    while app.step < n:
        before = app.step
        await until(
            pilot,
            lambda: not app.query_one("#next").disabled,
            message=lambda: f"Next stays disabled on step {before}: {app.nav_message}",
        )
        for attempt in range(3):  # a click that lands while the step is redrawing does nothing
            await flush(pilot)
            await click(pilot, app, "#next")
            try:
                await until(pilot, lambda: app.step == before + 1, timeout=10)
                break
            except AssertionError:
                if attempt == 2:
                    raise AssertionError(f"could not leave step {before}: {app.nav_message}")


def text_of(app, widget_id):
    return app.query_one(widget_id, Note).text


@pytest.fixture(scope="module")
def area(tmp_path_factory):
    """One folder with an OPERA run and an ISCE2 run, as a user would have them."""
    root = tmp_path_factory.mktemp("tui_area")
    (root / "notes").mkdir()
    syn_o, op = synth.build_geo_case(root / "valley_opera")
    dem, _ = synth.write_dem(root / "valley_opera" / "dem.tif", op)
    syn_i, isce = synth.build_radar_case(root / "delta_isce2")
    return {"root": root, "opera": syn_o, "op": op, "dem": dem, "isce": syn_i, "isce_in": isce}


# --------------------------------------------------------------------------------------
# discovery of Dolphin runs
# --------------------------------------------------------------------------------------
def make_run(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "dolphin_config.yaml").write_text("x: 1\n")
    return path


def test_find_runs_depth_and_order(tmp_path):
    a = make_run(tmp_path / "a")
    b = make_run(tmp_path / "x" / "y" / "b")  # depth 3
    make_run(tmp_path / "x" / "y" / "z" / "too_deep")  # depth 4
    found = find_runs(tmp_path, max_depth=3)
    assert found.runs == [a, b]  # shallow runs first
    assert not found.stopped_early and found.folders_seen > 3


def test_find_runs_includes_the_root_and_does_not_enter_a_run(tmp_path):
    root = make_run(tmp_path / "run")
    make_run(root / "nested")
    assert find_runs(root).runs == [root]


def test_find_runs_skips_hidden_and_known_large_folders(tmp_path):
    make_run(tmp_path / ".hidden" / "run")
    make_run(tmp_path / "node_modules" / "run")
    visible = make_run(tmp_path / "visible")
    assert find_runs(tmp_path).runs == [visible]


def test_find_runs_gives_up_on_a_folder_with_too_many_entries(tmp_path):
    big = tmp_path / "big"
    big.mkdir()
    for i in range(6):
        (big / f"f{i}").mkdir()
    make_run(big / "f0" / "run")
    ok = make_run(tmp_path / "ok")
    found = find_runs(tmp_path, max_entries=5)
    assert found.runs == [ok] and found.skipped_large == 1


def test_find_runs_stops_at_the_time_limit(tmp_path):
    for name in "abcde":
        make_run(tmp_path / name)
    ticks = iter(range(100))
    found = find_runs(tmp_path, time_limit=2.5, clock=lambda: next(ticks))
    assert found.stopped_early and len(found.runs) < 5


def test_is_dolphin_run(tmp_path):
    assert not is_dolphin_run(tmp_path)
    assert is_dolphin_run(make_run(tmp_path / "r"))
    assert not is_dolphin_run(tmp_path / "missing")


# --------------------------------------------------------------------------------------
# step 1
# --------------------------------------------------------------------------------------
def test_step_1_lists_runs_tags_the_tree_and_shows_the_summary(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot, app)
            assert [str(r.relative_to(area["root"])) for r in app.runs] == [
                "delta_isce2/dolphin",
                "valley_opera/dolphin",
            ]
            assert app.query_one("#runs_list", OptionList).option_count == 2
            assert "2 found" in text_of(app, "#scan_note")
            # the folder opened first is not a run: a clear message, Next is blocked
            assert app.summary_state == "not_run"
            assert app.query_one("#next").disabled
            assert "dolphin_config.yaml" in app.nav_message

            await choose_run(pilot, app, area["opera"].work_dir)
            assert app.summary_state == "run"
            rows = dict(app.cand_pre["rows"])
            assert app.cand_pre["source"] == "opera"
            assert rows["Pairs"] == str(len(area["opera"].date12))
            assert "Strides (y, x)" in rows and "Grid (L x W)" in rows and "Dates" in rows
            assert app.source == "opera"  # the detected input type is preselected
            assert not app.query_one("#next").disabled

            tree = app.query_one("#tree", RunTree)
            assert tree.tagged(area["opera"].work_dir) and not tree.tagged(area["root"])

    drive(go())


def test_the_tree_label_of_a_run_carries_the_tag(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"] / "valley_opera")
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot, app)
            tree = app.query_one("#tree", RunTree)
            tree.root.expand()
            await until(pilot, lambda: any(c.data for c in tree.root.children))
            labels = {
                Path(c.data.path).name: tree.render_label(c, *_styles()).plain
                for c in tree.root.children
                if c.data
            }
            assert "Dolphin run" in labels["dolphin"]
            assert "Dolphin run" not in labels["cslc"]

    drive(go())


def _styles():
    from rich.style import Style

    return Style(), Style()


def test_typing_a_path_and_the_parent_button_move_the_tree(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot, app)
            field = app.query_one("#dir_input", Input)
            field.focus()
            field.value = str(area["root"] / "valley_opera")
            await pilot.press("enter")
            tree = app.query_one("#tree", RunTree)
            await until(
                pilot,
                lambda: (
                    Path(tree.path) == area["root"] / "valley_opera"
                    and [r.name for r in app.runs] == ["dolphin"]
                ),
            )
            await settle(pilot, app)
            await click(pilot, app, "#parent")
            await until(
                pilot,
                lambda: (
                    Path(app.query_one("#tree", RunTree).path) == area["root"]
                    and len(app.runs) == 2
                ),
            )

    drive(go())


def test_not_a_dolphin_run_and_a_missing_folder(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(tmp_path)
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot, app)
            assert app.summary_state == "not_run" and app.runs == []
            assert "None found" in text_of(app, "#scan_note")
            field = app.query_one("#dir_input", Input)
            field.value = str(tmp_path / "missing")
            await until(
                pilot, lambda: app.summary_state == "not_dir" and app.query_one("#next").disabled
            )

    drive(go())


# --------------------------------------------------------------------------------------
# steps 2 to 4
# --------------------------------------------------------------------------------------
def test_step_2_prefills_opera_fields_and_marks_each_one(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 2)
            names = ("cslc_dir", "static", "dem")
            await until(
                pilot,
                lambda: all(app.query_one(f"#st_{name}", Note).level == "ok" for name in names),
                message=lambda: str([app.query_one(f"#st_{name}", Note).text for name in names]),
            )
            assert app._input("in_cslc_dir") == str(area["op"].cslc_dir)
            assert app._input("in_static") == str(area["op"].static_file)
            assert app._input("in_dem") == str(area["dem"])  # the one raster next to the run
            for name in names:
                note = app.query_one(f"#st_{name}", Note)
                assert note.level == "ok", (name, note.text)
            # a wrong path is red and blocks Next; a right one turns green again
            app.query_one("#in_cslc_dir", Input).value = str(tmp_path / "nope")
            note = app.query_one("#st_cslc_dir", Note)
            await until(
                pilot,
                lambda: (
                    (note.level, note.text) == ("error", "Directory not found")
                    and app.query_one("#next").disabled
                ),
            )
            app.query_one("#in_cslc_dir", Input).value = str(area["op"].cslc_dir)
            await until(pilot, lambda: note.level == "ok" and not app.query_one("#next").disabled)

    drive(go())


def test_step_2_isce2_fields_follow_the_stack_directory(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        isce = area["isce_in"]
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["isce"].work_dir)
            assert app.source == "isce2"
            await to_step(pilot, app, 2)
            assert app._input("in_isce_dir") == str(isce.isce_dir)
            assert app._input("in_geom_dir") == str(isce.geom_dir)
            assert app._input("in_baseline_dir") == str(isce.baseline_dir)
            assert app.query_one("#st_meta_file", Note).level in ("ok", "info")
            # the user's own value is not overwritten when the stack directory changes
            app.query_one("#in_geom_dir", Input).value = str(tmp_path)
            await flush(pilot)
            app.query_one("#in_isce_dir", Input).value = str(isce.isce_dir)
            await holds(pilot, lambda: app._input("in_geom_dir") == str(tmp_path))

    drive(go())


def test_browse_opens_a_picker_and_fills_the_field(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 2)
            app.query_one("#in_dem", Input).value = ""
            await until(pilot, lambda: app.query_one("#st_dem", Note).level == "error")
            await click(pilot, app, "#br_dem")
            await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            assert app.screen.files
            box = app.screen.query_one("#picker_input", Input)
            box.focus()
            box.value = str(area["dem"])
            await pilot.press("enter")
            await until(pilot, lambda: not isinstance(app.screen, PickerScreen))
            await until(
                pilot,
                lambda: (
                    app._input("in_dem") == str(area["dem"])
                    and app.query_one("#st_dem", Note).level == "ok"
                ),
            )

    drive(go())


def test_folder_picker_selects_a_folder_or_cancels(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 3)
            target = tmp_path / "chosen"
            target.mkdir()
            await click(pilot, app, "#br_out")
            await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            picker = app.screen
            assert not picker.files
            box = picker.query_one("#picker_input", Input)
            box.focus()
            box.value = str(target)
            await pilot.press("enter")  # opens the folder in the picker
            await until(pilot, lambda: picker.chosen == target)
            await click(pilot, app, "#picker_select")
            await until(pilot, lambda: not isinstance(app.screen, PickerScreen))
            await until(pilot, lambda: app._input("out_input") == str(target))
            # Escape leaves the picker without changing anything
            await click(pilot, app, "#br_out")
            await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            await pilot.press("escape")
            await until(pilot, lambda: not isinstance(app.screen, PickerScreen))
            await holds(pilot, lambda: app._input("out_input") == str(target))

    drive(go())


def test_step_3_rejects_an_output_inside_an_input_and_warns_about_existing_outputs(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 3)
            assert app._input("out_input") == str(area["root"] / "valley_opera" / "mintpy")
            field = app.query_one("#out_input", Input)
            field.value = str(area["opera"].work_dir / "out")
            note = app.query_one("#out_note", Note)
            await until(
                pilot,
                lambda: (
                    note.level == "error"
                    and "inside the --dolphin-dir input" in note.text
                    and app.query_one("#next").disabled
                ),
            )
            field.value = ""
            await until(pilot, lambda: note.text == "Enter an output directory")
            existing = tmp_path / "existing_output"
            (existing / "inputs").mkdir(parents=True)
            (existing / "inputs" / "ifgramStack.h5").write_bytes(b"")
            field.value = str(existing)
            await until(pilot, lambda: note.level == "warn" and "ifgramStack.h5" in note.text)
            assert app.query_one("#overwrite_row").display
            assert not app.query_one("#next").disabled

    drive(go())


def test_step_4_checks_the_number_and_the_offset(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["isce"].work_dir)
            await to_step(pilot, app, 4)
            assert app.query_one("#grp_opts_isce2").display
            assert not app.query_one("#grp_opts_opera").display
            for text, ok in (
                ("-2", False),
                ("abc", False),
                ("0", False),
                ("6.5", True),
                ("", True),
            ):
                app.query_one("#ncorr", Input).value = text
                await flush(pilot)
                await until(
                    pilot, lambda: app.query_one("#next").disabled is (not ok), message=repr(text)
                )
            app.query_one("#ncorr", Input).value = ""
            app.query_one("#offset", Input).value = "9;6"
            await until(
                pilot,
                lambda: (
                    app.query_one("#offset_note", Note).level == "error"
                    and app.query_one("#next").disabled
                ),
            )
            app.query_one("#offset", Input).value = "9,6"
            await until(pilot, lambda: not app.query_one("#next").disabled)

    drive(go())


def test_step_4_shows_the_opera_options_only_for_opera(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 4)
            assert app.query_one("#grp_opts_opera").display
            assert not app.query_one("#grp_opts_isce2").display

    drive(go())


def test_going_back_keeps_the_answers(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 3)
            app.query_one("#out_input", Input).value = "/somewhere/else"
            await pilot.press("escape")
            await until(pilot, lambda: app.step == 2)
            await click(pilot, app, "#back")
            await until(pilot, lambda: app.step == 1 and app.query_one("#back").disabled)
            await to_step(pilot, app, 3)
            await holds(pilot, lambda: app._input("out_input") == "/somewhere/else")

    drive(go())


# --------------------------------------------------------------------------------------
# step 5: running, saving, results
# --------------------------------------------------------------------------------------
async def prepare(pilot, app, run_dir, out, *, step=5):
    await choose_run(pilot, app, run_dir)
    await to_step(pilot, app, 3)
    app.query_one("#out_input", Input).value = str(out)
    await flush(pilot)
    await to_step(pilot, app, step)


def summary_of(app):
    return dict(app.summary_rows)


def test_opera_run_load_validate_results_report_and_config(area, tmp_path):
    out = tmp_path / "mp"

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 3)
            app.query_one("#out_input", Input).value = str(out)
            await flush(pilot)
            await to_step(pilot, app, 4)
            app.query_one("#datum", Select).value = "ellipsoid"
            await to_step(pilot, app, 5)
            summary = summary_of(app)
            assert summary["Input type"] == "opera" and summary["DEM datum"] == "ellipsoid"
            assert summary["Output directory"] == str(out)
            assert summary["DEM raster"] == str(area["dem"])

            await click(pilot, app, "#btn_run")
            await until(pilot, lambda: app.phase in ("done", "failed"), timeout=120)
            assert app.phase == "done", app.result_message
            assert app.status == 0
            assert (out / "inputs" / "ifgramStack.h5").is_file()
            assert (out / "metadata_manifest.json").is_file()
            assert app.load_result["num_pairs"] == len(area["opera"].date12)
            assert any("Load finished" in line for line in app.log_lines)

            statuses = {s for _, s, _ in app.result_rows}
            assert "FAIL" not in statuses and "PASS" in statuses
            table = app.query_one("#results", DataTable)
            assert table.row_count == len(app.result_rows) > 5
            assert app.query_one("#tabs").active == "tab_results"
            assert "Validation: PASS" in app.result_message
            # the next MintPy command is shown and can be copied
            assert app.next_lines[-1].startswith("smallbaselineApp.py ")
            assert app.next_lines[0].startswith("dolphin2mintpy mintpy-config")

            # The run ends by focusing the results table; the tab bar answers that focus with a
            # message ("show the tab that holds the focus"). Let it be handled first, otherwise it
            # can arrive after the switch below and put the tab back on Results.
            await flush(pilot)
            app.query_one("#tabs").active = "tab_next"  # the buttons are on the Next step tab
            await holds(pilot, lambda: app.query_one("#tabs").active == "tab_next")
            await click(pilot, app, "#btn_html")
            await until(pilot, lambda: (out / "validation_report.html").is_file())
            assert (out / "validation_report.html").is_file()
            await click(pilot, app, "#btn_cfg")
            await until(pilot, lambda: (out / "smallbaselineApp.cfg").is_file())
            assert (out / "smallbaselineApp.cfg").is_file()
            assert len(app.next_lines) == 1 and str(out) in app.next_lines[0]
            with patch.object(app, "copy_to_clipboard") as copy:
                await pilot.press("c")
            copy.assert_called_once_with(app.next_lines[0])

    drive(go())
    manifest = (out / "metadata_manifest.json").read_text()
    assert "ellipsoid" in manifest  # what the interface chose is what load recorded


def fake_load_result():
    return {"stack": "s", "geometry": "g", "manifest": "m", "num_pairs": 4, "shape": (2, 3),
            "seconds": 0.5, "warnings": ["a fallback was used"]}  # fmt: skip


def fake_report(exit_code=0, status="PASS"):
    check = {"name": "stack.layout", "status": status, "detail": "", "measured": None}
    return {
        "summary": {
            "status": status,
            "exit_code": exit_code,
            "n_pass": 1,
            "n_warn": 0,
            "n_fail": 0,
            "n_info": 0,
        },  # fmt: skip
        "checks": [check],
    }


def test_isce2_run_options_reach_load_and_warnings_reach_the_log(area, tmp_path):
    out = tmp_path / "mp"

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["isce"].work_dir)
            await to_step(pilot, app, 3)
            app.query_one("#out_input", Input).value = str(out)
            await flush(pilot)
            await to_step(pilot, app, 4)
            app.query_one("#zeroed", Select).value = "prefer"
            app.query_one("#ncorr", Input).value = "6.5"
            app.query_one("#offset", Input).value = "9,6"
            await flush(pilot)
            await to_step(pilot, app, 5)
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()) as load,
                patch("dolphin2mintpy.validate.validate", return_value=fake_report()),
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            kw = load.call_args.kwargs
            isce = area["isce_in"]
            assert kw["source"] == "isce2" and kw["isce_dir"] == str(isce.isce_dir)
            assert kw["out_dir"] == str(out) and kw["zeroed"] == "prefer"
            assert kw["ncorrlooks"] == 6.5 and kw["src_offset"] == (9, 6)
            assert kw["overwrite"] is False
            assert any("WARNING: a fallback was used" in line for line in app.log_lines)

    drive(go())


def test_a_validation_fail_sets_exit_status_1_and_is_red(area, tmp_path):
    out = tmp_path / "mp"

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, out)
            report = fake_report(1, "FAIL")
            report["checks"] += [
                {"name": "a.warn", "status": "WARN", "detail": "careful", "measured": None},
                {"name": "a.info", "status": "INFO", "detail": "fyi", "measured": None},
            ]
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()),
                patch("dolphin2mintpy.validate.validate", return_value=report),
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            assert app.phase == "done" and app.status == 1
            table = app.query_one("#results", DataTable)
            cells = {
                table.get_row_at(i)[1].plain.split("\n")[0]: table.get_row_at(i)[0]
                for i in range(3)
            }
            theme = app.current_theme
            colours = {
                "stack.layout": theme.error,
                "a.warn": theme.warning,
                "a.info": theme.variables["muted"],
            }
            for name, hex_colour in colours.items():
                assert hex_colour.lower() in str(cells[name].style).lower(), name
            await pilot.press("q")
        assert app.return_code == 1

    drive(go())


def test_load_error_is_shown_and_the_user_can_go_back(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, tmp_path / "mp")
            with patch("dolphin2mintpy.loader.load", side_effect=ValueError("no such DEM")):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            assert app.phase == "failed" and app.status == 2
            assert "ERROR: no such DEM" in app.result_message
            assert not app.query_one("#btn_run").disabled
            await pilot.press("escape")
            await until(pilot, lambda: app.step == 4)

    drive(go())


def test_save_only_writes_a_run_file_and_loads_nothing(area, tmp_path):
    out = tmp_path / "mp"
    run_file = tmp_path / "saved.yaml"

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, out)
            app.query_one("#run_path", Input).value = str(run_file)
            with patch("dolphin2mintpy.loader.load") as load:
                await click(pilot, app, "#btn_save")
                await until(pilot, lambda: run_file.exists())
                await until(pilot, lambda: app.phase == "saved" and app.status == 0)
                await until(pilot, lambda: app.query_one("#run_note", Note).level == "ok")
                await holds(pilot, lambda: load.call_count == 0)
            # saving again asks before replacing; Keep leaves the file as it is
            stamp = run_file.stat().st_mtime_ns
            await click(pilot, app, "#btn_save")
            await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            await click(pilot, app, "#confirm_no")
            await until(pilot, lambda: not isinstance(app.screen, ConfirmScreen))
            await holds(pilot, lambda: run_file.stat().st_mtime_ns == stamp)
            await pilot.press("q")

    drive(go())
    assert not out.exists()
    saved = runconfig.read_run_file(run_file)
    assert saved["source"] == "opera" and saved["out"] == str(out)
    assert saved["dolphin_dir"] == str(area["opera"].work_dir)
    assert saved["dem"] == str(area["dem"]) and saved["static"] == str(area["op"].static_file)


def test_both_saves_the_run_file_and_runs(area, tmp_path):
    out = tmp_path / "mp"
    run_file = tmp_path / "both.yaml"

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, out)
            app.query_one("#run_path", Input).value = str(run_file)
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()) as load,
                patch("dolphin2mintpy.validate.validate", return_value=fake_report()),
            ):
                await click(pilot, app, "#btn_both")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            load.assert_called_once()
            assert run_file.is_file() and app.phase == "done"

    drive(go())


def test_save_to_a_directory_is_refused(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, tmp_path / "mp")
            app.query_one("#run_path", Input).value = str(tmp_path)
            await click(pilot, app, "#btn_save")
            note = app.query_one("#run_note", Note)
            await until(pilot, lambda: note.level == "error" and "directory" in note.text)

    drive(go())


def test_existing_outputs_ask_before_they_are_replaced(area, tmp_path):
    out = tmp_path / "mp"
    (out / "inputs").mkdir(parents=True)
    stack = out / "inputs" / "ifgramStack.h5"
    stack.write_bytes(b"stack")

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, out)
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()) as load,
                patch("dolphin2mintpy.validate.validate", return_value=fake_report()),
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
                await click(pilot, app, "#confirm_no")  # Cancel
                await until(pilot, lambda: "kept" in app.query_one("#run_note", Note).text)
                await holds(pilot, lambda: load.call_count == 0)
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
                await click(pilot, app, "#confirm_yes")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            assert load.call_args.kwargs["overwrite"] is True
            assert app.phase == "done"

    drive(go())


# --------------------------------------------------------------------------------------
# leaving
# --------------------------------------------------------------------------------------
def test_ctrl_c_leaves_with_status_130(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot, app)
            await pilot.press("ctrl+c")
            await until(pilot, lambda: app.return_code is not None)
        return app.return_code

    assert drive(go()) == 130


def test_q_leaves_with_status_0_when_nothing_runs(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot, app)
            await pilot.press("q")
            await until(pilot, lambda: app.return_code is not None)
        return app.return_code

    assert drive(go()) == 0


def test_q_during_a_run_asks_first(area, tmp_path):
    release = threading.Event()

    def slow_load(**kwargs):
        release.wait(30)
        return fake_load_result()

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, tmp_path / "mp")
            with (
                patch("dolphin2mintpy.loader.load", slow_load),
                patch("dolphin2mintpy.validate.validate", return_value=fake_report()),
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase == "running")
                await until(
                    pilot,
                    lambda: app.query_one("#btn_run").disabled and app.query_one("#back").disabled,
                )
                await pilot.press("escape")  # Back is not possible while running
                await holds(pilot, lambda: app.step == 5)
                await pilot.press("q")
                await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
                await click(pilot, app, "#confirm_no")  # keep running
                await until(pilot, lambda: not isinstance(app.screen, ConfirmScreen))
                await holds(pilot, lambda: app.phase == "running" and app.return_code is None)
                release.set()
                await until(pilot, lambda: app.phase == "done")

    try:
        drive(go())
    finally:
        release.set()


def test_quitting_during_a_run_after_confirmation_returns_130(area, tmp_path):
    release = threading.Event()

    def slow_load(**kwargs):
        release.wait(30)
        return fake_load_result()

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, tmp_path / "mp")
            with patch("dolphin2mintpy.loader.load", slow_load):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase == "running")
                await pilot.press("q")
                await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
                await click(pilot, app, "#confirm_yes")
                await until(pilot, lambda: app.return_code is not None)
        return app.return_code

    try:
        assert drive(go()) == 130
    finally:
        release.set()


# --------------------------------------------------------------------------------------
# appearance
# --------------------------------------------------------------------------------------
def test_the_theme_uses_the_logo_colours_and_can_switch(area):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot, app)
            assert app.theme == "dolphin"
            assert app.current_theme.primary.lower() == "#1b6ca8"
            assert app.current_theme.accent.lower() == "#3fb6a8"
            await pilot.press("f2")
            await until(pilot, lambda: app.theme == "dolphin-light")
            assert not app.current_theme.dark
            assert app.current_theme.primary.lower() == "#1b6ca8"
            await pilot.press("f2")
            await until(pilot, lambda: app.theme == "dolphin")

    drive(go())


def test_the_screens_fit_a_small_terminal(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=(80, 24)) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            for expected in range(2, 6):
                app.action_next()
                await until(pilot, lambda: app.step == expected, message=lambda: app.nav_message)
            await flush(pilot)
            app.save_screenshot(str(tmp_path / "small.svg"))
            assert (tmp_path / "small.svg").stat().st_size > 1000

    drive(go())


def test_run_tui_returns_the_status_of_the_app(area):
    with patch.object(Dolphin2MintPyApp, "run", lambda self: None):
        assert run_tui(area["root"]) == 0
    with patch.object(Dolphin2MintPyApp, "run", side_effect=KeyboardInterrupt):
        assert run_tui(area["root"]) == 130


def test_run_tui_does_not_wait_for_a_worker_that_cannot_be_stopped(area):
    def fake_run(self):
        self.phase = "running"
        self._return_code = 130

    with patch.object(Dolphin2MintPyApp, "run", fake_run):
        with patch("os._exit", side_effect=SystemExit) as leave:
            with pytest.raises(SystemExit):
                run_tui(area["root"])
    leave.assert_called_once_with(130)


# --------------------------------------------------------------------------------------
# validation sample from the run file, ISCE .xml DEM in step 2
# --------------------------------------------------------------------------------------
def test_run_file_sample_pairs_reach_validate(area, tmp_path):
    out = tmp_path / "mp"

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, out)
            app.sample_pairs = 4  # as open_run_file does from a run file with sample_pairs: 4
            assert app._settings()["sample_pairs"] == 4
            await to_step(pilot, app, 5)
            assert dict(model_rows(app))["Validation sample"] == "4 pairs"
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()),
                patch("dolphin2mintpy.validate.validate", return_value=fake_report()) as validate,
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            assert validate.call_args.kwargs["sample_pairs"] == 4

    drive(go())


def model_rows(app):
    from dolphin2mintpy.tui import model

    return model.summary_rows({**app._settings(), "out": "x"})


def test_without_sample_pairs_validate_gets_none(area, tmp_path):
    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await prepare(pilot, app, area["opera"].work_dir, tmp_path / "mp")
            assert "sample_pairs" not in app._settings()
            with (
                patch("dolphin2mintpy.loader.load", return_value=fake_load_result()),
                patch("dolphin2mintpy.validate.validate", return_value=fake_report()) as validate,
            ):
                await click(pilot, app, "#btn_run")
                await until(pilot, lambda: app.phase in ("done", "failed"))
            assert validate.call_args.kwargs["sample_pairs"] is None

    drive(go())


def test_run_file_with_sample_pairs_fills_the_interface(area, tmp_path):
    """A run file's ``sample_pairs`` is kept when the five steps are filled from it."""
    out = tmp_path / "mp"
    run = tmp_path / "run.yaml"
    runconfig.write_run_file(
        run,
        {
            "dolphin_dir": str(area["opera"].work_dir),
            "source": "opera",
            "cslc_dir": str(area["op"].cslc_dir),
            "static": str(area["op"].static_file),
            "dem": str(area["dem"]),
            "dem_datum": "ellipsoid",
            "out": str(out),
            "sample_pairs": 3,
        },
    )
    assert runconfig.read_run_file(run)["sample_pairs"] == 3

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await settle(pilot, app)
            app.open_run_file(runconfig.read_run_file(run))
            await until(pilot, lambda: app.step == 5)
            assert app.sample_pairs == 3
            assert app._settings()["sample_pairs"] == 3
            await flush(pilot)  # the messages of the last step are handled

    drive(go())


def test_step_2_accepts_an_isce_xml_dem(area, tmp_path):
    from dolphin2mintpy import detect

    isce = synth.write_isce_dem(tmp_path / "isce_dem", area["op"])
    assert detect.check_path("dem", str(isce["xml"])).level == "ok"

    async def go():
        app = Dolphin2MintPyApp(area["root"])
        async with app.run_test(size=SIZE) as pilot:
            await choose_run(pilot, app, area["opera"].work_dir)
            await to_step(pilot, app, 2)
            app.query_one("#in_dem", Input).value = str(isce["xml"])
            await until(pilot, lambda: app._can_next()[0], message=lambda: app.nav_message)
            assert app.query_one("#in_dem", Input).value == str(isce["xml"])

    drive(go())
