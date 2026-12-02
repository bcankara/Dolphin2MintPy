"""Colours and style sheet of the full-screen interface.

The two brand colours come from the logo: blue ``#1B6CA8`` (primary) and turquoise ``#3FB6A8``
(accent). Green, amber and red are used for status only (OK, warning, error); grey is INFO.
Both themes paint their own background, so the screen looks the same on a dark or a light
terminal.
"""

from __future__ import annotations

from textual.theme import Theme

BLUE = "#1B6CA8"
TURQUOISE = "#3FB6A8"

DARK = Theme(
    name="dolphin",
    primary=BLUE,
    secondary="#2F86C4",
    accent=TURQUOISE,
    success="#3DBA72",
    warning="#E6A93A",
    error="#E5605A",
    foreground="#DCE7EF",
    background="#0D1822",
    surface="#13222E",
    panel="#1A2E3D",
    dark=True,
    variables={"muted": "#8CA2B3", "on-accent": "#0A1620"},
)

LIGHT = Theme(
    name="dolphin-light",
    primary=BLUE,
    secondary="#2F86C4",
    accent="#2A9D8F",
    success="#1F8A4C",
    warning="#B7791F",
    error="#C0392B",
    foreground="#17232D",
    background="#F3F7FA",
    surface="#FFFFFF",
    panel="#E2ECF3",
    dark=False,
    variables={"muted": "#5B6F7E", "on-accent": "#FFFFFF"},
)

CSS = """
Screen { background: $background; color: $foreground; }

#top { height: 3; background: $primary; color: white; padding: 0 2; border-bottom: hkey $accent; }
#title { height: 1; text-style: bold; color: white; margin-top: 0; }
StepBar { height: 1; color: white; }

#switcher { height: 1fr; padding: 0 1; }
.step { height: 100%; }
.group { height: auto; }
* {
    scrollbar-color: $primary;
    scrollbar-background: $surface;
    scrollbar-color-hover: $accent;
    scrollbar-color-active: $accent;
}
.col { width: 1fr; height: 100%; padding: 0 1; }
.heading { color: $accent; text-style: bold; margin-top: 1; }
.heading.first { margin-top: 0; }
.hint { color: $muted; }
.panel { border: round $primary; background: $surface; padding: 0 1; }
.panel:focus-within { border: round $accent; }

Input { border: tall $primary 60%; background: $surface; }
Input:focus { border: tall $accent; }
Select { width: 100%; }
SelectCurrent { background: $surface; }

Button { min-width: 10; }
Button.-primary { background: $primary; color: white; }
Button.-primary:hover { background: $secondary; }
Button.accent {
    background: $accent;
    color: $on-accent;
    text-style: bold;
    border: none;
    border-top: tall $accent;
    border-bottom: tall $accent;
}
Button.accent:hover { background: $accent 80%; }
Button.small { min-width: 8; margin-left: 1; }
Button:disabled { opacity: 45%; }

DirectoryTree, OptionList { background: $surface; border: round $primary 70%; }
DirectoryTree:focus, OptionList:focus { border: round $accent; }
DirectoryTree > .tree--cursor { background: $primary 50%; }
OptionList > .option-list--option-highlighted { background: $primary 50%; }

DataTable { background: $surface; border: round $primary 70%; }
DataTable:focus { border: round $accent; }
DataTable > .datatable--header { background: $panel; color: $foreground; text-style: bold; }
RichLog { background: $surface; border: round $primary 70%; height: 100%; }

#dir_row { height: 3; }
#dir_input { width: 1fr; }
#folder_head { height: 1; margin-top: 0; }
#left1 { width: 1fr; }
#step1_tabs { height: 1fr; margin-top: 1; }
#tree, #runs_list { height: 1fr; }
#summary { height: 1fr; overflow-y: auto; }
#source_row { height: auto; margin-top: 1; }

.field { height: auto; margin-bottom: 1; }
.field_row { height: 3; }
.field_row Input { width: 1fr; }
.field .note { height: auto; padding-left: 1; }
.field .label { height: 1; text-style: bold; }

.switch_row { height: 3; align: left middle; }
.switch_row Label { margin-left: 2; height: 3; content-align: left middle; }
Switch { background: $surface; border: tall $primary 60%; }
Switch > .switch--slider { color: $muted; background: $panel; }
Switch.-on > .switch--slider { color: $accent; }
Switch:focus { border: tall $accent; }

#nav { height: 3; padding: 0 1; align: left middle; }
#nav_msg { width: 1fr; padding: 0 2; color: $muted; content-align: left middle; height: 3; }
#nav_msg.blocked { color: $warning; }

#left5 { width: 2fr; }
#right5 { width: 3fr; }
#summary_scroll { height: 1fr; }
#summary_table { height: auto; }
#run_buttons { height: auto; margin-top: 1; }
#run_buttons Button { width: 100%; margin-bottom: 0; }
#progress_label { color: $muted; height: 1; }
ProgressBar { width: 100%; height: 1; }
Bar > .bar--bar { color: $accent; }
Bar > .bar--complete { color: $success; }
#result_line { height: auto; min-height: 1; }
#tabs { height: 1fr; }
TabbedContent ContentSwitcher { height: 1fr; }
TabPane { padding: 0; height: 1fr; }
Tabs { background: $background; }
Tab.-active { color: $accent; text-style: bold; }
Underline > .underline--bar { color: $accent; background: $panel; }
#next_scroll { height: 1fr; padding: 0 1; }
#next_cmd { height: auto; }
#after_buttons { height: 3; padding: 0 1; display: none; }
#after_buttons.shown { display: block; }
#after_buttons Button { margin-right: 1; }

#subtitle { height: 1; color: #CFE3F1; }

/* terminals under 38 rows (SHORT_ROWS): flat buttons, no gaps between the blocks */
.-short #nav { height: 1; }
.-short #nav_msg { height: 1; }
.-short #nav Button, .-short #run_buttons Button {
    height: 1;
    min-width: 8;
    border: none;
    margin-bottom: 0;
}
.-short #run_buttons { margin-top: 0; }
.-short #run_file_head { display: none; }
.-short #step1_tabs { margin-top: 0; }
.-short .heading { margin-top: 0; }

StartScreen, MenuScreen, ManifestScreen, CheckScreen { background: $background; }
#splash { width: 100%; height: 100%; align: center middle; }
#splash_art { width: 100%; height: auto; }
#splash_text { width: 100%; height: auto; text-align: center; margin-top: 1; }
#menu { width: 100%; height: 1fr; align: center middle; }
#menu_art { width: 100%; height: auto; margin-bottom: 1; }
#menu_col { width: 72; height: auto; }
#menu_box { width: 100%; height: auto; border: round $primary; background: $surface; padding: 1 2; }
#menu_list { height: auto; border: none; background: $surface; padding: 0; }
#menu_list > .option-list--option-highlighted { background: $primary 60%; }
#menu_note { height: auto; margin-top: 1; }
#menu_hint { width: 100%; height: 1; color: $muted; margin-top: 1; text-align: center; }
MenuScreen.-compact #menu_art { margin-bottom: 0; }
MenuScreen.-compact #menu_box { padding: 0 2; }
MenuScreen.-compact #menu_hint { display: none; }
#page { height: 1fr; padding: 1 2; }
#manifest, #check_results { height: 1fr; margin-top: 1; }
#page_buttons { height: 3; align-horizontal: right; }
#page_buttons Button { margin-left: 1; }
#check_label { color: $muted; margin-top: 1; height: 1; }
#check_verdict { height: auto; min-height: 1; margin-top: 1; }
AboutScreen { align: center middle; background: $background 70%; }
#about { width: 78; height: auto; border: thick $primary; background: $background; padding: 1 2; }
#about_buttons { height: 3; margin-top: 1; align-horizontal: right; }

PickerScreen, ConfirmScreen { align: center middle; background: $background 70%; }
#picker {
    width: 90%;
    max-width: 110;
    height: 85%;
    border: thick $primary;
    background: $background;
    padding: 1 2;
}
PickerScreen.-short #picker {
    width: 100%;
    max-width: 100%;
    height: 100%;
    border: heavy $primary;
    padding: 0 1;
}
#picker_title { color: $accent; text-style: bold; height: 1; }
#picker_hint { height: 1; }
#picker_row { height: 3; }
#picker_input { width: 1fr; }
#picker_tree { height: 1fr; margin-top: 1; }
PickerScreen.-short #picker_tree { margin-top: 0; }
#picker_note { height: 1; }
#picker_buttons { height: 3; margin-top: 1; align-horizontal: right; }
PickerScreen.-short #picker_buttons { margin-top: 0; }
#picker_buttons Button { margin-left: 1; }
#confirm { width: 70; height: auto; border: thick $warning; background: $background; padding: 1 2; }
#confirm_buttons { height: 3; margin-top: 1; align-horizontal: right; }
#confirm_buttons Button { margin-left: 1; }
"""
