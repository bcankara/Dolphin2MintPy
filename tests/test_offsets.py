"""Crop offset parser shared by the command line and the window."""

import pytest

from dolphin2mintpy.offsets import parse_offset


@pytest.mark.parametrize(
    "text, expected",
    [("3,4", (3, 4)), ("3, 4", (3, 4)), ("3 4", (3, 4)), ("  0   0 ", (0, 0)), ("10,20", (10, 20))],
)
def test_parse_offset_accepts_comma_or_space(text, expected):
    assert parse_offset(text) == expected


@pytest.mark.parametrize("text", ["", "3", "3;4", "-1,4", "3,-4", "1.5,2", "1,2,3", "a b", None])
def test_parse_offset_rejects(text):
    with pytest.raises(ValueError, match="x0,y0"):
        parse_offset(text)
