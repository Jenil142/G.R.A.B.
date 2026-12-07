# Copyright 2026 Jenil Bhanderi
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Unit tests for natural-language mission command parser."""

from grab_mission_manager.command_parser import (
    build_rack_search_order,
    infer_source_rack,
    parse_mission_command,
)
import pytest


@pytest.mark.parametrize(
    'text,expected_box,expected_src,expected_dst',
    [
        ('pick up BOX-C-005 and place rack A', 'BOX-C-005', 'C', 'A'),
        ('pick up BOX-C-005 and place on rack A', 'BOX-C-005', 'C', 'A'),
        ('pick up BOX-C-005 and place at A', 'BOX-C-005', 'C', 'A'),
        ('pick up box-c-005 and place at rack a', 'BOX-C-005', 'C', 'A'),
        ('PICK BOX-B-003 PLACE TO RACK D.', 'BOX-B-003', 'B', 'D'),
        ('pick up BOX-A001 and place rack C', 'BOX-A001', 'A', 'C'),
        ('pick up BOX-005 and place rack A', 'BOX-005', None, 'A'),
        ('pick up GRAB-BOX-028 and place on rack B', 'GRAB-BOX-028', None, 'B'),
    ],
)
def test_parse_valid_commands(
    text: str,
    expected_box: str,
    expected_src: str | None,
    expected_dst: str,
) -> None:
    """Parse canonical and natural variations of pick-and-place commands."""
    cmd = parse_mission_command(text)
    assert cmd.box_id == expected_box
    assert cmd.source_rack == expected_src
    assert cmd.dest_rack == expected_dst


@pytest.mark.parametrize(
    'bad_text',
    [
        '',
        '   ',
        'pick up BOX-C-005',
        'place rack A',
        'go to rack B',
        'pick up and place rack A',
    ],
)
def test_parse_invalid_commands_raise(bad_text: str) -> None:
    """Reject empty, incomplete, or malformed commands with ValueError."""
    with pytest.raises(ValueError):
        parse_mission_command(bad_text)


def test_infer_source_rack() -> None:
    """Extract rack letter from standard and legacy box IDs."""
    assert infer_source_rack('BOX-C-005') == 'C'
    assert infer_source_rack('box-d-009') == 'D'
    assert infer_source_rack('BOX-A001') == 'A'
    assert infer_source_rack('GRAB-BOX-028|RACK_C|L2|S1') == 'RACK_C'
    assert infer_source_rack('BOX-005') is None
    assert infer_source_rack('') is None


def test_build_rack_search_order() -> None:
    """Order source rack first when present, with deterministic fallback over all racks."""
    assert build_rack_search_order(['D', 'B', 'A', 'C'], 'C') == ['C', 'A', 'B', 'D']
    assert build_rack_search_order(['D', 'B', 'A', 'C'], None) == ['A', 'B', 'C', 'D']
    assert build_rack_search_order(['D', 'B', 'A', 'C'], 'Z') == ['A', 'B', 'C', 'D']
    assert build_rack_search_order(['AA', 'B', 'A'], None) == ['A', 'B', 'AA']
    assert build_rack_search_order([], 'A') == []
