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

"""Natural-language mission command parser for /grab/command."""

from dataclasses import dataclass
import re

_COMMAND_PATTERN = re.compile(
    r'^\s*pick(?:\s+up)?\s+'
    r'(?P<box_id>[A-Za-z0-9][A-Za-z0-9_-]*)\s+'
    r'(?:and\s+)?place'
    r'(?:\s+(?:on|at|to|in))?'
    r'(?:\s+rack)?\s+'
    r'(?P<dest_rack>[A-Za-z][A-Za-z0-9_-]*)\s*[.!?]?\s*$',
    re.IGNORECASE,
)

_BOX_RACK_PATTERN = re.compile(r'^BOX-([A-Z])-?\d{3}$')
_GRAB_BOX_RACK_PATTERN = re.compile(r'^GRAB-BOX-\d+\|([A-Z0-9_-]+)\|')
_RESERVED_TOKENS = frozenset({'AND', 'AT', 'IN', 'ON', 'PICK', 'PLACE', 'RACK', 'TO', 'UP'})


@dataclass(frozen=True)
class ParsedCommand:
    """Structured pick-and-place mission command extracted from natural language."""

    box_id: str
    source_rack: str | None
    dest_rack: str
    raw_text: str


def infer_source_rack(box_id: str) -> str | None:
    """Infer source rack name from box_id (e.g. BOX-C-005 -> 'C'), or None if absent."""
    norm = (box_id or '').strip().upper()
    match = _BOX_RACK_PATTERN.match(norm)
    if match:
        return match.group(1)
    grab_match = _GRAB_BOX_RACK_PATTERN.match(norm)
    if grab_match:
        return grab_match.group(1)
    return None


def parse_mission_command(raw_text: str) -> ParsedCommand:
    """
    Parse natural-language pick-and-place command string into ParsedCommand.

    Accepted forms (case-insensitive):
      - "pick up BOX-C-005 and place rack A"
      - "pick up BOX-C-005 and place on rack A"
      - "pick up BOX-C-005 and place at A"
      - "pick BOX-C-005 place rack A"
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError('Mission command must be a non-empty string')

    match = _COMMAND_PATTERN.match(raw_text)
    if not match:
        raise ValueError(
            f'Could not parse mission command {raw_text!r}; expected '
            '"pick [up] <BOX-ID> [and] place [on|at|to] [rack] <DEST-RACK>"'
        )

    box_id = match.group('box_id').strip().upper()
    dest_rack = match.group('dest_rack').strip().upper()
    if box_id in _RESERVED_TOKENS or dest_rack in _RESERVED_TOKENS:
        raise ValueError(
            f'Invalid box_id {box_id!r} or dest_rack {dest_rack!r} in command {raw_text!r}'
        )
    source_rack = infer_source_rack(box_id)
    return ParsedCommand(
        box_id=box_id,
        source_rack=source_rack,
        dest_rack=dest_rack,
        raw_text=raw_text.strip(),
    )


def build_rack_search_order(
    available_racks: list[str] | tuple[str, ...],
    source_rack: str | None = None,
) -> list[str]:
    """Return deterministic rack scan order: source_rack first (if known), then remaining."""
    unique = sorted(
        {str(r).strip().upper() for r in available_racks if str(r).strip()},
        key=lambda name: (len(name), name),
    )
    if not unique:
        return []
    norm_source = (source_rack or '').strip().upper()
    if norm_source and norm_source in unique:
        return [norm_source] + [r for r in unique if r != norm_source]
    return unique
