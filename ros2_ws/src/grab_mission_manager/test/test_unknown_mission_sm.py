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

"""Unit tests for the unknown-warehouse mission lifecycle state machine."""

import json

from grab_mission_manager.unknown_mission_sm import (
    parse_rack_table_json,
    UnknownMissionState,
    UnknownMissionStateMachine,
)


def _sample_rack_table_json() -> str:
    return json.dumps([
        {
            'name': 'A',
            'cx': 4.68,
            'cy': -0.62,
            'yaw_rad': 0.0,
            'length_m': 1.9,
            'width_m': 0.45,
            'approaches': [
                {'x': 4.68, 'y': 0.39, 'yaw': -1.5708, 'facing_rad': 1.5708, 'clearance_m': 1.66}
            ],
        },
        {
            'name': 'B',
            'cx': 8.76,
            'cy': 3.20,
            'yaw_rad': -1.5708,
            'length_m': 1.8,
            'width_m': 0.45,
            'approaches': [
                {'x': 7.78, 'y': 3.20, 'yaw': 0.0, 'facing_rad': 3.1416, 'clearance_m': 1.66}
            ],
        },
        {
            'name': 'C',
            'cx': 2.02,
            'cy': 5.56,
            'yaw_rad': 0.0,
            'length_m': 1.8,
            'width_m': 0.45,
            'approaches': [
                {'x': 2.02, 'y': 4.56, 'yaw': 1.5708, 'facing_rad': -1.5708, 'clearance_m': 1.66}
            ],
        },
    ])


def test_full_happy_path_lifecycle() -> None:
    """Verify full EXPLORING -> ... -> PLACE_AND_VERIFY -> IDLE lifecycle."""
    sm = UnknownMissionStateMachine(max_retries=2)
    assert sm.state == UnknownMissionState.EXPLORING

    sm.update_rack_table(parse_rack_table_json(_sample_rack_table_json()))
    assert sorted(sm.rack_table.keys()) == ['A', 'B', 'C']

    assert sm.on_exploration_complete().new_state == UnknownMissionState.SAVING_MAP
    assert sm.on_map_saved().new_state == UnknownMissionState.RETURNING_START
    assert sm.on_returned_to_start().new_state == UnknownMissionState.IDLE

    res = sm.on_command('pick up BOX-C-005 and place rack A')
    assert res.accepted is True
    assert res.new_state == UnknownMissionState.NAV_TO_RACK
    assert sm.active_rack == 'C'
    assert sm.dest_rack_entry is not None
    assert sm.dest_rack_entry.name == 'A'

    assert sm.on_nav_to_rack_succeeded().new_state == UnknownMissionState.ALIGN_TO_RACK
    assert sm.on_align_to_rack_succeeded().new_state == UnknownMissionState.SCANNING_RACK
    assert sm.on_scan_found('BOX-C-005', ('BOX-C-006', 'BOX-C-005')).new_state == (
        UnknownMissionState.ALIGN_AND_PICK
    )
    assert sm.scanned_qrs == ('BOX-C-006', 'BOX-C-005')
    assert sm.on_pick_succeeded().new_state == UnknownMissionState.TRANSPORT
    assert sm.on_transport_succeeded().new_state == UnknownMissionState.PLACE_AND_VERIFY
    assert sm.on_place_succeeded().new_state == UnknownMissionState.IDLE
    assert sm.completed_missions == 1


def test_fallback_to_next_rack_on_not_found() -> None:
    """Fall back through remaining racks in name order when first rack misses target."""
    sm = UnknownMissionStateMachine(start_in_idle=True)
    sm.update_rack_table(parse_rack_table_json(_sample_rack_table_json()))

    assert sm.on_command('pick up BOX-C-005 and place rack A').accepted
    assert sm.active_rack == 'C'
    assert sm.on_nav_to_rack_succeeded().accepted
    assert sm.on_align_to_rack_succeeded().accepted

    res = sm.on_scan_not_found(('BOX-C-006',))
    assert res.accepted
    assert res.new_state == UnknownMissionState.NAV_TO_RACK
    assert sm.active_rack == 'A'

    assert sm.on_nav_to_rack_succeeded().accepted
    assert sm.on_align_to_rack_succeeded().accepted
    res2 = sm.on_scan_not_found(('BOX-A-001',))
    assert res2.new_state == UnknownMissionState.NAV_TO_RACK
    assert sm.active_rack == 'B'

    assert sm.on_nav_to_rack_succeeded().accepted
    assert sm.on_align_to_rack_succeeded().accepted
    res3 = sm.on_scan_not_found(())
    assert res3.new_state == UnknownMissionState.IDLE
    assert 'box_not_found' in res3.event


def test_recovery_and_safe_stop_bounded_retries() -> None:
    """Retry bounded times via RECOVERY then enter SAFE_STOP."""
    sm = UnknownMissionStateMachine(max_retries=1, start_in_idle=True)
    sm.update_rack_table(parse_rack_table_json(_sample_rack_table_json()))
    assert sm.on_command('pick up BOX-C-005 and place rack A').accepted

    r1 = sm.on_step_failed('nav_timeout')
    assert r1.new_state == UnknownMissionState.RECOVERY
    assert sm.retry_count == 1
    assert sm.execute_recovery().new_state == UnknownMissionState.NAV_TO_RACK

    r2 = sm.on_step_failed('nav_timeout')
    assert r2.new_state == UnknownMissionState.SAFE_STOP
    assert sm.reset().new_state == UnknownMissionState.IDLE


def test_reject_unknown_dest_rack_or_not_idle() -> None:
    """Reject commands when not IDLE or when destination rack is missing."""
    sm = UnknownMissionStateMachine(start_in_idle=False)
    sm.update_rack_table(parse_rack_table_json(_sample_rack_table_json()))
    assert not sm.on_command('pick up BOX-C-005 and place rack A').accepted

    sm.reset()
    assert not sm.on_command('pick up BOX-C-005 and place rack Z').accepted
    assert sm.state == UnknownMissionState.IDLE
