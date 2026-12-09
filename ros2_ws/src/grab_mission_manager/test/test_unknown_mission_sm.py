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
import os
import threading
import time

from grab_mission_manager.mission_state_machine import Pose2D
from grab_mission_manager.unknown_mission_sm import (
    parse_rack_table_json,
    UnknownMissionState,
    UnknownMissionStateMachine,
)
from grab_mission_manager.unknown_warehouse_coordinator import (
    DEFAULT_SAVE_MAP_PATH,
    UnknownWarehouseCoordinatorNode,
    verify_saved_map_files,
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


def test_return_to_start_failure_does_not_enter_idle() -> None:
    """Return-to-start failure must enter RECOVERY/SAFE_STOP, never IDLE."""
    sm = UnknownMissionStateMachine(max_retries=1, start_in_idle=False)
    assert sm.on_exploration_complete().new_state == UnknownMissionState.SAVING_MAP
    assert sm.on_map_saved().new_state == UnknownMissionState.RETURNING_START

    r1 = sm.on_return_to_start_failed('return_to_start_timeout')
    assert r1.accepted is True
    assert r1.new_state == UnknownMissionState.RECOVERY
    assert sm.state != UnknownMissionState.IDLE

    assert sm.execute_recovery().new_state == UnknownMissionState.RETURNING_START
    r2 = sm.on_return_to_start_failed('return_to_start_timeout')
    assert r2.accepted is True
    assert r2.new_state == UnknownMissionState.SAFE_STOP
    assert sm.state != UnknownMissionState.IDLE


def test_active_command_cleared_on_all_transitions_to_idle() -> None:
    """Clear active_command when returning to IDLE on place success, not found, or reset."""
    sm = UnknownMissionStateMachine(start_in_idle=True)
    sm.update_rack_table(parse_rack_table_json(_sample_rack_table_json()))

    # 1. Place success clears active_command
    assert sm.on_command('pick up BOX-C-005 and place rack A').accepted
    assert sm.active_command is not None
    assert sm.on_nav_to_rack_succeeded().accepted
    assert sm.on_align_to_rack_succeeded().accepted
    assert sm.on_scan_found('BOX-C-005').accepted
    assert sm.on_pick_succeeded().accepted
    assert sm.on_transport_succeeded().accepted
    assert sm.on_place_succeeded().new_state == UnknownMissionState.IDLE
    assert sm.active_command is None
    assert sm.to_status_dict()['target_qr'] == ''

    # 2. Box not found clears active_command
    assert sm.on_command('pick up BOX-Z-999 and place rack A').accepted
    assert sm.active_command is not None
    for _ in range(3):
        assert sm.on_nav_to_rack_succeeded().accepted
        assert sm.on_align_to_rack_succeeded().accepted
        res = sm.on_scan_not_found(())
    assert res.new_state == UnknownMissionState.IDLE
    assert sm.active_command is None
    assert sm.to_status_dict()['target_qr'] == ''


def test_verify_saved_map_files_and_default_path(tmp_path) -> None:
    """Verify map files must exist, be non-empty, and be freshly written; portable default path."""
    expected_default = os.path.join(
        os.path.expanduser('~'), '.grab_robot', 'maps', 'unknown_warehouse_map'
    )
    assert DEFAULT_SAVE_MAP_PATH == expected_default
    assert 'GRAB-ROBOT/docs/testing/artifacts' not in DEFAULT_SAVE_MAP_PATH

    prefix = str(tmp_path / 'test_map')
    now_wall = time.time()
    ok, err = verify_saved_map_files(prefix, min_mtime=now_wall - 1.0)
    assert ok is False
    assert 'missing' in err

    yaml_p = tmp_path / 'test_map.yaml'
    pgm_p = tmp_path / 'test_map.pgm'
    yaml_p.write_text('image: test_map.pgm\n', encoding='utf-8')
    pgm_p.write_bytes(b'')  # empty
    ok2, err2 = verify_saved_map_files(prefix, min_mtime=now_wall - 1.0)
    assert ok2 is False
    assert 'empty' in err2

    pgm_p.write_bytes(b'P5\n1 1\n255\n\x00')
    # Stale mtime check
    old_ts = now_wall - 60.0
    os.utime(yaml_p, (old_ts, old_ts))
    os.utime(pgm_p, (old_ts, old_ts))
    ok3, err3 = verify_saved_map_files(prefix, min_mtime=now_wall - 1.0)
    assert ok3 is False
    assert 'stale' in err3

    # Fresh non-empty files pass
    fresh_ts = time.time()
    os.utime(yaml_p, (fresh_ts, fresh_ts))
    os.utime(pgm_p, (fresh_ts, fresh_ts))
    ok4, err4 = verify_saved_map_files(prefix, min_mtime=now_wall - 1.0)
    assert ok4 is True
    assert err4 == ''


def test_coordinator_fresh_candidates_filters_invalid_and_pose_correction_checks_motion() -> None:
    """Verify coordinator filters valid=False QR candidates and checks pose correction returns."""
    coord = object.__new__(UnknownWarehouseCoordinatorNode)
    coord._lock = threading.Lock()
    coord._epoch = 1
    coord._qr_candidates = {
        'BOX-GOOD': ({'raw_text': 'BOX-GOOD', 'valid': True}, 10.0),
        'BOX-BAD': ({'raw_text': 'BOX-BAD', 'valid': False}, 10.0),
        'BOX-OLD': ({'raw_text': 'BOX-OLD', 'valid': True}, 5.0),
    }

    fresh = coord._get_fresh_candidates_since(9.0)
    assert len(fresh) == 1
    assert fresh[0]['raw_text'] == 'BOX-GOOD'

    # Pose correction aborts and returns False when turn or drive fails
    class _StubLogger:
        def warning(self, _msg: str) -> None:
            pass

    coord.get_logger = lambda: _StubLogger()
    coord._lookup_map_pose = lambda: (0.0, 0.0, 0.0)
    coord._turn_odom_angle = lambda *_a, **_kw: False
    coord._drive_odom_distance = lambda *_a, **_kw: True
    assert coord._correct_pose_to_approach(Pose2D(x=0.5, y=0.0, yaw=0.0), epoch=1) is False

    coord._turn_odom_angle = lambda *_a, **_kw: True
    coord._drive_odom_distance = lambda *_a, **_kw: False
    assert coord._correct_pose_to_approach(Pose2D(x=0.5, y=0.0, yaw=0.0), epoch=1) is False

    coord._drive_odom_distance = lambda *_a, **_kw: True
    assert coord._correct_pose_to_approach(Pose2D(x=0.5, y=0.0, yaw=0.0), epoch=1) is True
