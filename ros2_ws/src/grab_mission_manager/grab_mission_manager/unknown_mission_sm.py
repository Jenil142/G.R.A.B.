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

"""Pure testable state machine for end-to-end unknown-warehouse missions."""

from dataclasses import dataclass
from enum import Enum
import json
import math
from typing import Any

from grab_mission_manager.command_parser import (
    build_rack_search_order,
    parse_mission_command,
    ParsedCommand,
)
from grab_mission_manager.mission_state_machine import Pose2D


class UnknownMissionState(str, Enum):
    """Full lifecycle states published on /grab/mission_state."""

    EXPLORING = 'EXPLORING'
    SAVING_MAP = 'SAVING_MAP'
    RETURNING_START = 'RETURNING_START'
    IDLE = 'IDLE'
    NAV_TO_RACK = 'NAV_TO_RACK'
    ALIGN_TO_RACK = 'ALIGN_TO_RACK'
    SCANNING_RACK = 'SCANNING_RACK'
    ALIGN_AND_PICK = 'ALIGN_AND_PICK'
    TRANSPORT = 'TRANSPORT'
    PLACE_AND_VERIFY = 'PLACE_AND_VERIFY'
    RECOVERY = 'RECOVERY'
    SAFE_STOP = 'SAFE_STOP'


@dataclass(frozen=True)
class RuntimeApproach:
    """One map-derived front-face approach pose for a discovered rack."""

    x: float
    y: float
    yaw: float
    facing_rad: float
    clearance_m: float

    def to_pose2d(self) -> Pose2D:
        """Convert to planar Pose2D navigation goal."""
        return Pose2D(x=self.x, y=self.y, yaw=self.yaw)


@dataclass(frozen=True)
class RuntimeRack:
    """One rack entry received from /grab/rack_table at runtime."""

    name: str
    cx: float
    cy: float
    yaw_rad: float
    length_m: float
    width_m: float
    approaches: tuple[RuntimeApproach, ...]

    @property
    def primary_approach(self) -> RuntimeApproach | None:
        """Return the highest-clearance front-face approach pose, if available."""
        return self.approaches[0] if self.approaches else None


@dataclass(frozen=True)
class UnknownTransitionResult:
    """Outcome of a state machine transition attempt."""

    accepted: bool
    previous_state: UnknownMissionState
    new_state: UnknownMissionState
    event: str
    message: str


def parse_rack_table_json(raw_json: str) -> dict[str, RuntimeRack]:
    """Parse /grab/rack_table JSON string into a dict keyed by uppercase rack name."""
    if not isinstance(raw_json, str) or not raw_json.strip():
        return {}
    try:
        items = json.loads(raw_json)
    except (TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(items, list):
        return {}

    racks: dict[str, RuntimeRack] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get('name', '')).strip().upper()
        if not name:
            continue
        try:
            cx = float(item['cx'])
            cy = float(item['cy'])
            yaw_rad = float(item.get('yaw_rad', 0.0))
            length_m = float(item.get('length_m', 1.8))
            width_m = float(item.get('width_m', 0.45))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (cx, cy, yaw_rad, length_m, width_m)):
            continue

        approaches: list[RuntimeApproach] = []
        raw_approaches = item.get('approaches', [])
        if isinstance(raw_approaches, list):
            for ap in raw_approaches:
                if not isinstance(ap, dict):
                    continue
                try:
                    ax = float(ap['x'])
                    ay = float(ap['y'])
                    ayaw = float(ap['yaw'])
                    facing = float(ap.get('facing_rad', 0.0))
                    clearance = float(ap.get('clearance_m', 0.0))
                except (KeyError, TypeError, ValueError):
                    continue
                if all(math.isfinite(v) for v in (ax, ay, ayaw, facing, clearance)):
                    approaches.append(
                        RuntimeApproach(
                            x=ax,
                            y=ay,
                            yaw=ayaw,
                            facing_rad=facing,
                            clearance_m=clearance,
                        )
                    )

        racks[name] = RuntimeRack(
            name=name,
            cx=cx,
            cy=cy,
            yaw_rad=yaw_rad,
            length_m=length_m,
            width_m=width_m,
            approaches=tuple(approaches),
        )
    return racks


class UnknownMissionStateMachine:
    """Lifecycle state machine for unknown-warehouse explore, command, scan, pick, place."""

    def __init__(
        self,
        max_retries: int = 2,
        start_in_idle: bool = False,
    ) -> None:
        """Initialize state machine in EXPLORING (or IDLE when start_in_idle=True)."""
        self._max_retries = max(0, int(max_retries))
        self._state = (
            UnknownMissionState.IDLE
            if start_in_idle
            else UnknownMissionState.EXPLORING
        )
        self._rack_table: dict[str, RuntimeRack] = {}
        self._active_command: ParsedCommand | None = None
        self._search_queue: list[str] = []
        self._search_index: int = 0
        self._active_rack: str | None = None
        self._verified_qr: str | None = None
        self._scanned_qrs: list[str] = []
        self._retry_count: int = 0
        self._recovery_source: UnknownMissionState | None = None
        self._last_event: str = 'initialized'
        self._completed_missions: int = 0

    @property
    def state(self) -> UnknownMissionState:
        """Return current UnknownMissionState."""
        return self._state

    @property
    def rack_table(self) -> dict[str, RuntimeRack]:
        """Return current runtime rack table keyed by uppercase rack name."""
        return dict(self._rack_table)

    @property
    def active_command(self) -> ParsedCommand | None:
        """Return currently executing ParsedCommand, if any."""
        return self._active_command

    @property
    def active_rack(self) -> str | None:
        """Return name of rack currently targeted for navigation/alignment/scan."""
        return self._active_rack

    @property
    def active_rack_entry(self) -> RuntimeRack | None:
        """Return RuntimeRack for active_rack, if present in rack_table."""
        if not self._active_rack:
            return None
        return self._rack_table.get(self._active_rack)

    @property
    def dest_rack_entry(self) -> RuntimeRack | None:
        """Return RuntimeRack for active command's destination rack."""
        if self._active_command is None:
            return None
        return self._rack_table.get(self._active_command.dest_rack)

    @property
    def verified_qr(self) -> str | None:
        """Return matched QR text from the current mission."""
        return self._verified_qr

    @property
    def scanned_qrs(self) -> tuple[str, ...]:
        """Return all unique QR IDs scanned during the current mission."""
        return tuple(self._scanned_qrs)

    @property
    def retry_count(self) -> int:
        """Return current recovery retry count."""
        return self._retry_count

    @property
    def last_event(self) -> str:
        """Return most recent transition or rejection event tag."""
        return self._last_event

    @property
    def completed_missions(self) -> int:
        """Return count of completed pick-and-place commands."""
        return self._completed_missions

    def update_rack_table(self, racks: dict[str, RuntimeRack]) -> None:
        """Update runtime rack table from /grab/rack_table."""
        if racks:
            self._rack_table = dict(racks)

    def to_status_dict(self) -> dict[str, Any]:
        """Serialize status snapshot for /grab/mission_state."""
        return {
            'state': self._state.value,
            'racks': sorted(
                self._rack_table.keys(), key=lambda n: (len(n), n)
            ),
            'active_rack': self._active_rack,
            'target_qr': (
                self._active_command.box_id if self._active_command else ''
            ),
            'dest_rack': (
                self._active_command.dest_rack if self._active_command else None
            ),
            'verified_qr': self._verified_qr,
            'scanned_qrs': list(self._scanned_qrs),
            'search_queue': list(self._search_queue),
            'retry_count': self._retry_count,
            'completed_missions': self._completed_missions,
            'last_event': self._last_event,
        }

    def _transition(
        self, new_state: UnknownMissionState, event: str, message: str
    ) -> UnknownTransitionResult:
        prev = self._state
        self._state = new_state
        self._last_event = event
        if new_state == UnknownMissionState.IDLE:
            self._active_command = None
        return UnknownTransitionResult(
            accepted=True,
            previous_state=prev,
            new_state=new_state,
            event=event,
            message=message,
        )

    def _reject(self, event: str, message: str) -> UnknownTransitionResult:
        return UnknownTransitionResult(
            accepted=False,
            previous_state=self._state,
            new_state=self._state,
            event=event,
            message=message,
        )

    def on_exploration_complete(self) -> UnknownTransitionResult:
        """Transition EXPLORING -> SAVING_MAP."""
        if self._state != UnknownMissionState.EXPLORING:
            return self._reject(
                'unexpected_exploration_complete',
                f'Ignored exploration complete in state {self._state.value}',
            )
        return self._transition(
            UnknownMissionState.SAVING_MAP,
            'exploration_complete',
            'Exploration complete; verifying/saving map',
        )

    def on_map_saved(self) -> UnknownTransitionResult:
        """Transition SAVING_MAP -> RETURNING_START."""
        if self._state != UnknownMissionState.SAVING_MAP:
            return self._reject(
                'unexpected_map_saved',
                f'Ignored map saved in state {self._state.value}',
            )
        return self._transition(
            UnknownMissionState.RETURNING_START,
            'map_saved',
            'Map saved; returning to start pose',
        )

    def on_returned_to_start(self) -> UnknownTransitionResult:
        """Transition RETURNING_START -> IDLE."""
        if self._state != UnknownMissionState.RETURNING_START:
            return self._reject(
                'unexpected_return_start',
                f'Ignored return-to-start in state {self._state.value}',
            )
        return self._transition(
            UnknownMissionState.IDLE,
            'returned_to_start',
            'Returned to start pose; IDLE awaiting /grab/command',
        )

    def on_return_to_start_failed(
        self, reason: str = 'return_to_start_failed'
    ) -> UnknownTransitionResult:
        """Handle return-to-start failure via RECOVERY/SAFE_STOP instead of IDLE."""
        if self._state != UnknownMissionState.RETURNING_START:
            return self._reject(
                'unexpected_return_start_failed',
                f'Ignored return-to-start failure in state {self._state.value}',
            )
        return self.on_step_failed(reason)

    def on_command(self, raw_text: str) -> UnknownTransitionResult:
        """Accept natural-language /grab/command in IDLE and transition to NAV_TO_RACK."""
        if self._state != UnknownMissionState.IDLE:
            return self._reject(
                'command_rejected_not_idle',
                f'Cannot accept command in state {self._state.value}; must be IDLE',
            )
        try:
            cmd = parse_mission_command(raw_text)
        except ValueError as exc:
            self._last_event = 'command_parse_error'
            return self._reject('command_parse_error', str(exc))

        dest_entry = self._rack_table.get(cmd.dest_rack)
        if dest_entry is None or dest_entry.primary_approach is None:
            self._last_event = f'unknown_dest_rack:{cmd.dest_rack}'
            return self._reject(
                'unknown_dest_rack',
                f'Destination rack {cmd.dest_rack!r} not in runtime rack table '
                f'{sorted(self._rack_table.keys())}',
            )

        reachable = [
            name
            for name, entry in self._rack_table.items()
            if entry.primary_approach is not None
        ]
        queue = build_rack_search_order(reachable, cmd.source_rack)
        if not queue:
            self._last_event = 'no_reachable_racks'
            return self._reject(
                'no_reachable_racks',
                'No racks with valid approach poses in runtime rack table',
            )

        self._active_command = cmd
        self._search_queue = queue
        self._search_index = 0
        self._active_rack = queue[0]
        self._verified_qr = None
        self._scanned_qrs = []
        self._retry_count = 0
        self._recovery_source = None
        return self._transition(
            UnknownMissionState.NAV_TO_RACK,
            f'command_accepted:{cmd.box_id}->{cmd.dest_rack}',
            f'Accepted command: pick {cmd.box_id}, search={queue}, dest={cmd.dest_rack}',
        )

    def on_nav_to_rack_succeeded(self) -> UnknownTransitionResult:
        """Transition NAV_TO_RACK -> ALIGN_TO_RACK."""
        if self._state != UnknownMissionState.NAV_TO_RACK:
            return self._reject(
                'unexpected_nav_to_rack',
                f'Ignored nav_to_rack success in {self._state.value}',
            )
        return self._transition(
            UnknownMissionState.ALIGN_TO_RACK,
            f'arrived_at_rack:{self._active_rack}',
            f'Arrived at rack {self._active_rack}; aligning',
        )

    def on_align_to_rack_succeeded(self) -> UnknownTransitionResult:
        """Transition ALIGN_TO_RACK -> SCANNING_RACK."""
        if self._state != UnknownMissionState.ALIGN_TO_RACK:
            return self._reject(
                'unexpected_align_to_rack',
                f'Ignored align_to_rack success in {self._state.value}',
            )
        return self._transition(
            UnknownMissionState.SCANNING_RACK,
            f'aligned_at_rack:{self._active_rack}',
            f'Aligned to rack {self._active_rack}; starting QR sweep',
        )

    def _record_scanned_qrs(self, scanned_qrs: tuple[str, ...] | list[str]) -> None:
        for qr in scanned_qrs:
            if qr and qr not in self._scanned_qrs:
                self._scanned_qrs.append(qr)

    def on_scan_found(
        self, qr_id: str, scanned_qrs: tuple[str, ...] | list[str] = ()
    ) -> UnknownTransitionResult:
        """Transition SCANNING_RACK -> ALIGN_AND_PICK when target box QR is found."""
        if self._state != UnknownMissionState.SCANNING_RACK:
            return self._reject(
                'unexpected_scan_found',
                f'Ignored scan_found in {self._state.value}',
            )
        self._record_scanned_qrs(scanned_qrs)
        self._verified_qr = qr_id
        return self._transition(
            UnknownMissionState.ALIGN_AND_PICK,
            f'qr_found:{qr_id}@rack_{self._active_rack}',
            f'Found {qr_id} on rack {self._active_rack}; proceeding to pick',
        )

    def on_scan_not_found(
        self, scanned_qrs: tuple[str, ...] | list[str] = ()
    ) -> UnknownTransitionResult:
        """Advance to next rack in search_queue or return to IDLE when exhausted."""
        if self._state != UnknownMissionState.SCANNING_RACK:
            return self._reject(
                'unexpected_scan_not_found',
                f'Ignored scan_not_found in {self._state.value}',
            )
        self._record_scanned_qrs(scanned_qrs)
        prev_rack = self._active_rack
        self._search_index += 1
        while self._search_index < len(self._search_queue):
            cand = self._search_queue[self._search_index]
            entry = self._rack_table.get(cand)
            if entry is not None and entry.primary_approach is not None:
                self._active_rack = cand
                return self._transition(
                    UnknownMissionState.NAV_TO_RACK,
                    f'rack_fallback:{prev_rack}->{self._active_rack}',
                    f'Target not found on rack {prev_rack}; '
                    f'falling back to rack {self._active_rack}',
                )
            self._search_index += 1

        box_id = self._active_command.box_id if self._active_command else ''
        self._active_command = None
        self._active_rack = None
        self._verified_qr = None
        return self._transition(
            UnknownMissionState.IDLE,
            f'box_not_found:{box_id}',
            f'Target {box_id} not found on any searched rack {self._search_queue}; returning IDLE',
        )

    def on_pick_succeeded(self) -> UnknownTransitionResult:
        """Transition ALIGN_AND_PICK -> TRANSPORT."""
        if self._state != UnknownMissionState.ALIGN_AND_PICK:
            return self._reject(
                'unexpected_pick_succeeded',
                f'Ignored pick_succeeded in {self._state.value}',
            )
        dest = self._active_command.dest_rack if self._active_command else ''
        return self._transition(
            UnknownMissionState.TRANSPORT,
            f'pick_complete:{self._verified_qr}',
            f'Picked {self._verified_qr}; transporting to rack {dest}',
        )

    def on_transport_succeeded(self) -> UnknownTransitionResult:
        """Transition TRANSPORT -> PLACE_AND_VERIFY."""
        if self._state != UnknownMissionState.TRANSPORT:
            return self._reject(
                'unexpected_transport_succeeded',
                f'Ignored transport_succeeded in {self._state.value}',
            )
        dest = self._active_command.dest_rack if self._active_command else ''
        return self._transition(
            UnknownMissionState.PLACE_AND_VERIFY,
            f'arrived_at_dest_rack:{dest}',
            f'Arrived at destination rack {dest}; placing box',
        )

    def on_place_succeeded(self) -> UnknownTransitionResult:
        """Transition PLACE_AND_VERIFY -> IDLE after verified placement."""
        if self._state != UnknownMissionState.PLACE_AND_VERIFY:
            return self._reject(
                'unexpected_place_succeeded',
                f'Ignored place_succeeded in {self._state.value}',
            )
        dest = self._active_command.dest_rack if self._active_command else ''
        box = self._verified_qr or (
            self._active_command.box_id if self._active_command else ''
        )
        self._completed_missions += 1
        self._active_command = None
        self._active_rack = None
        self._verified_qr = None
        return self._transition(
            UnknownMissionState.IDLE,
            f'mission_complete:{box}->rack_{dest}',
            f'Placed {box} on rack {dest}; IDLE awaiting next command',
        )

    def on_step_failed(self, reason: str = 'step_failed') -> UnknownTransitionResult:
        """Enter RECOVERY (up to max_retries) or SAFE_STOP on failure."""
        if self._state in (
            UnknownMissionState.IDLE,
            UnknownMissionState.SAFE_STOP,
        ):
            return self._reject(
                'failure_ignored',
                f'Failure ignored in state {self._state.value}',
            )
        if self._state == UnknownMissionState.RECOVERY:
            return self._transition(
                UnknownMissionState.SAFE_STOP,
                f'recovery_failed:{reason}',
                f'Recovery failed ({reason}); entering SAFE_STOP',
            )
        if self._retry_count < self._max_retries:
            self._retry_count += 1
            self._recovery_source = self._state
            return self._transition(
                UnknownMissionState.RECOVERY,
                f'retry_{self._retry_count}:{reason}',
                f'Step failed in {self._recovery_source.value} ({reason}); '
                f'retry {self._retry_count}/{self._max_retries}',
            )
        return self._transition(
            UnknownMissionState.SAFE_STOP,
            f'retries_exhausted:{reason}',
            f'Retries exhausted ({reason}); entering SAFE_STOP',
        )

    def execute_recovery(self) -> UnknownTransitionResult:
        """Resume recovery_source state after backoff."""
        if self._state != UnknownMissionState.RECOVERY:
            return self._reject(
                'not_in_recovery',
                f'Cannot execute recovery from {self._state.value}',
            )
        target = self._recovery_source or UnknownMissionState.IDLE
        self._recovery_source = None
        return self._transition(
            target,
            f'recovery_resume:{target.value}',
            f'Resuming {target.value} after recovery backoff',
        )

    def abort(self, reason: str = 'operator_abort') -> UnknownTransitionResult:
        """Immediately transition to SAFE_STOP."""
        return self._transition(
            UnknownMissionState.SAFE_STOP,
            f'aborted:{reason}',
            f'Mission aborted ({reason}); SAFE_STOP',
        )

    def reset(self) -> UnknownTransitionResult:
        """Reset from any state back to IDLE."""
        self._active_command = None
        self._search_queue = []
        self._search_index = 0
        self._active_rack = None
        self._verified_qr = None
        self._scanned_qrs = []
        self._retry_count = 0
        self._recovery_source = None
        return self._transition(
            UnknownMissionState.IDLE,
            'reset_to_idle',
            'Reset to IDLE',
        )
