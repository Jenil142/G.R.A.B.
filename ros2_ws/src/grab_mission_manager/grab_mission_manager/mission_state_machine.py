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

"""Pure testable mission state machine and waypoint loader for GRAB-ROBOT."""

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Any

import yaml

REQUIRED_WAYPOINTS: tuple[str, ...] = (
    'stow',
    'pick_approach',
    'pick_engage',
    'carry',
    'place_approach',
    'place_release',
)
MAX_LATERAL_OFFSET_M: float = 0.35
MAX_QR_CANDIDATES: int = 128
QR_CANDIDATE_TTL_SEC: float = 30.0


def prune_qr_candidates(
    candidates: dict[str, tuple[dict[str, Any], float]],
    now_mono: float,
    max_entries: int = MAX_QR_CANDIDATES,
    ttl_sec: float = QR_CANDIDATE_TTL_SEC,
) -> None:
    """Evict stale (> ttl_sec) and oldest entries so candidates stays <= max_entries."""
    cutoff = float(now_mono) - max(0.0, float(ttl_sec))
    stale_keys = [k for k, (_, ts) in candidates.items() if ts < cutoff]
    for key in stale_keys:
        del candidates[key]
    limit = max(1, int(max_entries))
    if len(candidates) > limit:
        overflow = len(candidates) - limit
        oldest_keys = sorted(
            candidates.keys(), key=lambda k: candidates[k][1]
        )[:overflow]
        for key in oldest_keys:
            del candidates[key]


def normalize_qr_text(text: Any) -> str:
    """Normalize a QR payload string by trimming whitespace and uppercasing."""
    if not isinstance(text, str):
        return ''
    return text.strip().upper()


def clamp_lateral_offset(
    value: Any, max_abs_m: float = MAX_LATERAL_OFFSET_M
) -> float:
    """Convert lateral offset to float and clamp safely to [-max_abs_m, +max_abs_m]."""
    if value is None:
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed):
        return 0.0
    limit = abs(float(max_abs_m))
    return max(-limit, min(limit, parsed))


def _candidate_distance_m(candidate: dict[str, Any]) -> float:
    dist = candidate.get('distance_m')
    if dist is None:
        return float('inf')
    try:
        parsed = float(dist)
    except (TypeError, ValueError):
        return float('inf')
    return parsed if math.isfinite(parsed) else float('inf')


def extract_qr_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract candidate QR detection dicts from /grab/qr_detection JSON payload."""
    if not isinstance(payload, dict):
        return []
    detections = payload.get('detections')
    if isinstance(detections, list):
        candidates = [d for d in detections if isinstance(d, dict)]
        if candidates:
            return candidates
    if 'raw_text' in payload:
        return [payload]
    return []


class MissionState(str, Enum):
    """Explicit autonomous warehouse mission states."""

    IDLE = 'IDLE'
    NAVIGATE_TO_ZONE = 'NAVIGATE_TO_ZONE'
    DETECT_AND_VERIFY = 'DETECT_AND_VERIFY'
    ALIGN_AND_PICK = 'ALIGN_AND_PICK'
    TRANSPORT = 'TRANSPORT'
    PLACE_AND_VERIFY = 'PLACE_AND_VERIFY'
    RETURN_HOME = 'RETURN_HOME'
    COMPLETED = 'COMPLETED'
    RECOVERY = 'RECOVERY'
    SAFE_STOP = 'SAFE_STOP'


ACTIVE_MISSION_STATES: frozenset[MissionState] = frozenset({
    MissionState.NAVIGATE_TO_ZONE,
    MissionState.DETECT_AND_VERIFY,
    MissionState.ALIGN_AND_PICK,
    MissionState.TRANSPORT,
    MissionState.PLACE_AND_VERIFY,
    MissionState.RETURN_HOME,
    MissionState.RECOVERY,
})


@dataclass(frozen=True)
class Pose2D:
    """Planar 2D navigation goal pose in the configured map frame."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class JointWaypoint:
    """Manipulator 3-DOF joint setpoint and segment duration."""

    mast_rotation_joint: float
    lift_joint: float
    suction_slide_joint: float
    duration_sec: float = 2.0

    def as_positions(self) -> tuple[float, float, float]:
        """Return ordered joint positions matching manipulator_controller."""
        return (
            self.mast_rotation_joint,
            self.lift_joint,
            self.suction_slide_joint,
        )


@dataclass(frozen=True)
class RackTarget:
    """Rack approach pose, QR rack filter, and AlignToRack tolerances."""

    name: str
    approach_pose: Pose2D
    expected_qr_rack_id: str | None = None
    target_standoff_m: float = 0.45
    distance_tolerance_m: float = 0.02
    yaw_tolerance_rad: float = 0.03
    target_qr: str = ''


@dataclass(frozen=True)
class DropoffSlot:
    """Target shelf slot on a different rack for placing a picked box."""

    name: str
    rack_id: str
    approach_pose: Pose2D
    shelf_height_m: float = 0.35
    target_standoff_m: float = 0.25


@dataclass(frozen=True)
class MissionConfig:
    """Parsed autonomous mission parameters, poses, racks, and joint waypoints."""

    frame_id: str
    default_rack: str
    max_retries: int
    qr_timeout_sec: float
    nav_timeout_sec: float
    align_timeout_sec: float
    manipulator_timeout_sec: float
    recovery_backoff_sec: float
    pick_dwell_sec: float
    home_pose: Pose2D
    dropoff_pose: Pose2D
    racks: dict[str, RackTarget]
    manipulator_waypoints: dict[str, JointWaypoint]
    target_qr: str = ''
    search_order: tuple[str, ...] = ()
    dropoff_slots: tuple[DropoffSlot, ...] = ()


@dataclass(frozen=True)
class TransitionResult:
    """Outcome of a single state machine transition attempt."""

    accepted: bool
    previous_state: MissionState
    new_state: MissionState
    event: str
    message: str


def _finite_float(val: Any, name: str) -> float:
    parsed = float(val)
    if not math.isfinite(parsed):
        raise ValueError(f'{name} must be finite, got {val!r}')
    return parsed


def _parse_pose2d(raw: dict[str, Any], name: str) -> Pose2D:
    if not isinstance(raw, dict):
        raise ValueError(f'{name} must be a mapping')
    for key in ('x', 'y', 'yaw'):
        if key not in raw:
            raise ValueError(f'{name} missing required key {key!r}')
    return Pose2D(
        x=_finite_float(raw['x'], f'{name}.x'),
        y=_finite_float(raw['y'], f'{name}.y'),
        yaw=_finite_float(raw['yaw'], f'{name}.yaw'),
    )


def _parse_joint_waypoint(raw: dict[str, Any], name: str) -> JointWaypoint:
    if not isinstance(raw, dict):
        raise ValueError(f'manipulator_waypoints.{name} must be a mapping')
    for key in ('mast_rotation_joint', 'lift_joint', 'suction_slide_joint'):
        if key not in raw:
            raise ValueError(f'manipulator_waypoints.{name} missing key {key!r}')
    dur = _finite_float(raw.get('duration_sec', 2.0), f'{name}.duration_sec')
    if dur <= 0.0:
        raise ValueError(f'manipulator_waypoints.{name}.duration_sec must be > 0')
    return JointWaypoint(
        mast_rotation_joint=_finite_float(
            raw['mast_rotation_joint'], f'{name}.mast_rotation_joint'
        ),
        lift_joint=_finite_float(raw['lift_joint'], f'{name}.lift_joint'),
        suction_slide_joint=_finite_float(
            raw['suction_slide_joint'], f'{name}.suction_slide_joint'
        ),
        duration_sec=dur,
    )


def parse_mission_config(raw_data: dict[str, Any]) -> MissionConfig:
    """Parse and validate mission configuration dictionary."""
    if not isinstance(raw_data, dict):
        raise ValueError('Mission config YAML root must be a mapping')
    cfg = raw_data.get('mission_config', raw_data)
    if not isinstance(cfg, dict):
        raise ValueError('mission_config section must be a mapping')

    max_retries = int(cfg.get('max_retries', 2))
    if max_retries < 0:
        raise ValueError(f'max_retries must be >= 0, got {max_retries}')

    racks_raw = cfg.get('racks')
    if not isinstance(racks_raw, dict) or not racks_raw:
        raise ValueError('mission_config.racks must be a non-empty mapping')

    racks: dict[str, RackTarget] = {}
    for rack_name, rack_raw in racks_raw.items():
        if not isinstance(rack_raw, dict):
            raise ValueError(f'racks.{rack_name} must be a mapping')
        approach = _parse_pose2d(
            rack_raw.get('approach_pose'), f'racks.{rack_name}.approach_pose'
        )
        expected_id = rack_raw.get('expected_qr_rack_id')
        racks[str(rack_name)] = RackTarget(
            name=str(rack_name),
            approach_pose=approach,
            expected_qr_rack_id=(str(expected_id) if expected_id else None),
            target_standoff_m=_finite_float(
                rack_raw.get('target_standoff_m', 0.45),
                f'racks.{rack_name}.target_standoff_m',
            ),
            distance_tolerance_m=_finite_float(
                rack_raw.get('distance_tolerance_m', 0.02),
                f'racks.{rack_name}.distance_tolerance_m',
            ),
            yaw_tolerance_rad=_finite_float(
                rack_raw.get('yaw_tolerance_rad', 0.03),
                f'racks.{rack_name}.yaw_tolerance_rad',
            ),
            target_qr=normalize_qr_text(rack_raw.get('target_qr', '')),
        )

    default_rack = str(cfg.get('default_rack', next(iter(racks.keys()))))
    if default_rack not in racks:
        raise ValueError(f'default_rack {default_rack!r} is not defined in racks')

    waypoints_raw = cfg.get('manipulator_waypoints')
    if not isinstance(waypoints_raw, dict):
        raise ValueError('mission_config.manipulator_waypoints must be a mapping')
    waypoints: dict[str, JointWaypoint] = {
        str(wp_name): _parse_joint_waypoint(wp_raw, str(wp_name))
        for wp_name, wp_raw in waypoints_raw.items()
    }
    missing_wps = [wp for wp in REQUIRED_WAYPOINTS if wp not in waypoints]
    if missing_wps:
        raise ValueError(f'Missing required manipulator waypoints: {missing_wps}')

    search_order_raw = cfg.get('search_order', [])
    if search_order_raw is None:
        search_order_raw = []
    if not isinstance(search_order_raw, list):
        raise ValueError('mission_config.search_order must be a list')
    search_order: list[str] = []
    for entry in search_order_raw:
        rack_key = str(entry)
        if rack_key not in racks:
            raise ValueError(
                f'search_order rack {rack_key!r} is not defined in racks'
            )
        search_order.append(rack_key)

    dropoff_slots_raw = cfg.get('dropoff_slots', {})
    if dropoff_slots_raw is None:
        dropoff_slots_raw = {}
    if not isinstance(dropoff_slots_raw, dict):
        raise ValueError('mission_config.dropoff_slots must be a mapping')
    dropoff_slots: list[DropoffSlot] = []
    for slot_name, slot_raw in dropoff_slots_raw.items():
        if not isinstance(slot_raw, dict):
            raise ValueError(f'dropoff_slots.{slot_name} must be a mapping')
        slot_rack_id = str(slot_raw.get('rack_id', '')).strip()
        if not slot_rack_id:
            raise ValueError(f'dropoff_slots.{slot_name} missing required key rack_id')
        dropoff_slots.append(
            DropoffSlot(
                name=str(slot_name),
                rack_id=slot_rack_id,
                approach_pose=_parse_pose2d(
                    slot_raw.get('approach_pose'),
                    f'dropoff_slots.{slot_name}.approach_pose',
                ),
                shelf_height_m=_finite_float(
                    slot_raw.get('shelf_height_m', 0.35),
                    f'dropoff_slots.{slot_name}.shelf_height_m',
                ),
                target_standoff_m=_finite_float(
                    slot_raw.get('target_standoff_m', 0.25),
                    f'dropoff_slots.{slot_name}.target_standoff_m',
                ),
            )
        )

    return MissionConfig(
        frame_id=str(cfg.get('frame_id', 'map')),
        default_rack=default_rack,
        max_retries=max_retries,
        qr_timeout_sec=_finite_float(cfg.get('qr_timeout_sec', 8.0), 'qr_timeout_sec'),
        nav_timeout_sec=_finite_float(
            cfg.get('nav_timeout_sec', 90.0), 'nav_timeout_sec'
        ),
        align_timeout_sec=_finite_float(
            cfg.get('align_timeout_sec', 20.0), 'align_timeout_sec'
        ),
        manipulator_timeout_sec=_finite_float(
            cfg.get('manipulator_timeout_sec', 15.0), 'manipulator_timeout_sec'
        ),
        recovery_backoff_sec=_finite_float(
            cfg.get('recovery_backoff_sec', 1.5), 'recovery_backoff_sec'
        ),
        pick_dwell_sec=_finite_float(cfg.get('pick_dwell_sec', 1.0), 'pick_dwell_sec'),
        home_pose=_parse_pose2d(cfg.get('home_pose'), 'home_pose'),
        dropoff_pose=_parse_pose2d(cfg.get('dropoff_pose'), 'dropoff_pose'),
        racks=racks,
        manipulator_waypoints=waypoints,
        target_qr=normalize_qr_text(cfg.get('target_qr', '')),
        search_order=tuple(search_order),
        dropoff_slots=tuple(dropoff_slots),
    )


def load_mission_config(yaml_path: str | Path) -> MissionConfig:
    """Load and validate MissionConfig from a YAML file path."""
    path = Path(yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f'Mission waypoints YAML not found: {path}')
    with path.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return parse_mission_config(data)


class MissionStateMachine:
    """Bounded-retry autonomous warehouse pick-and-place state machine."""

    def __init__(
        self,
        config: MissionConfig,
        require_qr_verification: bool = True,
        target_qr: str = '',
    ) -> None:
        """Initialize state machine in IDLE."""
        self._config = config
        self._require_qr_verification = bool(require_qr_verification)
        self._override_target_qr = normalize_qr_text(target_qr)
        self._state = MissionState.IDLE
        self._active_rack: str | None = None
        self._target_qr: str = (
            self._override_target_qr or normalize_qr_text(config.target_qr)
        )
        self._verified_qr: str | None = None
        self._verified_rack_id: str | None = None
        self._verified_lateral_offset_m = 0.0
        self._active_dropoff_slot: DropoffSlot | None = None
        self._retry_count = 0
        self._last_event = 'initialized'
        self._recovery_source_state: MissionState | None = None

    @property
    def config(self) -> MissionConfig:
        """Return immutable mission configuration."""
        return self._config

    @property
    def require_qr_verification(self) -> bool:
        """Return whether QR verification is required during DETECT_AND_VERIFY."""
        return self._require_qr_verification

    @property
    def state(self) -> MissionState:
        """Return current MissionState."""
        return self._state

    @property
    def active_rack(self) -> str | None:
        """Return active target rack identifier."""
        return self._active_rack

    @property
    def active_rack_target(self) -> RackTarget | None:
        """Return RackTarget configuration for active_rack, if set."""
        if self._active_rack is None:
            return None
        return self._config.racks.get(self._active_rack)

    @property
    def target_qr(self) -> str:
        """Return configured or active mission target QR ID (empty when unset)."""
        return self._target_qr

    def set_target_qr_override(self, target_qr: str) -> None:
        """Update override target QR ID (takes effect immediately while IDLE)."""
        self._override_target_qr = normalize_qr_text(target_qr)
        if self._state == MissionState.IDLE:
            self._target_qr = (
                self._override_target_qr
                or normalize_qr_text(self._config.target_qr)
            )

    @property
    def verified_qr(self) -> str | None:
        """Return verified QR payload text for the current mission."""
        return self._verified_qr

    @property
    def verified_lateral_offset_m(self) -> float:
        """Return lateral offset in meters from the verified QR detection."""
        return self._verified_lateral_offset_m

    @property
    def active_dropoff_slot(self) -> DropoffSlot | None:
        """Return selected DropoffSlot on a different rack from the pick source."""
        return self._active_dropoff_slot

    def select_dropoff_for_source_rack(
        self, source_rack_id: str
    ) -> DropoffSlot | None:
        """Return the first DropoffSlot whose rack_id differs from source_rack_id."""
        norm_source = (source_rack_id or '').strip().lower()
        for slot in self._config.dropoff_slots:
            if slot.rack_id.strip().lower() != norm_source:
                return slot
        return None

    def _next_search_rack(self) -> str | None:
        """Return next rack name in search_order after _active_rack, if any."""
        if not self._config.search_order or self._active_rack is None:
            return None
        try:
            idx = self._config.search_order.index(self._active_rack)
        except ValueError:
            return None
        if idx + 1 < len(self._config.search_order):
            return self._config.search_order[idx + 1]
        return None

    @property
    def retry_count(self) -> int:
        """Return number of recovery retries attempted in current mission."""
        return self._retry_count

    @property
    def last_event(self) -> str:
        """Return most recent transition/event string."""
        return self._last_event

    @property
    def recovery_source_state(self) -> MissionState | None:
        """Return state that triggered RECOVERY, if currently recovering."""
        return self._recovery_source_state

    @property
    def is_active(self) -> bool:
        """Return True while executing or recovering an active mission."""
        return self._state in ACTIVE_MISSION_STATES

    def to_status_dict(self) -> dict[str, Any]:
        """Serialize mission state snapshot for /grab/mission_state."""
        return {
            'state': self._state.value,
            'active_rack': self._active_rack,
            'target_qr': self._target_qr,
            'verified_qr': self._verified_qr,
            'verified_lateral_offset_m': self._verified_lateral_offset_m,
            'active_dropoff_slot': (
                self._active_dropoff_slot.name
                if self._active_dropoff_slot is not None
                else None
            ),
            'retry_count': self._retry_count,
            'last_event': self._last_event,
        }

    def _transition(
        self, new_state: MissionState, event: str, message: str
    ) -> TransitionResult:
        prev = self._state
        self._state = new_state
        self._last_event = event
        return TransitionResult(
            accepted=True,
            previous_state=prev,
            new_state=new_state,
            event=event,
            message=message,
        )

    def _reject(self, event: str, message: str) -> TransitionResult:
        return TransitionResult(
            accepted=False,
            previous_state=self._state,
            new_state=self._state,
            event=event,
            message=message,
        )

    def start_mission(
        self,
        rack_name: str | None = None,
        target_qr: str | None = None,
    ) -> TransitionResult:
        """Transition IDLE -> NAVIGATE_TO_ZONE for the requested or default rack."""
        if self._state != MissionState.IDLE:
            return self._reject(
                'start_rejected',
                f'Cannot start mission from state {self._state.value}; must be IDLE',
            )
        target_name = rack_name if rack_name else self._config.default_rack
        if target_name not in self._config.racks:
            return self._reject(
                'invalid_rack',
                f'Unknown target rack {target_name!r}',
            )

        rack_cfg = self._config.racks[target_name]
        self._active_rack = target_name
        self._target_qr = (
            normalize_qr_text(target_qr)
            or self._override_target_qr
            or normalize_qr_text(rack_cfg.target_qr)
            or normalize_qr_text(self._config.target_qr)
        )
        self._verified_qr = None
        self._verified_rack_id = None
        self._verified_lateral_offset_m = 0.0
        self._active_dropoff_slot = None
        self._retry_count = 0
        self._recovery_source_state = None
        target_desc = (
            f'rack {target_name!r} (target_qr={self._target_qr!r})'
            if self._target_qr
            else f'rack {target_name!r}'
        )
        return self._transition(
            MissionState.NAVIGATE_TO_ZONE,
            'mission_started',
            f'Mission started for {target_desc}',
        )

    def on_navigation_succeeded(self) -> TransitionResult:
        """Advance state after a NavigateToPose goal succeeds."""
        if self._state == MissionState.NAVIGATE_TO_ZONE:
            return self._transition(
                MissionState.DETECT_AND_VERIFY,
                'arrived_at_zone',
                'Reached target rack approach pose',
            )
        if self._state == MissionState.TRANSPORT:
            return self._transition(
                MissionState.PLACE_AND_VERIFY,
                'arrived_at_dropoff',
                'Reached dropoff zone',
            )
        if self._state == MissionState.RETURN_HOME:
            return self._transition(
                MissionState.COMPLETED,
                'mission_completed',
                'Returned home; mission completed',
            )
        return self._reject(
            'unexpected_navigation_success',
            f'Navigation success ignored in state {self._state.value}',
        )

    def matches_qr_payload(
        self, raw_text: str, valid: bool, rack_id: str | None
    ) -> bool:
        """Return True when a valid QR detection satisfies target QR or rack constraints."""
        if not isinstance(raw_text, str) or not raw_text.strip():
            return False
        if not valid:
            return False
        if self._target_qr:
            norm_full = normalize_qr_text(raw_text)
            norm_prefix = normalize_qr_text(raw_text.split('|', 1)[0])
            return norm_full == self._target_qr or norm_prefix == self._target_qr
        target = self.active_rack_target
        if target is not None and target.expected_qr_rack_id:
            norm_rack = rack_id.strip().upper() if isinstance(rack_id, str) else ''
            return norm_rack == target.expected_qr_rack_id.strip().upper()
        return True

    def select_matching_qr_candidate(
        self, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Select nearest detection dict from /grab/qr_detection matching constraints."""
        candidates = extract_qr_candidates(payload)
        matching = [
            cand
            for cand in candidates
            if self.matches_qr_payload(
                raw_text=str(cand.get('raw_text', '')),
                valid=bool(cand.get('valid', False)),
                rack_id=(
                    str(cand['rack_id']) if cand.get('rack_id') is not None else None
                ),
            )
        ]
        if not matching:
            return None
        return min(matching, key=_candidate_distance_m)

    def on_qr_payload(self, payload: dict[str, Any]) -> TransitionResult:
        """Advance DETECT_AND_VERIFY -> ALIGN_AND_PICK from a /grab/qr_detection dict."""
        if self._state != MissionState.DETECT_AND_VERIFY:
            return self._reject(
                'unexpected_qr_detection',
                f'QR verification ignored in state {self._state.value}',
            )
        matched = self.select_matching_qr_candidate(payload)
        if matched is None:
            return self._reject(
                'qr_mismatch',
                f'No QR detection matches target_qr={self._target_qr!r} '
                f'or rack={self._active_rack!r}',
            )
        raw_text = str(matched.get('raw_text', ''))
        valid = bool(matched.get('valid', False))
        rack_id = (
            str(matched['rack_id']) if matched.get('rack_id') is not None else None
        )
        lat_m = clamp_lateral_offset(matched.get('lateral_offset_m'))
        return self.on_qr_verified(
            qr_text=raw_text,
            valid=valid,
            rack_id=rack_id,
            lateral_offset_m=lat_m,
        )

    def on_qr_verified(
        self,
        qr_text: str,
        valid: bool = True,
        rack_id: str | None = None,
        lateral_offset_m: float = 0.0,
    ) -> TransitionResult:
        """Advance DETECT_AND_VERIFY -> ALIGN_AND_PICK upon valid target QR."""
        if self._state != MissionState.DETECT_AND_VERIFY:
            return self._reject(
                'unexpected_qr_detection',
                f'QR verification ignored in state {self._state.value}',
            )
        if not self.matches_qr_payload(qr_text, valid, rack_id):
            return self._reject(
                'qr_mismatch',
                f'QR {qr_text!r} does not match target rack {self._active_rack!r}',
            )

        self._verified_qr = qr_text
        self._verified_lateral_offset_m = clamp_lateral_offset(lateral_offset_m)
        source_rack = (rack_id or '').strip()
        if not source_rack and '|' in qr_text:
            parts = qr_text.split('|')
            if len(parts) >= 2:
                source_rack = parts[1].strip()
        if not source_rack and self.active_rack_target is not None:
            source_rack = (
                self.active_rack_target.expected_qr_rack_id
                or self._active_rack
                or ''
            )
        self._verified_rack_id = source_rack or None
        self._active_dropoff_slot = (
            self.select_dropoff_for_source_rack(source_rack)
            if source_rack
            else None
        )
        return self._transition(
            MissionState.ALIGN_AND_PICK,
            f'qr_verified:{qr_text}',
            f'Verified QR {qr_text!r}',
        )

    def skip_qr_verification(self) -> TransitionResult:
        """Advance DETECT_AND_VERIFY -> ALIGN_AND_PICK when verification is disabled."""
        if self._state != MissionState.DETECT_AND_VERIFY:
            return self._reject(
                'skip_qr_rejected',
                f'Cannot skip QR verification in state {self._state.value}',
            )
        if self._require_qr_verification:
            return self._reject(
                'qr_verification_required',
                'Cannot skip QR verification when require_qr_verification is True',
            )
        return self._transition(
            MissionState.ALIGN_AND_PICK,
            'qr_verification_skipped',
            'QR verification disabled; advancing to ALIGN_AND_PICK',
        )

    def on_pick_succeeded(self) -> TransitionResult:
        """Advance ALIGN_AND_PICK -> TRANSPORT after rack alignment and pickup."""
        if self._state != MissionState.ALIGN_AND_PICK:
            return self._reject(
                'unexpected_pick_success',
                f'Pick success ignored in state {self._state.value}',
            )
        if self._active_dropoff_slot is None:
            source_rack = self._verified_rack_id or ''
            if not source_rack and self.active_rack_target is not None:
                source_rack = (
                    self.active_rack_target.expected_qr_rack_id
                    or self._active_rack
                    or ''
                )
            if source_rack:
                self._active_dropoff_slot = self.select_dropoff_for_source_rack(
                    source_rack
                )
        return self._transition(
            MissionState.TRANSPORT,
            'pick_complete',
            'Rack alignment and pickup complete',
        )

    def on_place_succeeded(self) -> TransitionResult:
        """Advance PLACE_AND_VERIFY -> RETURN_HOME after placement and stow."""
        if self._state != MissionState.PLACE_AND_VERIFY:
            return self._reject(
                'unexpected_place_success',
                f'Place success ignored in state {self._state.value}',
            )
        return self._transition(
            MissionState.RETURN_HOME,
            'place_complete',
            'Placement verified; returning home',
        )

    def on_step_failed(self, reason: str = 'step_failed') -> TransitionResult:
        """Advance search or enter RECOVERY on step failure (SAFE_STOP if recovering)."""
        if self._state in (
            MissionState.IDLE,
            MissionState.COMPLETED,
            MissionState.SAFE_STOP,
        ):
            return self._reject(
                'failure_ignored',
                f'Step failure ignored in terminal/idle state {self._state.value}',
            )
        if (
            self._state == MissionState.DETECT_AND_VERIFY
            and reason == 'qr_verification_timeout'
        ):
            next_rack = self._next_search_rack()
            if next_rack is not None:
                prev_rack = self._active_rack
                self._active_rack = next_rack
                target_desc = (
                    f'Target QR {self._target_qr!r}'
                    if self._target_qr
                    else 'Valid QR'
                )
                return self._transition(
                    MissionState.NAVIGATE_TO_ZONE,
                    f'search_advance:{next_rack}',
                    f'{target_desc} not at {prev_rack!r}; '
                    f'advancing search to {next_rack!r}',
                )
        if self._state == MissionState.RECOVERY:
            self._recovery_source_state = None
            return self._transition(
                MissionState.SAFE_STOP,
                f'recovery_failed:{reason}',
                f'Failure during RECOVERY ({reason}); escalated to SAFE_STOP',
            )

        self._recovery_source_state = self._state
        return self._transition(
            MissionState.RECOVERY,
            reason,
            f'Step {self._recovery_source_state.value} failed ({reason}); entering RECOVERY',
        )

    def execute_recovery(self) -> TransitionResult:
        """Retry failed state while retry_count < max_retries, else enter SAFE_STOP."""
        if self._state != MissionState.RECOVERY:
            return self._reject(
                'recovery_rejected',
                f'Cannot execute recovery in state {self._state.value}',
            )
        if (
            self._recovery_source_state is None
            or self._retry_count >= self._config.max_retries
        ):
            self._recovery_source_state = None
            return self._transition(
                MissionState.SAFE_STOP,
                'max_retries_exceeded',
                f'Exhausted max_retries={self._config.max_retries}; entering SAFE_STOP',
            )

        self._retry_count += 1
        target_state = self._recovery_source_state
        self._recovery_source_state = None
        return self._transition(
            target_state,
            f'retry_{self._retry_count}_{target_state.value}',
            f'Retrying {target_state.value} ({self._retry_count}/{self._config.max_retries})',
        )

    def abort_mission(self, reason: str = 'operator_abort') -> TransitionResult:
        """Immediately transition any state to SAFE_STOP."""
        self._recovery_source_state = None
        return self._transition(
            MissionState.SAFE_STOP,
            reason,
            f'Mission aborted ({reason}); entered SAFE_STOP',
        )

    def on_critical_fault(
        self, reason: str = 'critical_diagnostics_fault'
    ) -> TransitionResult:
        """Transition any state to SAFE_STOP on critical diagnostic fault."""
        self._recovery_source_state = None
        return self._transition(
            MissionState.SAFE_STOP,
            reason,
            f'Critical fault ({reason}); entered SAFE_STOP',
        )

    def reset(self) -> TransitionResult:
        """Reset COMPLETED or SAFE_STOP state back to IDLE."""
        if self._state not in (
            MissionState.IDLE,
            MissionState.COMPLETED,
            MissionState.SAFE_STOP,
        ):
            return self._reject(
                'reset_rejected',
                f'Cannot reset while mission is active in {self._state.value}',
            )
        self._active_rack = None
        self._target_qr = (
            self._override_target_qr or normalize_qr_text(self._config.target_qr)
        )
        self._verified_qr = None
        self._verified_rack_id = None
        self._verified_lateral_offset_m = 0.0
        self._active_dropoff_slot = None
        self._retry_count = 0
        self._recovery_source_state = None
        return self._transition(
            MissionState.IDLE,
            'mission_reset',
            'Mission state machine reset to IDLE',
        )
