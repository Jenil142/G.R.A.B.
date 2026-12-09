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

"""Modular rack QR sweep skill stepping lift height and mast rotation."""

from dataclasses import dataclass
import math
import time
from typing import Any, Callable

from grab_manipulation.kinematics import ManipulatorGeometry
from grab_mission_manager.mission_state_machine import normalize_qr_text

DEFAULT_SHELF_HEIGHTS_M: tuple[float, ...] = (0.41, 0.56)
DEFAULT_MAST_SWEEP_ANGLES_RAD: tuple[float, ...] = (0.0, -0.48, 0.48)


@dataclass(frozen=True)
class SweepStep:
    """One (lift_joint, mast_offset_rad) camera observation pose in a rack sweep."""

    shelf_index: int
    shelf_height_m: float
    lift_m: float
    mast_offset_rad: float


@dataclass(frozen=True)
class ScannedQrRecord:
    """One decoded QR code observed during a rack sweep."""

    qr_id: str
    rack_name: str
    shelf_height_m: float
    lift_m: float
    mast_offset_rad: float
    cam_xyz: tuple[float, float, float] | None
    base_xyz: tuple[float, float, float] | None


@dataclass(frozen=True)
class SweepResult:
    """Structured outcome of a rack QR sweep pass."""

    status: str  # 'FOUND', 'NOT_FOUND', 'MOVE_FAILED', or 'ABORTED'
    rack_name: str
    target_box_id: str
    matched_record: ScannedQrRecord | None
    scanned_qrs: tuple[str, ...]
    scanned_records: tuple[ScannedQrRecord, ...]
    steps_executed: int
    move_failed: bool = False
    restore_failed: bool = False
    reason: str = ''

    @property
    def found(self) -> bool:
        """Return True when the target box QR was matched."""
        return self.status == 'FOUND' and self.matched_record is not None


def lift_for_camera_z(geom: ManipulatorGeometry, target_camera_z_m: float) -> float:
    """Compute clamped lift_joint setpoint to place the lift camera at target Z."""
    raw = float(target_camera_z_m) - (
        geom.lift_zero_carriage_z_m + geom.camera_z_offset_m
    )
    return geom.clamp_lift(raw)


def generate_sweep_plan(
    geom: ManipulatorGeometry,
    shelf_heights_m: tuple[float, ...] = DEFAULT_SHELF_HEIGHTS_M,
    mast_angles_rad: tuple[float, ...] = DEFAULT_MAST_SWEEP_ANGLES_RAD,
) -> list[SweepStep]:
    """Build ordered sweep poses across every configured shelf level and mast angle."""
    steps: list[SweepStep] = []
    for shelf_idx, height_m in enumerate(shelf_heights_m, start=1):
        lift_m = lift_for_camera_z(geom, float(height_m))
        for mast_offset in mast_angles_rad:
            steps.append(
                SweepStep(
                    shelf_index=shelf_idx,
                    shelf_height_m=float(height_m),
                    lift_m=lift_m,
                    mast_offset_rad=float(mast_offset),
                )
            )
    return steps


def qr_matches_target(
    raw_text: str, target_box_id: str, valid: bool = True
) -> bool:
    """Return True when a valid raw_text (or its '|' prefix) matches target_box_id."""
    if not valid:
        return False
    norm_target = normalize_qr_text(target_box_id)
    if not norm_target:
        return False
    norm_full = normalize_qr_text(raw_text)
    if not norm_full:
        return False
    norm_prefix = normalize_qr_text(raw_text.split('|', 1)[0])
    return norm_full == norm_target or norm_prefix == norm_target


def _extract_cam_xyz(cand: dict[str, Any]) -> tuple[float, float, float] | None:
    lat = cand.get('lateral_offset_m')
    vert = cand.get('vertical_offset_m')
    dist = cand.get('distance_m')
    if lat is None or vert is None or dist is None:
        return None
    try:
        xyz = (float(lat), float(vert), float(dist))
    except (TypeError, ValueError):
        return None
    return xyz if all(math.isfinite(v) for v in xyz) else None


def nearest_forward_mast_base(current_mast_rad: float) -> float:
    """Return the integer multiple of 2*pi closest to current_mast_rad (forward heading)."""
    two_pi = 2.0 * math.pi
    return round(float(current_mast_rad) / two_pi) * two_pi


def execute_rack_qr_sweep(
    rack_name: str,
    target_box_id: str,
    geom: ManipulatorGeometry,
    base_mast_rad: float,
    move_manipulator: Callable[[float, float, float], bool],
    get_fresh_candidates: Callable[[float], list[dict[str, Any]]],
    shelf_heights_m: tuple[float, ...] = DEFAULT_SHELF_HEIGHTS_M,
    mast_angles_rad: tuple[float, ...] = DEFAULT_MAST_SWEEP_ANGLES_RAD,
    dwell_sec: float = 1.2,
    poll_period_sec: float = 0.1,
    move_duration_sec: float = 1.2,
    is_cancelled: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.monotonic,
    log_fn: Callable[[str], None] | None = None,
) -> SweepResult:
    """
    Sweep lift height and mast rotation at a rack front, decoding QRs until match.

    Returns immediately upon matching target_box_id, or NOT_FOUND after a full pass.
    Always returns mast_rotation_joint to base_mast_rad before returning (unless aborted).
    """
    norm_target = normalize_qr_text(target_box_id)
    plan = generate_sweep_plan(geom, shelf_heights_m, mast_angles_rad)
    seen_order: list[str] = []
    seen_set: set[str] = set()
    records: list[ScannedQrRecord] = []
    steps_executed = 0

    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    def _cancelled() -> bool:
        return is_cancelled is not None and bool(is_cancelled())

    for step in plan:
        if _cancelled():
            return SweepResult(
                status='ABORTED',
                rack_name=rack_name,
                target_box_id=norm_target,
                matched_record=None,
                scanned_qrs=tuple(seen_order),
                scanned_records=tuple(records),
                steps_executed=steps_executed,
            )

        target_mast = float(base_mast_rad) + step.mast_offset_rad
        _log(
            f'QR sweep rack {rack_name}: step {steps_executed + 1}/{len(plan)} '
            f'shelf=L{step.shelf_index} (z={step.shelf_height_m:.2f}m, '
            f'lift={step.lift_m:+.3f}m, mast_offset={step.mast_offset_rad:+.2f}rad)'
        )
        moved = move_manipulator(target_mast, step.lift_m, float(move_duration_sec))
        steps_executed += 1
        if _cancelled():
            return SweepResult(
                status='ABORTED',
                rack_name=rack_name,
                target_box_id=norm_target,
                matched_record=None,
                scanned_qrs=tuple(seen_order),
                scanned_records=tuple(records),
                steps_executed=steps_executed,
            )
        if not moved:
            _log(
                f'QR sweep rack {rack_name}: manipulator move failed at step {steps_executed}'
            )
            return SweepResult(
                status='MOVE_FAILED',
                rack_name=rack_name,
                target_box_id=norm_target,
                matched_record=None,
                scanned_qrs=tuple(seen_order),
                scanned_records=tuple(records),
                steps_executed=steps_executed,
                move_failed=True,
                reason='manipulator_move_failed',
            )

        step_start = now_fn()
        dwell_deadline = step_start + max(0.05, float(dwell_sec))
        while True:
            if _cancelled():
                return SweepResult(
                    status='ABORTED',
                    rack_name=rack_name,
                    target_box_id=norm_target,
                    matched_record=None,
                    scanned_qrs=tuple(seen_order),
                    scanned_records=tuple(records),
                    steps_executed=steps_executed,
                )

            candidates = get_fresh_candidates(step_start)
            for cand in candidates:
                cand_valid = bool(cand.get('valid', True))
                if not cand_valid:
                    continue
                raw_text = str(cand.get('raw_text', '')).strip()
                norm_qr = normalize_qr_text(raw_text)
                if not norm_qr:
                    continue
                cam_xyz = _extract_cam_xyz(cand)
                base_xyz = (
                    geom.camera_optical_to_base_footprint(
                        cam_xyz[0],
                        cam_xyz[1],
                        cam_xyz[2],
                        step.mast_offset_rad,
                        step.lift_m,
                    )
                    if cam_xyz is not None
                    else None
                )
                rec = ScannedQrRecord(
                    qr_id=norm_qr,
                    rack_name=rack_name,
                    shelf_height_m=step.shelf_height_m,
                    lift_m=step.lift_m,
                    mast_offset_rad=step.mast_offset_rad,
                    cam_xyz=cam_xyz,
                    base_xyz=base_xyz,
                )
                if norm_qr not in seen_set:
                    seen_set.add(norm_qr)
                    seen_order.append(norm_qr)
                    records.append(rec)
                    _log(
                        f'QR sweep rack {rack_name}: decoded {norm_qr} at '
                        f'L{step.shelf_index} (lift={step.lift_m:+.3f}m, '
                        f'mast_offset={step.mast_offset_rad:+.2f}rad)'
                    )

                if qr_matches_target(raw_text, norm_target, valid=cand_valid):
                    _log(
                        f'QR sweep rack {rack_name}: MATCHED {norm_qr} '
                        f'at L{step.shelf_index} (lift={step.lift_m:+.3f}m, '
                        f'mast_offset={step.mast_offset_rad:+.2f}rad)'
                    )
                    restore_failed = False
                    if abs(step.mast_offset_rad) > 0.02 and not _cancelled():
                        if not move_manipulator(
                            float(base_mast_rad),
                            step.lift_m,
                            float(move_duration_sec),
                        ):
                            restore_failed = True
                            _log(
                                f'QR sweep rack {rack_name}: failed to restore '
                                f'mast forward after matching {norm_qr}'
                            )
                    return SweepResult(
                        status='FOUND',
                        rack_name=rack_name,
                        target_box_id=norm_target,
                        matched_record=rec,
                        scanned_qrs=tuple(seen_order),
                        scanned_records=tuple(records),
                        steps_executed=steps_executed,
                        restore_failed=restore_failed,
                    )

            if now_fn() >= dwell_deadline:
                break
            sleep_fn(min(float(poll_period_sec), max(0.01, dwell_deadline - now_fn())))

    restore_failed = False
    if not _cancelled():
        if not move_manipulator(float(base_mast_rad), 0.0, float(move_duration_sec)):
            restore_failed = True
            _log(
                f'QR sweep rack {rack_name}: failed to restore manipulator '
                f'to home after sweep'
            )
    _log(
        f'QR sweep rack {rack_name}: target {norm_target} NOT_FOUND '
        f'(scanned={seen_order})'
    )
    return SweepResult(
        status='NOT_FOUND',
        rack_name=rack_name,
        target_box_id=norm_target,
        matched_record=None,
        scanned_qrs=tuple(seen_order),
        scanned_records=tuple(records),
        steps_executed=steps_executed,
        restore_failed=restore_failed,
    )
