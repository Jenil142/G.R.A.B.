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

"""Unified ROS 2 mission coordinator for unknown-warehouse explore, scan, pick, and place."""

import json
import math
import os
import subprocess
import threading
import time
from typing import Callable

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from grab_interfaces.action import AlignToRack, PickBox, PlaceBox
from grab_manipulation.kinematics import MANIPULATOR_JOINTS, ManipulatorGeometry
from grab_mission_manager.mission_manager_node import (
    compute_lateral_turn_angle,
    compute_odom_turn_cmd,
    compute_pose_correction_steps,
    shortest_angular_diff,
)
from grab_mission_manager.mission_state_machine import (
    clamp_lateral_offset,
    extract_qr_candidates,
    normalize_qr_text,
    Pose2D,
    prune_qr_candidates,
)
from grab_mission_manager.rack_qr_sweep import (
    DEFAULT_MAST_SWEEP_ANGLES_RAD,
    DEFAULT_SHELF_HEIGHTS_M,
    execute_rack_qr_sweep,
    nearest_forward_mast_base,
    ScannedQrRecord,
)
from grab_mission_manager.unknown_mission_sm import (
    parse_rack_table_json,
    UnknownMissionState,
    UnknownMissionStateMachine,
    UnknownTransitionResult,
)
from grab_mission_manager.visual_servo import (
    compute_qr_alignment_deltas,
    extract_qr_center_px,
    VisualServoConfig,
)
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
import rclpy.duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
import rclpy.time
from sensor_msgs.msg import JointState
try:
    from slam_toolbox.srv import Pause as SlamPause
except ImportError:  # pragma: no cover
    SlamPause = None
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
import tf2_ros
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


DEFAULT_SAVE_MAP_PATH: str = os.path.join(
    os.path.expanduser('~'),
    '.grab_robot',
    'maps',
    'unknown_warehouse_map',
)


def verify_saved_map_files(
    map_prefix: str, min_mtime: float
) -> tuple[bool, str]:
    """Verify <prefix>.yaml and <prefix>.pgm exist, are non-empty, and are freshly written."""
    for ext in ('.yaml', '.pgm'):
        path = f'{map_prefix}{ext}'
        if not os.path.isfile(path):
            return False, f'map_file_missing:{ext}'
        try:
            st = os.stat(path)
        except OSError as exc:
            return False, f'map_file_stat_error:{ext}:{exc}'
        if st.st_size <= 0:
            return False, f'map_file_empty:{ext}'
        if st.st_mtime < float(min_mtime):
            return False, f'map_file_stale:{ext}'
    return True, ''


class UnknownWarehouseCoordinatorNode(Node):
    """Coordinate SLAM exploration, runtime rack table, QR sweep, pick, and place."""

    def __init__(self) -> None:
        """Initialize parameters, ROS 2 interfaces, state machine, and timers."""
        super().__init__('unknown_warehouse_coordinator')

        self.map_frame = str(self.declare_parameter('map_frame', 'map').value)
        self.base_frame = str(
            self.declare_parameter('base_frame', 'base_footprint').value
        )
        self.save_map_path = str(
            self.declare_parameter(
                'save_map_path',
                DEFAULT_SAVE_MAP_PATH,
            ).value
        )
        self.vacuum_release_timeout_sec = float(
            self.declare_parameter('vacuum_release_timeout_sec', 2.0).value
        )
        self.start_in_idle = bool(
            self.declare_parameter('start_in_idle', False).value
        )
        self.max_retries = int(self.declare_parameter('max_retries', 2).value)
        self.nav_timeout_sec = float(
            self.declare_parameter('nav_timeout_sec', 240.0).value
        )
        self.align_timeout_sec = float(
            self.declare_parameter('align_timeout_sec', 45.0).value
        )
        self.skill_timeout_sec = float(
            self.declare_parameter('skill_timeout_sec', 180.0).value
        )
        self.recovery_backoff_sec = float(
            self.declare_parameter('recovery_backoff_sec', 2.0).value
        )
        self.scan_standoff_m = float(
            self.declare_parameter('scan_standoff_m', 0.65).value
        )
        self.sweep_dwell_sec = float(
            self.declare_parameter('sweep_dwell_sec', 2.0).value
        )
        self.sweep_move_duration_sec = float(
            self.declare_parameter('sweep_move_duration_sec', 1.4).value
        )
        self.rear_slab_height_m = float(
            self.declare_parameter('rear_slab_height_m', 0.335).value
        )
        self.dropoff_height_m = float(
            self.declare_parameter('dropoff_height_m', 0.35).value
        )
        self.box_height_m = float(
            self.declare_parameter('box_height_m', 0.12).value
        )
        self.action_server_wait_sec = float(
            self.declare_parameter('action_server_wait_sec', 10.0).value
        )
        self.exploration_timeout_sec = float(
            self.declare_parameter('exploration_timeout_sec', 900.0).value
        )
        self.enable_visual_pick_verify = bool(
            self.declare_parameter('enable_visual_pick_verify', False).value
        )
        self.visual_pick_verify_wait_sec = float(
            self.declare_parameter('visual_pick_verify_wait_sec', 0.4).value
        )
        self.visual_pick_verify_min_dist_m = float(
            self.declare_parameter('visual_pick_verify_min_dist_m', 0.15).value
        )
        self.travel_lift_max_z_m = float(
            self.declare_parameter('travel_lift_max_z_m', 0.38).value
        )
        shelf_heights_param = list(
            self.declare_parameter(
                'sweep_shelf_heights_m', list(DEFAULT_SHELF_HEIGHTS_M)
            ).value
        )
        mast_angles_param = list(
            self.declare_parameter(
                'sweep_mast_angles_rad', list(DEFAULT_MAST_SWEEP_ANGLES_RAD)
            ).value
        )
        self.sweep_shelf_heights_m = tuple(float(h) for h in shelf_heights_param)
        self.sweep_mast_angles_rad = tuple(float(a) for a in mast_angles_param)

        self._geom = ManipulatorGeometry(rear_slab_height_m=self.rear_slab_height_m)
        self._visual_servo_cfg = VisualServoConfig()
        self._sm = UnknownMissionStateMachine(
            max_retries=self.max_retries,
            start_in_idle=self.start_in_idle,
        )

        self._lock = threading.Lock()
        self._epoch = 0
        self._active_goal_handles: list = []
        self._start_pose: Pose2D = Pose2D(x=0.0, y=0.0, yaw=0.0)
        self._start_pose_recorded = False
        self._exploration_start_mono = time.monotonic()
        self._odom_pose: tuple[float, float, float] | None = None
        self._joint_pos: dict[str, float] = dict.fromkeys(MANIPULATOR_JOINTS, 0.0)
        self._qr_candidates: dict[str, tuple[dict, float]] = {}
        self._box_attached = False
        self._matched_record: ScannedQrRecord | None = None
        self._slam_paused = False
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.mission_state_pub = self.create_publisher(
            String, '/grab/mission_state', latched_qos
        )
        self.cmd_vel_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)

        self.create_subscription(
            String, '/frontier_explorer/status', self._on_explorer_status, latched_qos
        )
        self.create_subscription(
            String, '/grab/rack_table', self._on_rack_table, latched_qos
        )
        self.create_subscription(String, '/grab/command', self._on_command, 10)
        self.create_subscription(
            String, '/grab/qr_detection', self._on_qr_detection, 10
        )
        self.create_subscription(
            Bool, '/grab/vacuum/attached', self._on_vacuum_attached, 10
        )
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(
            JointState, '/joint_states', self._on_joint_states, 10
        )

        self.create_service(Trigger, '/grab/abort_mission', self._on_abort)
        self.create_service(Trigger, '/grab/reset_mission', self._on_reset)
        self.finalize_racks_client = self.create_client(
            Trigger, '/grab/finalize_rack_table'
        )
        self.slam_pause_client = (
            self.create_client(SlamPause, '/slam_toolbox/pause_new_measurements')
            if SlamPause is not None
            else None
        )

        self.nav_client = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.align_client = ActionClient(self, AlignToRack, '/grab/align_to_rack')
        self.pick_client = ActionClient(self, PickBox, '/grab/pick_box')
        self.place_client = ActionClient(self, PlaceBox, '/grab/place_box')
        self.manip_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/manipulator_controller/follow_joint_trajectory',
        )

        self.create_timer(0.5, self._heartbeat_tick)
        self._publish_state()
        self.get_logger().info(
            f'unknown_warehouse_coordinator ready (state={self._sm.state.value}, '
            f'save_map_path={self.save_map_path})'
        )

    def _publish_state(self) -> None:
        msg = String()
        msg.data = json.dumps(self._sm.to_status_dict())
        self.mission_state_pub.publish(msg)

    def _publish_cmd_vel(self, linear_x: float = 0.0, angular_z: float = 0.0) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.twist.linear.x = float(linear_x)
        msg.twist.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(msg)

    def _heartbeat_tick(self) -> None:
        if not self._start_pose_recorded:
            pose = self._lookup_map_pose()
            if pose is not None:
                self._start_pose = Pose2D(x=pose[0], y=pose[1], yaw=pose[2])
                self._start_pose_recorded = True
                self.get_logger().info(
                    f'Recorded start pose in {self.map_frame}: '
                    f'({pose[0]:.2f}, {pose[1]:.2f}, yaw={pose[2]:.2f})'
                )

        if self._sm.state == UnknownMissionState.EXPLORING:
            elapsed = time.monotonic() - self._exploration_start_mono
            if elapsed >= self.exploration_timeout_sec:
                self.get_logger().warning(
                    f'Exploration timeout ({self.exploration_timeout_sec:.0f}s) reached; '
                    'advancing to SAVING_MAP'
                )
                self._apply_transition(self._sm.on_exploration_complete())

        self._publish_state()

    def _on_explorer_status(self, msg: String) -> None:
        status = (msg.data or '').strip().upper()
        self.get_logger().info(f'Frontier explorer status: {status}')
        if (
            status in ('EXPLORATION_COMPLETE_MAP_SAVED', 'EXPLORATION_COMPLETE_MAP_FAILED')
            and self._sm.state == UnknownMissionState.EXPLORING
        ):
            if status == 'EXPLORATION_COMPLETE_MAP_FAILED':
                self.get_logger().warning(
                    'Frontier explorer reported map save failure; '
                    'running coordinator map_saver_cli with fail-closed verification'
                )
            self._apply_transition(self._sm.on_exploration_complete())

    def _on_rack_table(self, msg: String) -> None:
        parsed = parse_rack_table_json(msg.data)
        if not parsed:
            return
        prev_names = sorted(self._sm.rack_table.keys())
        self._sm.update_rack_table(parsed)
        new_names = sorted(self._sm.rack_table.keys())
        if new_names != prev_names:
            self.get_logger().info(f'Runtime rack table updated: {new_names}')
            self._publish_state()

    def _on_command(self, msg: String) -> None:
        text = (msg.data or '').strip()
        self.get_logger().info(f'Received /grab/command: {text!r}')
        res = self._sm.on_command(text)
        if not res.accepted:
            self.get_logger().warning(f'Command rejected: {res.message}')
            self._publish_state()
            return
        self._epoch += 1
        self._matched_record = None
        self._apply_transition(res)

    def _on_qr_detection(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except (TypeError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        now_mono = time.monotonic()
        candidates = extract_qr_candidates(payload)
        with self._lock:
            for cand in candidates:
                raw_text = str(cand.get('raw_text', ''))
                norm_full = normalize_qr_text(raw_text)
                if not norm_full:
                    continue
                self._qr_candidates[norm_full] = (cand, now_mono)
                norm_prefix = normalize_qr_text(raw_text.split('|', 1)[0])
                if norm_prefix and norm_prefix != norm_full:
                    self._qr_candidates[norm_prefix] = (cand, now_mono)
            prune_qr_candidates(self._qr_candidates, now_mono)

    def _on_vacuum_attached(self, msg: Bool) -> None:
        with self._lock:
            self._box_attached = bool(msg.data)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny, cosy)
        with self._lock:
            self._odom_pose = (float(p.x), float(p.y), float(yaw))

    def _on_joint_states(self, msg: JointState) -> None:
        with self._lock:
            for idx, name in enumerate(msg.name):
                if name in self._joint_pos and idx < len(msg.position):
                    self._joint_pos[name] = float(msg.position[idx])

    def _get_mast_lift(self) -> tuple[float, float]:
        with self._lock:
            return (
                self._joint_pos.get('mast_rotation_joint', 0.0),
                self._joint_pos.get('lift_joint', 0.0),
            )

    def _get_fresh_candidates_since(self, since_mono: float) -> list[dict]:
        with self._lock:
            return [
                cand
                for cand, ts in self._qr_candidates.values()
                if ts >= since_mono and bool(cand.get('valid', False))
            ]

    def _get_fresh_qr_candidate(
        self, qr_text: str | None, max_age_sec: float = 1.5
    ) -> dict | None:
        if not qr_text:
            return None
        norm_full = normalize_qr_text(qr_text)
        norm_prefix = normalize_qr_text(qr_text.split('|', 1)[0])
        now_mono = time.monotonic()
        with self._lock:
            entry = self._qr_candidates.get(norm_full) or self._qr_candidates.get(
                norm_prefix
            )
        if entry is None or (now_mono - entry[1]) > max_age_sec:
            return None
        return entry[0]

    def _get_fresh_qr_xyz(
        self, qr_text: str | None, max_age_sec: float = 1.5
    ) -> tuple[float, float, float] | None:
        cand = self._get_fresh_qr_candidate(qr_text, max_age_sec=max_age_sec)
        if cand is None:
            return None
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

    def _visual_servo_align_qr(
        self,
        target_qr: str,
        dist_m: float,
        epoch: int | None = None,
        max_iters: int = 2,
    ) -> bool:
        """Micro-align mast yaw and lift height using live QR pixel coordinates."""
        active_epoch = self._epoch if epoch is None else epoch
        for iteration in range(max(1, int(max_iters))):
            if active_epoch != self._epoch or not rclpy.ok():
                return False
            cand = self._get_fresh_qr_candidate(target_qr, max_age_sec=1.5)
            if cand is None:
                return True
            center_px = extract_qr_center_px(cand)
            if center_px is None:
                return True

            cand_dist = cand.get('distance_m')
            try:
                use_dist = (
                    float(cand_dist)
                    if cand_dist is not None and math.isfinite(float(cand_dist)) and float(cand_dist) > 0.0
                    else float(dist_m)
                )
            except (TypeError, ValueError):
                use_dist = float(dist_m)

            res = compute_qr_alignment_deltas(
                center_px[0], center_px[1], use_dist, self._visual_servo_cfg
            )
            if res.converged:
                self.get_logger().info(
                    f'Visual-servo QR alignment converged for {target_qr} '
                    f'(err_px=({res.err_px_x:+.1f}, {res.err_px_y:+.1f}))'
                )
                return True

            cur_mast, cur_lift = self._get_mast_lift()
            self.get_logger().info(
                f'Visual-servo QR micro-align iter {iteration + 1}/{max_iters} '
                f'for {target_qr}: err_px=({res.err_px_x:+.1f}, {res.err_px_y:+.1f}) '
                f'-> d_mast={res.delta_mast_rad:+.3f}rad, d_lift={res.delta_lift_m:+.4f}m'
            )
            moved = self._move_manipulator_sync(
                cur_mast + res.delta_mast_rad,
                cur_lift + res.delta_lift_m,
                0.0,
                0.6,
                active_epoch,
            )
            if not moved or active_epoch != self._epoch:
                return False
            time.sleep(0.2)
        return True

    def _is_qr_still_on_shelf(
        self, target_qr: str, since_mono: float
    ) -> tuple[bool, float | None]:
        """Return (True, dist_m) if target_qr is freshly detected at shelf distance."""
        if not target_qr:
            return False, None
        norm_full = normalize_qr_text(target_qr)
        norm_prefix = normalize_qr_text(target_qr.split('|', 1)[0])
        with self._lock:
            entry = self._qr_candidates.get(norm_full) or self._qr_candidates.get(
                norm_prefix
            )
        if entry is None:
            return False, None
        cand, ts = entry
        if ts < since_mono or not bool(cand.get('valid', True)):
            return False, None
        raw_dist = cand.get('distance_m')
        if raw_dist is None:
            return True, None
        try:
            dist_val = float(raw_dist)
        except (TypeError, ValueError):
            return True, None
        if not math.isfinite(dist_val):
            return True, None
        if dist_val >= self.visual_pick_verify_min_dist_m:
            return True, dist_val
        return False, dist_val

    def _ensure_travel_lift_height(self, epoch: int) -> bool:
        """Lower lift carriage to travel_lift_max_z_m before TRANSPORT to prevent mast sway."""
        if self.travel_lift_max_z_m <= 0.0:
            return True
        max_travel_lift_m = self._geom.lift_from_tcp_z(self.travel_lift_max_z_m)
        cur_mast, cur_lift = self._get_mast_lift()
        if cur_lift <= max_travel_lift_m + 0.01:
            return True
        self.get_logger().info(
            f'Lowering lift carriage from {cur_lift:+.3f}m '
            f'(z={self._geom.tcp_z_from_lift(cur_lift):.3f}m) to travel height '
            f'{max_travel_lift_m:+.3f}m (z={self.travel_lift_max_z_m:.3f}m) '
            'before TRANSPORT navigation'
        )
        return self._move_manipulator_sync(
            cur_mast, max_travel_lift_m, 0.0, 1.2, epoch
        )

    def _lookup_map_pose(self) -> tuple[float, float, float] | None:
        try:
            tf = self._tf_buffer.lookup_transform(
                self.map_frame,
                self.base_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.2),
            )
        except Exception:
            return None
        t = tf.transform.translation
        q = tf.transform.rotation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return (float(t.x), float(t.y), math.atan2(siny, cosy))

    def _cancel_active_goals(self) -> None:
        handles = list(self._active_goal_handles)
        self._active_goal_handles.clear()
        for handle in handles:
            try:
                handle.cancel_goal_async()
            except Exception:
                pass

    def _on_abort(
        self, _req: Trigger.Request, resp: Trigger.Response
    ) -> Trigger.Response:
        self._epoch += 1
        self._cancel_active_goals()
        self._publish_cmd_vel(0.0, 0.0)
        res = self._sm.abort('operator_abort')
        self._publish_state()
        resp.success = True
        resp.message = res.message
        return resp

    def _on_reset(
        self, _req: Trigger.Request, resp: Trigger.Response
    ) -> Trigger.Response:
        self._epoch += 1
        self._cancel_active_goals()
        self._publish_cmd_vel(0.0, 0.0)
        self._matched_record = None
        res = self._sm.reset()
        self._publish_state()
        resp.success = True
        resp.message = res.message
        return resp

    def _post_worker_result(self, epoch: int, callback: Callable[[], None]) -> None:
        if epoch != self._epoch or not rclpy.ok():
            return
        holder: dict[str, object] = {}

        def _run() -> None:
            t = holder.get('timer')
            if t is not None:
                t.cancel()
                self.destroy_timer(t)
            if epoch != self._epoch:
                return
            callback()

        holder['timer'] = self.create_timer(0.01, _run)

    def _apply_transition(self, res: UnknownTransitionResult) -> None:
        if not res.accepted:
            return
        self._publish_state()
        self.get_logger().info(
            f'State transition: {res.previous_state.value} -> '
            f'{res.new_state.value} ({res.event})'
        )
        self._enter_state(res.new_state)

    def _fail_step(self, epoch: int, reason: str) -> None:
        if epoch != self._epoch:
            return
        self._cancel_active_goals()
        self._publish_cmd_vel(0.0, 0.0)
        self._epoch += 1
        self._apply_transition(self._sm.on_step_failed(reason))

    def _enter_state(self, state: UnknownMissionState) -> None:
        epoch = self._epoch
        if state in (
            UnknownMissionState.EXPLORING,
            UnknownMissionState.IDLE,
            UnknownMissionState.SAFE_STOP,
        ):
            return

        worker_map = {
            UnknownMissionState.SAVING_MAP: self._saving_map_worker,
            UnknownMissionState.RETURNING_START: self._returning_start_worker,
            UnknownMissionState.NAV_TO_RACK: self._nav_to_rack_worker,
            UnknownMissionState.ALIGN_TO_RACK: self._align_to_rack_worker,
            UnknownMissionState.SCANNING_RACK: self._scanning_rack_worker,
            UnknownMissionState.ALIGN_AND_PICK: self._align_and_pick_worker,
            UnknownMissionState.TRANSPORT: self._transport_worker,
            UnknownMissionState.PLACE_AND_VERIFY: self._place_and_verify_worker,
            UnknownMissionState.RECOVERY: self._recovery_worker,
        }
        worker = worker_map.get(state)
        if worker is not None:
            threading.Thread(target=worker, args=(epoch,), daemon=True).start()

    def _call_action_sync(
        self,
        client: ActionClient,
        make_goal: Callable[[], object],
        label: str,
        timeout_sec: float,
        epoch: int,
    ) -> tuple[bool, object | None, str]:
        wait_deadline = time.monotonic() + max(1.0, self.action_server_wait_sec)
        while not client.server_is_ready():
            if epoch != self._epoch or not rclpy.ok():
                return False, None, f'{label}_aborted'
            if time.monotonic() >= wait_deadline:
                return False, None, f'{label}_server_unavailable'
            time.sleep(0.05)

        send_ev = threading.Event()
        send_holder: dict[str, object] = {}
        send_fut = client.send_goal_async(make_goal())
        send_fut.add_done_callback(
            lambda f: (send_holder.setdefault('fut', f), send_ev.set())
        )
        send_deadline = time.monotonic() + 10.0
        while not send_ev.wait(timeout=0.05):
            if epoch != self._epoch or not rclpy.ok():
                return False, None, f'{label}_aborted'
            if time.monotonic() >= send_deadline:
                return False, None, f'{label}_send_timeout'

        try:
            goal_handle = send_holder['fut'].result()
        except Exception as exc:
            return False, None, f'{label}_send_error:{exc}'
        if goal_handle is None or not goal_handle.accepted:
            return False, None, f'{label}_goal_rejected'

        self._active_goal_handles.append(goal_handle)
        res_ev = threading.Event()
        res_holder: dict[str, object] = {}
        res_fut = goal_handle.get_result_async()
        res_fut.add_done_callback(
            lambda f: (res_holder.setdefault('fut', f), res_ev.set())
        )
        res_deadline = time.monotonic() + max(1.0, float(timeout_sec))
        while not res_ev.wait(timeout=0.05):
            if epoch != self._epoch or not rclpy.ok():
                try:
                    goal_handle.cancel_goal_async()
                except Exception:
                    pass
                if goal_handle in self._active_goal_handles:
                    self._active_goal_handles.remove(goal_handle)
                return False, None, f'{label}_aborted'
            if time.monotonic() >= res_deadline:
                try:
                    goal_handle.cancel_goal_async()
                except Exception:
                    pass
                if goal_handle in self._active_goal_handles:
                    self._active_goal_handles.remove(goal_handle)
                return False, None, f'{label}_timeout'

        if goal_handle in self._active_goal_handles:
            self._active_goal_handles.remove(goal_handle)
        try:
            wrapped = res_holder['fut'].result()
        except Exception as exc:
            return False, None, f'{label}_result_error:{exc}'
        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            return False, wrapped.result, f'{label}_status_{wrapped.status}'
        return True, wrapped.result, ''

    def _build_nav_goal(self, pose: Pose2D) -> NavigateToPose.Goal:
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.map_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(pose.x)
        goal.pose.pose.position.y = float(pose.y)
        goal.pose.pose.position.z = 0.0
        goal.pose.pose.orientation.z = math.sin(pose.yaw * 0.5)
        goal.pose.pose.orientation.w = math.cos(pose.yaw * 0.5)
        return goal

    def _build_align_goal(
        self,
        rack_id: str,
        target_standoff_m: float,
        distance_tol_m: float = 0.03,
        yaw_tol_rad: float = 0.04,
    ) -> AlignToRack.Goal:
        goal = AlignToRack.Goal()
        goal.rack_id = rack_id
        goal.target_standoff_m = float(target_standoff_m)
        goal.lateral_offset_m = 0.0
        goal.distance_tolerance_m = float(distance_tol_m)
        goal.yaw_tolerance_rad = float(yaw_tol_rad)
        goal.timeout_sec = float(self.align_timeout_sec)
        return goal

    def _move_manipulator_sync(
        self,
        mast_rad: float,
        lift_m: float,
        slide_m: float,
        duration_sec: float,
        epoch: int,
    ) -> bool:
        def _make_goal() -> FollowJointTrajectory.Goal:
            traj = JointTrajectory()
            traj.joint_names = list(MANIPULATOR_JOINTS)
            pt = JointTrajectoryPoint()
            pt.positions = [
                self._geom.clamp_mast(mast_rad),
                self._geom.clamp_lift(lift_m),
                self._geom.clamp_slide(slide_m),
            ]
            pt.velocities = [0.0, 0.0, 0.0]
            dur = max(0.2, float(duration_sec))
            sec = int(math.floor(dur))
            nanosec = int(round((dur - sec) * 1e9))
            pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
            traj.points = [pt]
            goal = FollowJointTrajectory.Goal()
            goal.trajectory = traj
            return goal

        ok, res, _ = self._call_action_sync(
            self.manip_client,
            _make_goal,
            'manip_move',
            timeout_sec=max(12.0, duration_sec * 5.0),
            epoch=epoch,
        )
        return (
            ok
            and res is not None
            and res.error_code == FollowJointTrajectory.Result.SUCCESSFUL
        )

    def _drive_odom_distance(
        self,
        distance_m: float,
        speed_mps: float,
        timeout_sec: float = 20.0,
        epoch: int | None = None,
    ) -> bool:
        target_dist = abs(float(distance_m))
        if target_dist < 1e-4:
            self._publish_cmd_vel(0.0, 0.0)
            return True
        wait_end = time.monotonic() + 3.0
        start_pose = None
        while start_pose is None and time.monotonic() < wait_end:
            if epoch is not None and epoch != self._epoch:
                return False
            with self._lock:
                start_pose = self._odom_pose
            if start_pose is None:
                time.sleep(0.05)
        if start_pose is None:
            return False

        sx, sy, _ = start_pose
        vx = math.copysign(abs(float(speed_mps)), float(distance_m))
        deadline = time.monotonic() + max(1.0, float(timeout_sec))
        traveled = 0.0
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                if epoch is not None and epoch != self._epoch:
                    return False
                with self._lock:
                    cur = self._odom_pose
                if cur is not None:
                    traveled = math.hypot(cur[0] - sx, cur[1] - sy)
                    if traveled >= target_dist:
                        return True
                self._publish_cmd_vel(linear_x=vx, angular_z=0.0)
                time.sleep(0.05)
            return traveled >= target_dist
        finally:
            self._publish_cmd_vel(0.0, 0.0)

    def _turn_odom_angle(
        self,
        angle_rad: float,
        angular_speed: float = 0.45,
        timeout_sec: float = 25.0,
        epoch: int | None = None,
    ) -> bool:
        if abs(float(angle_rad)) <= 0.03:
            self._publish_cmd_vel(0.0, 0.0)
            return True
        wait_end = time.monotonic() + 3.0
        start_pose = None
        while start_pose is None and time.monotonic() < wait_end:
            if epoch is not None and epoch != self._epoch:
                return False
            with self._lock:
                start_pose = self._odom_pose
            if start_pose is None:
                time.sleep(0.05)
        if start_pose is None:
            return False

        _, _, yaw0 = start_pose
        target_yaw = math.atan2(
            math.sin(yaw0 + float(angle_rad)),
            math.cos(yaw0 + float(angle_rad)),
        )
        deadline = time.monotonic() + max(1.0, float(timeout_sec))
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                if epoch is not None and epoch != self._epoch:
                    return False
                with self._lock:
                    cur = self._odom_pose
                if cur is not None:
                    cmd_z = compute_odom_turn_cmd(
                        target_yaw, cur[2], max_speed=angular_speed, tol_rad=0.03
                    )
                    if cmd_z == 0.0:
                        return True
                    self._publish_cmd_vel(linear_x=0.0, angular_z=cmd_z)
                time.sleep(0.05)
            return False
        finally:
            self._publish_cmd_vel(0.0, 0.0)

    def _correct_pose_to_approach(self, pose: Pose2D, epoch: int) -> bool:
        map_pose = self._lookup_map_pose()
        if map_pose is None:
            return True
        mx, my, myaw = map_pose
        move_turn, move_dist, final_turn = compute_pose_correction_steps(
            mx, my, myaw, pose.x, pose.y, pose.yaw
        )
        if move_dist > 0.08 and move_dist < 1.2:
            if not self._turn_odom_angle(move_turn, epoch=epoch):
                self.get_logger().warning(
                    'Pose correction initial turn failed; aborting alignment'
                )
                return False
            if epoch != self._epoch:
                return False
            if not self._drive_odom_distance(
                move_dist, 0.12, timeout_sec=20.0, epoch=epoch
            ):
                self.get_logger().warning(
                    'Pose correction drive failed; aborting alignment'
                )
                return False
            if epoch != self._epoch:
                return False
            post = self._lookup_map_pose()
            if post is not None:
                final_turn = shortest_angular_diff(pose.yaw, post[2])
        if abs(final_turn) > 0.06:
            if not self._turn_odom_angle(final_turn, epoch=epoch):
                self.get_logger().warning(
                    'Pose correction final turn failed; aborting alignment'
                )
                return False
        return True

    def _saving_map_worker(self, epoch: int) -> None:
        yaml_path = f'{self.save_map_path}.yaml'
        pgm_path = f'{self.save_map_path}.pgm'
        parent_dir = os.path.dirname(self.save_map_path) or '.'
        try:
            os.makedirs(parent_dir, exist_ok=True)
        except OSError as exc:
            self.get_logger().error(
                f'Failed to create map directory {parent_dir!r}: {exc}'
            )
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'map_save_dir_error')
            )
            return

        save_start_wall = time.time()
        self.get_logger().info(
            f'Saving map to {self.save_map_path} via map_saver_cli'
        )
        try:
            proc = subprocess.run(
                [
                    'ros2',
                    'run',
                    'nav2_map_server',
                    'map_saver_cli',
                    '-f',
                    self.save_map_path,
                    '--ros-args',
                    '-p',
                    'map_subscribe_transient_local:=true',
                ],
                timeout=30.0,
                check=False,
            )
        except Exception as exc:
            self.get_logger().error(f'map_saver_cli invocation failed: {exc}')
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'map_saver_cli_exception')
            )
            return

        if epoch != self._epoch or not rclpy.ok():
            return

        if proc.returncode != 0:
            self.get_logger().error(
                f'map_saver_cli exited with non-zero code {proc.returncode}'
            )
            self._post_worker_result(
                epoch,
                lambda: self._fail_step(
                    epoch, f'map_saver_cli_rc_{proc.returncode}'
                ),
            )
            return

        files_ok, verify_err = verify_saved_map_files(
            self.save_map_path, min_mtime=save_start_wall - 1.0
        )
        if not files_ok:
            self.get_logger().error(
                f'Map file verification failed for {self.save_map_path}: {verify_err}'
            )
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, verify_err)
            )
            return

        if self.finalize_racks_client.wait_for_service(timeout_sec=5.0):
            fin_ev = threading.Event()
            fin_holder: dict[str, object] = {}
            fin_fut = self.finalize_racks_client.call_async(Trigger.Request())
            fin_fut.add_done_callback(
                lambda f: (fin_holder.setdefault('fut', f), fin_ev.set())
            )
            if fin_ev.wait(timeout=30.0):
                try:
                    fin_resp = fin_holder['fut'].result()
                    self.get_logger().info(
                        f'/grab/finalize_rack_table -> success={fin_resp.success}, '
                        f'msg={fin_resp.message}'
                    )
                except Exception as exc:
                    self.get_logger().warning(
                        f'/grab/finalize_rack_table failed: {exc}'
                    )
            else:
                self.get_logger().warning('/grab/finalize_rack_table timed out (30s)')
            time.sleep(0.6)

        # Keep SLAM active during open-aisle navigation so wheel-slip is corrected;
        # close-range docking pauses SLAM temporarily around PickBox/PlaceBox.
        self._set_slam_paused(False)

        wait_deadline = time.monotonic() + 8.0
        while not self._sm.rack_table and time.monotonic() < wait_deadline:
            if epoch != self._epoch or not rclpy.ok():
                return
            time.sleep(0.2)

        self.get_logger().info(
            f'Map verified (yaml={os.path.isfile(yaml_path)}, '
            f'pgm={os.path.isfile(pgm_path)}), '
            f'runtime racks={sorted(self._sm.rack_table.keys())}'
        )
        self._post_worker_result(
            epoch, lambda: self._apply_transition(self._sm.on_map_saved())
        )

    def _returning_start_worker(self, epoch: int) -> None:
        cur = self._lookup_map_pose()
        if cur is not None:
            dist = math.hypot(
                cur[0] - self._start_pose.x, cur[1] - self._start_pose.y
            )
            if dist <= 0.35:
                self.get_logger().info(
                    f'Already within {dist:.2f}m of start pose; entering IDLE'
                )
                self._post_worker_result(
                    epoch,
                    lambda: self._apply_transition(self._sm.on_returned_to_start()),
                )
                return

        ok, _, err = self._call_action_sync(
            self.nav_client,
            lambda: self._build_nav_goal(self._start_pose),
            'return_to_start',
            timeout_sec=self.nav_timeout_sec,
            epoch=epoch,
        )
        if epoch != self._epoch:
            return
        if not ok:
            reason = err or 'return_to_start_failed'
            self.get_logger().error(
                f'Return-to-start nav failed ({reason}); NOT entering IDLE'
            )

            def _handle_return_failed() -> None:
                if epoch != self._epoch:
                    return
                self._cancel_active_goals()
                self._publish_cmd_vel(0.0, 0.0)
                self._epoch += 1
                self._apply_transition(
                    self._sm.on_return_to_start_failed(reason)
                )

            self._post_worker_result(epoch, _handle_return_failed)
            return
        self._post_worker_result(
            epoch, lambda: self._apply_transition(self._sm.on_returned_to_start())
        )

    def _nav_to_rack_worker(self, epoch: int) -> None:
        rack = self._sm.active_rack_entry
        if rack is None or rack.primary_approach is None:
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'missing_source_rack_approach')
            )
            return
        pose = rack.primary_approach.to_pose2d()
        self.get_logger().info(
            f'Navigating to rack {rack.name} approach '
            f'({pose.x:.2f}, {pose.y:.2f}, yaw={pose.yaw:.2f})'
        )
        ok, _, err = self._call_action_sync(
            self.nav_client,
            lambda: self._build_nav_goal(pose),
            f'nav_to_rack_{rack.name}',
            timeout_sec=self.nav_timeout_sec,
            epoch=epoch,
        )
        if epoch != self._epoch:
            return
        if not ok:
            self._post_worker_result(epoch, lambda: self._fail_step(epoch, err))
            return
        self._post_worker_result(
            epoch,
            lambda: self._apply_transition(self._sm.on_nav_to_rack_succeeded()),
        )

    def _align_to_rack_worker(self, epoch: int) -> None:
        rack = self._sm.active_rack_entry
        if rack is None or rack.primary_approach is None:
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'missing_align_rack')
            )
            return
        if not self._correct_pose_to_approach(rack.primary_approach.to_pose2d(), epoch):
            if epoch != self._epoch:
                return
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'pose_correction_failed')
            )
            return
        if epoch != self._epoch:
            return

        ok, res, err = self._call_action_sync(
            self.align_client,
            lambda: self._build_align_goal(
                rack_id=rack.name,
                target_standoff_m=self.scan_standoff_m,
                distance_tol_m=0.05,
                yaw_tol_rad=0.05,
            ),
            f'align_to_rack_{rack.name}',
            timeout_sec=self.align_timeout_sec + 10.0,
            epoch=epoch,
        )
        if epoch != self._epoch:
            return
        if not ok or res is None or not bool(res.success):
            self.get_logger().warning(
                f'AlignToRack at rack {rack.name} returned {err}; proceeding to QR sweep'
            )
        self._post_worker_result(
            epoch,
            lambda: self._apply_transition(self._sm.on_align_to_rack_succeeded()),
        )

    def _scanning_rack_worker(self, epoch: int) -> None:
        rack = self._sm.active_rack_entry
        cmd = self._sm.active_command
        if rack is None or cmd is None:
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'missing_scan_context')
            )
            return

        cur_mast, _ = self._get_mast_lift()
        base_mast = nearest_forward_mast_base(cur_mast)
        result = execute_rack_qr_sweep(
            rack_name=rack.name,
            target_box_id=cmd.box_id,
            geom=self._geom,
            base_mast_rad=base_mast,
            move_manipulator=lambda mast, lift, dur: self._move_manipulator_sync(
                mast, lift, 0.0, dur, epoch
            ),
            get_fresh_candidates=self._get_fresh_candidates_since,
            shelf_heights_m=self.sweep_shelf_heights_m,
            mast_angles_rad=self.sweep_mast_angles_rad,
            dwell_sec=self.sweep_dwell_sec,
            move_duration_sec=self.sweep_move_duration_sec,
            is_cancelled=lambda: epoch != self._epoch or not rclpy.ok(),
            log_fn=self.get_logger().info,
        )
        if epoch != self._epoch:
            return
        if result.move_failed or result.status == 'MOVE_FAILED':
            reason = result.reason or 'manipulator_move_failed'
            self.get_logger().error(
                f'QR sweep on rack {rack.name} failed due to manipulator error: {reason}'
            )
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, reason)
            )
            return
        if result.restore_failed:
            self.get_logger().warning(
                f'QR sweep on rack {rack.name} failed to restore manipulator pose'
            )
        if result.found and result.matched_record is not None:
            self._matched_record = result.matched_record
            self._post_worker_result(
                epoch,
                lambda: self._apply_transition(
                    self._sm.on_scan_found(
                        result.matched_record.qr_id, result.scanned_qrs
                    )
                ),
            )
            return

        self._post_worker_result(
            epoch,
            lambda: self._apply_transition(
                self._sm.on_scan_not_found(result.scanned_qrs)
            ),
        )

    def _set_slam_paused(self, desired_paused: bool) -> None:
        """Toggle /slam_toolbox/pause_new_measurements only when state differs."""
        if (
            self.slam_pause_client is None
            or SlamPause is None
            or self._slam_paused == bool(desired_paused)
        ):
            return
        if not self.slam_pause_client.wait_for_service(timeout_sec=2.0):
            return
        ev = threading.Event()
        holder: dict[str, object] = {}
        fut = self.slam_pause_client.call_async(SlamPause.Request())
        fut.add_done_callback(lambda f: (holder.setdefault('fut', f), ev.set()))
        if ev.wait(timeout=4.0):
            try:
                resp = holder['fut'].result()
                self._slam_paused = bool(resp.status)
                self.get_logger().info(
                    f'/slam_toolbox/pause_new_measurements -> status={self._slam_paused}'
                )
            except Exception as exc:
                self.get_logger().warning(f'SLAM pause toggle failed: {exc}')

    def _align_and_pick_worker(self, epoch: int) -> None:
        self._set_slam_paused(True)
        try:
            self._align_and_pick_body(epoch)
        finally:
            self._set_slam_paused(False)

    def _align_and_pick_body(self, epoch: int) -> None:
        verified_qr = self._sm.verified_qr or ''
        rack = self._sm.active_rack_entry
        rack_name = rack.name if rack else ''

        lat_m = 0.0
        target_lift_m = 0.0
        if self._matched_record is not None:
            if self._matched_record.base_xyz is not None:
                lat_m = clamp_lateral_offset(
                    -self._matched_record.base_xyz[1], max_abs_m=0.80
                )
                target_lift_m = self._geom.lift_from_tcp_z(
                    self._matched_record.base_xyz[2]
                )
            else:
                target_lift_m = self._matched_record.lift_m
        else:
            fresh_pre = self._get_fresh_qr_xyz(verified_qr, max_age_sec=3.0)
            if fresh_pre is not None:
                lat_m = clamp_lateral_offset(fresh_pre[0], max_abs_m=0.80)

        # 1. Deterministic odom lateral centering onto the matched box slot
        if abs(lat_m) > 0.04:
            turn_angle = compute_lateral_turn_angle(lat_m)
            self.get_logger().info(
                f'Odom lateral centering for {verified_qr}: '
                f'lat_m={lat_m:+.3f}m, turn={turn_angle:+.3f}rad'
            )
            self._turn_odom_angle(turn_angle, epoch=epoch)
            if epoch != self._epoch:
                return
            self._drive_odom_distance(abs(lat_m), 0.12, timeout_sec=20.0, epoch=epoch)
            if epoch != self._epoch:
                return
            self._turn_odom_angle(-turn_angle, epoch=epoch)
            if epoch != self._epoch:
                return

        # 2. Ensure lift is at matched shelf height and mast faces forward
        cur_mast, _ = self._get_mast_lift()
        base_mast = nearest_forward_mast_base(cur_mast)
        self._move_manipulator_sync(base_mast, target_lift_m, 0.0, 1.4, epoch)
        if epoch != self._epoch:
            return

        # 3. Square yaw at close standoff before visual servoing
        align_ok, align_res, align_err = self._call_action_sync(
            self.align_client,
            lambda: self._build_align_goal(
                rack_id=rack_name,
                target_standoff_m=0.25,
                distance_tol_m=0.03,
                yaw_tol_rad=0.04,
            ),
            'pick_align_to_rack',
            timeout_sec=self.align_timeout_sec + 10.0,
            epoch=epoch,
        )
        if epoch != self._epoch:
            return
        if not align_ok or align_res is None or not bool(align_res.success):
            self.get_logger().warning(
                f'Close align_to_rack returned {align_err}; continuing to visual servo'
            )

        # 4. Close-range visual servo + odom roll-in on target QR
        last_xyz = self._get_fresh_qr_xyz(verified_qr, max_age_sec=3.0)
        if last_xyz is None:
            wait_end = time.monotonic() + 3.0
            while time.monotonic() < wait_end:
                if epoch != self._epoch:
                    return
                last_xyz = self._get_fresh_qr_xyz(verified_qr, max_age_sec=2.0)
                if last_xyz is not None:
                    break
                time.sleep(0.05)

        last_xyz_mono: float | None = time.monotonic() if last_xyz is not None else None
        servo_start = time.monotonic()
        servo_deadline = servo_start + 45.0
        try:
            while rclpy.ok() and time.monotonic() < servo_deadline:
                if epoch != self._epoch:
                    return
                now_mono = time.monotonic()
                fresh = self._get_fresh_qr_xyz(verified_qr, max_age_sec=1.5)
                if fresh is not None:
                    last_xyz = fresh
                    last_xyz_mono = now_mono
                if fresh is not None and fresh[2] <= 0.23:
                    break
                if (
                    last_xyz is not None
                    and last_xyz_mono is not None
                    and (now_mono - last_xyz_mono) <= 4.0
                    and last_xyz[2] <= 0.23
                ):
                    break
                if last_xyz is None and (now_mono - servo_start) > 6.0:
                    break
                if last_xyz_mono is not None and (now_mono - last_xyz_mono) > 4.0:
                    break
                cur_lat = fresh[0] if fresh is not None else 0.0
                w_cmd = max(-0.25, min(0.25, -1.8 * cur_lat))
                self._publish_cmd_vel(linear_x=0.07, angular_z=w_cmd)
                time.sleep(0.05)
        finally:
            self._publish_cmd_vel(0.0, 0.0)

        if epoch != self._epoch:
            return
        time.sleep(0.3)
        final_xyz = self._get_fresh_qr_xyz(verified_qr, max_age_sec=2.0) or last_xyz
        if final_xyz is None or abs(final_xyz[0]) > 0.16:
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'qr_lost_during_docking')
            )
            return

        lat_final, vert_final, dist_final = final_xyz
        d_rem = max(0.0, min(0.10, dist_final - 0.165))
        if d_rem > 1e-3:
            self._drive_odom_distance(d_rem, 0.05, timeout_sec=12.0, epoch=epoch)
            if epoch != self._epoch:
                return

        if not self._visual_servo_align_qr(
            verified_qr, dist_final, epoch=epoch, max_iters=2
        ):
            if epoch != self._epoch:
                return
        refreshed_xyz = self._get_fresh_qr_xyz(verified_qr, max_age_sec=1.0)
        if refreshed_xyz is not None:
            lat_final, vert_final, dist_final = refreshed_xyz
            final_xyz = refreshed_xyz

        for pick_attempt in range(2):
            _, cur_lift = self._get_mast_lift()
            box_z_base = (
                self._geom.lift_zero_carriage_z_m
                + cur_lift
                + self._geom.camera_z_offset_m
                - vert_final
            )
            target_x_base = 0.135 + min(0.165, dist_final) + 0.060
            target_y_base = -lat_final
            self.get_logger().info(
                f'Calling PickBox (attempt {pick_attempt + 1}/2) for {verified_qr}: '
                f'base_xyz=({target_x_base:.3f}, {target_y_base:.3f}, {box_z_base:.3f}) '
                f'from cam_xyz={final_xyz}'
            )

            def _make_pick_goal() -> PickBox.Goal:
                g = PickBox.Goal()
                g.box_id = verified_qr
                g.target_frame = 'base_footprint'
                g.has_target_pose = True
                g.target_box_position = Point(
                    x=float(target_x_base),
                    y=float(target_y_base),
                    z=float(box_z_base),
                )
                g.slab_height_m = float(self.rear_slab_height_m)
                g.box_height_m = float(self.box_height_m)
                g.timeout_sec = float(self.skill_timeout_sec)
                return g

            pick_ok, pick_res, pick_err = self._call_action_sync(
                self.pick_client,
                _make_pick_goal,
                'pick_box',
                timeout_sec=self.skill_timeout_sec + 10.0,
                epoch=epoch,
            )
            if epoch != self._epoch:
                return
            if (
                not pick_ok
                or pick_res is None
                or not bool(pick_res.success)
                or not bool(pick_res.stowed_on_slab)
            ):
                reason = pick_err or 'pick_box_result_failed'
                self._post_worker_result(epoch, lambda: self._fail_step(epoch, reason))
                return

            if not self.enable_visual_pick_verify:
                break

            verify_since = time.monotonic()
            time.sleep(max(0.05, self.visual_pick_verify_wait_sec))
            if epoch != self._epoch:
                return
            still_present, seen_dist = self._is_qr_still_on_shelf(
                verified_qr, verify_since
            )
            if not still_present:
                break

            if pick_attempt == 0:
                self.get_logger().warning(
                    f'Visual pick verify: target QR {verified_qr} still detected on shelf '
                    f'(dist_m={seen_dist}); triggering one clean PickBox retry'
                )
                self._visual_servo_align_qr(
                    verified_qr,
                    seen_dist if seen_dist is not None else dist_final,
                    epoch=epoch,
                    max_iters=2,
                )
                if epoch != self._epoch:
                    return
                retry_xyz = self._get_fresh_qr_xyz(verified_qr, max_age_sec=1.5)
                if retry_xyz is not None:
                    lat_final, vert_final, dist_final = retry_xyz
                    final_xyz = retry_xyz
            else:
                self.get_logger().error(
                    f'Visual pick verify failed after retry: {verified_qr} still visible '
                    f'on shelf (dist_m={seen_dist})'
                )
                self._post_worker_result(
                    epoch, lambda: self._fail_step(epoch, 'visual_pick_verify_failed')
                )
                return

        # 5. Back out cleanly before Nav2 transport
        self._drive_odom_distance(-0.45, -0.10, timeout_sec=15.0, epoch=epoch)
        if epoch != self._epoch:
            return
        self._post_worker_result(
            epoch, lambda: self._apply_transition(self._sm.on_pick_succeeded())
        )

    def _transport_worker(self, epoch: int) -> None:
        dest = self._sm.dest_rack_entry
        if dest is None or dest.primary_approach is None:
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'missing_dest_rack_approach')
            )
            return
        if not self._ensure_travel_lift_height(epoch):
            if epoch != self._epoch:
                return
            self.get_logger().warning(
                'Failed lowering lift to travel_lift_max_z_m; continuing TRANSPORT'
            )
        pose = dest.primary_approach.to_pose2d()
        self.get_logger().info(
            f'Transporting {self._sm.verified_qr} to rack {dest.name} '
            f'({pose.x:.2f}, {pose.y:.2f}, yaw={pose.yaw:.2f})'
        )
        ok, _, err = self._call_action_sync(
            self.nav_client,
            lambda: self._build_nav_goal(pose),
            f'transport_to_rack_{dest.name}',
            timeout_sec=self.nav_timeout_sec,
            epoch=epoch,
        )
        if epoch != self._epoch:
            return
        if not ok:
            self._post_worker_result(epoch, lambda: self._fail_step(epoch, err))
            return
        self._post_worker_result(
            epoch, lambda: self._apply_transition(self._sm.on_transport_succeeded())
        )

    def _place_and_verify_worker(self, epoch: int) -> None:
        self._set_slam_paused(True)
        try:
            self._place_and_verify_body(epoch)
        finally:
            self._set_slam_paused(False)

    def _place_and_verify_body(self, epoch: int) -> None:
        dest = self._sm.dest_rack_entry
        if dest is None or dest.primary_approach is None:
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'missing_dest_rack_for_place')
            )
            return

        if not self._correct_pose_to_approach(dest.primary_approach.to_pose2d(), epoch):
            if epoch != self._epoch:
                return
            self._post_worker_result(
                epoch, lambda: self._fail_step(epoch, 'place_pose_correction_failed')
            )
            return
        if epoch != self._epoch:
            return

        align_ok, align_res, align_err = self._call_action_sync(
            self.align_client,
            lambda: self._build_align_goal(
                rack_id=dest.name,
                target_standoff_m=0.25,
                distance_tol_m=0.03,
                yaw_tol_rad=0.04,
            ),
            'place_align_to_rack',
            timeout_sec=self.align_timeout_sec + 10.0,
            epoch=epoch,
        )
        if epoch != self._epoch:
            return
        if not align_ok or align_res is None or not bool(align_res.success):
            reason = align_err or 'place_align_to_rack_failed'
            self._post_worker_result(epoch, lambda: self._fail_step(epoch, reason))
            return

        # Roll straight into shelf slot so suction extension seats box onto shelf
        self._drive_odom_distance(0.22, 0.07, timeout_sec=20.0, epoch=epoch)
        if epoch != self._epoch:
            return

        def _make_place_goal() -> PlaceBox.Goal:
            g = PlaceBox.Goal()
            g.box_id = self._sm.verified_qr or ''
            g.slab_height_m = float(self.rear_slab_height_m)
            g.dropoff_height_m = float(self.dropoff_height_m)
            g.box_height_m = float(self.box_height_m)
            g.timeout_sec = float(self.skill_timeout_sec)
            return g

        place_ok, place_res, place_err = self._call_action_sync(
            self.place_client,
            _make_place_goal,
            'place_box',
            timeout_sec=self.skill_timeout_sec + 10.0,
            epoch=epoch,
        )
        if epoch != self._epoch:
            return
        if not place_ok or place_res is None or not bool(place_res.success):
            reason = place_err or 'place_box_result_failed'
            self._post_worker_result(epoch, lambda: self._fail_step(epoch, reason))
            return

        # Verify vacuum release (poll up to vacuum_release_timeout_sec)
        release_deadline = time.monotonic() + max(0.0, self.vacuum_release_timeout_sec)
        while True:
            if epoch != self._epoch or not rclpy.ok():
                return
            with self._lock:
                still_attached = self._box_attached
            if not still_attached:
                break
            remaining = release_deadline - time.monotonic()
            if remaining <= 0.0:
                self._post_worker_result(
                    epoch, lambda: self._fail_step(epoch, 'vacuum_release_unverified')
                )
                return
            time.sleep(min(0.05, remaining))

        # Back out cleanly and return to IDLE
        self._drive_odom_distance(-0.45, -0.10, timeout_sec=20.0, epoch=epoch)
        if epoch != self._epoch:
            return
        self._post_worker_result(
            epoch, lambda: self._apply_transition(self._sm.on_place_succeeded())
        )

    def _recovery_worker(self, epoch: int) -> None:
        time.sleep(max(0.2, self.recovery_backoff_sec))
        if epoch != self._epoch or not rclpy.ok():
            return
        self._post_worker_result(
            epoch, lambda: self._apply_transition(self._sm.execute_recovery())
        )


def main(args=None) -> None:
    """Run UnknownWarehouseCoordinatorNode."""
    rclpy.init(args=args)
    node = UnknownWarehouseCoordinatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
