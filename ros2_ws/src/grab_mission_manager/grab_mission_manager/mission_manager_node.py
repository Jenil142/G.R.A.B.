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

"""ROS 2 mission manager node orchestrating autonomous warehouse pick-and-place."""

from dataclasses import replace
import json
import math
import os
import threading
import time
from typing import Callable

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from grab_interfaces.action import AlignToRack, PickBox, PlaceBox
from grab_manipulation.kinematics import ManipulatorGeometry
from grab_mission_manager.mission_state_machine import (
    clamp_lateral_offset,
    extract_qr_candidates,
    JointWaypoint,
    load_mission_config,
    MissionState,
    MissionStateMachine,
    normalize_qr_text,
    Pose2D,
    prune_qr_candidates,
    TransitionResult,
)
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.action import ActionClient
import rclpy.duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
import rclpy.time
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
import tf2_ros
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


MANIPULATOR_JOINTS: tuple[str, ...] = (
    'mast_rotation_joint',
    'lift_joint',
    'suction_slide_joint',
)


def _is_diag_error(level: object) -> bool:
    """Return True when DiagnosticStatus.level corresponds to ERROR (>= 2)."""
    if level == DiagnosticStatus.ERROR:
        return True
    if isinstance(level, (bytes, bytearray)):
        return int.from_bytes(level, 'little') >= 2
    try:
        return int(level) >= 2
    except (TypeError, ValueError):
        return False


def shortest_angular_diff(target_yaw: float, cur_yaw: float) -> float:
    """Return signed shortest angular difference (target_yaw - cur_yaw) in [-pi, pi]."""
    diff = float(target_yaw) - float(cur_yaw)
    return math.atan2(math.sin(diff), math.cos(diff))


def compute_odom_turn_cmd(
    target_yaw: float,
    cur_yaw: float,
    max_speed: float = 0.45,
    tol_rad: float = 0.03,
) -> float:
    """Compute clamped angular velocity command to rotate from cur_yaw to target_yaw."""
    err = shortest_angular_diff(target_yaw, cur_yaw)
    if abs(err) <= tol_rad:
        return 0.0
    limit = abs(float(max_speed))
    if limit <= 0.0:
        return 0.0
    cmd = max(-limit, min(limit, 1.8 * err))
    min_mag = min(limit, 0.15)
    if abs(cmd) < min_mag:
        cmd = math.copysign(min_mag, err)
    return cmd


def compute_lateral_turn_angle(lat_m: float) -> float:
    """Return 90-degree yaw angle toward box lateral offset in camera_optical_frame."""
    # In camera_optical_frame, lat_m < 0 means box is to robot's LEFT (+Y_base -> +pi/2).
    return -math.copysign(math.pi * 0.5, float(lat_m))


def compute_pose_correction_steps(
    cur_x: float,
    cur_y: float,
    cur_yaw: float,
    target_x: float,
    target_y: float,
    target_yaw: float,
    xy_tol: float = 0.08,
    yaw_tol: float = 0.06,
) -> tuple[float, float, float]:
    """Compute (move_turn_rad, move_dist_m, final_turn_rad) to reach a 2D target pose."""
    dx = float(target_x) - float(cur_x)
    dy = float(target_y) - float(cur_y)
    dist = math.hypot(dx, dy)
    if dist > float(xy_tol):
        heading_to_target = math.atan2(dy, dx)
        move_turn_rad = shortest_angular_diff(heading_to_target, float(cur_yaw))
        final_turn_rad = shortest_angular_diff(float(target_yaw), heading_to_target)
        return (move_turn_rad, dist, final_turn_rad)
    final_turn_rad = shortest_angular_diff(float(target_yaw), float(cur_yaw))
    if abs(final_turn_rad) <= float(yaw_tol):
        final_turn_rad = 0.0
    return (0.0, 0.0, final_turn_rad)


class MissionManagerNode(Node):
    """Coordinate Nav2, QR perception, AlignToRack, and manipulator trajectories."""

    def __init__(self) -> None:
        """Initialize config, ROS 2 interfaces, state machine, and 2 Hz status timer."""
        super().__init__('mission_manager')

        default_waypoints = os.path.join(
            get_package_share_directory('grab_mission_manager'),
            'config',
            'mission_waypoints.yaml',
        )
        self.waypoints_file = str(
            self.declare_parameter('waypoints_file', default_waypoints).value
        )
        self.target_rack_override = str(
            self.declare_parameter('target_rack', '').value
        ).strip()
        self.target_qr_override = normalize_qr_text(
            self.declare_parameter('target_qr', '').value
        )
        max_retries_param = int(self.declare_parameter('max_retries', -1).value)
        self.require_qr_verification = bool(
            self.declare_parameter('require_qr_verification', True).value
        )
        self.dry_run_mode = bool(self.declare_parameter('dry_run_mode', False).value)
        self.dry_run_step_sec = float(
            self.declare_parameter('dry_run_step_sec', 0.35).value
        )
        self.qr_freshness_sec = float(
            self.declare_parameter('qr_freshness_sec', 2.0).value
        )
        self.action_server_wait_sec = float(
            self.declare_parameter('action_server_wait_sec', 3.0).value
        )
        self.state_publish_rate_hz = float(
            self.declare_parameter('state_publish_rate_hz', 2.0).value
        )
        self.cmd_vel_topic = str(
            self.declare_parameter('cmd_vel_topic', '/cmd_vel').value
        )
        self.odom_topic = str(
            self.declare_parameter('odom_topic', '/odom').value
        )
        self.joint_states_topic = str(
            self.declare_parameter('joint_states_topic', '/joint_states').value
        )
        self.qr_topic = str(
            self.declare_parameter('qr_topic', '/grab/qr_detection').value
        )
        self.diagnostics_topic = str(
            self.declare_parameter('diagnostics_topic', '/diagnostics').value
        )
        self.mission_state_topic = str(
            self.declare_parameter('mission_state_topic', '/grab/mission_state').value
        )
        self.base_frame_id = str(
            self.declare_parameter('base_frame_id', 'base_footprint').value
        )
        self.monitor_diagnostics = bool(
            self.declare_parameter('monitor_diagnostics', True).value
        )
        self.enforce_diagnostics_in_dry_run = bool(
            self.declare_parameter('enforce_diagnostics_in_dry_run', False).value
        )
        self.use_manipulation_skills = bool(
            self.declare_parameter('use_manipulation_skills', True).value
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
        self.skill_timeout_sec = float(
            self.declare_parameter('skill_timeout_sec', 120.0).value
        )
        self.vacuum_attached_topic = str(
            self.declare_parameter('vacuum_attached_topic', '/grab/vacuum/attached').value
        )
        self.vacuum_release_timeout_sec = float(
            self.declare_parameter('vacuum_release_timeout_sec', 2.0).value
        )

        config = load_mission_config(self.waypoints_file)
        if max_retries_param >= 0:
            config = replace(config, max_retries=max_retries_param)
        if self.target_qr_override:
            config = replace(config, target_qr=self.target_qr_override)

        self._config = config
        self._geom = ManipulatorGeometry(rear_slab_height_m=self.rear_slab_height_m)
        self._sm = MissionStateMachine(
            config=config,
            require_qr_verification=self.require_qr_verification,
            target_qr=self.target_qr_override,
        )
        self.add_on_set_parameters_callback(self._on_parameters_set)

        self._state_lock = threading.Lock()
        self._mission_epoch = 0
        self._step_timer = None
        self._timeout_timer = None
        self._active_goal_handles: list = []
        self._latest_qr: tuple[dict, float] | None = None
        self._qr_candidates: dict[str, tuple[dict, float]] = {}
        self._verified_qr_cam_xyz: tuple[float, float, float] | None = None
        self._odom_pose: tuple[float, float, float] | None = None
        self._joint_pos: dict[str, float] = {j: 0.0 for j in MANIPULATOR_JOINTS}
        self._box_attached = False
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self.mission_state_pub = self.create_publisher(
            String, self.mission_state_topic, 10
        )
        self.cmd_vel_pub = self.create_publisher(
            TwistStamped, self.cmd_vel_topic, 10
        )

        self.create_subscription(String, self.qr_topic, self._on_qr_detection, 10)
        self.create_subscription(
            DiagnosticArray, self.diagnostics_topic, self._on_diagnostics, 10
        )
        self.create_subscription(Odometry, self.odom_topic, self._on_odom, 10)
        self.create_subscription(
            JointState, self.joint_states_topic, self._on_joint_states, 10
        )
        self.create_subscription(
            Bool, self.vacuum_attached_topic, self._on_vacuum_attached, 10
        )

        self.create_service(Trigger, '/grab/start_mission', self._on_start_mission)
        self.create_service(Trigger, '/grab/abort_mission', self._on_abort_mission)
        self.create_service(Trigger, '/grab/reset_mission', self._on_reset_mission)

        self.nav_client = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.align_client = ActionClient(self, AlignToRack, '/grab/align_to_rack')
        self.pick_client = ActionClient(self, PickBox, '/grab/pick_box')
        self.place_client = ActionClient(self, PlaceBox, '/grab/place_box')
        self.manip_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/manipulator_controller/follow_joint_trajectory',
        )

        pub_period = 1.0 / max(0.5, self.state_publish_rate_hz)
        self.create_timer(pub_period, self._publish_state)
        self._publish_state()

        self.get_logger().info(
            f'mission_manager ready (default_rack={self._config.default_rack}, '
            f'target_qr={self._sm.target_qr!r}, '
            f'require_qr={self.require_qr_verification}, dry_run={self.dry_run_mode})'
        )

    def _on_parameters_set(self, params) -> SetParametersResult:
        for param in params:
            if param.name == 'target_rack':
                self.target_rack_override = str(param.value).strip()
            elif param.name == 'target_qr':
                self.target_qr_override = normalize_qr_text(str(param.value))
                self._sm.set_target_qr_override(self.target_qr_override)
                self._publish_state()
            elif param.name == 'skill_timeout_sec':
                self.skill_timeout_sec = float(param.value)
        return SetParametersResult(successful=True)

    def _publish_state(self) -> None:
        msg = String()
        msg.data = json.dumps(self._sm.to_status_dict())
        self.mission_state_pub.publish(msg)

    def _publish_cmd_vel(self, linear_x: float = 0.0, angular_z: float = 0.0) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame_id
        msg.twist.linear.x = float(linear_x)
        msg.twist.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(msg)

    def _publish_zero_cmd_vel(self) -> None:
        self._publish_cmd_vel(0.0, 0.0)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        with self._state_lock:
            self._odom_pose = (float(p.x), float(p.y), float(yaw))

    def _lookup_map_pose(self) -> tuple[float, float, float] | None:
        try:
            tf = self._tf_buffer.lookup_transform(
                self._config.frame_id,
                self.base_frame_id,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.2),
            )
        except Exception as exc:
            self.get_logger().warning(
                f'TF lookup {self._config.frame_id}->{self.base_frame_id} failed: {exc}'
            )
            return None
        t = tf.transform.translation
        q = tf.transform.rotation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return (float(t.x), float(t.y), float(yaw))

    def _on_joint_states(self, msg: JointState) -> None:
        with self._state_lock:
            for idx, name in enumerate(msg.name):
                if name in self._joint_pos and idx < len(msg.position):
                    self._joint_pos[name] = float(msg.position[idx])

    def _on_vacuum_attached(self, msg: Bool) -> None:
        with self._state_lock:
            self._box_attached = bool(msg.data)

    def _wait_for_vacuum_release(
        self,
        epoch: int,
        timeout_sec: float | None = None,
        poll_period_sec: float = 0.05,
    ) -> bool:
        timeout = (
            self.vacuum_release_timeout_sec
            if timeout_sec is None
            else float(timeout_sec)
        )
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if epoch != self._mission_epoch or not rclpy.ok():
                return False
            with self._state_lock:
                still_attached = self._box_attached
            if not still_attached:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(float(poll_period_sec), remaining))

    def _get_mast_lift(self) -> tuple[float, float]:
        with self._state_lock:
            return (
                self._joint_pos.get('mast_rotation_joint', 0.0),
                self._joint_pos.get('lift_joint', 0.0),
            )

    def _get_fresh_qr_xyz(
        self, qr_text: str | None, max_age_sec: float = 1.0
    ) -> tuple[float, float, float] | None:
        if not qr_text:
            return None
        norm_full = normalize_qr_text(qr_text)
        norm_prefix = normalize_qr_text(qr_text.split('|', 1)[0])
        now_mono = time.monotonic()
        with self._state_lock:
            entry = self._qr_candidates.get(norm_full) or self._qr_candidates.get(
                norm_prefix
            )
        if entry is None or (now_mono - entry[1]) > max_age_sec:
            return None
        cand = entry[0]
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

    def _cancel_timer(self, attr_name: str) -> None:
        timer = getattr(self, attr_name)
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
            setattr(self, attr_name, None)

    def _schedule_timer(
        self, attr_name: str, delay_sec: float, callback: Callable[[], None]
    ) -> None:
        self._cancel_timer(attr_name)
        holder: dict[str, object] = {}

        def _wrapped() -> None:
            timer = holder.get('timer')
            if timer is not None:
                timer.cancel()
                self.destroy_timer(timer)
            if getattr(self, attr_name) is timer:
                setattr(self, attr_name, None)
            callback()

        t = self.create_timer(max(0.01, float(delay_sec)), _wrapped)
        holder['timer'] = t
        setattr(self, attr_name, t)

    def _cancel_active_goals(self) -> None:
        handles = list(self._active_goal_handles)
        self._active_goal_handles.clear()
        for handle in handles:
            try:
                handle.cancel_goal_async()
            except Exception as exc:
                self.get_logger().warning(f'Failed to cancel active goal: {exc}')

    def _abort_to_safe_stop(self, reason: str, is_fault: bool = False) -> TransitionResult:
        self._mission_epoch += 1
        self._cancel_timer('_step_timer')
        self._cancel_timer('_timeout_timer')
        self._cancel_active_goals()
        self._publish_zero_cmd_vel()

        res = (
            self._sm.on_critical_fault(reason)
            if is_fault
            else self._sm.abort_mission(reason)
        )
        self._publish_state()
        self.get_logger().warning(res.message)
        return res

    def _apply_transition(self, res: TransitionResult) -> None:
        if not res.accepted:
            return
        self._publish_state()
        self.get_logger().info(
            f'State transition: {res.previous_state.value} -> {res.new_state.value} '
            f'({res.event})'
        )
        self._enter_state(res.new_state)

    def _fail_active_step(self, reason: str) -> None:
        self._cancel_timer('_step_timer')
        self._cancel_timer('_timeout_timer')
        self._cancel_active_goals()
        self._publish_zero_cmd_vel()
        self._mission_epoch += 1
        self._apply_transition(self._sm.on_step_failed(reason))

    def _on_start_mission(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        rack = self.target_rack_override or None
        target_qr = self.target_qr_override or None
        res = self._sm.start_mission(rack, target_qr=target_qr)
        if not res.accepted:
            response.success = False
            response.message = res.message
            return response

        self._mission_epoch += 1
        self._cancel_timer('_step_timer')
        self._cancel_timer('_timeout_timer')
        self._cancel_active_goals()
        self._apply_transition(res)
        response.success = True
        response.message = res.message
        return response

    def _on_abort_mission(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        res = self._abort_to_safe_stop('operator_abort', is_fault=False)
        response.success = True
        response.message = res.message
        return response

    def _on_reset_mission(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        res = self._sm.reset()
        if not res.accepted:
            response.success = False
            response.message = res.message
            return response

        self._mission_epoch += 1
        self._cancel_timer('_step_timer')
        self._cancel_timer('_timeout_timer')
        self._cancel_active_goals()
        self._latest_qr = None
        with self._state_lock:
            self._qr_candidates.clear()
        self._verified_qr_cam_xyz = None
        self._publish_state()
        response.success = True
        response.message = res.message
        return response

    def _on_qr_detection(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except (TypeError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return

        now_mono = time.monotonic()
        self._latest_qr = (payload, now_mono)
        candidates = extract_qr_candidates(payload)
        with self._state_lock:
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
        if self._sm.state == MissionState.DETECT_AND_VERIFY:
            self._try_verify_qr(payload)

    def _try_verify_qr(self, payload: dict) -> bool:
        matched = self._sm.select_matching_qr_candidate(payload)
        res = self._sm.on_qr_payload(payload)
        if res.accepted:
            self._verified_qr_cam_xyz = None
            if isinstance(matched, dict):
                dist = matched.get('distance_m')
                lat = matched.get('lateral_offset_m')
                vert = matched.get('vertical_offset_m')
                if dist is not None and lat is not None and vert is not None:
                    try:
                        self._verified_qr_cam_xyz = (float(lat), float(vert), float(dist))
                    except (TypeError, ValueError):
                        self._verified_qr_cam_xyz = None
            self._cancel_timer('_step_timer')
            self._cancel_timer('_timeout_timer')
            self._apply_transition(res)
            return True
        return False

    def _on_diagnostics(self, msg: DiagnosticArray) -> None:
        if not self.monitor_diagnostics or not self._sm.is_active:
            return
        if self.dry_run_mode and not self.enforce_diagnostics_in_dry_run:
            return

        failing = [s for s in msg.status if _is_diag_error(s.level)]
        if not failing:
            return

        names = ','.join(s.name or 'unknown' for s in failing)
        self._abort_to_safe_stop(f'diagnostics_error:{names}', is_fault=True)

    def _enter_state(self, state: MissionState) -> None:
        epoch = self._mission_epoch
        if state in (MissionState.IDLE, MissionState.COMPLETED, MissionState.SAFE_STOP):
            self._cancel_timer('_step_timer')
            self._cancel_timer('_timeout_timer')
            return

        if state == MissionState.RECOVERY:
            self._cancel_active_goals()
            self._publish_zero_cmd_vel()
            delay = (
                min(self._config.recovery_backoff_sec, self.dry_run_step_sec)
                if self.dry_run_mode
                else self._config.recovery_backoff_sec
            )
            self._schedule_timer(
                '_step_timer',
                delay,
                lambda: self._on_recovery_ready(epoch),
            )
            return

        if self.dry_run_mode:
            self._enter_dry_run_state(state, epoch)
            return

        rack = self._sm.active_rack_target
        if rack is None:
            self._fail_active_step('missing_rack_target')
            return

        if state == MissionState.NAVIGATE_TO_ZONE:
            self._latest_qr = None
            self._start_navigate(
                rack.approach_pose,
                'navigate_to_zone',
                epoch,
                lambda: self._apply_transition(self._sm.on_navigation_succeeded()),
            )
        elif state == MissionState.DETECT_AND_VERIFY:
            self._start_detect_and_verify(epoch)
        elif state == MissionState.ALIGN_AND_PICK:
            self._start_align_and_pick(epoch)
        elif state == MissionState.TRANSPORT:
            slot = self._sm.active_dropoff_slot
            target_pose = (
                slot.approach_pose if slot is not None else self._config.dropoff_pose
            )
            self._start_navigate(
                target_pose,
                'transport',
                epoch,
                lambda: self._apply_transition(self._sm.on_navigation_succeeded()),
            )
        elif state == MissionState.PLACE_AND_VERIFY:
            self._start_place_and_verify(epoch)
        elif state == MissionState.RETURN_HOME:
            self._start_navigate(
                self._config.home_pose,
                'return_home',
                epoch,
                lambda: self._apply_transition(self._sm.on_navigation_succeeded()),
            )

    def _enter_dry_run_state(self, state: MissionState, epoch: int) -> None:
        if state == MissionState.DETECT_AND_VERIFY:
            if not self.require_qr_verification:
                self._apply_transition(self._sm.skip_qr_verification())
                return
            if self._latest_qr is not None:
                payload, seen_mono = self._latest_qr
                if (time.monotonic() - seen_mono) <= self.qr_freshness_sec:
                    if self._try_verify_qr(payload):
                        return

        def _advance() -> None:
            if epoch != self._mission_epoch or self._sm.state != state:
                return
            if state in (
                MissionState.NAVIGATE_TO_ZONE,
                MissionState.TRANSPORT,
                MissionState.RETURN_HOME,
            ):
                self._apply_transition(self._sm.on_navigation_succeeded())
            elif state == MissionState.DETECT_AND_VERIFY:
                rack = self._sm.active_rack_target
                rack_id = rack.expected_qr_rack_id if rack else 'A'
                sim_qr = self._sm.target_qr or f'BOX-{rack_id or "A"}001'
                self._apply_transition(
                    self._sm.on_qr_verified(
                        qr_text=sim_qr,
                        valid=True,
                        rack_id=rack_id or 'A',
                        lateral_offset_m=0.0,
                    )
                )
            elif state == MissionState.ALIGN_AND_PICK:
                self._apply_transition(self._sm.on_pick_succeeded())
            elif state == MissionState.PLACE_AND_VERIFY:
                self._apply_transition(self._sm.on_place_succeeded())

        self._schedule_timer('_step_timer', self.dry_run_step_sec, _advance)

    def _on_recovery_ready(self, epoch: int) -> None:
        if epoch != self._mission_epoch or self._sm.state != MissionState.RECOVERY:
            return
        self._apply_transition(self._sm.execute_recovery())

    def _start_detect_and_verify(self, epoch: int) -> None:
        if not self.require_qr_verification:
            self._apply_transition(self._sm.skip_qr_verification())
            return

        if self._latest_qr is not None:
            payload, seen_mono = self._latest_qr
            if (time.monotonic() - seen_mono) <= self.qr_freshness_sec:
                if self._try_verify_qr(payload):
                    return

        def _on_qr_timeout() -> None:
            if (
                epoch != self._mission_epoch
                or self._sm.state != MissionState.DETECT_AND_VERIFY
            ):
                return
            self._fail_active_step('qr_verification_timeout')

        self._schedule_timer('_timeout_timer', self._config.qr_timeout_sec, _on_qr_timeout)

    def _build_nav_goal(self, pose: Pose2D) -> NavigateToPose.Goal:
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self._config.frame_id
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(pose.x)
        goal.pose.pose.position.y = float(pose.y)
        goal.pose.pose.position.z = 0.0
        goal.pose.pose.orientation.z = math.sin(pose.yaw * 0.5)
        goal.pose.pose.orientation.w = math.cos(pose.yaw * 0.5)
        return goal

    def _build_align_goal(
        self,
        target_standoff_m: float | None = None,
        lateral_offset_m: float | None = None,
    ) -> AlignToRack.Goal:
        rack = self._sm.active_rack_target
        goal = AlignToRack.Goal()
        goal.rack_id = rack.name if rack else ''
        goal.target_standoff_m = float(
            target_standoff_m
            if target_standoff_m is not None
            else (rack.target_standoff_m if rack else 0.45)
        )
        goal.lateral_offset_m = float(
            clamp_lateral_offset(
                lateral_offset_m
                if lateral_offset_m is not None
                else self._sm.verified_lateral_offset_m
            )
        )
        goal.distance_tolerance_m = float(rack.distance_tolerance_m if rack else 0.02)
        goal.yaw_tolerance_rad = float(rack.yaw_tolerance_rad if rack else 0.03)
        goal.timeout_sec = float(self._config.align_timeout_sec)
        return goal

    def _build_manip_goal(self, wp: JointWaypoint) -> FollowJointTrajectory.Goal:
        traj = JointTrajectory()
        traj.joint_names = list(MANIPULATOR_JOINTS)
        pt = JointTrajectoryPoint()
        pt.positions = list(wp.as_positions())
        pt.velocities = [0.0, 0.0, 0.0]
        sec = int(math.floor(wp.duration_sec))
        nanosec = int(round((wp.duration_sec - sec) * 1e9))
        pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
        traj.points = [pt]

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        return goal

    def _send_action_when_ready(
        self,
        client: ActionClient,
        make_goal: Callable[[], object],
        label: str,
        timeout_sec: float,
        on_success: Callable[[object], None],
        epoch: int,
        deadline_mono: float | None = None,
        result_ok: Callable[[object], bool] | None = None,
    ) -> None:
        if epoch != self._mission_epoch:
            return
        if deadline_mono is None:
            deadline_mono = time.monotonic() + max(0.2, self.action_server_wait_sec)

        if not client.server_is_ready():
            if time.monotonic() < deadline_mono:
                self._schedule_timer(
                    '_step_timer',
                    0.2,
                    lambda: self._send_action_when_ready(
                        client,
                        make_goal,
                        label,
                        timeout_sec,
                        on_success,
                        epoch,
                        deadline_mono,
                        result_ok,
                    ),
                )
            else:
                self._fail_active_step(f'{label}_server_unavailable')
            return

        def _on_timeout() -> None:
            if epoch != self._mission_epoch:
                return
            self._fail_active_step(f'{label}_timeout')

        self._schedule_timer('_timeout_timer', timeout_sec, _on_timeout)
        send_future = client.send_goal_async(make_goal())

        def _on_goal_response(fut) -> None:
            if epoch != self._mission_epoch:
                return
            try:
                goal_handle = fut.result()
            except Exception as exc:
                self._fail_active_step(f'{label}_send_error:{exc}')
                return

            if goal_handle is None or not goal_handle.accepted:
                self._fail_active_step(f'{label}_goal_rejected')
                return

            self._active_goal_handles.append(goal_handle)
            res_future = goal_handle.get_result_async()
            res_future.add_done_callback(
                lambda r_fut: self._on_goal_result(
                    r_fut, goal_handle, label, on_success, epoch, result_ok
                )
            )

        send_future.add_done_callback(_on_goal_response)

    def _on_goal_result(
        self,
        fut,
        goal_handle,
        label: str,
        on_success: Callable[[object], None],
        epoch: int,
        result_ok: Callable[[object], bool] | None,
    ) -> None:
        if goal_handle in self._active_goal_handles:
            self._active_goal_handles.remove(goal_handle)
        if epoch != self._mission_epoch:
            return

        self._cancel_timer('_timeout_timer')
        try:
            wrapped = fut.result()
        except Exception as exc:
            self._fail_active_step(f'{label}_result_error:{exc}')
            return

        status = wrapped.status
        result = wrapped.result
        if status != GoalStatus.STATUS_SUCCEEDED:
            self._fail_active_step(f'{label}_status_{status}')
            return
        if result_ok is not None and not result_ok(result):
            self._fail_active_step(f'{label}_result_failed')
            return

        on_success(result)

    def _start_navigate(
        self,
        pose: Pose2D,
        label: str,
        epoch: int,
        on_success: Callable[[], None],
    ) -> None:
        self._send_action_when_ready(
            client=self.nav_client,
            make_goal=lambda: self._build_nav_goal(pose),
            label=label,
            timeout_sec=self._config.nav_timeout_sec,
            on_success=lambda _res: on_success(),
            epoch=epoch,
        )

    def _run_manip_waypoint(
        self,
        wp_name: str,
        epoch: int,
        on_success: Callable[[], None],
    ) -> None:
        wp = self._config.manipulator_waypoints[wp_name]
        self._send_action_when_ready(
            client=self.manip_client,
            make_goal=lambda: self._build_manip_goal(wp),
            label=f'manip_{wp_name}',
            timeout_sec=self._config.manipulator_timeout_sec,
            on_success=lambda _res: on_success(),
            epoch=epoch,
            result_ok=lambda res: res.error_code == FollowJointTrajectory.Result.SUCCESSFUL,
        )

    def _build_pick_goal(self) -> PickBox.Goal:
        goal = PickBox.Goal()
        goal.box_id = self._sm.verified_qr or ''
        goal.target_frame = 'camera_optical_frame'
        if self._verified_qr_cam_xyz is not None:
            goal.has_target_pose = True
            goal.target_box_position = Point(
                x=float(self._verified_qr_cam_xyz[0]),
                y=float(self._verified_qr_cam_xyz[1]),
                z=float(self._verified_qr_cam_xyz[2]),
            )
        else:
            goal.has_target_pose = False
        goal.slab_height_m = float(self.rear_slab_height_m)
        goal.box_height_m = float(self.box_height_m)
        goal.timeout_sec = float(self.skill_timeout_sec)
        return goal

    def _build_place_goal(self, dropoff_height_m: float | None = None) -> PlaceBox.Goal:
        goal = PlaceBox.Goal()
        goal.box_id = self._sm.verified_qr or ''
        goal.slab_height_m = float(self.rear_slab_height_m)
        goal.dropoff_height_m = float(
            dropoff_height_m if dropoff_height_m is not None else self.dropoff_height_m
        )
        goal.box_height_m = float(self.box_height_m)
        goal.timeout_sec = float(self.skill_timeout_sec)
        return goal

    def _post_worker_result(self, epoch: int, callback: Callable[[], None]) -> None:
        if epoch != self._mission_epoch or not rclpy.ok():
            return
        holder: dict[str, object] = {}

        def _run() -> None:
            t = holder.get('timer')
            if t is not None:
                t.cancel()
                self.destroy_timer(t)
            if epoch != self._mission_epoch:
                return
            callback()

        holder['timer'] = self.create_timer(0.01, _run)

    def _call_action_sync(
        self,
        client: ActionClient,
        make_goal: Callable[[], object],
        label: str,
        timeout_sec: float,
        epoch: int,
    ) -> tuple[bool, object | None, str]:
        wait_deadline = time.monotonic() + max(0.5, self.action_server_wait_sec)
        while not client.server_is_ready():
            if epoch != self._mission_epoch or not rclpy.ok():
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

        send_deadline = time.monotonic() + 5.0
        while not send_ev.wait(timeout=0.05):
            if epoch != self._mission_epoch or not rclpy.ok():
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
            if epoch != self._mission_epoch or not rclpy.ok():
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

    def _drive_odom_distance(
        self,
        distance_m: float,
        speed_mps: float,
        timeout_sec: float = 15.0,
        epoch: int | None = None,
    ) -> bool:
        target_dist = abs(float(distance_m))
        if target_dist < 1e-4:
            self._publish_zero_cmd_vel()
            return True

        odom_wait_deadline = time.monotonic() + 2.0
        start_pose = None
        while start_pose is None and time.monotonic() < odom_wait_deadline:
            if epoch is not None and epoch != self._mission_epoch:
                return False
            with self._state_lock:
                start_pose = self._odom_pose
            if start_pose is None:
                time.sleep(0.05)
        if start_pose is None:
            self.get_logger().warning('Cannot drive odom distance: /odom unavailable')
            return False

        sx, sy, _ = start_pose
        vx = math.copysign(abs(float(speed_mps)), float(distance_m))
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        traveled = 0.0
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                if epoch is not None and epoch != self._mission_epoch:
                    return False
                with self._state_lock:
                    cur = self._odom_pose
                if cur is not None:
                    traveled = math.hypot(cur[0] - sx, cur[1] - sy)
                    if traveled >= target_dist:
                        return True
                self._publish_cmd_vel(linear_x=vx, angular_z=0.0)
                time.sleep(0.05)
            return traveled >= target_dist
        finally:
            self._publish_zero_cmd_vel()

    def _turn_odom_angle(
        self,
        angle_rad: float,
        angular_speed: float = 0.45,
        timeout_sec: float = 20.0,
        epoch: int | None = None,
    ) -> bool:
        if abs(float(angle_rad)) <= 0.03:
            self._publish_zero_cmd_vel()
            return True

        odom_wait_deadline = time.monotonic() + 2.0
        start_pose = None
        while start_pose is None and time.monotonic() < odom_wait_deadline:
            if epoch is not None and epoch != self._mission_epoch:
                return False
            with self._state_lock:
                start_pose = self._odom_pose
            if start_pose is None:
                time.sleep(0.05)
        if start_pose is None:
            self.get_logger().warning('Cannot turn odom angle: /odom unavailable')
            return False

        _, _, yaw0 = start_pose
        target_yaw = math.atan2(
            math.sin(yaw0 + float(angle_rad)),
            math.cos(yaw0 + float(angle_rad)),
        )
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        reached = False
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                if epoch is not None and epoch != self._mission_epoch:
                    return False
                with self._state_lock:
                    cur = self._odom_pose
                if cur is not None:
                    cmd_z = compute_odom_turn_cmd(
                        target_yaw, cur[2], max_speed=angular_speed, tol_rad=0.03
                    )
                    if cmd_z == 0.0:
                        reached = True
                        return True
                    self._publish_cmd_vel(linear_x=0.0, angular_z=cmd_z)
                time.sleep(0.05)
            with self._state_lock:
                cur = self._odom_pose
            if (
                cur is not None
                and abs(shortest_angular_diff(target_yaw, cur[2])) <= 0.03
            ):
                reached = True
            return reached
        finally:
            self._publish_zero_cmd_vel()

    def _align_and_pick_worker(self, epoch: int) -> None:
        verified_qr = self._sm.verified_qr or ''
        fresh_pre = self._get_fresh_qr_xyz(verified_qr, max_age_sec=2.0)
        lat_m = (
            fresh_pre[0]
            if fresh_pre is not None
            else float(self._sm.verified_lateral_offset_m)
        )

        # 1. Deterministic closed-loop odom lateral centering when offset > 4 cm
        if abs(lat_m) > 0.04:
            turn_angle = compute_lateral_turn_angle(lat_m)
            self.get_logger().info(
                f'Odom lateral centering: lat_m={lat_m:+.3f}m, '
                f'turn={turn_angle:+.3f}rad'
            )
            if not self._turn_odom_angle(turn_angle, epoch=epoch):
                if epoch != self._mission_epoch:
                    return
                self.get_logger().warning('Lateral centering initial turn incomplete')
            if epoch != self._mission_epoch:
                return
            if not self._drive_odom_distance(
                abs(lat_m), 0.12, timeout_sec=15.0, epoch=epoch
            ):
                if epoch != self._mission_epoch:
                    return
                self.get_logger().warning('Lateral centering strafe drive incomplete')
            if epoch != self._mission_epoch:
                return
            if not self._turn_odom_angle(-turn_angle, epoch=epoch):
                if epoch != self._mission_epoch:
                    return
                self.get_logger().warning('Lateral centering return turn incomplete')
            if epoch != self._mission_epoch:
                return

            refresh_deadline = time.monotonic() + 2.5
            while time.monotonic() < refresh_deadline:
                if epoch != self._mission_epoch:
                    return
                if self._get_fresh_qr_xyz(verified_qr, max_age_sec=0.8) is not None:
                    break
                time.sleep(0.05)

        # 2. Pre-align lift_joint to detected box height to keep QR centered in 16:9 FOV
        cam_xyz = (
            self._get_fresh_qr_xyz(verified_qr, max_age_sec=2.0)
            or self._verified_qr_cam_xyz
        )
        if cam_xyz is not None:
            _, vert_m, _ = cam_xyz
            cur_mast, cur_lift = self._get_mast_lift()
            target_z_base = (
                self._geom.lift_zero_carriage_z_m
                + cur_lift
                + self._geom.camera_z_offset_m
                - vert_m
            )
            lift_target = self._geom.lift_from_tcp_z(target_z_base)
            mast_target = self._geom.forward_mast_target(cur_mast, 0.0)
            lift_wp = JointWaypoint(
                mast_rotation_joint=mast_target,
                lift_joint=lift_target,
                suction_slide_joint=0.0,
                duration_sec=1.5,
            )
            self._call_action_sync(
                self.manip_client,
                lambda: self._build_manip_goal(lift_wp),
                'pre_align_lift',
                timeout_sec=5.0,
                epoch=epoch,
            )
            if epoch != self._mission_epoch:
                return

        # 3. Square yaw with /grab/align_to_rack (target_standoff_m=0.25)
        align_ok, align_res, align_err = self._call_action_sync(
            self.align_client,
            lambda: self._build_align_goal(
                target_standoff_m=0.25, lateral_offset_m=0.0
            ),
            'align_to_rack',
            timeout_sec=self._config.align_timeout_sec + 5.0,
            epoch=epoch,
        )
        if epoch != self._mission_epoch:
            return
        if not align_ok or align_res is None or not bool(align_res.success):
            reason = align_err or 'align_to_rack_result_failed'
            self._post_worker_result(epoch, lambda: self._fail_active_step(reason))
            return

        # 4. Close-range visual-servo + odom roll-in (no stale pre-centering fallback)
        last_xyz = self._get_fresh_qr_xyz(verified_qr, max_age_sec=2.5)
        if last_xyz is None:
            self.get_logger().warning(
                f'Fresh QR {verified_qr!r} unavailable right after align_to_rack; '
                'waiting up to 2.0s for post-alignment frame'
            )
            qr_wait_deadline = time.monotonic() + 2.0
            while time.monotonic() < qr_wait_deadline:
                if epoch != self._mission_epoch:
                    return
                last_xyz = self._get_fresh_qr_xyz(verified_qr, max_age_sec=1.5)
                if last_xyz is not None:
                    break
                time.sleep(0.05)

        last_xyz_mono: float | None = time.monotonic() if last_xyz is not None else None
        servo_start = time.monotonic()
        servo_deadline = servo_start + 35.0
        try:
            while rclpy.ok() and time.monotonic() < servo_deadline:
                if epoch != self._mission_epoch:
                    return
                now_mono = time.monotonic()
                fresh = self._get_fresh_qr_xyz(verified_qr, max_age_sec=0.8)
                if fresh is not None:
                    last_xyz = fresh
                    last_xyz_mono = now_mono
                if fresh is not None and fresh[2] <= 0.23:
                    break
                if (
                    last_xyz is not None
                    and last_xyz_mono is not None
                    and (now_mono - last_xyz_mono) <= 3.0
                    and last_xyz[2] <= 0.23
                ):
                    break
                if last_xyz is None and (now_mono - servo_start) > 4.0:
                    self.get_logger().warning(
                        f'No QR detection for {verified_qr!r} after 4.0s of servoing; stopping'
                    )
                    break
                if last_xyz_mono is not None and (now_mono - last_xyz_mono) > 3.0:
                    self.get_logger().warning(
                        f'QR {verified_qr!r} lost for >3.0s during servoing; stopping'
                    )
                    break
                cur_lat = fresh[0] if fresh is not None else 0.0
                w_cmd = max(-0.25, min(0.25, -1.8 * cur_lat))
                self._publish_cmd_vel(linear_x=0.07, angular_z=w_cmd)
                time.sleep(0.05)
        finally:
            self._publish_zero_cmd_vel()

        if epoch != self._mission_epoch:
            return

        time.sleep(0.25)
        recent_last = (
            last_xyz
            if (
                last_xyz is not None
                and last_xyz_mono is not None
                and (time.monotonic() - last_xyz_mono) <= 3.0
            )
            else None
        )
        final_xyz = self._get_fresh_qr_xyz(verified_qr, max_age_sec=1.5) or recent_last
        if final_xyz is None or abs(final_xyz[0]) > 0.14:
            self.get_logger().warning(
                f'Close-range docking aborted for {verified_qr!r}: final_xyz={final_xyz}'
            )
            self._post_worker_result(
                epoch, lambda: self._fail_active_step('qr_lost_during_docking')
            )
            return

        lat_final, vert_final, dist_final = final_xyz
        d_rem = max(0.0, min(0.10, dist_final - 0.165))
        if d_rem > 1e-3:
            self._drive_odom_distance(d_rem, 0.05, timeout_sec=10.0, epoch=epoch)
            self._publish_zero_cmd_vel()
            if epoch != self._mission_epoch:
                return

        _, cur_lift = self._get_mast_lift()
        box_z_base = (
            self._geom.lift_zero_carriage_z_m
            + cur_lift
            + self._geom.camera_z_offset_m
            - vert_final
        )
        target_x_base = 0.135 + min(0.165, dist_final) + 0.060
        target_y_base = -lat_final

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
            timeout_sec=self.skill_timeout_sec + 5.0,
            epoch=epoch,
        )
        if epoch != self._mission_epoch:
            return
        if (
            not pick_ok
            or pick_res is None
            or not bool(pick_res.success)
            or not bool(pick_res.stowed_on_slab)
        ):
            reason = pick_err or 'pick_box_result_failed'
            self._post_worker_result(epoch, lambda: self._fail_active_step(reason))
            return

        # 5. Back out cleanly from rack before Nav2 transport
        self._drive_odom_distance(-0.45, -0.10, timeout_sec=12.0, epoch=epoch)
        if epoch != self._mission_epoch:
            return
        self._post_worker_result(
            epoch, lambda: self._apply_transition(self._sm.on_pick_succeeded())
        )

    def _place_and_verify_worker(self, epoch: int) -> None:
        slot = self._sm.active_dropoff_slot
        standoff = float(slot.target_standoff_m if slot is not None else 0.25)
        dropoff_h = float(
            slot.shelf_height_m if slot is not None else self.dropoff_height_m
        )

        # 0. Pre-alignment map-pose correction so rack_aligner faces the target rack squarely
        if slot is not None:
            map_pose = self._lookup_map_pose()
            if map_pose is not None:
                mx, my, myaw = map_pose
                move_turn_rad, move_dist_m, final_turn_rad = (
                    compute_pose_correction_steps(
                        mx,
                        my,
                        myaw,
                        slot.approach_pose.x,
                        slot.approach_pose.y,
                        slot.approach_pose.yaw,
                    )
                )
                self.get_logger().info(
                    f'Pre-place map pose ({mx:.3f}, {my:.3f}, yaw={myaw:.3f}) vs '
                    f'slot {slot.name} ({slot.approach_pose.x:.3f}, '
                    f'{slot.approach_pose.y:.3f}, yaw={slot.approach_pose.yaw:.3f}): '
                    f'turn={move_turn_rad:+.3f}rad, drive={move_dist_m:.3f}m, '
                    f'final_turn={final_turn_rad:+.3f}rad'
                )
                if move_dist_m > 0.08:
                    if not self._turn_odom_angle(move_turn_rad, epoch=epoch):
                        if epoch != self._mission_epoch:
                            return
                        self.get_logger().warning(
                            'Pre-place correction initial turn incomplete'
                        )
                    if epoch != self._mission_epoch:
                        return
                    if not self._drive_odom_distance(
                        move_dist_m, 0.12, timeout_sec=15.0, epoch=epoch
                    ):
                        if epoch != self._mission_epoch:
                            return
                        self.get_logger().warning(
                            'Pre-place correction drive incomplete'
                        )
                    if epoch != self._mission_epoch:
                        return
                    post_drive_pose = self._lookup_map_pose()
                    if post_drive_pose is not None:
                        final_turn_rad = shortest_angular_diff(
                            slot.approach_pose.yaw, post_drive_pose[2]
                        )
                    if abs(final_turn_rad) > 0.06:
                        if not self._turn_odom_angle(final_turn_rad, epoch=epoch):
                            if epoch != self._mission_epoch:
                                return
                            self.get_logger().warning(
                                'Pre-place correction final turn incomplete'
                            )
                        if epoch != self._mission_epoch:
                            return
                elif abs(final_turn_rad) > 0.06:
                    if not self._turn_odom_angle(final_turn_rad, epoch=epoch):
                        if epoch != self._mission_epoch:
                            return
                        self.get_logger().warning(
                            'Pre-place correction yaw turn incomplete'
                        )
                    if epoch != self._mission_epoch:
                        return

                after_pose = self._lookup_map_pose()
                after_str = (
                    f'({after_pose[0]:.3f}, {after_pose[1]:.3f}, yaw={after_pose[2]:.3f})'
                    if after_pose is not None
                    else 'unavailable'
                )
                self.get_logger().info(
                    f'Post-correction map pose before place_align_to_rack: {after_str}'
                )

        # 1. Align square to destination rack
        align_ok, align_res, align_err = self._call_action_sync(
            self.align_client,
            lambda: self._build_align_goal(
                target_standoff_m=standoff, lateral_offset_m=0.0
            ),
            'place_align_to_rack',
            timeout_sec=self._config.align_timeout_sec + 5.0,
            epoch=epoch,
        )
        if epoch != self._mission_epoch:
            return
        if not align_ok or align_res is None or not bool(align_res.success):
            reason = align_err or 'place_align_to_rack_result_failed'
            self._post_worker_result(epoch, lambda: self._fail_active_step(reason))
            return

        # 2. Roll straight into dropoff rack slot (clear bumper/mast of shelf edge, seat box center onto shelf)
        self._drive_odom_distance(0.22, 0.07, timeout_sec=20.0, epoch=epoch)
        self._publish_zero_cmd_vel()
        if epoch != self._mission_epoch:
            return

        # 3. Execute PlaceBox skill
        place_ok, place_res, place_err = self._call_action_sync(
            self.place_client,
            lambda: self._build_place_goal(dropoff_height_m=dropoff_h),
            'place_box',
            timeout_sec=self.skill_timeout_sec + 5.0,
            epoch=epoch,
        )
        if epoch != self._mission_epoch:
            return
        if not place_ok or place_res is None or not bool(place_res.success):
            reason = place_err or 'place_box_result_failed'
            self._post_worker_result(epoch, lambda: self._fail_active_step(reason))
            return

        # 3b. Verify vacuum release on /grab/vacuum/attached
        if not self._wait_for_vacuum_release(epoch):
            if epoch != self._mission_epoch:
                return
            self._post_worker_result(
                epoch, lambda: self._fail_active_step('vacuum_release_unverified')
            )
            return

        # 4. Back out before Nav2 return home
        self._drive_odom_distance(-0.45, -0.10, timeout_sec=20.0, epoch=epoch)
        if epoch != self._mission_epoch:
            return
        self._post_worker_result(
            epoch, lambda: self._apply_transition(self._sm.on_place_succeeded())
        )

    def _start_align_and_pick(self, epoch: int) -> None:
        if self.use_manipulation_skills:
            threading.Thread(
                target=self._align_and_pick_worker,
                args=(epoch,),
                daemon=True,
            ).start()
            return

        def _after_carry() -> None:
            if epoch == self._mission_epoch:
                self._apply_transition(self._sm.on_pick_succeeded())

        def _after_dwell() -> None:
            if epoch == self._mission_epoch:
                self._run_manip_waypoint('carry', epoch, _after_carry)

        def _after_engage() -> None:
            if epoch == self._mission_epoch:
                self._schedule_timer(
                    '_step_timer',
                    self._config.pick_dwell_sec,
                    _after_dwell,
                )

        def _after_approach() -> None:
            if epoch == self._mission_epoch:
                self._run_manip_waypoint('pick_engage', epoch, _after_engage)

        def _after_align(_res) -> None:
            if epoch == self._mission_epoch:
                self._run_manip_waypoint('pick_approach', epoch, _after_approach)

        self._send_action_when_ready(
            client=self.align_client,
            make_goal=self._build_align_goal,
            label='align_to_rack',
            timeout_sec=self._config.align_timeout_sec + 5.0,
            on_success=_after_align,
            epoch=epoch,
            result_ok=lambda res: bool(res.success),
        )

    def _start_place_and_verify(self, epoch: int) -> None:
        if self.use_manipulation_skills:
            threading.Thread(
                target=self._place_and_verify_worker,
                args=(epoch,),
                daemon=True,
            ).start()
            return

        def _after_stow() -> None:
            if epoch == self._mission_epoch:
                self._apply_transition(self._sm.on_place_succeeded())

        def _after_release() -> None:
            if epoch == self._mission_epoch:
                self._run_manip_waypoint('stow', epoch, _after_stow)

        def _after_approach() -> None:
            if epoch == self._mission_epoch:
                self._run_manip_waypoint('place_release', epoch, _after_release)

        self._run_manip_waypoint('place_approach', epoch, _after_approach)


def main(args=None) -> None:
    """Run MissionManagerNode."""
    rclpy.init(args=args)
    node = MissionManagerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
