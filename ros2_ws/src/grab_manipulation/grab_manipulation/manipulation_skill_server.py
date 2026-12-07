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

"""ROS 2 Action Server for RL-ready lift, pick, rear-slab stow, and place skills."""

import math
import threading
import time

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped, TwistStamped
from grab_interfaces.action import AlignToRack, PickBox, PlaceBox
from grab_manipulation.kinematics import (
    MANIPULATOR_JOINTS,
    ManipulatorGeometry,
    shortest_angular_diff,
)
from grab_manipulation.policy_interface import (
    create_policy,
    ManipulationObservation,
    ManipulatorPolicy,
)
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray


class ManipulationSkillServer(Node):
    """Execute /grab/pick_box and /grab/place_box using a pluggable RL policy."""

    def __init__(self) -> None:
        """Initialize geometry, policy, ROS 2 action/service interfaces, and RViz markers."""
        super().__init__('manipulation_skill_server')
        self._cb_group = ReentrantCallbackGroup()

        self.policy_type = str(
            self.declare_parameter('policy_type', 'kinematic_baseline').value
        )
        self.policy_path = str(self.declare_parameter('policy_path', '').value)
        self.policy_action_mode = str(
            self.declare_parameter('policy_action_mode', 'delta').value
        )
        self.policy_mast_scale = float(
            self.declare_parameter('policy_mast_scale', 0.25).value
        )
        self.policy_lift_scale = float(
            self.declare_parameter('policy_lift_scale', 0.03).value
        )
        self.control_rate_hz = float(
            self.declare_parameter('control_rate_hz', 10.0).value
        )
        self.max_mast_vel_rad_s = float(
            self.declare_parameter('max_mast_vel_rad_s', 1.0).value
        )
        self.max_lift_vel_m_s = float(
            self.declare_parameter('max_lift_vel_m_s', 0.12).value
        )

        self.base_frame = str(
            self.declare_parameter('base_frame', 'base_footprint').value
        )
        self.tcp_frame = str(
            self.declare_parameter('tcp_frame', 'suction_tcp_frame').value
        )
        self.default_box_height_m = float(
            self.declare_parameter('default_box_height_m', 0.12).value
        )
        self.default_box_depth_m = float(
            self.declare_parameter('default_box_depth_m', 0.12).value
        )
        self.default_dropoff_height_m = float(
            self.declare_parameter('default_dropoff_height_m', 0.35).value
        )
        self.dropoff_slide_m = float(
            self.declare_parameter('dropoff_slide_m', 0.15).value
        )
        self.dropoff_approach_clearance_m = float(
            self.declare_parameter('dropoff_approach_clearance_m', 0.015).value
        )
        self.dropoff_release_clearance_m = float(
            self.declare_parameter('dropoff_release_clearance_m', 0.004).value
        )
        self.align_before_dropoff_push = bool(
            self.declare_parameter('align_before_dropoff_push', True).value
        )
        self.dropoff_standoff_m = float(
            self.declare_parameter('dropoff_standoff_m', 0.22).value
        )
        self.dropoff_align_timeout_sec = float(
            self.declare_parameter('dropoff_align_timeout_sec', 15.0).value
        )
        self.shelf_lift_clearance_m = float(
            self.declare_parameter('shelf_lift_clearance_m', 0.025).value
        )
        self.plate_pick_clearance_m = float(
            self.declare_parameter('plate_pick_clearance_m', 0.002).value
        )
        self.qr_pose_freshness_sec = float(
            self.declare_parameter('qr_pose_freshness_sec', 2.0).value
        )
        self.slab_approach_clearance_m = float(
            self.declare_parameter('slab_approach_clearance_m', 0.014).value
        )
        self.slab_release_clearance_m = float(
            self.declare_parameter('slab_release_clearance_m', 0.006).value
        )
        self.mast_tolerance_rad = float(
            self.declare_parameter('mast_tolerance_rad', 0.04).value
        )
        self.lift_tolerance_m = float(
            self.declare_parameter('lift_tolerance_m', 0.008).value
        )
        self.vacuum_dwell_sec = float(
            self.declare_parameter('vacuum_dwell_sec', 0.45).value
        )
        self.slab_settle_sec = float(
            self.declare_parameter('slab_settle_sec', 0.75).value
        )
        self.slide_segment_sec = float(
            self.declare_parameter('slide_segment_sec', 1.0).value
        )
        self.stow_lift_m = float(self.declare_parameter('stow_lift_m', 0.0).value)
        self.require_vacuum_attachment = bool(
            self.declare_parameter('require_vacuum_attachment', False).value
        )
        self.cmd_vel_topic = str(
            self.declare_parameter('cmd_vel_topic', '/cmd_vel').value
        )
        self.odom_topic = str(
            self.declare_parameter('odom_topic', '/odom').value
        )
        self.base_hold_rate_hz = float(
            self.declare_parameter('base_hold_rate_hz', 10.0).value
        )
        self.base_linear_stop_tol_m_s = float(
            self.declare_parameter('base_linear_stop_tol_m_s', 0.01).value
        )
        self.base_angular_stop_tol_rad_s = float(
            self.declare_parameter('base_angular_stop_tol_rad_s', 0.02).value
        )
        self.base_settle_sec = float(
            self.declare_parameter('base_settle_sec', 0.35).value
        )

        self._geom = ManipulatorGeometry(
            mast_x_m=float(self.declare_parameter('mast_x_m', 0.09392237).value),
            lift_zero_tcp_z_m=float(
                self.declare_parameter('lift_zero_tcp_z_m', 0.48400).value
            ),
            tcp_base_radial_m=float(
                self.declare_parameter('tcp_base_radial_m', 0.048).value
            ),
            rear_slab_x_m=float(
                self.declare_parameter('rear_slab_x_m', -0.12107321).value
            ),
            rear_slab_y_m=float(
                self.declare_parameter('rear_slab_y_m', 0.00003599).value
            ),
            rear_slab_height_m=float(
                self.declare_parameter('rear_slab_height_m', 0.3331).value
            ),
            mast_continuous=bool(
                self.declare_parameter('mast_continuous', True).value
            ),
            mast_unidirectional=bool(
                self.declare_parameter('mast_unidirectional', True).value
            ),
            mast_min_rad=float(
                self.declare_parameter('mast_min_rad', -math.pi).value
            ),
            mast_max_rad=float(
                self.declare_parameter('mast_max_rad', math.pi).value
            ),
            lift_min_m=float(
                self.declare_parameter('lift_min_m', -0.171874).value
            ),
            lift_max_m=float(
                self.declare_parameter('lift_max_m', 0.139426).value
            ),
            slide_min_m=float(self.declare_parameter('slide_min_m', 0.0).value),
            slide_max_m=float(self.declare_parameter('slide_max_m', 0.165).value),
            carriage_plate_top_z_offset_m=float(
                self.declare_parameter('carriage_plate_top_z_offset_m', -0.023).value
            ),
            carriage_plate_thickness_m=float(
                self.declare_parameter('carriage_plate_thickness_m', 0.004).value
            ),
            qr_label_vertical_bias_m=float(
                self.declare_parameter('qr_label_vertical_bias_m', 0.0045).value
            ),
        )

        self._policy: ManipulatorPolicy = create_policy(
            policy_type=self.policy_type,
            geometry=self._geom,
            policy_path=self.policy_path,
            action_mode=self.policy_action_mode,
            mast_scale=self.policy_mast_scale,
            lift_scale=self.policy_lift_scale,
        )

        self._state_lock = threading.Lock()
        self._exec_lock = threading.Lock()
        self._joint_pos: dict[str, float] = {j: 0.0 for j in MANIPULATOR_JOINTS}
        self._joint_vel: dict[str, float] = {j: 0.0 for j in MANIPULATOR_JOINTS}
        self._vacuum_engaged = False
        self._box_attached = False
        self._hold_base_stationary = False
        self._base_lin_vel = 0.0
        self._base_ang_vel = 0.0
        self._odom_received = False
        self._latest_qr_pose: tuple[PoseStamped, float] | None = None
        self._active_target_xyz: tuple[float, float, float] | None = None
        self._active_phase = 'IDLE'

        self.create_subscription(
            JointState,
            '/joint_states',
            self._on_joint_states,
            10,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            Odometry,
            self.odom_topic,
            self._on_odom,
            10,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            PoseStamped,
            '/grab/qr_target_pose',
            self._on_qr_target_pose,
            10,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            Bool,
            '/grab/vacuum/attached',
            self._on_vacuum_attached,
            10,
            callback_group=self._cb_group,
        )

        self.cmd_vel_pub = self.create_publisher(
            TwistStamped, self.cmd_vel_topic, 10
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, '/grab/manipulation_markers', 10
        )

        self.manip_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/manipulator_controller/follow_joint_trajectory',
            callback_group=self._cb_group,
        )
        self.align_client = ActionClient(
            self,
            AlignToRack,
            '/grab/align_to_rack',
            callback_group=self._cb_group,
        )
        self.vacuum_client = self.create_client(
            SetBool, '/grab/vacuum/set', callback_group=self._cb_group
        )

        self._pick_server = ActionServer(
            self,
            PickBox,
            '/grab/pick_box',
            execute_callback=self._execute_pick,
            goal_callback=self._on_goal_request,
            cancel_callback=self._on_cancel_request,
            callback_group=self._cb_group,
        )
        self._place_server = ActionServer(
            self,
            PlaceBox,
            '/grab/place_box',
            execute_callback=self._execute_place,
            goal_callback=self._on_goal_request,
            cancel_callback=self._on_cancel_request,
            callback_group=self._cb_group,
        )

        base_hold_period = 1.0 / max(2.0, self.base_hold_rate_hz)
        self.create_timer(
            base_hold_period, self._on_base_hold_timer, callback_group=self._cb_group
        )
        self.create_timer(0.5, self._publish_rviz_markers, callback_group=self._cb_group)
        self.get_logger().info(
            f'manipulation_skill_server ready (policy={self._policy.name}, '
            f'rear_slab_height_m={self._geom.rear_slab_height_m:.4f})'
        )

    def _on_goal_request(self, _goal_request) -> GoalResponse:
        if self._exec_lock.locked():
            self.get_logger().warning('Rejecting manipulation goal: another skill is active')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _on_cancel_request(self, _goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _on_joint_states(self, msg: JointState) -> None:
        with self._state_lock:
            for idx, name in enumerate(msg.name):
                if name in self._joint_pos:
                    if idx < len(msg.position):
                        self._joint_pos[name] = float(msg.position[idx])
                    if idx < len(msg.velocity):
                        self._joint_vel[name] = float(msg.velocity[idx])

    def _on_qr_target_pose(self, msg: PoseStamped) -> None:
        with self._state_lock:
            self._latest_qr_pose = (msg, time.monotonic())

    def _on_vacuum_attached(self, msg: Bool) -> None:
        with self._state_lock:
            self._box_attached = bool(msg.data)

    def _on_odom(self, msg: Odometry) -> None:
        with self._state_lock:
            self._base_lin_vel = float(msg.twist.twist.linear.x)
            self._base_ang_vel = float(msg.twist.twist.angular.z)
            self._odom_received = True

    def _publish_zero_cmd_vel(self) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        self.cmd_vel_pub.publish(msg)

    def _on_base_hold_timer(self) -> None:
        with self._state_lock:
            holding = self._hold_base_stationary
        if holding:
            self._publish_zero_cmd_vel()

    def _set_base_hold(self, hold: bool) -> None:
        with self._state_lock:
            self._hold_base_stationary = bool(hold)
        if hold:
            self._publish_zero_cmd_vel()

    def _wait_for_base_stationary(
        self, goal_handle, deadline_mono: float
    ) -> bool:
        """Hold zero /cmd_vel and wait until the robot base is completely steady."""
        self._set_base_hold(True)
        steady_since: float | None = None
        settle_sec = max(0.05, float(self.base_settle_sec))

        while time.monotonic() < deadline_mono:
            if goal_handle.is_cancel_requested:
                return False
            self._publish_zero_cmd_vel()
            with self._state_lock:
                has_odom = self._odom_received
                lin_v = abs(self._base_lin_vel)
                ang_v = abs(self._base_ang_vel)

            is_steady = (
                (not has_odom)
                or (
                    lin_v <= self.base_linear_stop_tol_m_s
                    and ang_v <= self.base_angular_stop_tol_rad_s
                )
            )
            now = time.monotonic()
            if is_steady:
                if steady_since is None:
                    steady_since = now
                elif (now - steady_since) >= settle_sec:
                    return True
            else:
                steady_since = None
            time.sleep(0.05)

        self.get_logger().warning('Timed out waiting for robot base to come to a standstill')
        return False

    def _get_joint_snapshot(self) -> tuple[float, float, float, float, float]:
        with self._state_lock:
            return (
                self._joint_pos['mast_rotation_joint'],
                self._joint_vel['mast_rotation_joint'],
                self._joint_pos['lift_joint'],
                self._joint_vel['lift_joint'],
                self._joint_pos['suction_slide_joint'],
            )

    def _send_trajectory_sync(
        self,
        mast_rad: float,
        lift_m: float,
        slide_m: float,
        duration_sec: float,
        goal_handle,
        deadline_mono: float,
    ) -> bool:
        if not self.manip_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error('manipulator_controller action server unavailable')
            return False

        traj = JointTrajectory()
        traj.joint_names = list(MANIPULATOR_JOINTS)
        pt = JointTrajectoryPoint()
        pt.positions = [
            self._geom.clamp_mast(mast_rad),
            self._geom.clamp_lift(lift_m),
            self._geom.clamp_slide(slide_m),
        ]
        pt.velocities = [0.0, 0.0, 0.0]
        dur = max(0.05, float(duration_sec))
        sec = int(math.floor(dur))
        nanosec = int(round((dur - sec) * 1e9))
        pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
        traj.points = [pt]

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj

        send_future = self.manip_client.send_goal_async(goal)
        while not send_future.done():
            if goal_handle.is_cancel_requested or time.monotonic() > deadline_mono:
                return False
            time.sleep(0.02)

        traj_handle = send_future.result()
        if traj_handle is None or not traj_handle.accepted:
            self.get_logger().error('Manipulator trajectory goal rejected')
            return False

        res_future = traj_handle.get_result_async()
        while not res_future.done():
            if goal_handle.is_cancel_requested or time.monotonic() > deadline_mono:
                traj_handle.cancel_goal_async()
                return False
            time.sleep(0.02)

        wrapped = res_future.result()
        return (
            wrapped is not None
            and wrapped.status == GoalStatus.STATUS_SUCCEEDED
            and wrapped.result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
        )

    def _drive_mast_lift_with_policy(
        self,
        target_mast_rad: float,
        target_lift_m: float,
        hold_slide_m: float,
        phase_norm: float,
        goal_handle,
        deadline_mono: float,
        publish_feedback,
    ) -> bool:
        """Closed-loop control of mast_rotation_joint and lift_joint via active policy."""
        clamped_mast = self._geom.clamp_mast(target_mast_rad)
        clamped_lift = self._geom.clamp_lift(target_lift_m)
        clamped_slide = self._geom.clamp_slide(hold_slide_m)
        step_dt = 1.0 / max(1.0, self.control_rate_hz)

        while time.monotonic() < deadline_mono:
            if goal_handle.is_cancel_requested:
                return False

            mast_p, mast_v, lift_p, lift_v, slide_p = self._get_joint_snapshot()
            if self._geom.mast_continuous:
                mast_err = abs(clamped_mast - mast_p)
            else:
                mast_err = abs(shortest_angular_diff(clamped_mast, mast_p))
            lift_err = abs(clamped_lift - lift_p)
            publish_feedback()

            if mast_err <= self.mast_tolerance_rad and lift_err <= self.lift_tolerance_m:
                return True

            with self._state_lock:
                vac = self._vacuum_engaged
                attached = self._box_attached

            obs = ManipulationObservation(
                mast_pos_rad=mast_p,
                mast_vel_rad_s=mast_v,
                lift_pos_m=lift_p,
                lift_vel_m_s=lift_v,
                slide_pos_m=slide_p,
                target_mast_rad=clamped_mast,
                target_lift_m=clamped_lift,
                vacuum_engaged=vac,
                box_attached=attached,
                phase_norm=phase_norm,
            )
            action = self._policy.select_action(obs)
            mast_dur = abs(action.mast_target_rad - mast_p) / max(
                0.1, self.max_mast_vel_rad_s
            )
            lift_dur = abs(action.lift_target_m - lift_p) / max(
                0.01, self.max_lift_vel_m_s
            )
            seg_dur = max(0.15, step_dt, mast_dur, lift_dur)
            ok = self._send_trajectory_sync(
                mast_rad=action.mast_target_rad,
                lift_m=action.lift_target_m,
                slide_m=clamped_slide,
                duration_sec=seg_dur,
                goal_handle=goal_handle,
                deadline_mono=deadline_mono,
            )
            if not ok:
                return False

        self.get_logger().warning(
            f'Policy step timed out reaching mast={clamped_mast:.3f}, lift={clamped_lift:.3f}'
        )
        return False

    def _align_to_destination_rack(
        self, rack_id: str, goal_handle, deadline_mono: float
    ) -> bool:
        """Align robot base to destination rack via /grab/align_to_rack."""
        if not self.align_client.wait_for_server(timeout_sec=1.5):
            self.get_logger().warning(
                '/grab/align_to_rack unavailable during PlaceBox; continuing from current pose'
            )
            return True

        align_goal = AlignToRack.Goal()
        align_goal.rack_id = rack_id or 'dropoff_rack'
        align_goal.target_standoff_m = float(self.dropoff_standoff_m)
        align_goal.lateral_offset_m = 0.0
        align_goal.distance_tolerance_m = 0.02
        align_goal.yaw_tolerance_rad = 0.03
        remaining = max(2.0, min(self.dropoff_align_timeout_sec, deadline_mono - time.monotonic()))
        align_goal.timeout_sec = float(remaining)

        # Temporarily release base brake only while AlignToRack drives the base
        self._set_base_hold(False)
        try:
            send_future = self.align_client.send_goal_async(align_goal)
            while not send_future.done():
                if goal_handle.is_cancel_requested or time.monotonic() > deadline_mono:
                    return False
                time.sleep(0.02)
            align_handle = send_future.result()
            if align_handle is None or not align_handle.accepted:
                self.get_logger().error('Destination AlignToRack goal rejected')
                return False

            res_future = align_handle.get_result_async()
            while not res_future.done():
                if goal_handle.is_cancel_requested or time.monotonic() > deadline_mono:
                    align_handle.cancel_goal_async()
                    return False
                time.sleep(0.02)

            wrapped = res_future.result()
            return (
                wrapped is not None
                and wrapped.status == GoalStatus.STATUS_SUCCEEDED
                and bool(wrapped.result.success)
            )
        finally:
            self._set_base_hold(True)

    def _set_vacuum(self, enable: bool) -> bool:
        with self._state_lock:
            self._vacuum_engaged = bool(enable)

        if not self.vacuum_client.wait_for_service(timeout_sec=1.5):
            self.get_logger().warning(
                f'/grab/vacuum/set service unavailable; continuing with virtual vacuum={enable}'
            )
            return True

        req = SetBool.Request()
        req.data = bool(enable)
        fut = self.vacuum_client.call_async(req)
        deadline = time.monotonic() + 2.0
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not fut.done():
            self.get_logger().warning('Timed out calling /grab/vacuum/set')
            return False
        res = fut.result()
        return bool(res is not None and res.success)

    def _resolve_target_box_base_xyz(
        self, goal: PickBox.Goal, box_height_m: float
    ) -> tuple[float, float, float]:
        """Resolve geometric 3D box center in base_footprint (preferring fresh QR pose)."""
        mast_p, _, lift_p, _, _ = self._get_joint_snapshot()

        # 1. Prefer a fresh post-alignment QR pose from /grab/qr_target_pose
        with self._state_lock:
            latest = self._latest_qr_pose

        if latest is not None and (time.monotonic() - latest[1]) <= self.qr_pose_freshness_sec:
            pose_msg = latest[0]
            bx, by, bz = self._geom.camera_optical_to_base_footprint(
                pose_msg.pose.position.x,
                pose_msg.pose.position.y,
                pose_msg.pose.position.z,
                mast_p,
                lift_p,
            )
            return bx, by, bz - self._geom.qr_label_vertical_bias_m

        # 2. Fall back to the goal's verified QR pose (captured during DETECT_AND_VERIFY)
        if goal.has_target_pose:
            frame = (goal.target_frame or self.base_frame).strip()
            px = float(goal.target_box_position.x)
            py = float(goal.target_box_position.y)
            pz = float(goal.target_box_position.z)
            if frame == 'camera_optical_frame':
                bx, by, bz = self._geom.camera_optical_to_base_footprint(
                    px, py, pz, mast_p, lift_p
                )
                return bx, by, bz - self._geom.qr_label_vertical_bias_m
            return px, py, pz

        # 3. Fallback: box resting flush on current carriage plate height
        fallback_z = self._geom.plate_top_z_from_lift(lift_p) + 0.5 * float(box_height_m)
        return (self._geom.mast_x_m + 0.22, 0.0, fallback_z)

    def _execute_pick(self, goal_handle) -> PickBox.Result:
        with self._exec_lock:
            self._set_base_hold(True)
            try:
                return self._execute_pick_locked(goal_handle)
            finally:
                self._set_base_hold(False)

    def _execute_pick_locked(self, goal_handle) -> PickBox.Result:
        goal: PickBox.Goal = goal_handle.request
        result = PickBox.Result()
        result.active_policy = self._policy.name
        result.stowed_on_slab = False

        timeout_sec = float(goal.timeout_sec) if goal.timeout_sec > 1.0 else 30.0
        deadline = time.monotonic() + timeout_sec
        slab_h = (
            float(goal.slab_height_m)
            if goal.slab_height_m > 0.05
            else self._geom.rear_slab_height_m
        )
        box_h = (
            float(goal.box_height_m)
            if goal.box_height_m > 0.02
            else self.default_box_height_m
        )

        def _pub_fb(phase: str, progress: float) -> None:
            with self._state_lock:
                self._active_phase = phase
                vac = self._vacuum_engaged
            mp, _, lp, _, sp = self._get_joint_snapshot()
            fb = PickBox.Feedback()
            fb.phase = phase
            fb.progress = float(progress)
            fb.mast_position_rad = float(mp)
            fb.lift_position_m = float(lp)
            fb.slide_position_m = float(sp)
            fb.vacuum_engaged = bool(vac)
            goal_handle.publish_feedback(fb)

        def _fail(msg: str) -> PickBox.Result:
            self._set_vacuum(False)
            with self._state_lock:
                self._active_phase = 'FAILED'
            result.success = False
            result.stowed_on_slab = False
            result.message = msg
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
            else:
                goal_handle.abort()
            return result

        # 0. Ensure robot base is at a complete standstill before any manipulation
        _pub_fb('WAIT_STEADY_BASE', 0.04)
        if not self._wait_for_base_stationary(goal_handle, deadline):
            return _fail('Robot base did not settle to a standstill before pick')

        self._policy.reset()
        target_x, target_y, target_z = self._resolve_target_box_base_xyz(goal, box_h)
        with self._state_lock:
            self._active_target_xyz = (target_x, target_y, target_z)

        cur_mast, _, _, _, _ = self._get_joint_snapshot()
        pick_heading = self._geom.mast_angle_for_base_point(target_x, target_y)
        pick_mast = self._geom.forward_mast_target(
            cur_mast, pick_heading, self.mast_tolerance_rad
        )
        # Align carriage support plate top flush/just below box base so the box slides
        # cleanly onto the plate instead of catching the plate lip and falling.
        pick_lift = self._geom.lift_for_box_pick(
            box_center_z_m=target_z,
            box_height_m=box_h,
            plate_clearance_below_base_m=self.plate_pick_clearance_m,
        )
        pick_slide = self._geom.slide_for_base_point(
            target_x, target_y, box_depth_m=self.default_box_depth_m
        )

        self.get_logger().info(
            f'PickBox geometry (base locked): box_center_z={target_z:.4f} m, '
            f'box_base_z={target_z - 0.5 * box_h:.4f} m, '
            f'plate_top_z={self._geom.plate_top_z_from_lift(pick_lift):.4f} m, '
            f'tcp_z={self._geom.tcp_z_from_lift(pick_lift):.4f} m, '
            f'pick_lift={pick_lift:.4f} m, pick_slide={pick_slide:.4f} m'
        )

        slab_heading = self._geom.rear_slab_mast_angle()
        slab_mast = self._geom.forward_mast_target(
            pick_mast, slab_heading, self.mast_tolerance_rad
        )
        stow_mast = self._geom.forward_mast_target(
            slab_mast, 0.0, self.mast_tolerance_rad
        )
        slab_approach_lift = self._geom.lift_for_slab_drop(
            slab_height_m=slab_h,
            clearance_above_slab_m=self.slab_approach_clearance_m,
        )
        slab_release_lift = self._geom.lift_for_slab_drop(
            slab_height_m=slab_h,
            clearance_above_slab_m=self.slab_release_clearance_m,
        )
        slab_slide = self._geom.rear_slab_slide_extension(
            box_depth_m=self.default_box_depth_m
        )

        # 1. Align mast & lift to perceived box 3D target (RL-controlled DOFs)
        if not self._drive_mast_lift_with_policy(
            pick_mast, pick_lift, 0.0, 0.125, goal_handle, deadline,
            lambda: _pub_fb('APPROACH_BOX', 0.125),
        ):
            return _fail('Failed during APPROACH_BOX')

        # 2. Extend suction slide to box front face (deterministic plumbing)
        _pub_fb('EXTEND_SLIDE', 0.25)
        if not self._send_trajectory_sync(
            pick_mast, pick_lift, pick_slide, self.slide_segment_sec, goal_handle, deadline
        ):
            return _fail('Failed during EXTEND_SLIDE')

        # 3. Engage vacuum & dwell
        _pub_fb('ENGAGE_VACUUM', 0.375)
        if not self._set_vacuum(True):
            return _fail('Failed to engage vacuum')
        time.sleep(max(0.05, self.vacuum_dwell_sec))
        with self._state_lock:
            attached = self._box_attached
        if self.require_vacuum_attachment and not attached:
            return _fail('Vacuum engaged but no box attachment confirmed')

        # 4a. Retract suction slide horizontally at pick_lift first so the box slides
        #     cleanly off the shelf onto the carriage plate without hitting the upper shelf.
        _pub_fb('RETRACT_FROM_RACK', 0.48)
        if not self._send_trajectory_sync(
            pick_mast, pick_lift, 0.0, self.slide_segment_sec, goal_handle, deadline
        ):
            return _fail('Failed retracting box onto carriage plate')

        # 4b. Lift slightly clear now that the box is seated on the carriage plate
        _pub_fb('RETRACT_FROM_RACK', 0.55)
        clear_lift = self._geom.clamp_lift(pick_lift + self.shelf_lift_clearance_m)
        if not self._send_trajectory_sync(
            pick_mast, clear_lift, 0.0, 0.6, goal_handle, deadline
        ):
            return _fail('Failed lifting clear after RETRACT_FROM_RACK')

        # 5. Verify base is still completely stationary, then rotate 180 deg to rear slab
        if not self._wait_for_base_stationary(goal_handle, deadline):
            return _fail('Robot base moved before ROTATE_TO_SLAB')
        if not self._drive_mast_lift_with_policy(
            slab_mast, slab_approach_lift, 0.0, 0.65, goal_handle, deadline,
            lambda: _pub_fb('ROTATE_TO_SLAB', 0.65),
        ):
            return _fail('Failed during ROTATE_TO_SLAB')

        # 6. Extend over rear slab and lower to 33.31 cm slab drop height (base stationary)
        _pub_fb('LOWER_TO_SLAB', 0.78)
        if not self._send_trajectory_sync(
            slab_mast, slab_approach_lift, slab_slide, self.slide_segment_sec,
            goal_handle, deadline,
        ):
            return _fail('Failed extending over rear slab')
        if not self._drive_mast_lift_with_policy(
            slab_mast, slab_release_lift, slab_slide, 0.82, goal_handle, deadline,
            lambda: _pub_fb('LOWER_TO_SLAB', 0.82),
        ):
            return _fail('Failed lowering onto rear slab')

        # 7. Release vacuum & wait for box to settle completely on the rear slab
        _pub_fb('RELEASE_ON_SLAB', 0.90)
        if not self._set_vacuum(False):
            return _fail('Failed releasing vacuum on rear slab')
        time.sleep(max(0.25, self.slab_settle_sec))

        # 8. Retract slide and stow mast forward BEFORE releasing base for transport
        _pub_fb('STOW', 0.95)
        if not self._send_trajectory_sync(
            slab_mast, slab_approach_lift, 0.0, self.slide_segment_sec,
            goal_handle, deadline,
        ):
            return _fail('Failed retracting from rear slab')
        if not self._drive_mast_lift_with_policy(
            stow_mast, self.stow_lift_m, 0.0, 1.0, goal_handle, deadline,
            lambda: _pub_fb('STOW', 0.98),
        ):
            return _fail('Failed stowing manipulator after rear-slab drop')

        with self._state_lock:
            self._active_phase = 'IDLE'
        result.success = True
        result.stowed_on_slab = True
        result.message = (
            f'Picked box {goal.box_id!r} and stowed onto rear slab at steady base '
            f'(height={slab_h:.4f} m, policy={self._policy.name})'
        )
        goal_handle.succeed()
        return result

    def _execute_place(self, goal_handle) -> PlaceBox.Result:
        with self._exec_lock:
            self._set_base_hold(True)
            try:
                return self._execute_place_locked(goal_handle)
            finally:
                self._set_base_hold(False)

    def _execute_place_locked(self, goal_handle) -> PlaceBox.Result:
        goal: PlaceBox.Goal = goal_handle.request
        result = PlaceBox.Result()
        result.active_policy = self._policy.name

        timeout_sec = float(goal.timeout_sec) if goal.timeout_sec > 1.0 else 30.0
        deadline = time.monotonic() + timeout_sec
        slab_h = (
            float(goal.slab_height_m)
            if goal.slab_height_m > 0.05
            else self._geom.rear_slab_height_m
        )
        dropoff_h = (
            float(goal.dropoff_height_m)
            if goal.dropoff_height_m > 0.05
            else self.default_dropoff_height_m
        )
        box_h = (
            float(goal.box_height_m)
            if goal.box_height_m > 0.02
            else self.default_box_height_m
        )

        def _pub_fb(phase: str, progress: float) -> None:
            with self._state_lock:
                self._active_phase = phase
                vac = self._vacuum_engaged
            mp, _, lp, _, sp = self._get_joint_snapshot()
            fb = PlaceBox.Feedback()
            fb.phase = phase
            fb.progress = float(progress)
            fb.mast_position_rad = float(mp)
            fb.lift_position_m = float(lp)
            fb.slide_position_m = float(sp)
            fb.vacuum_engaged = bool(vac)
            goal_handle.publish_feedback(fb)

        def _fail(msg: str) -> PlaceBox.Result:
            self._set_vacuum(False)
            with self._state_lock:
                self._active_phase = 'FAILED'
            result.success = False
            result.message = msg
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
            else:
                goal_handle.abort()
            return result

        # 0. Hold robot base steady before retrieving from rear slab
        _pub_fb('WAIT_STEADY_BASE', 0.05)
        if not self._wait_for_base_stationary(goal_handle, deadline):
            return _fail('Robot base did not settle to a standstill before place')

        self._policy.reset()
        cur_mast, _, _, _, _ = self._get_joint_snapshot()
        slab_heading = self._geom.rear_slab_mast_angle()
        slab_mast = self._geom.forward_mast_target(
            cur_mast, slab_heading, self.mast_tolerance_rad
        )
        front_mast = self._geom.forward_mast_target(
            slab_mast, 0.0, self.mast_tolerance_rad
        )
        slab_pick_lift = self._geom.lift_for_slab_drop(
            slab_height_m=slab_h,
            clearance_above_slab_m=self.slab_release_clearance_m,
        )
        slab_clear_lift = self._geom.lift_for_slab_drop(
            slab_height_m=slab_h,
            clearance_above_slab_m=self.slab_approach_clearance_m,
        )
        slab_slide = self._geom.rear_slab_slide_extension(
            box_depth_m=self.default_box_depth_m
        )
        dropoff_approach_lift = self._geom.lift_for_slab_drop(
            slab_height_m=dropoff_h,
            clearance_above_slab_m=self.dropoff_approach_clearance_m,
        )
        dropoff_release_lift = self._geom.lift_for_slab_drop(
            slab_height_m=dropoff_h,
            clearance_above_slab_m=self.dropoff_release_clearance_m,
        )
        dropoff_slide = self._geom.clamp_slide(self.dropoff_slide_m)

        self.get_logger().info(
            f'PlaceBox geometry (base locked): slab_h={slab_h:.4f} m, '
            f'slab_pick_lift={slab_pick_lift:.4f} m, slab_clear_lift={slab_clear_lift:.4f} m, '
            f'dropoff_h={dropoff_h:.4f} m, dropoff_approach_lift={dropoff_approach_lift:.4f} m, '
            f'dropoff_release_lift={dropoff_release_lift:.4f} m, dropoff_slide={dropoff_slide:.4f} m'
        )

        # 1. Rotate to rear slab & align lift (base stationary)
        if not self._drive_mast_lift_with_policy(
            slab_mast, slab_pick_lift, 0.0, 0.16, goal_handle, deadline,
            lambda: _pub_fb('ROTATE_TO_SLAB', 0.16),
        ):
            return _fail('Failed during ROTATE_TO_SLAB')

        # 2. Extend to slab box, engage vacuum, lift off slab FIRST, then retract onto plate
        _pub_fb('PICK_FROM_SLAB', 0.30)
        if not self._send_trajectory_sync(
            slab_mast, slab_pick_lift, slab_slide, self.slide_segment_sec,
            goal_handle, deadline,
        ):
            return _fail('Failed extending to rear slab box')
        if not self._set_vacuum(True):
            return _fail('Failed engaging vacuum on rear slab box')
        time.sleep(max(0.05, self.vacuum_dwell_sec))
        with self._state_lock:
            attached = self._box_attached
        if self.require_vacuum_attachment and not attached:
            return _fail('Vacuum engaged on rear slab but no box attachment confirmed')

        # Lift straight up off rear slab (clearing Bay 1 & Bay 2) before pulling onto plate
        _pub_fb('PICK_FROM_SLAB', 0.40)
        if not self._send_trajectory_sync(
            slab_mast, slab_clear_lift, slab_slide, 0.6,
            goal_handle, deadline,
        ):
            return _fail('Failed lifting box off rear slab')
        if not self._send_trajectory_sync(
            slab_mast, slab_clear_lift, 0.0, self.slide_segment_sec,
            goal_handle, deadline,
        ):
            return _fail('Failed pulling box onto carriage plate from rear slab')

        # 3. Verify base still steady, then complete the remaining +180 deg (360 deg total)
        #    so the suction head faces FRONT before adjusting height to the rack level.
        if not self._wait_for_base_stationary(goal_handle, deadline):
            return _fail('Robot base moved before ROTATE_TO_FRONT')
        if not self._drive_mast_lift_with_policy(
            front_mast, slab_clear_lift, 0.0, 0.52, goal_handle, deadline,
            lambda: _pub_fb('ROTATE_TO_FRONT', 0.52),
        ):
            return _fail('Failed during ROTATE_TO_FRONT')

        # 4. Adjust lift height to the required destination rack level (input dropoff_height_m)
        if not self._drive_mast_lift_with_policy(
            front_mast, dropoff_approach_lift, 0.0, 0.64, goal_handle, deadline,
            lambda: _pub_fb('ADJUST_DROPOFF_HEIGHT', 0.64),
        ):
            return _fail('Failed during ADJUST_DROPOFF_HEIGHT')

        # 5. Align robot with the destination rack, then re-lock base stationary
        if self.align_before_dropoff_push:
            _pub_fb('ALIGN_TO_RACK', 0.72)
            if not self._align_to_destination_rack(goal.box_id, goal_handle, deadline):
                return _fail('Failed during ALIGN_TO_RACK at destination')
            if not self._wait_for_base_stationary(goal_handle, deadline):
                return _fail('Robot base did not settle after destination ALIGN_TO_RACK')

        # 6. Push box completely into the rack and lower onto the rack shelf
        _pub_fb('PUSH_TO_RACK', 0.80)
        if not self._send_trajectory_sync(
            front_mast, dropoff_approach_lift, dropoff_slide, self.slide_segment_sec,
            goal_handle, deadline,
        ):
            return _fail('Failed pushing box into destination rack')
        if not self._drive_mast_lift_with_policy(
            front_mast, dropoff_release_lift, dropoff_slide, 0.85, goal_handle, deadline,
            lambda: _pub_fb('PUSH_TO_RACK', 0.85),
        ):
            return _fail('Failed lowering box onto destination rack')

        # 7. Release vacuum & wait for box to settle completely inside the rack
        _pub_fb('RELEASE_AT_DROPOFF', 0.90)
        if not self._set_vacuum(False):
            return _fail('Failed during RELEASE_AT_DROPOFF')
        time.sleep(max(0.25, self.slab_settle_sec))

        # 8. Once box is completely placed inside the rack, return suction cup to home position
        _pub_fb('STOW', 0.95)
        if not self._send_trajectory_sync(
            front_mast, dropoff_approach_lift, 0.0, self.slide_segment_sec,
            goal_handle, deadline,
        ):
            return _fail('Failed retracting suction cup after rack placement')
        if not self._drive_mast_lift_with_policy(
            front_mast, self.stow_lift_m, 0.0, 1.0, goal_handle, deadline,
            lambda: _pub_fb('STOW', 0.98),
        ):
            return _fail('Failed stowing manipulator after rack placement')

        with self._state_lock:
            self._active_phase = 'IDLE'
        result.success = True
        result.message = (
            f'Placed box {goal.box_id!r} from rear slab at dropoff '
            f'(height={dropoff_h:.3f} m, policy={self._policy.name})'
        )
        goal_handle.succeed()
        return result

    def _publish_rviz_markers(self) -> None:
        now = self.get_clock().now().to_msg()
        markers = MarkerArray()

        with self._state_lock:
            vac = self._vacuum_engaged
            attached = self._box_attached
            base_locked = self._hold_base_stationary
            target_xyz = self._active_target_xyz
            phase = self._active_phase

        # Marker 0: Rear robot slab drop zone (33.31 cm)
        slab_m = Marker()
        slab_m.header.frame_id = self.base_frame
        slab_m.header.stamp = now
        slab_m.ns = 'grab_manipulation'
        slab_m.id = 0
        slab_m.type = Marker.CUBE
        slab_m.action = Marker.ADD
        slab_m.pose.position.x = self._geom.rear_slab_x_m
        slab_m.pose.position.y = self._geom.rear_slab_y_m
        slab_m.pose.position.z = self._geom.rear_slab_height_m
        slab_m.pose.orientation.w = 1.0
        slab_m.scale.x = 0.16
        slab_m.scale.y = 0.28
        slab_m.scale.z = 0.01
        slab_m.color.r = 0.15
        slab_m.color.g = 0.75
        slab_m.color.b = 0.95
        slab_m.color.a = 0.65
        markers.markers.append(slab_m)

        # Marker 1: Suction TCP status sphere
        tcp_m = Marker()
        tcp_m.header.frame_id = self.tcp_frame
        tcp_m.header.stamp = now
        tcp_m.ns = 'grab_manipulation'
        tcp_m.id = 1
        tcp_m.type = Marker.SPHERE
        tcp_m.action = Marker.ADD
        tcp_m.pose.orientation.w = 1.0
        tcp_m.scale.x = 0.04
        tcp_m.scale.y = 0.04
        tcp_m.scale.z = 0.04
        if attached:
            tcp_m.color.r, tcp_m.color.g, tcp_m.color.b = 0.1, 0.95, 0.2
        elif vac:
            tcp_m.color.r, tcp_m.color.g, tcp_m.color.b = 0.95, 0.8, 0.1
        else:
            tcp_m.color.r, tcp_m.color.g, tcp_m.color.b = 0.5, 0.5, 0.55
        tcp_m.color.a = 0.85
        markers.markers.append(tcp_m)

        # Marker 2: Active target box estimate (if available)
        if target_xyz is not None:
            tgt_m = Marker()
            tgt_m.header.frame_id = self.base_frame
            tgt_m.header.stamp = now
            tgt_m.ns = 'grab_manipulation'
            tgt_m.id = 2
            tgt_m.type = Marker.CUBE
            tgt_m.action = Marker.ADD
            tgt_m.pose.position.x = float(target_xyz[0])
            tgt_m.pose.position.y = float(target_xyz[1])
            tgt_m.pose.position.z = float(target_xyz[2])
            tgt_m.pose.orientation.w = 1.0
            tgt_m.scale.x = 0.12
            tgt_m.scale.y = 0.12
            tgt_m.scale.z = 0.12
            tgt_m.color.r = 1.0
            tgt_m.color.g = 0.45
            tgt_m.color.b = 0.1
            tgt_m.color.a = 0.45
            markers.markers.append(tgt_m)

        # Marker 3: Floating status text (policy + active phase)
        txt_m = Marker()
        txt_m.header.frame_id = self.base_frame
        txt_m.header.stamp = now
        txt_m.ns = 'grab_manipulation'
        txt_m.id = 3
        txt_m.type = Marker.TEXT_VIEW_FACING
        txt_m.action = Marker.ADD
        txt_m.pose.position.x = 0.0
        txt_m.pose.position.y = 0.0
        txt_m.pose.position.z = 0.72
        txt_m.pose.orientation.w = 1.0
        txt_m.scale.z = 0.05
        txt_m.color.r = 1.0
        txt_m.color.g = 1.0
        txt_m.color.b = 1.0
        txt_m.color.a = 0.95
        txt_m.text = (
            f'{self._policy.name} | {phase} | '
            f'VAC={"ON" if vac else "OFF"} | '
            f'BASE={"LOCKED" if base_locked else "FREE"}'
        )
        markers.markers.append(txt_m)

        # Marker 4: Carriage support plate reference (verify flush with box base in RViz2)
        plate_m = Marker()
        plate_m.header.frame_id = 'lift_carriage_link'
        plate_m.header.stamp = now
        plate_m.ns = 'grab_manipulation'
        plate_m.id = 4
        plate_m.type = Marker.CUBE
        plate_m.action = Marker.ADD
        plate_m.pose.position.x = 0.0975
        plate_m.pose.position.y = 0.0
        plate_m.pose.position.z = (
            self._geom.carriage_plate_top_z_offset_m
            - 0.5 * self._geom.carriage_plate_thickness_m
        )
        plate_m.pose.orientation.w = 1.0
        plate_m.scale.x = 0.115
        plate_m.scale.y = 0.148
        plate_m.scale.z = self._geom.carriage_plate_thickness_m
        plate_m.color.r = 0.2
        plate_m.color.g = 0.95
        plate_m.color.b = 0.45
        plate_m.color.a = 0.75
        markers.markers.append(plate_m)

        self.marker_pub.publish(markers)


def main(args=None) -> None:
    """Run ManipulationSkillServer with MultiThreadedExecutor."""
    rclpy.init(args=args)
    node = ManipulationSkillServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
