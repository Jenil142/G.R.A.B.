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

"""Gazebo Sim vacuum gripper bridge for dynamic qr_box attachment and release."""

import math
import subprocess
import threading

import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from tf2_msgs.msg import TFMessage
import tf2_ros


def rotate_vector_by_quaternion(
    vx: float, vy: float, vz: float, qx: float, qy: float, qz: float, qw: float
) -> tuple[float, float, float]:
    """Rotate a 3D vector by a unit quaternion (x, y, z, w)."""
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return rx, ry, rz


class GazeboVacuumBridge(Node):
    """Bridge /grab/vacuum/set to Gazebo Sim dynamic box attachment via set_pose."""

    def __init__(self) -> None:
        """Initialize TF listener, Gazebo pose tracker, vacuum service, and timer."""
        super().__init__('gazebo_vacuum_bridge')

        self.world_name = str(
            self.declare_parameter('world_name', 'warehouse_playground').value
        )
        self.tcp_frame = str(
            self.declare_parameter('tcp_frame', 'suction_tcp_frame').value
        )
        self.world_frame = str(self.declare_parameter('world_frame', 'odom').value)
        self.attach_radius_m = float(
            self.declare_parameter('attach_radius_m', 0.18).value
        )
        self.box_depth_offset_m = float(
            self.declare_parameter('box_depth_offset_m', 0.06).value
        )
        # Keep attached box center strictly above TCP so box bottom clears carriage plate
        # (for 0.12 m box & 43.13 mm TCP-above-plate: 0.060 - 0.04313 + 0.002 = 0.0189 m)
        self.min_box_z_offset_m = float(
            self.declare_parameter('min_box_z_offset_m', 0.0189).value
        )
        self.max_box_z_offset_m = float(
            self.declare_parameter('max_box_z_offset_m', 0.045).value
        )
        self.box_prefix = str(self.declare_parameter('box_prefix', 'qr_box').value)
        self.update_rate_hz = float(
            self.declare_parameter('update_rate_hz', 25.0).value
        )
        self.dynamic_pose_topic = str(
            self.declare_parameter(
                'dynamic_pose_topic', f'/world/{self.world_name}/dynamic_pose/info'
            ).value
        )

        self._lock = threading.Lock()
        self._vacuum_on = False
        self._attached_model: str | None = None
        self._attached_z_offset_m: float = self.min_box_z_offset_m
        self._box_poses: dict[str, tuple[float, float, float]] = {}

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self.create_subscription(
            TFMessage, self.dynamic_pose_topic, self._on_dynamic_poses, 10
        )
        self.state_pub = self.create_publisher(Bool, '/grab/vacuum/state', 10)
        self.attached_pub = self.create_publisher(Bool, '/grab/vacuum/attached', 10)
        self.create_service(SetBool, '/grab/vacuum/set', self._on_set_vacuum)

        period = 1.0 / max(1.0, self.update_rate_hz)
        self.create_timer(period, self._on_update_timer)

        self.get_logger().info(
            f'gazebo_vacuum_bridge ready (world={self.world_name}, '
            f'tcp={self.tcp_frame}, radius={self.attach_radius_m:.2f} m)'
        )

    def _on_dynamic_poses(self, msg: TFMessage) -> None:
        with self._lock:
            for tf in msg.transforms:
                name = tf.child_frame_id
                if name.startswith(self.box_prefix):
                    t = tf.transform.translation
                    self._box_poses[name] = (float(t.x), float(t.y), float(t.z))

    def _lookup_tcp_pose(
        self,
    ) -> tuple[float, float, float, float, float, float, float] | None:
        try:
            tf = self._tf_buffer.lookup_transform(
                self.world_frame,
                self.tcp_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.05),
            )
            t = tf.transform.translation
            q = tf.transform.rotation
            return (
                float(t.x),
                float(t.y),
                float(t.z),
                float(q.x),
                float(q.y),
                float(q.z),
                float(q.w),
            )
        except Exception:
            return None

    def _find_nearest_box(self, tcp_x: float, tcp_y: float, tcp_z: float) -> str | None:
        best_name: str | None = None
        best_dist = float('inf')
        with self._lock:
            candidates = list(self._box_poses.items())
        for name, (bx, by, bz) in candidates:
            dist = math.sqrt(
                (bx - tcp_x) ** 2 + (by - tcp_y) ** 2 + (bz - tcp_z) ** 2
            )
            if dist <= self.attach_radius_m and dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name

    def _on_set_vacuum(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        enable = bool(request.data)
        if not enable:
            with self._lock:
                released = self._attached_model
                self._vacuum_on = False
                self._attached_model = None
            response.success = True
            response.message = (
                f'Vacuum OFF; released {released}' if released else 'Vacuum OFF'
            )
            return response

        tcp_pose = self._lookup_tcp_pose()
        attached_name = None
        z_offset = self.min_box_z_offset_m
        if tcp_pose is not None:
            attached_name = self._find_nearest_box(tcp_pose[0], tcp_pose[1], tcp_pose[2])
            if attached_name is not None:
                with self._lock:
                    box_xyz = self._box_poses.get(attached_name)
                if box_xyz is not None:
                    raw_dz = float(box_xyz[2]) - float(tcp_pose[2])
                    z_offset = max(
                        self.min_box_z_offset_m,
                        min(self.max_box_z_offset_m, raw_dz),
                    )

        with self._lock:
            self._vacuum_on = True
            self._attached_model = attached_name
            self._attached_z_offset_m = z_offset

        response.success = True
        response.message = (
            f'Vacuum ON; attached to {attached_name} (z_offset={z_offset:.4f} m)'
            if attached_name
            else 'Vacuum ON; no box within attach_radius_m'
        )
        return response

    def _set_gz_entity_pose(
        self,
        model_name: str,
        x: float,
        y: float,
        z: float,
        qx: float,
        qy: float,
        qz: float,
        qw: float,
    ) -> None:
        req = (
            f'name: "{model_name}" '
            f'position {{ x: {x:.5f} y: {y:.5f} z: {z:.5f} }} '
            f'orientation {{ x: {qx:.5f} y: {qy:.5f} z: {qz:.5f} w: {qw:.5f} }}'
        )
        try:
            subprocess.run(
                [
                    'gz',
                    'service',
                    '-s',
                    f'/world/{self.world_name}/set_pose',
                    '--reqtype',
                    'gz.msgs.Pose',
                    '--reptype',
                    'gz.msgs.Boolean',
                    '--timeout',
                    '100',
                    '--req',
                    req,
                ],
                capture_output=True,
                check=False,
                timeout=0.25,
            )
        except Exception:
            pass

    def _on_update_timer(self) -> None:
        with self._lock:
            vac_on = self._vacuum_on
            attached = self._attached_model
            z_offset = self._attached_z_offset_m

        state_msg = Bool()
        state_msg.data = vac_on
        self.state_pub.publish(state_msg)

        att_msg = Bool()
        att_msg.data = attached is not None
        self.attached_pub.publish(att_msg)

        if not vac_on or attached is None:
            return

        tcp_pose = self._lookup_tcp_pose()
        if tcp_pose is None:
            return
        tx, ty, tz, qx, qy, qz, qw = tcp_pose
        ox, oy, oz = rotate_vector_by_quaternion(
            self.box_depth_offset_m, 0.0, z_offset, qx, qy, qz, qw
        )
        self._set_gz_entity_pose(
            attached, tx + ox, ty + oy, tz + oz, qx, qy, qz, qw
        )


def main(args=None) -> None:
    """Run GazeboVacuumBridge."""
    rclpy.init(args=args)
    node = GazeboVacuumBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
