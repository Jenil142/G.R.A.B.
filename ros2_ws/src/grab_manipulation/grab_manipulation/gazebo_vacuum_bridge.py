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
from ros_gz_interfaces.srv import SetEntityPose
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


def compose_transforms(
    p1: tuple[float, float, float],
    q1: tuple[float, float, float, float],
    p2: tuple[float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Compose two 3D rigid transforms T = T1 * T2 with (x, y, z) and (x, y, z, w)."""
    x1, y1, z1 = float(p1[0]), float(p1[1]), float(p1[2])
    qx1, qy1, qz1, qw1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2 = float(p2[0]), float(p2[1]), float(p2[2])
    qx2, qy2, qz2, qw2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])

    rx, ry, rz = rotate_vector_by_quaternion(x2, y2, z2, qx1, qy1, qz1, qw1)
    px = x1 + rx
    py = y1 + ry
    pz = z1 + rz

    qx = qw1 * qx2 + qx1 * qw2 + qy1 * qz2 - qz1 * qy2
    qy = qw1 * qy2 - qx1 * qz2 + qy1 * qw2 + qz1 * qx2
    qz = qw1 * qz2 + qx1 * qy2 - qy1 * qx2 + qz1 * qw2
    qw = qw1 * qw2 - qx1 * qx2 - qy1 * qy2 - qz1 * qz2
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm > 1e-12:
        qx /= norm
        qy /= norm
        qz /= norm
        qw /= norm
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    return (px, py, pz), (qx, qy, qz, qw)


class GzPoseStreamParser:
    """Incremental parser for `gz topic -e` Pose_V protobuf text output."""

    def __init__(self) -> None:
        """Initialize streaming lexer and brace-depth parser state."""
        self.reset()

    def reset(self) -> None:
        """Reset all buffered text and partial pose state."""
        self._buf = ''
        self._stack: list[str] = []
        self._pending_key: str | None = None
        self._expect_value = False
        self._current_pose: dict[str, object] | None = None

    def feed_line(
        self, line: str
    ) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float, float]]]:
        """Feed a single line of protobuf text and return any completed root poses."""
        return self.feed(line if line.endswith('\n') else line + '\n')

    def feed(
        self, chunk: str
    ) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float, float]]]:
        """Feed an arbitrary text chunk and emit completed `(name, pos, ori)` tuples."""
        if not chunk:
            return []
        self._buf += chunk
        emitted: list[
            tuple[str, tuple[float, float, float], tuple[float, float, float, float]]
        ] = []

        buf = self._buf
        n = len(buf)
        pos = 0

        while pos < n:
            ch = buf[pos]
            if ch.isspace():
                pos += 1
                continue

            if ch == '#':
                nl = buf.find('\n', pos)
                if nl == -1:
                    break
                pos = nl + 1
                continue

            if ch in ('{', '}', ':'):
                self._handle_token(ch, ch, emitted)
                pos += 1
                continue

            if ch == '"':
                chars: list[str] = []
                i = pos + 1
                closed = False
                while i < n:
                    cur = buf[i]
                    if cur == '\\':
                        if i + 1 >= n:
                            break
                        nxt = buf[i + 1]
                        if nxt == 'n':
                            chars.append('\n')
                        elif nxt == 't':
                            chars.append('\t')
                        elif nxt == 'r':
                            chars.append('\r')
                        else:
                            chars.append(nxt)
                        i += 2
                    elif cur == '"':
                        closed = True
                        i += 1
                        break
                    else:
                        chars.append(cur)
                        i += 1
                if not closed:
                    break
                self._handle_token('STR', ''.join(chars), emitted)
                pos = i
                continue

            i = pos
            while i < n and not buf[i].isspace() and buf[i] not in '{}"#:':
                i += 1
            if i == n:
                break
            self._handle_token('WORD', buf[pos:i], emitted)
            pos = i

        self._buf = buf[pos:]
        return emitted

    def _handle_token(
        self,
        tok_type: str,
        val: str,
        emitted: list[
            tuple[str, tuple[float, float, float], tuple[float, float, float, float]]
        ],
    ) -> None:
        if tok_type == ':':
            if self._pending_key is not None:
                self._expect_value = True
            return

        if tok_type == '{':
            block_name = self._pending_key or ''
            self._pending_key = None
            self._expect_value = False
            self._stack.append(block_name)
            if self._stack == ['pose']:
                self._current_pose = {
                    'name': None,
                    'pos': [0.0, 0.0, 0.0],
                    'ori': [0.0, 0.0, 0.0, 1.0],
                }
            return

        if tok_type == '}':
            self._pending_key = None
            self._expect_value = False
            if self._stack:
                closed = self._stack.pop()
                if closed == 'pose' and not self._stack and self._current_pose is not None:
                    pose_data = self._current_pose
                    self._current_pose = None
                    name = pose_data['name']
                    if isinstance(name, str) and name and '::' not in name:
                        p = pose_data['pos']
                        q = pose_data['ori']
                        emitted.append((
                            name,
                            (float(p[0]), float(p[1]), float(p[2])),
                            (float(q[0]), float(q[1]), float(q[2]), float(q[3])),
                        ))
            return

        if self._expect_value and self._pending_key is not None:
            key = self._pending_key
            self._pending_key = None
            self._expect_value = False
            if self._current_pose is not None:
                if self._stack == ['pose'] and key == 'name':
                    self._current_pose['name'] = val
                elif self._stack == ['pose', 'position']:
                    idx = {'x': 0, 'y': 1, 'z': 2}.get(key)
                    if idx is not None:
                        try:
                            fval = float(val)
                        except ValueError:
                            return
                        if math.isfinite(fval):
                            self._current_pose['pos'][idx] = fval
                elif self._stack == ['pose', 'orientation']:
                    idx = {'x': 0, 'y': 1, 'z': 2, 'w': 3}.get(key)
                    if idx is not None:
                        try:
                            fval = float(val)
                        except ValueError:
                            return
                        if math.isfinite(fval):
                            self._current_pose['ori'][idx] = fval
            return

        if tok_type == 'WORD':
            self._pending_key = val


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
        self.robot_base_frame = str(
            self.declare_parameter('robot_base_frame', 'base_footprint').value
        )
        self.robot_model_name = str(
            self.declare_parameter('robot_model_name', 'grab_robot').value
        )
        self.world_frame = str(self.declare_parameter('world_frame', 'odom').value)
        self.attach_radius_m = float(
            self.declare_parameter('attach_radius_m', 0.14).value
        )
        self.box_depth_offset_m = float(
            self.declare_parameter('box_depth_offset_m', 0.062).value
        )
        self.box_prefix = str(self.declare_parameter('box_prefix', 'qr_box').value)
        self.update_rate_hz = float(
            self.declare_parameter('update_rate_hz', 25.0).value
        )
        self.pose_topic = str(
            self.declare_parameter(
                'pose_topic', f'/world/{self.world_name}/pose/info'
            ).value
        )
        self.dynamic_pose_topic = str(
            self.declare_parameter(
                'dynamic_pose_topic', f'/world/{self.world_name}/dynamic_pose/info'
            ).value
        )

        self._accepted_robot_names = {
            self.robot_model_name,
            'grab_robot',
            'grab_usd_robot',
        }

        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._gz_proc: subprocess.Popen[str] | None = None
        self._vacuum_on = False
        self._attached_model: str | None = None
        self._box_poses: dict[str, tuple[float, float, float]] = {}
        self._box_root_seen: set[str] = set()
        self._robot_pose: tuple[float, float, float, float, float, float, float] | None = None
        self._robot_root_seen = False
        self._logged_pose_acquired = False
        self._set_pose_in_flight = False

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self.create_subscription(
            TFMessage, self.pose_topic, self._on_poses, 10
        )
        self.create_subscription(
            TFMessage, self.dynamic_pose_topic, self._on_poses, 10
        )
        self.state_pub = self.create_publisher(Bool, '/grab/vacuum/state', 10)
        self.attached_pub = self.create_publisher(Bool, '/grab/vacuum/attached', 10)
        self.create_service(SetBool, '/grab/vacuum/set', self._on_set_vacuum)
        self.set_pose_client = self.create_client(
            SetEntityPose, f'/world/{self.world_name}/set_pose'
        )

        period = 1.0 / max(1.0, self.update_rate_hz)
        self.create_timer(period, self._on_update_timer)

        self._gz_thread = threading.Thread(
            target=self._gz_pose_reader_loop,
            name='gz_pose_reader',
            daemon=True,
        )
        self._gz_thread.start()

        self.get_logger().info(
            f'gazebo_vacuum_bridge ready (world={self.world_name}, '
            f'robot={self.robot_model_name}, tcp={self.tcp_frame}, '
            f'radius={self.attach_radius_m:.2f} m)'
        )

    def _consume_pose_acquired_log_locked(self) -> str | None:
        if (
            not self._logged_pose_acquired
            and self._robot_pose is not None
            and len(self._box_poses) > 0
        ):
            self._logged_pose_acquired = True
            rx, ry, rz = self._robot_pose[0], self._robot_pose[1], self._robot_pose[2]
            return (
                f'Acquired Gazebo poses: {len(self._box_poses)} {self.box_prefix}* '
                f'boxes, robot at ({rx:.3f}, {ry:.3f}, {rz:.3f})'
            )
        return None

    def _apply_gz_poses(
        self,
        poses: list[
            tuple[str, tuple[float, float, float], tuple[float, float, float, float]]
        ],
    ) -> None:
        log_msg: str | None = None
        with self._lock:
            for name, pos, ori in poses:
                if name in self._accepted_robot_names:
                    self._robot_pose = (
                        pos[0],
                        pos[1],
                        pos[2],
                        ori[0],
                        ori[1],
                        ori[2],
                        ori[3],
                    )
                    self._robot_root_seen = True
                elif name.startswith(self.box_prefix):
                    self._box_poses[name] = pos
                    self._box_root_seen.add(name)
            log_msg = self._consume_pose_acquired_log_locked()
        if log_msg is not None:
            self.get_logger().info(log_msg)

    def _gz_pose_reader_loop(self) -> None:
        parser = GzPoseStreamParser()
        topic = self.dynamic_pose_topic
        while not self._stop_event.is_set() and rclpy.ok():
            proc: subprocess.Popen[str] | None = None
            try:
                proc = subprocess.Popen(
                    ['gz', 'topic', '-e', '-t', topic],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                with self._proc_lock:
                    self._gz_proc = proc
                if self._stop_event.is_set():
                    break
                if proc.stdout is not None:
                    for line in proc.stdout:
                        if self._stop_event.is_set() or not rclpy.ok():
                            break
                        poses = parser.feed(line)
                        if poses:
                            self._apply_gz_poses(poses)
            except FileNotFoundError:
                self.get_logger().warning(
                    'gz CLI not found; Gazebo pose reader thread exiting'
                )
                break
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.get_logger().debug(f'gz topic pose reader error: {exc}')
            finally:
                with self._proc_lock:
                    if self._gz_proc is proc:
                        self._gz_proc = None
                if proc is not None:
                    try:
                        if proc.stdout is not None:
                            proc.stdout.close()
                    except Exception:
                        pass
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            try:
                                proc.wait(timeout=1.0)
                            except Exception:
                                pass
                parser.reset()
            if self._stop_event.wait(1.0):
                break

    def destroy_node(self) -> bool:
        """Stop the background gz pose reader subprocess and destroy the ROS 2 node."""
        self._stop_event.set()
        with self._proc_lock:
            proc = self._gz_proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        if self._gz_thread.is_alive():
            self._gz_thread.join(timeout=1.5)
        return super().destroy_node()

    def _on_poses(self, msg: TFMessage) -> None:
        log_msg: str | None = None
        with self._lock:
            for tf in msg.transforms:
                raw_name = tf.child_frame_id
                if not raw_name:
                    continue
                has_link_sep = '::' in raw_name
                model_name = raw_name.split('::', 1)[0]
                t = tf.transform.translation
                q = tf.transform.rotation

                if model_name in self._accepted_robot_names:
                    pose_tuple = (
                        float(t.x),
                        float(t.y),
                        float(t.z),
                        float(q.x),
                        float(q.y),
                        float(q.z),
                        float(q.w),
                    )
                    if not has_link_sep:
                        self._robot_pose = pose_tuple
                        self._robot_root_seen = True
                    elif not self._robot_root_seen:
                        if raw_name.endswith(('::base_footprint', '::base_link')) or (
                            self._robot_pose is None
                        ):
                            self._robot_pose = pose_tuple
                    continue

                if model_name.startswith(self.box_prefix):
                    pos = (float(t.x), float(t.y), float(t.z))
                    if not has_link_sep:
                        self._box_poses[model_name] = pos
                        self._box_root_seen.add(model_name)
                    elif model_name not in self._box_root_seen:
                        self._box_poses[model_name] = pos
            log_msg = self._consume_pose_acquired_log_locked()
        if log_msg is not None:
            self.get_logger().info(log_msg)

    def _lookup_tcp_pose(
        self,
    ) -> tuple[float, float, float, float, float, float, float] | None:
        with self._lock:
            robot_pose = self._robot_pose
        if robot_pose is None:
            return None

        try:
            tf = self._tf_buffer.lookup_transform(
                self.robot_base_frame,
                self.tcp_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.05),
            )
            t = tf.transform.translation
            q = tf.transform.rotation
            pos, rot = compose_transforms(
                (robot_pose[0], robot_pose[1], robot_pose[2]),
                (robot_pose[3], robot_pose[4], robot_pose[5], robot_pose[6]),
                (float(t.x), float(t.y), float(t.z)),
                (float(q.x), float(q.y), float(q.z), float(q.w)),
            )
            return (
                pos[0],
                pos[1],
                pos[2],
                rot[0],
                rot[1],
                rot[2],
                rot[3],
            )
        except Exception:
            return None

    def _find_nearest_box_info(
        self, tcp_x: float, tcp_y: float, tcp_z: float
    ) -> tuple[str | None, float, str | None, float]:
        best_in_radius_name: str | None = None
        best_in_radius_dist = float('inf')
        nearest_any_name: str | None = None
        nearest_any_dist = float('inf')
        with self._lock:
            candidates = list(self._box_poses.items())
        for name, (bx, by, bz) in candidates:
            dist = math.sqrt(
                (bx - tcp_x) ** 2 + (by - tcp_y) ** 2 + (bz - tcp_z) ** 2
            )
            if dist < nearest_any_dist:
                nearest_any_dist = dist
                nearest_any_name = name
            if dist <= self.attach_radius_m and dist < best_in_radius_dist:
                best_in_radius_dist = dist
                best_in_radius_name = name
        return best_in_radius_name, best_in_radius_dist, nearest_any_name, nearest_any_dist

    def _find_nearest_box(self, tcp_x: float, tcp_y: float, tcp_z: float) -> str | None:
        best_name, _, _, _ = self._find_nearest_box_info(tcp_x, tcp_y, tcp_z)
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
            if released:
                self.get_logger().info(f'Vacuum OFF; released {released}')
            response.success = True
            response.message = (
                f'Vacuum OFF; released {released}' if released else 'Vacuum OFF'
            )
            return response

        tcp_pose = self._lookup_tcp_pose()
        attached_name = None
        attached_dist = float('inf')
        nearest_any_name = None
        nearest_any_dist = float('inf')
        if tcp_pose is not None:
            (
                attached_name,
                attached_dist,
                nearest_any_name,
                nearest_any_dist,
            ) = self._find_nearest_box_info(tcp_pose[0], tcp_pose[1], tcp_pose[2])

        with self._lock:
            self._vacuum_on = True
            self._attached_model = attached_name

        if attached_name is not None:
            self.get_logger().info(
                f'Vacuum ON; attached to {attached_name} (dist={attached_dist:.4f} m)'
            )
        elif tcp_pose is None:
            self.get_logger().warning(
                'Vacuum ON; TCP world pose unavailable (missing robot pose or TF)'
            )
        elif nearest_any_name is not None:
            self.get_logger().warning(
                f'Vacuum ON; no box within {self.attach_radius_m:.3f} m '
                f'(nearest {nearest_any_name} at {nearest_any_dist:.4f} m)'
            )
        else:
            self.get_logger().warning('Vacuum ON; no qr_box poses received yet')

        response.success = True
        response.message = (
            f'Vacuum ON; attached to {attached_name} ({attached_dist:.4f} m)'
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
        if self.set_pose_client.service_is_ready():
            with self._lock:
                if self._set_pose_in_flight:
                    return
                self._set_pose_in_flight = True

            req = SetEntityPose.Request()
            req.entity.name = model_name
            req.pose.position.x = float(x)
            req.pose.position.y = float(y)
            req.pose.position.z = float(z)
            req.pose.orientation.x = float(qx)
            req.pose.orientation.y = float(qy)
            req.pose.orientation.z = float(qz)
            req.pose.orientation.w = float(qw)

            fut = self.set_pose_client.call_async(req)

            def _on_done(_fut) -> None:
                with self._lock:
                    self._set_pose_in_flight = False

            fut.add_done_callback(_on_done)
            return

        req_str = (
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
                    req_str,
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
            self.box_depth_offset_m, 0.0, 0.0, qx, qy, qz, qw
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
