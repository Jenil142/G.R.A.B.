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

"""System health evaluator and ROS 2 diagnostics publisher node."""

from dataclasses import dataclass

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState, LaserScan


LEVEL_OK = DiagnosticStatus.OK
LEVEL_WARN = DiagnosticStatus.WARN
LEVEL_ERROR = DiagnosticStatus.ERROR


@dataclass(frozen=True)
class HealthCheckResult:
    """Single subsystem health evaluation result."""

    name: str
    hardware_id: str
    level: bytes
    message: str
    values: tuple[tuple[str, str], ...]


def read_cpu_temperature_c(
    thermal_path: str = '/sys/class/thermal/thermal_zone0/temp',
) -> float | None:
    """Read Linux thermal zone temperature in degrees Celsius, or None if unavailable."""
    try:
        with open(thermal_path, 'r', encoding='utf-8') as f:
            raw = f.read().strip()
        if not raw:
            return None
        return float(int(raw)) / 1000.0
    except (OSError, ValueError):
        return None


def evaluate_topic_freshness(
    name: str,
    last_seen_sec: float | None,
    now_sec: float,
    timeout_sec: float,
    required: bool = True,
    hardware_id: str = 'grab_robot',
) -> HealthCheckResult:
    """Evaluate topic age against timeout_sec and return a HealthCheckResult."""
    if not required and last_seen_sec is None:
        return HealthCheckResult(
            name=name,
            hardware_id=hardware_id,
            level=LEVEL_OK,
            message='disabled (optional)',
            values=(('required', 'false'), ('age_sec', 'n/a')),
        )

    if last_seen_sec is None:
        return HealthCheckResult(
            name=name,
            hardware_id=hardware_id,
            level=LEVEL_ERROR,
            message='no messages received',
            values=(('age_sec', 'inf'), ('timeout_sec', f'{timeout_sec:.2f}')),
        )

    age_sec = max(0.0, now_sec - last_seen_sec)
    if age_sec > timeout_sec:
        return HealthCheckResult(
            name=name,
            hardware_id=hardware_id,
            level=LEVEL_ERROR,
            message=f'stale ({age_sec:.2f}s > {timeout_sec:.2f}s)',
            values=(('age_sec', f'{age_sec:.3f}'), ('timeout_sec', f'{timeout_sec:.2f}')),
        )

    return HealthCheckResult(
        name=name,
        hardware_id=hardware_id,
        level=LEVEL_OK,
        message=f'ok ({age_sec:.2f}s ago)',
        values=(('age_sec', f'{age_sec:.3f}'), ('timeout_sec', f'{timeout_sec:.2f}')),
    )


def evaluate_cpu_temperature(
    temp_c: float | None,
    warn_c: float = 75.0,
    error_c: float = 85.0,
    hardware_id: str = 'rpi4_host',
) -> HealthCheckResult:
    """Evaluate host CPU temperature against warning and error thresholds."""
    if temp_c is None:
        return HealthCheckResult(
            name='grab_compute/cpu_temperature',
            hardware_id=hardware_id,
            level=LEVEL_OK,
            message='thermal sensor unavailable',
            values=(('temp_c', 'unavailable'),),
        )

    if temp_c >= error_c:
        return HealthCheckResult(
            name='grab_compute/cpu_temperature',
            hardware_id=hardware_id,
            level=LEVEL_ERROR,
            message=f'over-temperature ({temp_c:.1f} C >= {error_c:.1f} C)',
            values=(('temp_c', f'{temp_c:.1f}'),),
        )

    if temp_c >= warn_c:
        return HealthCheckResult(
            name='grab_compute/cpu_temperature',
            hardware_id=hardware_id,
            level=LEVEL_WARN,
            message=f'elevated temperature ({temp_c:.1f} C >= {warn_c:.1f} C)',
            values=(('temp_c', f'{temp_c:.1f}'),),
        )

    return HealthCheckResult(
        name='grab_compute/cpu_temperature',
        hardware_id=hardware_id,
        level=LEVEL_OK,
        message=f'ok ({temp_c:.1f} C)',
        values=(('temp_c', f'{temp_c:.1f}'),),
    )


def evaluate_system_health(
    now_sec: float,
    last_odom_sec: float | None,
    last_scan_sec: float | None,
    last_joint_states_sec: float | None,
    cpu_temp_c: float | None,
    odom_timeout_sec: float = 2.0,
    scan_timeout_sec: float = 2.0,
    joint_states_timeout_sec: float = 2.0,
    require_scan: bool = True,
    cpu_temp_warn_c: float = 75.0,
    cpu_temp_error_c: float = 85.0,
) -> list[HealthCheckResult]:
    """Evaluate topic freshness and CPU thermal status across all monitored subsystems."""
    return [
        evaluate_topic_freshness(
            name='grab_base/odometry',
            last_seen_sec=last_odom_sec,
            now_sec=now_sec,
            timeout_sec=odom_timeout_sec,
            required=True,
            hardware_id='esp32_base',
        ),
        evaluate_topic_freshness(
            name='grab_base/joint_states',
            last_seen_sec=last_joint_states_sec,
            now_sec=now_sec,
            timeout_sec=joint_states_timeout_sec,
            required=True,
            hardware_id='esp32_base',
        ),
        evaluate_topic_freshness(
            name='grab_sensors/lidar_scan',
            last_seen_sec=last_scan_sec,
            now_sec=now_sec,
            timeout_sec=scan_timeout_sec,
            required=require_scan,
            hardware_id='rplidar_a1m8',
        ),
        evaluate_cpu_temperature(
            temp_c=cpu_temp_c,
            warn_c=cpu_temp_warn_c,
            error_c=cpu_temp_error_c,
        ),
    ]


class HealthMonitorNode(Node):
    """Monitor /odom, /scan, /joint_states, and Pi CPU temperature on /diagnostics."""

    def __init__(self) -> None:
        """Initialize parameters, subscriptions, diagnostics publisher, and 1 Hz timer."""
        super().__init__('health_monitor')

        self.odom_topic = str(self.declare_parameter('odom_topic', '/odom').value)
        self.scan_topic = str(self.declare_parameter('scan_topic', '/scan').value)
        self.joint_states_topic = str(
            self.declare_parameter('joint_states_topic', '/joint_states').value
        )
        self.odom_timeout_sec = float(
            self.declare_parameter('odom_timeout_sec', 2.0).value
        )
        self.scan_timeout_sec = float(
            self.declare_parameter('scan_timeout_sec', 2.0).value
        )
        self.joint_states_timeout_sec = float(
            self.declare_parameter('joint_states_timeout_sec', 2.0).value
        )
        self.require_scan = bool(self.declare_parameter('require_scan', True).value)
        self.publish_rate_hz = float(
            self.declare_parameter('publish_rate_hz', 1.0).value
        )
        self.thermal_zone_path = str(
            self.declare_parameter(
                'thermal_zone_path', '/sys/class/thermal/thermal_zone0/temp'
            ).value
        )
        self.cpu_temp_warn_c = float(
            self.declare_parameter('cpu_temp_warn_c', 75.0).value
        )
        self.cpu_temp_error_c = float(
            self.declare_parameter('cpu_temp_error_c', 85.0).value
        )

        self.last_odom_sec: float | None = None
        self.last_scan_sec: float | None = None
        self.last_joint_states_sec: float | None = None

        sub_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, self.odom_topic, self._on_odom, sub_qos)
        self.create_subscription(LaserScan, self.scan_topic, self._on_scan, sub_qos)
        self.create_subscription(
            JointState, self.joint_states_topic, self._on_joint_states, sub_qos
        )

        self.diag_pub = self.create_publisher(DiagnosticArray, '/diagnostics', 10)
        period = 1.0 / max(0.1, self.publish_rate_hz)
        self.create_timer(period, self._on_timer)

        self.get_logger().info(
            f'health_monitor ready (odom={self.odom_topic}, scan={self.scan_topic}, '
            f'joint_states={self.joint_states_topic}, require_scan={self.require_scan})'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, _msg: Odometry) -> None:
        self.last_odom_sec = self._now_sec()

    def _on_scan(self, _msg: LaserScan) -> None:
        self.last_scan_sec = self._now_sec()

    def _on_joint_states(self, _msg: JointState) -> None:
        self.last_joint_states_sec = self._now_sec()

    def _on_timer(self) -> None:
        now = self.get_clock().now()
        now_sec = now.nanoseconds * 1e-9
        cpu_temp = read_cpu_temperature_c(self.thermal_zone_path)
        checks = evaluate_system_health(
            now_sec=now_sec,
            last_odom_sec=self.last_odom_sec,
            last_scan_sec=self.last_scan_sec,
            last_joint_states_sec=self.last_joint_states_sec,
            cpu_temp_c=cpu_temp,
            odom_timeout_sec=self.odom_timeout_sec,
            scan_timeout_sec=self.scan_timeout_sec,
            joint_states_timeout_sec=self.joint_states_timeout_sec,
            require_scan=self.require_scan,
            cpu_temp_warn_c=self.cpu_temp_warn_c,
            cpu_temp_error_c=self.cpu_temp_error_c,
        )

        msg = DiagnosticArray()
        msg.header.stamp = now.to_msg()
        for check in checks:
            status = DiagnosticStatus()
            status.level = check.level
            status.name = check.name
            status.hardware_id = check.hardware_id
            status.message = check.message
            status.values = [KeyValue(key=k, value=v) for k, v in check.values]
            msg.status.append(status)

        self.diag_pub.publish(msg)


def main(args=None) -> None:
    """Run HealthMonitorNode."""
    rclpy.init(args=args)
    node = HealthMonitorNode()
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
