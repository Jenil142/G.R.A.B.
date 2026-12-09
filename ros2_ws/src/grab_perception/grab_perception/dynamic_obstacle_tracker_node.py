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

"""ROS 2 node tracking moving 2D LiDAR obstacles and publishing smear-free static scans."""

import json
import math
import struct
from typing import Sequence

from geometry_msgs.msg import Point
from grab_perception.dynamic_obstacle_tracker import (
    cluster_scan_points,
    DynamicObstacleTracker,
    flag_occluded_clusters,
    mask_dynamic_beams,
    predict_track_poses,
    TrackedObject,
)
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def _transform_scan_to_frame(
    msg: LaserScan,
    tf_msg,
    min_range_m: float = 0.25,
    max_range_m: float = 5.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert finite LaserScan ranges to (N, 2) XY in target frame plus original beam indices."""
    ranges = np.asarray(msg.ranges, dtype=np.float64)
    n_beams = len(ranges)
    if n_beams == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.int64)

    r_min = max(float(min_range_m), float(msg.range_min))
    r_max = min(float(max_range_m), float(msg.range_max))
    valid = np.isfinite(ranges) & (ranges >= r_min) & (ranges <= r_max)
    beam_indices = np.nonzero(valid)[0]
    if len(beam_indices) == 0:
        return np.empty((0, 2), dtype=np.float64), beam_indices

    r = ranges[beam_indices]
    angles = float(msg.angle_min) + beam_indices.astype(np.float64) * float(msg.angle_increment)
    pts_laser = np.column_stack([r * np.cos(angles), r * np.sin(angles), np.zeros_like(r)])

    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    rot = _quat_to_rot(q.x, q.y, q.z, q.w)
    pts_target = (rot @ pts_laser.T).T + np.array([t.x, t.y, t.z], dtype=np.float64)
    return pts_target[:, :2], beam_indices


def _make_dynamic_pointcloud2(
    points_xy: list[tuple[float, float]], frame_id: str, stamp
) -> PointCloud2:
    """Pack dynamic obstacle footprint points into a PointCloud2 at Z=0.25 m."""
    msg = PointCloud2()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.height = 1
    msg.width = len(points_xy)
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * len(points_xy)
    msg.is_dense = True
    buf = bytearray(12 * len(points_xy))
    for idx, (x, y) in enumerate(points_xy):
        struct.pack_into('<fff', buf, idx * 12, float(x), float(y), 0.25)
    msg.data = bytes(buf)
    return msg


def _make_dynamic_markers(
    tracks: list[TrackedObject],
    frame_id: str,
    stamp,
    horizons_sec: Sequence[float] = (0.0, 0.35, 0.70, 1.05, 1.40),
    pad_m: float = 0.04,
    uncertainty_growth_mps: float = 0.04,
    max_prediction_dist_m: float = 1.8,
    min_predict_speed_mps: float = 0.08,
) -> MarkerArray:
    """Build MarkerArray with body, predictive cone, velocity arrows, and labels."""
    arr = MarkerArray()
    clear_marker = Marker()
    clear_marker.header.frame_id = frame_id
    clear_marker.header.stamp = stamp
    clear_marker.action = Marker.DELETEALL
    arr.markers.append(clear_marker)

    for tr in tracks:
        speed = math.hypot(tr.vx, tr.vy)

        cyl = Marker()
        cyl.header.frame_id = frame_id
        cyl.header.stamp = stamp
        cyl.ns = 'dynamic_obstacles_body'
        cyl.id = tr.track_id
        cyl.type = Marker.CYLINDER
        cyl.action = Marker.ADD
        cyl.pose.position.x = float(tr.x)
        cyl.pose.position.y = float(tr.y)
        cyl.pose.position.z = 0.275
        cyl.pose.orientation.w = 1.0
        diam = max(0.24, 2.0 * float(tr.radius_m))
        cyl.scale.x = diam
        cyl.scale.y = diam
        cyl.scale.z = 0.55
        cyl.color.r = 0.92
        cyl.color.g = 0.08
        cyl.color.b = 0.18
        cyl.color.a = 0.85
        arr.markers.append(cyl)

        poses = predict_track_poses(
            tr,
            horizons_sec=horizons_sec,
            pad_m=pad_m,
            uncertainty_growth_mps=uncertainty_growth_mps,
            max_prediction_dist_m=max_prediction_dist_m,
            min_predict_speed_mps=min_predict_speed_mps,
        )
        future_poses = [(h, px, py, rad) for h, px, py, rad in poses if h > 0.0]
        n_future = len(future_poses)
        for idx, (_, px, py, rad) in enumerate(future_poses, start=1):
            frac = (idx - 1) / (n_future - 1) if n_future > 1 else 0.0
            alpha = 0.45 - 0.30 * frac
            pred = Marker()
            pred.header.frame_id = frame_id
            pred.header.stamp = stamp
            pred.ns = 'dynamic_obstacles_pred'
            pred.id = tr.track_id * 100 + idx
            pred.type = Marker.CYLINDER
            pred.action = Marker.ADD
            pred.pose.position.x = float(px)
            pred.pose.position.y = float(py)
            pred.pose.position.z = 0.225
            pred.pose.orientation.w = 1.0
            pred_diam = max(0.10, 2.0 * float(rad))
            pred.scale.x = pred_diam
            pred.scale.y = pred_diam
            pred.scale.z = 0.45
            pred.color.r = 1.0
            pred.color.g = 0.65
            pred.color.b = 0.05
            pred.color.a = float(alpha)
            arr.markers.append(pred)

        if speed >= 0.02:
            arrow = Marker()
            arrow.header.frame_id = frame_id
            arrow.header.stamp = stamp
            arrow.ns = 'dynamic_obstacles_vel'
            arrow.id = tr.track_id
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.points = [
                Point(x=float(tr.x), y=float(tr.y), z=0.35),
                Point(x=float(tr.x + tr.vx), y=float(tr.y + tr.vy), z=0.35),
            ]
            arrow.scale.x = 0.05
            arrow.scale.y = 0.11
            arrow.scale.z = 0.14
            arrow.color.r = 1.0
            arrow.color.g = 0.90
            arrow.color.b = 0.05
            arrow.color.a = 0.95
            arr.markers.append(arrow)

        label = Marker()
        label.header.frame_id = frame_id
        label.header.stamp = stamp
        label.ns = 'dynamic_obstacles_label'
        label.id = tr.track_id
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = float(tr.x)
        label.pose.position.y = float(tr.y)
        label.pose.position.z = 0.85
        label.pose.orientation.w = 1.0
        label.scale.z = 0.20
        label.color.r = 1.0
        label.color.g = 0.95
        label.color.b = 0.85
        label.color.a = 1.0
        label.text = f'MOVING #{tr.track_id} ({speed:.2f} m/s)'
        arr.markers.append(label)

    return arr


def _copy_scan_with_ranges(msg: LaserScan, ranges: list[float]) -> LaserScan:
    """Copy a LaserScan message with replacement range values."""
    out = LaserScan()
    out.header = msg.header
    out.angle_min = msg.angle_min
    out.angle_max = msg.angle_max
    out.angle_increment = msg.angle_increment
    out.time_increment = msg.time_increment
    out.scan_time = msg.scan_time
    out.range_min = msg.range_min
    out.range_max = msg.range_max
    out.ranges = ranges
    out.intensities = list(msg.intensities)
    return out


class DynamicObstacleTrackerNode(Node):
    """Track moving 2D LiDAR obstacles in odom frame and publish masked static scans."""

    def __init__(self) -> None:
        """Initialize subscriptions, publishers, TF buffer, and tracker state."""
        super().__init__('dynamic_obstacle_tracker')

        self.track_frame = str(self.declare_parameter('track_frame', 'odom').value)
        self.scan_topic = str(self.declare_parameter('scan_topic', '/scan').value)
        self.static_scan_topic = str(
            self.declare_parameter('static_scan_topic', '/scan_static').value
        )
        self.min_range_m = float(self.declare_parameter('min_range_m', 0.25).value)
        self.max_range_m = float(self.declare_parameter('max_range_m', 5.5).value)
        self.jump_dist_m = float(self.declare_parameter('jump_dist_m', 0.16).value)
        self.min_points = int(self.declare_parameter('min_points', 3).value)
        self.min_diameter_m = float(self.declare_parameter('min_diameter_m', 0.14).value)
        self.max_diameter_m = float(self.declare_parameter('max_diameter_m', 1.25).value)
        self.mask_margin_beams = int(self.declare_parameter('mask_margin_beams', 6).value)
        self.range_jump_scale = float(self.declare_parameter('range_jump_scale', 0.05).value)
        self.occlusion_margin_m = float(
            self.declare_parameter('occlusion_margin_m', 0.25).value
        )
        self.occlusion_neighbor_beams = int(
            self.declare_parameter('occlusion_neighbor_beams', 3).value
        )
        self.prediction_horizons_sec = tuple(
            float(h)
            for h in self.declare_parameter(
                'prediction_horizons_sec', [0.0, 0.35, 0.70, 1.05, 1.40]
            ).value
        )
        self.prediction_pad_m = float(
            self.declare_parameter('prediction_pad_m', 0.04).value
        )
        self.uncertainty_growth_mps = float(
            self.declare_parameter('uncertainty_growth_mps', 0.04).value
        )
        self.max_prediction_dist_m = float(
            self.declare_parameter('max_prediction_dist_m', 1.8).value
        )
        self.min_predict_speed_mps = float(
            self.declare_parameter('min_predict_speed_mps', 0.08).value
        )

        self.tracker = DynamicObstacleTracker(
            max_assoc_dist_m=float(self.declare_parameter('max_assoc_dist_m', 0.45).value),
            min_hits=int(self.declare_parameter('min_hits', 4).value),
            max_misses=int(self.declare_parameter('max_misses', 8).value),
            min_displacement_m=float(self.declare_parameter('min_displacement_m', 0.20).value),
            min_speed_mps=float(self.declare_parameter('min_speed_mps', 0.12).value),
            vel_alpha=float(self.declare_parameter('vel_alpha', 0.45).value),
            stationary_demote_sec=float(
                self.declare_parameter('stationary_demote_sec', 2.5).value
            ),
            stationary_speed_mps=float(
                self.declare_parameter('stationary_speed_mps', 0.06).value
            ),
            max_dynamic_radius_m=float(
                self.declare_parameter('max_dynamic_radius_m', 0.45).value
            ),
            min_moving_hits=int(self.declare_parameter('min_moving_hits', 3).value),
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        scan_sub_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        reliable_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)

        self.create_subscription(LaserScan, self.scan_topic, self._on_scan, scan_sub_qos)
        self.static_scan_pub = self.create_publisher(
            LaserScan, self.static_scan_topic, reliable_qos
        )
        self.cloud_pub = self.create_publisher(PointCloud2, '/dynamic_obstacles', reliable_qos)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/dynamic_obstacles/markers', reliable_qos
        )
        self.tracks_pub = self.create_publisher(
            String, '/dynamic_obstacles/tracks', reliable_qos
        )

        self.get_logger().info(
            f'dynamic_obstacle_tracker ready [frame={self.track_frame}, '
            f'{self.scan_topic} -> {self.static_scan_topic}, /dynamic_obstacles]'
        )

    def _lookup_transform(self, source_frame: str, stamp):
        query_time = rclpy.time.Time.from_msg(stamp)
        try:
            return self.tf_buffer.lookup_transform(self.track_frame, source_frame, query_time)
        except Exception:
            try:
                return self.tf_buffer.lookup_transform(
                    self.track_frame, source_frame, rclpy.time.Time()
                )
            except Exception:
                return None

    def _on_scan(self, msg: LaserScan) -> None:
        laser_frame = msg.header.frame_id or 'laser_frame'
        tf_msg = self._lookup_transform(laser_frame, msg.header.stamp)
        if tf_msg is None:
            # Always republish raw scan before TF warms up so SLAM never starves.
            self.static_scan_pub.publish(msg)
            return

        points_xy, beam_indices = _transform_scan_to_frame(
            msg, tf_msg, min_range_m=self.min_range_m, max_range_m=self.max_range_m
        )
        clusters = cluster_scan_points(
            points_xy,
            beam_indices,
            jump_dist_m=self.jump_dist_m,
            min_points=self.min_points,
            min_diameter_m=self.min_diameter_m,
            max_diameter_m=self.max_diameter_m,
            raw_ranges=msg.ranges,
            range_jump_scale=self.range_jump_scale,
        )
        clusters = flag_occluded_clusters(
            clusters,
            msg.ranges,
            occlusion_margin_m=self.occlusion_margin_m,
            neighbor_beams=self.occlusion_neighbor_beams,
        )

        stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp_sec <= 0.0:
            stamp_sec = self.get_clock().now().nanoseconds * 1e-9

        self.tracker.update(clusters, stamp_sec)
        confirmed = self.tracker.confirmed_dynamic_tracks()

        masked_ranges = mask_dynamic_beams(
            msg.ranges, confirmed, margin_beams=self.mask_margin_beams
        )
        self.static_scan_pub.publish(_copy_scan_with_ranges(msg, masked_ranges))

        footprint_pts = self.tracker.predict_footprint_points(
            horizons_sec=self.prediction_horizons_sec,
            pad_m=self.prediction_pad_m,
            uncertainty_growth_mps=self.uncertainty_growth_mps,
            max_prediction_dist_m=self.max_prediction_dist_m,
            min_predict_speed_mps=self.min_predict_speed_mps,
        )
        self.cloud_pub.publish(
            _make_dynamic_pointcloud2(footprint_pts, self.track_frame, msg.header.stamp)
        )
        self.marker_pub.publish(
            _make_dynamic_markers(
                confirmed,
                self.track_frame,
                msg.header.stamp,
                horizons_sec=self.prediction_horizons_sec,
                pad_m=self.prediction_pad_m,
                uncertainty_growth_mps=self.uncertainty_growth_mps,
                max_prediction_dist_m=self.max_prediction_dist_m,
                min_predict_speed_mps=self.min_predict_speed_mps,
            )
        )

        payload = [
            {
                'id': tr.track_id,
                'frame_id': self.track_frame,
                'x': round(float(tr.x), 4),
                'y': round(float(tr.y), 4),
                'vx': round(float(tr.vx), 4),
                'vy': round(float(tr.vy), 4),
                'speed': round(float(math.hypot(tr.vx, tr.vy)), 4),
                'radius': round(float(tr.radius_m), 4),
                'predicted_poses': [
                    {
                        't': round(float(h), 4),
                        'x': round(float(px), 4),
                        'y': round(float(py), 4),
                        'r': round(float(rad), 4),
                    }
                    for h, px, py, rad in predict_track_poses(
                        tr,
                        horizons_sec=self.prediction_horizons_sec,
                        pad_m=self.prediction_pad_m,
                        uncertainty_growth_mps=self.uncertainty_growth_mps,
                        max_prediction_dist_m=self.max_prediction_dist_m,
                        min_predict_speed_mps=self.min_predict_speed_mps,
                    )
                ],
            }
            for tr in confirmed
        ]
        tracks_msg = String()
        tracks_msg.data = json.dumps(payload)
        self.tracks_pub.publish(tracks_msg)


def main(args=None) -> None:
    """Run DynamicObstacleTrackerNode."""
    rclpy.init(args=args)
    node = DynamicObstacleTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
