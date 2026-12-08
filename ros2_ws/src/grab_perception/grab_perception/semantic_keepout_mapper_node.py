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

"""ROS 2 node fusing IMX219 camera + 2D LiDAR into live semantic obstacles and keepout mask."""

import json
import math
import os
import struct
import threading

import cv2
from geometry_msgs.msg import Point
from grab_perception.rack_export import build_rack_entries, serialize_rack_table
from grab_perception.semantic_fusion import (
    CameraIntrinsics,
    DetectedRack,
    estimate_dominant_wall_yaw,
    extract_post_centroids,
    extract_scan_post_centroids,
    FusedObstacleObservation,
    LivePostAccumulator,
    match_rack_detection_to_posts,
    project_ground_bbox_to_map,
    RackCalibration,
    RackNameRegistry,
    SemanticObstacleGrid,
    WarehouseColorDetector,
)
from grab_perception.yolo_detector import YoloOnnxDetector
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image as RosImage, LaserScan, PointCloud2, PointField
from std_msgs.msg import String
from std_srvs.srv import Trigger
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


def _tf_to_matrix(tf_msg) -> np.ndarray:
    """Convert TransformStamped to a 4x4 homogeneous matrix."""
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _quat_to_rot(q.x, q.y, q.z, q.w)
    mat[:3, 3] = [t.x, t.y, t.z]
    return mat


def _image_to_bgr(msg: RosImage) -> np.ndarray | None:
    """Decode rgb8 or bgr8 ROS Image into an OpenCV BGR uint8 array."""
    if msg.encoding not in ('rgb8', 'bgr8'):
        return None
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
    if msg.encoding == 'rgb8':
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr.copy()


def _scan_to_xy(msg: LaserScan) -> np.ndarray:
    """Convert LaserScan polar ranges to (N, 2) finite Cartesian points."""
    ranges = np.asarray(msg.ranges, dtype=np.float64)
    angles = msg.angle_min + np.arange(len(ranges), dtype=np.float64) * msg.angle_increment
    valid = np.isfinite(ranges) & (ranges >= max(0.25, msg.range_min)) & (ranges <= msg.range_max)
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float64)
    r = ranges[valid]
    a = angles[valid]
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def _bgr_to_image(bgr: np.ndarray, frame_id: str, stamp) -> RosImage:
    """Encode an OpenCV BGR uint8 image as a ROS sensor_msgs/Image."""
    msg = RosImage()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.height = int(bgr.shape[0])
    msg.width = int(bgr.shape[1])
    msg.encoding = 'bgr8'
    msg.is_bigendian = False
    msg.step = int(bgr.shape[1] * 3)
    msg.data = bgr.tobytes()
    return msg


def _filter_dynamic_observation(
    obs: FusedObstacleObservation | None,
    exclude_circles: list[tuple[float, float, float]],
) -> FusedObstacleObservation | None:
    """Remove any map points falling inside active dynamic obstacle exclusion circles."""
    if obs is None or not exclude_circles:
        return obs
    kept = tuple(
        (px, py)
        for px, py in obs.map_points
        if not any(
            (px - ex) * (px - ex) + (py - ey) * (py - ey) <= er * er
            for ex, ey, er in exclude_circles
        )
    )
    if not kept:
        return None
    return FusedObstacleObservation(obs.label, kept, obs.source)


def _serialize_racks_json(detected_racks: list[DetectedRack]) -> str:
    """Serialize detected racks into a compact JSON array for /semantic_mapper/racks."""
    payload = [
        {
            'id': rack.rack_id,
            'name': rack.name,
            'cx': round(rack.cx, 4),
            'cy': round(rack.cy, 4),
            'length_m': round(rack.length_m, 4),
            'width_m': round(rack.width_m, 4),
            'yaw_deg': round(math.degrees(rack.yaw_rad), 2),
            'height_m': round(rack.height_m, 4),
            'num_posts': rack.num_posts,
            'source': rack.source,
        }
        for rack in detected_racks
    ]
    return json.dumps(payload)


def _make_keepout_markers(
    points_xy: list[tuple[float, float]],
    frame_id: str,
    stamp,
    rack_rects: list[tuple[tuple[float, float], tuple[float, float], float]] | None = None,
    detected_racks: list[DetectedRack] | None = None,
) -> MarkerArray:
    """Build 3D MarkerArray with clean rack cubes/labels/wireframes plus fused keepout cells."""
    arr = MarkerArray()
    if rack_rects is None and detected_racks is None:
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = stamp
        marker.ns = 'semantic_keepout'
        marker.id = 0
        marker.type = Marker.CUBE_LIST
        marker.action = Marker.ADD
        marker.scale.x = 0.055
        marker.scale.y = 0.055
        marker.scale.z = 0.45
        marker.color.r = 1.0
        marker.color.g = 0.25
        marker.color.b = 0.05
        marker.color.a = 0.75
        marker.points = [Point(x=float(x), y=float(y), z=0.225) for x, y in points_xy]
        arr.markers.append(marker)
        return arr

    clear_marker = Marker()
    clear_marker.header.frame_id = frame_id
    clear_marker.header.stamp = stamp
    clear_marker.action = Marker.DELETEALL
    arr.markers.append(clear_marker)

    if detected_racks is not None:
        for rack in detected_racks:
            cube = Marker()
            cube.header.frame_id = frame_id
            cube.header.stamp = stamp
            cube.ns = 'semantic_keepout_racks'
            cube.id = rack.rack_id
            cube.type = Marker.CUBE
            cube.action = Marker.ADD
            cube.pose.position.x = float(rack.cx)
            cube.pose.position.y = float(rack.cy)
            cube.pose.position.z = 0.5 * float(rack.height_m)
            cube.pose.orientation.z = math.sin(0.5 * rack.yaw_rad)
            cube.pose.orientation.w = math.cos(0.5 * rack.yaw_rad)
            cube.scale.x = max(0.05, float(rack.length_m))
            cube.scale.y = max(0.05, float(rack.width_m))
            cube.scale.z = max(0.05, float(rack.height_m))
            cube.color.r = 1.0
            cube.color.g = 0.45
            cube.color.b = 0.05
            cube.color.a = 0.55
            arr.markers.append(cube)

            label = Marker()
            label.header.frame_id = frame_id
            label.header.stamp = stamp
            label.ns = 'semantic_keepout_labels'
            label.id = rack.rack_id
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = float(rack.cx)
            label.pose.position.y = float(rack.cy)
            label.pose.position.z = float(rack.height_m) + 0.20
            label.pose.orientation.w = 1.0
            label.scale.z = 0.22
            label.color.r = 1.0
            label.color.g = 0.92
            label.color.b = 0.55
            label.color.a = 1.0
            label.text = (
                f'RACK {rack.name or rack.rack_id} ({rack.length_m:.2f}x{rack.width_m:.2f}m)'
            )
            arr.markers.append(label)

            outline = Marker()
            outline.header.frame_id = frame_id
            outline.header.stamp = stamp
            outline.ns = 'semantic_keepout_outlines'
            outline.id = rack.rack_id
            outline.type = Marker.LINE_STRIP
            outline.action = Marker.ADD
            outline.pose.orientation.w = 1.0
            outline.scale.x = 0.03
            outline.color.r = 1.0
            outline.color.g = 0.85
            outline.color.b = 0.10
            outline.color.a = 1.0
            corners = rack.corners_xy()
            outline.points = [
                Point(x=float(corners[i, 0]), y=float(corners[i, 1]), z=0.03)
                for i in (0, 1, 2, 3, 0)
            ]
            arr.markers.append(outline)
    elif rack_rects is not None:
        for idx, ((cx, cy), (rw, rh), angle_deg) in enumerate(rack_rects, start=1):
            yaw = math.radians(float(angle_deg))
            cube = Marker()
            cube.header.frame_id = frame_id
            cube.header.stamp = stamp
            cube.ns = 'semantic_keepout_racks'
            cube.id = idx
            cube.type = Marker.CUBE
            cube.action = Marker.ADD
            cube.pose.position.x = float(cx)
            cube.pose.position.y = float(cy)
            cube.pose.position.z = 0.425
            cube.pose.orientation.z = math.sin(0.5 * yaw)
            cube.pose.orientation.w = math.cos(0.5 * yaw)
            cube.scale.x = max(0.05, float(rw))
            cube.scale.y = max(0.05, float(rh))
            cube.scale.z = 0.85
            cube.color.r = 1.0
            cube.color.g = 0.45
            cube.color.b = 0.05
            cube.color.a = 0.68
            arr.markers.append(cube)

            label = Marker()
            label.header.frame_id = frame_id
            label.header.stamp = stamp
            label.ns = 'semantic_keepout_labels'
            label.id = idx
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = float(cx)
            label.pose.position.y = float(cy)
            label.pose.position.z = 1.05
            label.pose.orientation.w = 1.0
            label.scale.z = 0.22
            label.color.r = 1.0
            label.color.g = 0.90
            label.color.b = 0.55
            label.color.a = 1.0
            label.text = f'RACK #{idx}'
            arr.markers.append(label)

    if points_xy:
        fused = Marker()
        fused.header.frame_id = frame_id
        fused.header.stamp = stamp
        fused.ns = 'semantic_keepout_fused'
        fused.id = 0
        fused.type = Marker.CUBE_LIST
        fused.action = Marker.ADD
        fused.scale.x = 0.055
        fused.scale.y = 0.055
        fused.scale.z = 0.45
        fused.color.r = 1.0
        fused.color.g = 0.30
        fused.color.b = 0.05
        fused.color.a = 0.72
        fused.points = [Point(x=float(x), y=float(y), z=0.225) for x, y in points_xy]
        arr.markers.append(fused)

    return arr


def _draw_debug_overlay(
    bgr: np.ndarray,
    detections,
    intrinsics: CameraIntrinsics,
    t_cam_from_laser: np.ndarray,
    scan_xy: np.ndarray,
    lidar_rack_obs: int,
    ground_obs: int,
    confirmed_pts: int,
    detector_tag: str = 'COLOR-HSV',
) -> np.ndarray:
    """Annotate camera image with rack/pallet boxes, projected LiDAR dots, and status HUD."""
    vis = bgr.copy()
    if scan_xy.shape[0] > 0:
        n_pts = scan_xy.shape[0]
        pts_l = np.hstack([scan_xy, np.zeros((n_pts, 1)), np.ones((n_pts, 1))])
        pts_c = (t_cam_from_laser @ pts_l.T).T
        in_front = pts_c[:, 2] > 0.20
        pts_c = pts_c[in_front]
        if pts_c.shape[0] > 0:
            u = intrinsics.fx * (pts_c[:, 0] / pts_c[:, 2]) + intrinsics.cx
            v = intrinsics.fy * (pts_c[:, 1] / pts_c[:, 2]) + intrinsics.cy
            for ui, vi in zip(u, v):
                iu, iv = int(round(ui)), int(round(vi))
                if 0 <= iu < intrinsics.width and 0 <= iv < intrinsics.height:
                    cv2.circle(vis, (iu, iv), 2, (255, 255, 0), -1)

    for det in detections:
        if det.label == 'rack':
            color = (0, 140, 255)
            tag = f'RACK {det.confidence:.2f} [CAM+LiDAR]'
        elif det.label == 'pallet':
            color = (0, 220, 0)
            tag = f'PALLET {det.confidence:.2f} [CAM]'
        else:
            color = (0, 230, 255)
            tag = f'{det.label.upper()} {det.confidence:.2f}'
        x1, y1, x2, y2 = det.u_min, det.v_min, det.u_max, det.v_max
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis, tag, (x1, max(28, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2
        )

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (20, 20, 20), -1)
    hud = (
        f'GRAB [{detector_tag}] | Racks: {lidar_rack_obs} '
        f'| Pallets: {ground_obs} | Keepout: {confirmed_pts}'
    )
    cv2.putText(vis, hud, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return vis


def _make_pointcloud2(points_xy: list[tuple[float, float]], frame_id: str, stamp) -> PointCloud2:
    """Pack (x, y) obstacle centers into a PointCloud2 at Z=0.25 m for Nav2 obstacle_layer."""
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


class SemanticKeepoutMapperNode(Node):
    """Fuse IMX219 camera + 2D LiDAR to publish /semantic_obstacles and export keepout masks."""

    def __init__(self) -> None:
        """Initialize subscriptions, publishers, TF buffer, and export service."""
        super().__init__('semantic_keepout_mapper')

        self.map_frame = self.declare_parameter('map_frame', 'map').value
        self.base_frame = self.declare_parameter('base_frame', 'base_footprint').value
        self.process_hz = float(self.declare_parameter('process_hz', 4.0).value)
        self.min_hits = int(self.declare_parameter('min_hits', 2).value)
        self.inflation_m = float(self.declare_parameter('inflation_m', 0.05).value)
        self.slam_map_yaml = str(self.declare_parameter('slam_map_yaml', '').value)
        self.keepout_output_prefix = str(
            self.declare_parameter('keepout_output_prefix', '').value
        )
        self.use_camera = bool(self.declare_parameter('use_camera', False).value)
        self.require_camera_for_racks = bool(
            self.declare_parameter('require_camera_for_racks', False).value
        )
        self.scan_topic = str(self.declare_parameter('scan_topic', '/scan').value)
        self.live_scan_posts = bool(self.declare_parameter('live_scan_posts', True).value)
        self.defer_rack_naming = bool(self.declare_parameter('defer_rack_naming', False).value)
        self.live_scan_hz = float(self.declare_parameter('live_scan_hz', 2.0).value)
        self.live_post_min_hits = int(self.declare_parameter('live_post_min_hits', 3).value)
        rack_width_m = float(self.declare_parameter('rack_width_m', 0.0).value)
        rack_length_m = float(self.declare_parameter('rack_length_m', 0.0).value)
        rack_tol_m = float(self.declare_parameter('rack_dim_tolerance_m', 0.22).value)
        self.rack_calibration = RackCalibration(
            width_m=rack_width_m,
            length_m=rack_length_m,
            tolerance_m=rack_tol_m,
        )
        self.detector_type = str(self.declare_parameter('detector_type', 'auto').value)
        self.yolo_model_path = str(self.declare_parameter('yolo_model_path', '').value)
        self.yolo_input_size = int(self.declare_parameter('yolo_input_size', 416).value)
        self.yolo_conf_threshold = float(
            self.declare_parameter('yolo_conf_threshold', 0.50).value
        )
        self.yolo_iou_threshold = float(
            self.declare_parameter('yolo_iou_threshold', 0.45).value
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        if self.use_camera:
            self.detector, self.detector_tag = self._build_detector()
        else:
            self.detector, self.detector_tag = None, 'LIDAR-ONLY'
        self.grid = SemanticObstacleGrid(resolution=0.05)

        self.intrinsics: CameraIntrinsics | None = None
        self.latest_image: RosImage | None = None
        self.latest_scan: LaserScan | None = None
        self.map_post_centroids: list[tuple[float, float]] = []
        self.post_centroids: list[tuple[float, float]] = []
        self.live_posts = LivePostAccumulator(min_hits=self.live_post_min_hits)
        self.rack_name_registry = RackNameRegistry()
        self._racks_finalized = False
        self.dominant_yaw_rad: float | None = None
        self._last_occ: tuple[np.ndarray, float, float] | None = None
        self.live_map_resolution: float = 0.05
        self._last_geometry_posts_sig: frozenset[tuple[int, int]] | None = None
        self._pub_lock = threading.Lock()
        self._cached_pc_msg: PointCloud2 = _make_pointcloud2(
            [], self.map_frame, self.get_clock().now().to_msg()
        )
        self._cached_extra_pts: list[tuple[float, float]] = []
        self._cached_detected_racks: list[DetectedRack] = []
        self._publish_tick_count: int = 0
        self._pub_cb_group = MutuallyExclusiveCallbackGroup()
        self._work_cb_group = MutuallyExclusiveCallbackGroup()
        self.dynamic_tracks: list[dict] = []
        self.dynamic_tracks_stamp_sec: float = -1.0
        self.frames_processed = 0

        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            OccupancyGrid, '/map', self._on_map, map_qos, callback_group=self._work_cb_group
        )
        self.create_subscription(
            String, '/dynamic_obstacles/tracks', self._on_dynamic_tracks, 10
        )
        if self.use_camera:
            self.create_subscription(CameraInfo, '/camera/camera_info', self._on_info, 10)
            self.create_subscription(RosImage, '/camera/image_raw', self._on_image, sensor_qos)
        if self.use_camera or self.live_scan_posts:
            self.create_subscription(LaserScan, self.scan_topic, self._on_scan, sensor_qos)

        self.pc_pub = self.create_publisher(PointCloud2, '/semantic_obstacles', 10)
        self.debug_img_pub = self.create_publisher(RosImage, '/semantic_mapper/debug_image', 5)
        self.marker_pub = self.create_publisher(MarkerArray, '/semantic_mapper/markers', 5)
        self.racks_pub = self.create_publisher(String, '/semantic_mapper/racks', 5)
        self.rack_table_pub = self.create_publisher(
            String,
            '/grab/rack_table',
            QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self.rack_approach_m = float(self.declare_parameter('rack_approach_m', 0.78).value)
        self.create_service(Trigger, '/grab/export_keepout_mask', self._on_export)
        self.create_service(
            Trigger,
            '/grab/finalize_rack_table',
            self._on_finalize_rack_table,
            callback_group=self._work_cb_group,
        )

        if self.use_camera:
            self.create_timer(
                1.0 / max(0.5, self.process_hz),
                self._process_tick,
                callback_group=self._work_cb_group,
            )
        if self.live_scan_posts:
            self.create_timer(
                1.0 / max(0.5, self.live_scan_hz),
                self._live_scan_tick,
                callback_group=self._work_cb_group,
            )
        self.create_timer(0.2, self._publish_obstacles, callback_group=self._pub_cb_group)

        cal_str = (
            f'calibrated {self.rack_calibration.width_m:.2f}m x '
            f'{self.rack_calibration.length_m:.2f}m'
            if self.rack_calibration.enabled
            else 'auto-detect'
        )
        self.get_logger().info(
            f'semantic_keepout_mapper ready [{self.detector_tag}, racks={cal_str}] '
            '(-> /semantic_obstacles)'
        )

    def _build_detector(self):
        mode = self.detector_type.strip().lower()
        has_model = bool(self.yolo_model_path) and os.path.isfile(self.yolo_model_path)
        if mode == 'yolo_onnx' or (mode == 'auto' and has_model):
            det = YoloOnnxDetector(
                model_path=self.yolo_model_path,
                input_size=self.yolo_input_size,
                conf_threshold=self.yolo_conf_threshold,
                iou_threshold=self.yolo_iou_threshold,
            )
            self.get_logger().info(f'Loaded YOLO ONNX detector: {self.yolo_model_path}')
            return det, 'YOLO-ONNX'
        if mode == 'auto' and self.yolo_model_path:
            self.get_logger().warn(
                f'YOLO ONNX model not found at {self.yolo_model_path}; '
                'falling back to WarehouseColorDetector'
            )
        return WarehouseColorDetector(), 'COLOR-HSV'

    def _on_info(self, msg: CameraInfo) -> None:
        if self.intrinsics is None and msg.k[0] > 0.0:
            self.intrinsics = CameraIntrinsics(
                fx=float(msg.k[0]),
                fy=float(msg.k[4]),
                cx=float(msg.k[2]),
                cy=float(msg.k[5]),
                width=int(msg.width),
                height=int(msg.height),
            )

    def _on_image(self, msg: RosImage) -> None:
        self.latest_image = msg

    def _on_scan(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _on_dynamic_tracks(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            if isinstance(parsed, list):
                self.dynamic_tracks = [item for item in parsed if isinstance(item, dict)]
                self.dynamic_tracks_stamp_sec = self.get_clock().now().nanoseconds * 1e-9
        except Exception:
            pass

    def _active_dynamic_circles_in_map(
        self, margin_m: float = 0.30, max_age_sec: float = 1.5
    ) -> list[tuple[float, float, float]]:
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if (
            not self.dynamic_tracks
            or self.dynamic_tracks_stamp_sec < 0.0
            or (now_sec - self.dynamic_tracks_stamp_sec) > max_age_sec
        ):
            return []

        tf_cache: dict[str, np.ndarray | None] = {}
        circles: list[tuple[float, float, float]] = []
        for tr in self.dynamic_tracks:
            try:
                tx = float(tr['x'])
                ty = float(tr['y'])
                radius = float(tr.get('radius', 0.18))
                frame_id = str(tr.get('frame_id', self.map_frame))
            except (KeyError, TypeError, ValueError):
                continue

            if frame_id != self.map_frame:
                if frame_id not in tf_cache:
                    tf_cache[frame_id] = self._lookup_mat(self.map_frame, frame_id)
                mat = tf_cache[frame_id]
                if mat is None:
                    continue
                pt_map = mat[:3, :3] @ np.array([tx, ty, 0.0], dtype=np.float64) + mat[:3, 3]
                tx, ty = float(pt_map[0]), float(pt_map[1])

            circles.append((tx, ty, radius + margin_m))
        return circles

    def _on_map(self, msg: OccupancyGrid) -> None:
        w, h = int(msg.info.width), int(msg.info.height)
        if w <= 0 or h <= 0:
            return
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        occ = np.asarray(msg.data, dtype=np.int16).reshape((h, w))
        dyn_circles = self._active_dynamic_circles_in_map(margin_m=0.30)
        self.dominant_yaw_rad = estimate_dominant_wall_yaw(occ, res, max_post_extent_m=0.22)
        self.map_post_centroids = extract_post_centroids(
            occ,
            res,
            ox,
            oy,
            max_post_extent_m=0.22,
            wall_buffer_m=0.30,
            exclude_circles=dyn_circles,
            extend_wall_lines=True,
        )
        self.post_centroids = (
            list(self.map_post_centroids)
            if self._racks_finalized
            else self.live_posts.merge_with_map_posts(
                self.map_post_centroids, exclude_circles=dyn_circles
            )
        )
        self._last_occ = (occ, ox, oy)
        self.live_map_resolution = res
        if not self._racks_finalized and not self.defer_rack_naming:
            self.grid.update_rack_geometry(
                self.post_centroids,
                min_hits=self.min_hits,
                require_camera_confirmation=self.require_camera_for_racks,
                calibration=self.rack_calibration,
                dominant_yaw_rad=self.dominant_yaw_rad,
                occ_grid=occ,
                origin_x=ox,
                origin_y=oy,
                exclude_circles=dyn_circles,
                name_registry=self.rack_name_registry,
            )
            self._last_geometry_posts_sig = self._posts_signature(self.post_centroids)
            self._refresh_publish_snapshot()

    @staticmethod
    def _posts_signature(
        posts: list[tuple[float, float]],
        bin_m: float = 0.15,
    ) -> frozenset[tuple[int, int]]:
        return frozenset(
            (int(math.floor(x / bin_m)), int(math.floor(y / bin_m))) for x, y in posts
        )

    def _refresh_publish_snapshot(self) -> None:
        stamp = self.get_clock().now().to_msg()
        pts = self.grid.confirmed_points(min_hits=self.min_hits)
        pc_msg = _make_pointcloud2(pts, self.map_frame, stamp)
        res = self.grid.resolution
        extra_pts = [
            ((gx + 0.5) * res, (gy + 0.5) * res)
            for (gx, gy), count in self.grid.hits.items()
            if count >= self.min_hits and (gx, gy) not in self.grid.reconstructed_rack_cells
        ]
        racks = list(self.grid.detected_racks)
        with self._pub_lock:
            self._cached_pc_msg = pc_msg
            self._cached_extra_pts = extra_pts
            self._cached_detected_racks = racks

    def _live_scan_tick(self) -> None:
        if self._racks_finalized or self.latest_scan is None:
            return
        scan_msg = self.latest_scan
        scan_xy = _scan_to_xy(scan_msg)
        post_xy_laser = extract_scan_post_centroids(scan_xy)
        dyn_circles = self._active_dynamic_circles_in_map(margin_m=0.30)
        if len(post_xy_laser) > 0:
            laser_frame = scan_msg.header.frame_id or 'laser_frame'
            t_map_from_laser = self._lookup_mat(
                self.map_frame, laser_frame, scan_msg.header.stamp
            )
            if t_map_from_laser is None:
                return
            pts_3d = np.column_stack(
                [post_xy_laser, np.zeros(len(post_xy_laser), dtype=np.float64)]
            )
            pts_map = ((t_map_from_laser[:3, :3] @ pts_3d.T).T + t_map_from_laser[:3, 3])[:, :2]
            self.live_posts.add_points(pts_map, exclude_circles=dyn_circles)

        merged_posts = self.live_posts.merge_with_map_posts(
            self.map_post_centroids, exclude_circles=dyn_circles
        )
        sig = self._posts_signature(merged_posts)
        if sig == self._last_geometry_posts_sig:
            return
        self.post_centroids = merged_posts
        occ_grid, ox, oy = (
            self._last_occ if self._last_occ is not None else (None, 0.0, 0.0)
        )
        self.grid.update_rack_geometry(
            self.post_centroids,
            min_hits=self.min_hits,
            require_camera_confirmation=self.require_camera_for_racks,
            calibration=self.rack_calibration,
            dominant_yaw_rad=self.dominant_yaw_rad,
            occ_grid=occ_grid,
            origin_x=ox,
            origin_y=oy,
            exclude_circles=dyn_circles,
            name_registry=self.rack_name_registry,
        )
        self._last_geometry_posts_sig = sig
        self._refresh_publish_snapshot()

    def _lookup_mat(self, target: str, source: str, stamp=None) -> np.ndarray | None:
        query_time = rclpy.time.Time.from_msg(stamp) if stamp is not None else rclpy.time.Time()
        try:
            tf_msg = self.tf_buffer.lookup_transform(target, source, query_time)
            return _tf_to_matrix(tf_msg)
        except Exception:
            return None

    def _process_tick(self) -> None:
        if self.intrinsics is None or self.latest_image is None or self.latest_scan is None:
            return

        img_msg = self.latest_image
        scan_msg = self.latest_scan
        img_t = img_msg.header.stamp.sec + img_msg.header.stamp.nanosec * 1e-9
        scan_t = scan_msg.header.stamp.sec + scan_msg.header.stamp.nanosec * 1e-9
        if img_t > 0.0 and scan_t > 0.0 and abs(img_t - scan_t) > 0.25:
            return

        cam_frame = img_msg.header.frame_id or 'camera_optical_frame'
        laser_frame = scan_msg.header.frame_id or 'laser_frame'

        t_cam_from_laser = self._lookup_mat(cam_frame, laser_frame, img_msg.header.stamp)
        t_map_from_laser = self._lookup_mat(self.map_frame, laser_frame, scan_msg.header.stamp)
        t_base_from_cam = self._lookup_mat(self.base_frame, cam_frame, img_msg.header.stamp)
        t_map_from_base = self._lookup_mat(self.map_frame, self.base_frame, img_msg.header.stamp)
        if any(m is None for m in (
            t_cam_from_laser, t_map_from_laser, t_base_from_cam, t_map_from_base
        )):
            return

        bgr = _image_to_bgr(img_msg)
        if bgr is None:
            return

        t_map_from_cam = t_map_from_base @ t_base_from_cam
        cam_fwd_map = t_map_from_cam[:3, :3] @ np.array([0.0, 0.0, 1.0])
        cam_yaw = math.atan2(float(cam_fwd_map[1]), float(cam_fwd_map[0]))
        self.grid.mark_camera_frustum(
            float(t_map_from_cam[0, 3]), float(t_map_from_cam[1, 3]), cam_yaw
        )

        scan_xy = _scan_to_xy(scan_msg)
        detections = self.detector.detect(bgr)
        dyn_circles = self._active_dynamic_circles_in_map(margin_m=0.30)
        rack_updated = False
        obs_updated = False
        for det in detections:
            if det.label == 'rack':
                matched = match_rack_detection_to_posts(
                    det,
                    self.intrinsics,
                    t_cam_from_laser,
                    t_map_from_laser,
                    scan_xy,
                    self.post_centroids,
                )
                if matched:
                    self.grid.add_rack_post_evidence(matched)
                    rack_updated = True
            elif det.label == 'pallet':
                obs = _filter_dynamic_observation(
                    project_ground_bbox_to_map(
                        det,
                        self.intrinsics,
                        t_base_from_cam,
                        t_map_from_base,
                        depth_m=0.65,
                        max_range_m=3.6,
                    ),
                    dyn_circles,
                )
                if obs is not None:
                    self.grid.add_observation(obs)
                    obs_updated = True
            elif det.label == 'cone':
                obs = _filter_dynamic_observation(
                    project_ground_bbox_to_map(
                        det,
                        self.intrinsics,
                        t_base_from_cam,
                        t_map_from_base,
                        depth_m=0.25,
                        max_range_m=3.6,
                    ),
                    dyn_circles,
                )
                if obs is not None:
                    self.grid.add_observation(obs)
                    obs_updated = True

        if rack_updated:
            occ_grid, ox, oy = (
                self._last_occ if self._last_occ is not None else (None, 0.0, 0.0)
            )
            self.grid.update_rack_geometry(
                self.post_centroids,
                min_hits=self.min_hits,
                require_camera_confirmation=self.require_camera_for_racks,
                calibration=self.rack_calibration,
                dominant_yaw_rad=self.dominant_yaw_rad,
                occ_grid=occ_grid,
                origin_x=ox,
                origin_y=oy,
                exclude_circles=dyn_circles,
                name_registry=self.rack_name_registry,
            )
        if rack_updated or obs_updated:
            self._refresh_publish_snapshot()

        if self.debug_img_pub.get_subscription_count() > 0:
            vis = _draw_debug_overlay(
                bgr,
                detections,
                self.intrinsics,
                t_cam_from_laser,
                scan_xy,
                self.grid.lidar_rack_obs,
                self.grid.ground_obs,
                len(self.grid.confirmed_points(min_hits=self.min_hits)),
                detector_tag=self.detector_tag,
            )
            self.debug_img_pub.publish(_bgr_to_image(vis, cam_frame, img_msg.header.stamp))

        self.frames_processed += 1

    def _publish_obstacles(self) -> None:
        stamp = self.get_clock().now().to_msg()
        with self._pub_lock:
            pc_msg = self._cached_pc_msg
            extra_pts = self._cached_extra_pts
            detected_racks = self._cached_detected_racks
        pc_msg.header.stamp = stamp
        self.pc_pub.publish(pc_msg)

        self._publish_tick_count += 1
        if self._publish_tick_count % 5 != 1:
            return

        self.marker_pub.publish(
            _make_keepout_markers(
                extra_pts,
                self.map_frame,
                stamp,
                detected_racks=detected_racks,
            )
        )
        self.racks_pub.publish(String(data=_serialize_racks_json(detected_racks)))
        self._publish_rack_table(detected_racks)

    def _publish_rack_table(self, detected_racks: list[DetectedRack]) -> None:
        """Publish named racks with map-derived approach poses (runtime export, no YAML)."""
        if self._last_occ is None or not detected_racks:
            return
        occ, ox, oy = self._last_occ
        entries = build_rack_entries(
            detected_racks, occ, self.live_map_resolution, ox, oy,
            approach_m=self.rack_approach_m,
        )
        self.rack_table_pub.publish(String(data=serialize_rack_table(entries)))

    def _on_finalize_rack_table(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """Recompute rack table cleanly from final /map posts with deterministic A/B/C names."""
        if self._last_occ is None:
            response.success = False
            response.message = 'No /map occupancy grid received yet'
            return response

        occ, ox, oy = self._last_occ
        self.dominant_yaw_rad = estimate_dominant_wall_yaw(
            occ, self.live_map_resolution, max_post_extent_m=0.22
        )
        self.map_post_centroids = extract_post_centroids(
            occ,
            self.live_map_resolution,
            ox,
            oy,
            max_post_extent_m=0.22,
            wall_buffer_m=0.30,
            extend_wall_lines=True,
        )
        self.post_centroids = list(self.map_post_centroids)
        self.rack_name_registry = RackNameRegistry()
        self.grid.update_rack_geometry(
            self.post_centroids,
            min_hits=self.min_hits,
            require_camera_confirmation=self.require_camera_for_racks,
            calibration=self.rack_calibration,
            dominant_yaw_rad=self.dominant_yaw_rad,
            occ_grid=occ,
            origin_x=ox,
            origin_y=oy,
            name_registry=self.rack_name_registry,
        )
        self._racks_finalized = True
        self._last_geometry_posts_sig = self._posts_signature(self.post_centroids)
        self._refresh_publish_snapshot()
        racks = list(self.grid.detected_racks)
        self.racks_pub.publish(String(data=_serialize_racks_json(racks)))
        self._publish_rack_table(racks)
        names = [r.name for r in racks if r.name]
        response.success = bool(names)
        response.message = f'finalized {len(names)} racks: {names}'
        self.get_logger().info(f'Rack table finalized from /map: {names}')
        return response

    def _on_export(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        slam_yaml = self.slam_map_yaml
        out_prefix = self.keepout_output_prefix
        if not slam_yaml or not os.path.isfile(slam_yaml):
            response.success = False
            response.message = f'SLAM map yaml not found: {slam_yaml}'
            return response
        if not out_prefix:
            out_prefix = os.path.splitext(slam_yaml)[0] + '_keepout'

        try:
            pgm_path, yaml_path, cells = self.grid.export_keepout_mask(
                slam_yaml, out_prefix, inflation_m=self.inflation_m, min_hits=self.min_hits
            )
            response.success = True
            response.message = (
                f'exported {pgm_path} and {yaml_path}: keepout_cells={cells}, '
                f'lidar_rack_obs={self.grid.lidar_rack_obs}, '
                f'ground_obs={self.grid.ground_obs}, '
                f'coverage_cells={len(self.grid.coverage)}'
            )
            self.get_logger().info(response.message)
        except Exception as exc:
            response.success = False
            response.message = f'export failed: {exc}'
            self.get_logger().error(response.message)
        return response


def main(args=None) -> None:
    """Run SemanticKeepoutMapperNode."""
    rclpy.init(args=args)
    node = SemanticKeepoutMapperNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
