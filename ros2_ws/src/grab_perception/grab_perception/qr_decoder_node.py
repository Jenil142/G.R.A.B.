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

"""ROS 2 node for rate-limited warehouse QR decoding and pose publishing."""

import json

import cv2
from grab_perception.qr_decoder import (
    decode_qr_frame,
    draw_qr_overlay,
    is_pyzbar_available,
    select_primary_detection,
    SUPPORTED_QR_BACKENDS,
)
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image as RosImage
from std_msgs.msg import String


def _ros_image_to_bgr(msg: RosImage) -> np.ndarray | None:
    """Decode a ROS sensor_msgs/Image into a BGR uint8 numpy array."""
    if msg.height <= 0 or msg.width <= 0:
        return None
    enc = msg.encoding.lower()
    if enc in ('bgr8', 'rgb8'):
        channels = 3
    elif enc in ('bgra8', 'rgba8'):
        channels = 4
    elif enc == 'mono8':
        channels = 1
    else:
        return None

    row_bytes = msg.width * channels
    if msg.step < row_bytes or len(msg.data) < msg.step * msg.height:
        return None

    raw = np.frombuffer(msg.data, dtype=np.uint8)
    rows = raw[:msg.step * msg.height].reshape((msg.height, msg.step))
    pixels = rows[:, :row_bytes]
    if channels == 1:
        return cv2.cvtColor(pixels.reshape((msg.height, msg.width)), cv2.COLOR_GRAY2BGR)
    img = pixels.reshape((msg.height, msg.width, channels))
    if enc == 'rgb8':
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == 'bgra8':
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == 'rgba8':
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return img.copy()


def _bgr_to_ros_image(bgr: np.ndarray, frame_id: str, stamp) -> RosImage:
    """Encode an OpenCV BGR uint8 image into a ROS sensor_msgs/Image."""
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


class QrDecoderNode(Node):
    """Subscribe to camera frames, decode warehouse QRs at bounded Hz, and publish JSON."""

    def __init__(self) -> None:
        """Initialize parameters, camera subscriptions, publishers, and decode timer."""
        super().__init__('qr_decoder')

        self.image_topic = str(
            self.declare_parameter('image_topic', '/camera/image_raw').value
        )
        self.camera_info_topic = str(
            self.declare_parameter('camera_info_topic', '/camera/camera_info').value
        )
        self.detection_topic = str(
            self.declare_parameter('detection_topic', '/grab/qr_detection').value
        )
        self.debug_image_topic = str(
            self.declare_parameter('debug_image_topic', '/grab/qr_debug_image').value
        )
        self.target_pose_topic = str(
            self.declare_parameter('target_pose_topic', '/grab/qr_target_pose').value
        )
        self.decode_rate_hz = float(
            self.declare_parameter('decode_rate_hz', 5.0).value
        )
        self.hfov_deg = float(self.declare_parameter('hfov_deg', 62.2).value)
        self.qr_size_m = float(self.declare_parameter('qr_size_m', 0.06).value)
        self.qr_backend = (
            str(self.declare_parameter('qr_backend', 'auto').value).strip().lower()
            or 'auto'
        )
        if self.qr_backend not in SUPPORTED_QR_BACKENDS:
            self.get_logger().warning(
                f"Invalid qr_backend={self.qr_backend!r}; falling back to 'auto'"
            )
            self.qr_backend = 'auto'
        if self.qr_backend == 'pyzbar' and not is_pyzbar_available():
            self.get_logger().warning(
                "qr_backend='pyzbar' requested, but pyzbar/libzbar0 is not installed"
            )

        self._detector = cv2.QRCodeDetector()
        self._fx: float | None = None
        self._cx: float | None = None
        self._fy: float | None = None
        self._cy: float | None = None
        self._latest_image: RosImage | None = None
        self._has_new_frame = False

        image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(RosImage, self.image_topic, self._on_image, image_qos)
        self.create_subscription(
            CameraInfo, self.camera_info_topic, self._on_camera_info, 10
        )

        self.detection_pub = self.create_publisher(String, self.detection_topic, 10)
        self.target_pose_pub = self.create_publisher(
            PoseStamped, self.target_pose_topic, 10
        )
        self.debug_img_pub = self.create_publisher(RosImage, self.debug_image_topic, 5)

        period = 1.0 / max(0.2, self.decode_rate_hz)
        self.create_timer(period, self._on_decode_timer)

        self.get_logger().info(
            f'qr_decoder ready (image={self.image_topic}, rate={self.decode_rate_hz:.1f} Hz, '
            f'backend={self.qr_backend}, pub={self.detection_topic})'
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if msg.k[0] > 0.0:
            self._fx = float(msg.k[0])
            self._cx = float(msg.k[2])
        if msg.k[4] > 0.0:
            self._fy = float(msg.k[4])
            self._cy = float(msg.k[5])

    def _on_image(self, msg: RosImage) -> None:
        self._latest_image = msg
        self._has_new_frame = True

    def _on_decode_timer(self) -> None:
        if not self._has_new_frame or self._latest_image is None:
            return
        img_msg = self._latest_image
        self._has_new_frame = False

        bgr = _ros_image_to_bgr(img_msg)
        if bgr is None:
            return

        detections = decode_qr_frame(
            bgr,
            hfov_deg=self.hfov_deg,
            qr_size_m=self.qr_size_m,
            fx=self._fx,
            cx=self._cx,
            fy=self._fy,
            cy=self._cy,
            detector=self._detector,
            backend=self.qr_backend,
        )

        ordered_detections = sorted(
            detections,
            key=lambda d: (
                not d.valid,
                d.distance_m if d.distance_m is not None else float('inf'),
            ),
        )
        primary = select_primary_detection(ordered_detections)
        if primary is not None:
            stamp_sec = (
                float(img_msg.header.stamp.sec)
                + float(img_msg.header.stamp.nanosec) * 1e-9
            )
            if stamp_sec <= 0.0:
                stamp_sec = float(self.get_clock().now().nanoseconds) * 1e-9
            payload = primary.to_dict(stamp_sec=stamp_sec)
            payload['count'] = len(ordered_detections)
            payload['detections'] = [
                d.to_dict(stamp_sec=stamp_sec) for d in ordered_detections
            ]
            out_msg = String()
            out_msg.data = json.dumps(payload)
            self.detection_pub.publish(out_msg)

            if (
                primary.distance_m is not None
                and primary.lateral_offset_m is not None
                and primary.vertical_offset_m is not None
            ):
                pose_msg = PoseStamped()
                pose_msg.header.frame_id = (
                    img_msg.header.frame_id or 'camera_optical_frame'
                )
                pose_msg.header.stamp = img_msg.header.stamp
                pose_msg.pose.position.x = float(primary.lateral_offset_m)
                pose_msg.pose.position.y = float(primary.vertical_offset_m)
                pose_msg.pose.position.z = float(primary.distance_m)
                pose_msg.pose.orientation.w = 1.0
                self.target_pose_pub.publish(pose_msg)

        if self.debug_img_pub.get_subscription_count() > 0:
            vis = draw_qr_overlay(bgr, ordered_detections)
            frame_id = img_msg.header.frame_id or 'camera_optical_frame'
            self.debug_img_pub.publish(
                _bgr_to_ros_image(vis, frame_id, img_msg.header.stamp)
            )


def main(args=None) -> None:
    """Run QrDecoderNode."""
    rclpy.init(args=args)
    node = QrDecoderNode()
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
