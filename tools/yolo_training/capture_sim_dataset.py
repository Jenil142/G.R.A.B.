#!/usr/bin/env python3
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

"""Auto-capture pixel-accurate 3D-projected YOLO dataset from Gazebo Sim 10.

Generates a ready-to-upload zip (images/, labels/, data.yaml, preview/) with
GRAB-ROBOT's 3-class taxonomy (0: rack, 1: pallet, 2: cone) plus explicit
negative background frames (empty walls/aisles with empty .txt labels).
"""

import argparse
import math
import os
import re
import signal
import subprocess
import threading
import time
import zipfile

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import CameraInfo, Image as RosImage
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import yaml

REPO = '/home/jenil/GRAB-ROBOT'
MANIFEST = f'{REPO}/ros2_ws/src/grab_simulation/worlds/warehouse_playground_manifest.yaml'
CLASS_NAMES = ('rack', 'pallet', 'cone')
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

STATIC_PROPS = [
    ('pallet', 5.4, -1.6, 0.07, 1.0, 0.8, 0.14, 0.0),
    ('pallet', 5.4, 1.6, 0.07, 1.0, 0.8, 0.14, 0.0),
    ('cone', 5.2, -3.2, 0.25, 0.28, 0.28, 0.50, 0.0),
    ('cone', 5.2, 3.2, 0.25, 0.28, 0.28, 0.50, 0.0),
]


def load_world_boxes():
    """Return list of (label, cx, cy, cz, sx, sy, sz, yaw) in Gazebo world frame."""
    with open(MANIFEST, 'r') as f:
        manifest = yaml.safe_load(f)
    boxes = []
    for r in manifest['racks']:
        cx, cy = float(r['center_pose'][0]), float(r['center_pose'][1])
        yaw = float(r['center_pose'][3]) if len(r['center_pose']) >= 4 else 0.0
        sx, sy, sz = (float(r['dimensions'][0]), float(r['dimensions'][1]), float(r['dimensions'][2]))
        boxes.append(('rack', cx, cy, sz / 2.0, sx, sy, sz, yaw))
    boxes.extend(STATIC_PROPS)
    return boxes


def _quat_to_rot(qx, qy, qz, qw):
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def _pose_to_mat(x, y, z, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        [c, -s, 0.0, x],
        [s, c, 0.0, y],
        [0.0, 0.0, 1.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _box_corners_world(cx, cy, cz, sx, sy, sz, yaw):
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    local = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (local @ rot.T) + np.array([cx, cy, cz], dtype=np.float64)


def _box_overlap_ratio(inner, outer):
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer
    inter_w = max(0.0, min(ix2, ox2) - max(ix1, ox1))
    inter_h = max(0.0, min(iy2, oy2) - max(iy1, oy1))
    inner_area = max(1.0, (ix2 - ix1) * (iy2 - iy1))
    return (inter_w * inter_h) / inner_area


def project_boxes_to_yolo(boxes, t_cam_from_world, fx, fy, cx, cy, img_w, img_h):
    """Project 3D world boxes into camera pixels and return YOLO (cls_id, u1, v1, u2, v2)."""
    candidates = []
    for label, bx, by, bz, sx, sy, sz, yaw in boxes:
        center_h = np.array([bx, by, bz, 1.0], dtype=np.float64)
        center_c = t_cam_from_world @ center_h
        depth = float(center_c[2])
        max_depth = 6.2 if label == 'rack' else 4.8
        if depth < 0.45 or depth > max_depth:
            continue

        corners_w = _box_corners_world(bx, by, bz, sx, sy, sz, yaw)
        corners_h = np.hstack([corners_w, np.ones((8, 1), dtype=np.float64)])
        corners_c = (t_cam_from_world @ corners_h.T).T
        in_front = corners_c[:, 2] > 0.25
        if np.count_nonzero(in_front) < 4:
            continue

        pts = corners_c[in_front]
        us = fx * (pts[:, 0] / pts[:, 2]) + cx
        vs = fy * (pts[:, 1] / pts[:, 2]) + cy

        u1 = max(0.0, float(np.min(us)))
        v1 = max(0.0, float(np.min(vs)))
        u2 = min(float(img_w - 1), float(np.max(us)))
        v2 = min(float(img_h - 1), float(np.max(vs)))

        bw = u2 - u1
        bh = v2 - v1
        min_dim = 14.0 if label == 'cone' else 24.0
        if bw < min_dim or bh < min_dim:
            continue
        if (bw * bh) / float(img_w * img_h) > 0.78:
            continue
        candidates.append((depth, CLASS_TO_ID[label], label, u1, v1, u2, v2))

    # Nearest-first occlusion filter so hidden back racks are not labeled through front racks.
    candidates.sort(key=lambda item: item[0])
    kept = []
    for cand in candidates:
        _, cls_id, label, u1, v1, u2, v2 = cand
        occluded = False
        for _, _, _, ku1, kv1, ku2, kv2 in kept:
            if _box_overlap_ratio((u1, v1, u2, v2), (ku1, kv1, ku2, kv2)) > 0.70:
                occluded = True
                break
        if not occluded:
            kept.append(cand)
    return kept


class GzPoseTracker:
    """Streams ground-truth grab_robot world pose from Gazebo Sim."""

    def __init__(self, env):
        self.env = env
        self.lock = threading.Lock()
        self.latest = None
        self.stop_ev = threading.Event()
        self.proc = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_ev.set()
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except Exception:
                pass

    def get(self):
        with self.lock:
            return self.latest

    def _run(self):
        self.proc = subprocess.Popen(
            ['gz', 'topic', '-e', '-t', '/world/warehouse_playground/dynamic_pose/info'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            env=self.env, preexec_fn=os.setsid,
        )
        in_robot = False
        in_pos = False
        in_ori = False
        px = py = pz = 0.0
        qx = qy = qz = 0.0
        qw = 1.0
        for line in self.proc.stdout:
            if self.stop_ev.is_set():
                break
            s = line.strip()
            if s.startswith('name: "grab_robot"'):
                in_robot = True
                px = py = pz = qx = qy = qz = 0.0
                qw = 1.0
            elif s.startswith('name: "') and in_robot:
                in_robot = False
            if not in_robot:
                continue
            if s == 'position {':
                in_pos = True
                in_ori = False
            elif s == 'orientation {':
                in_ori = True
                in_pos = False
            elif s == '}':
                if in_ori:
                    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                    with self.lock:
                        self.latest = (px, py, pz, yaw)
                in_pos = False
                in_ori = False
            else:
                m = re.match(r'^([xyzw]):\s*([-+0-9.eE]+)$', s)
                if m:
                    k, v = m.group(1), float(m.group(2))
                    if in_pos:
                        if k == 'x':
                            px = v
                        elif k == 'y':
                            py = v
                        elif k == 'z':
                            pz = v
                    elif in_ori:
                        if k == 'x':
                            qx = v
                        elif k == 'y':
                            qy = v
                        elif k == 'z':
                            qz = v
                        elif k == 'w':
                            qw = v


class DatasetCapturer(Node):
    def __init__(self):
        super().__init__('yolo_sim_dataset_capturer')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.traj_pub = self.create_publisher(
            JointTrajectory, '/manipulator_controller/joint_trajectory', 10
        )
        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.latest_img = None
        self.intrinsics = None
        self.create_subscription(CameraInfo, '/camera/camera_info', self._on_info, 10)
        self.create_subscription(RosImage, '/camera/image_raw', self._on_img, sensor_qos)

    def _on_info(self, msg):
        if self.intrinsics is None and msg.k[0] > 0.0:
            self.intrinsics = (
                float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]),
                int(msg.width), int(msg.height),
            )

    def _on_img(self, msg):
        if msg.encoding == 'rgb8':
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            self.latest_img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def lookup_base_from_cam(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                'base_footprint', 'camera_optical_frame', rclpy.time.Time()
            )
            t = tf.transform.translation
            q = tf.transform.rotation
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = _quat_to_rot(q.x, q.y, q.z, q.w)
            mat[:3, 3] = [t.x, t.y, t.z]
            return mat
        except Exception:
            return None

    def set_mast(self, yaw_rad, lift_m=0.0, hold_s=1.8):
        msg = JointTrajectory()
        msg.joint_names = ['lift_joint', 'mast_rotation_joint', 'right_arm_joint', 'left_arm_joint']
        pt = JointTrajectoryPoint()
        pt.positions = [float(lift_m), float(yaw_rad), 0.0, 0.0]
        pt.time_from_start.sec = 1
        msg.points = [pt]
        self.traj_pub.publish(msg)
        t0 = time.monotonic()
        while time.monotonic() - t0 < hold_s:
            rclpy.spin_once(self, timeout_sec=0.05)

    def drive(self, lin_x, ang_z, duration_s):
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s:
            msg = TwistStamped()
            msg.header.frame_id = 'base_footprint'
            msg.twist.linear.x = float(lin_x)
            msg.twist.angular.z = float(ang_z)
            self.cmd_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)
        stop = TwistStamped()
        stop.header.frame_id = 'base_footprint'
        for _ in range(5):
            self.cmd_pub.publish(stop)
            rclpy.spin_once(self, timeout_sec=0.05)


def save_sample(out_dir, split, idx, bgr, boxes_2d, img_w, img_h, save_preview=False):
    stem = f'sim_{idx:04d}'
    img_path = os.path.join(out_dir, 'images', split, f'{stem}.jpg')
    lbl_path = os.path.join(out_dir, 'labels', split, f'{stem}.txt')
    cv2.imwrite(img_path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

    lines = []
    for _, cls_id, _, u1, v1, u2, v2 in boxes_2d:
        xc = ((u1 + u2) / 2.0) / float(img_w)
        yc = ((v1 + v2) / 2.0) / float(img_h)
        w = (u2 - u1) / float(img_w)
        h = (v2 - v1) / float(img_h)
        lines.append(f'{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}')
    with open(lbl_path, 'w') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))

    if save_preview:
        vis = bgr.copy()
        colors = {0: (0, 140, 255), 1: (0, 220, 0), 2: (0, 230, 255)}
        for _, cls_id, label, u1, v1, u2, v2 in boxes_2d:
            col = colors[cls_id]
            cv2.rectangle(vis, (int(u1), int(v1)), (int(u2), int(v2)), col, 2)
            cv2.putText(
                vis, label, (int(u1), max(16, int(v1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2,
            )
        if not boxes_2d:
            cv2.putText(vis, 'NEGATIVE (BACKGROUND)', (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(out_dir, 'preview', f'{stem}.jpg'), vis)


def make_gray_metal_variant(bgr):
    """Create a desaturated steel/gray lighting variant so YOLO learns rack geometry."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 0.18
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.92, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def kill_by_run_id(run_id):
    marker = f'GRAB_E2E_RUN_ID={run_id}'.encode()
    my_pid = os.getpid()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        found = []
        for entry in os.listdir('/proc'):
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid == my_pid:
                continue
            try:
                if marker in open(f'/proc/{pid}/environ', 'rb').read():
                    found.append(pid)
            except Exception:
                pass
        if not found:
            break
        for pid in found:
            try:
                os.kill(pid, sig)
            except Exception:
                pass
        time.sleep(1.5 if sig == signal.SIGTERM else 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-zip', default='/tmp/grab_sim_yolo_dataset.zip')
    parser.add_argument('--gui', action='store_true', help='Show Gazebo GUI while capturing')
    args = parser.parse_args()

    out_dir = '/tmp/grab_sim_yolo_dataset'
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val', 'preview'):
        p = os.path.join(out_dir, sub)
        os.makedirs(p, exist_ok=True)
        for fn in os.listdir(p):
            os.remove(os.path.join(p, fn))

    boxes = load_world_boxes()
    run_id = f'sim_cap_{os.getpid()}'
    env = os.environ.copy()
    env['ROS_DOMAIN_ID'] = '92'
    env['GZ_PARTITION'] = f'grab_{run_id}'
    env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    env['GRAB_E2E_RUN_ID'] = run_id

    sim_log = open('/tmp/sim_dataset_cap_92.log', 'w')
    headless = 'false' if args.gui else 'true'
    gz_tracker = None
    exit_code = 0

    try:
        print(f'[CAPTURE] Launching warehouse_playground (headless={headless})...')
        subprocess.Popen(
            [
                'bash', '-c',
                f'source /opt/ros/lyrical/setup.bash && source /home/jenil/GRAB/install/setup.bash '
                f'&& source {REPO}/ros2_ws/install/setup.bash '
                f'&& ros2 launch grab_simulation playground.launch.py headless:={headless}',
            ],
            stdout=sim_log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid,
        )

        t0 = time.monotonic()
        while time.monotonic() - t0 < 60.0:
            try:
                r = subprocess.run(
                    [
                        'bash', '-c',
                        f'source /opt/ros/lyrical/setup.bash && source {REPO}/ros2_ws/install/setup.bash '
                        '&& ros2 control list_controllers',
                    ],
                    capture_output=True, text=True, env=env, timeout=8,
                )
            except subprocess.TimeoutExpired:
                continue
            if 'diff_drive_controller' in r.stdout and 'active' in r.stdout:
                print('[CAPTURE] Gazebo controllers active.')
                time.sleep(2.0)
                break
            time.sleep(1.5)
        else:
            raise RuntimeError('Gazebo controllers did not activate')

        os.environ['ROS_DOMAIN_ID'] = '92'
        os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
        rclpy.init()
        node = DatasetCapturer()
        gz_tracker = GzPoseTracker(env)
        gz_tracker.start()

        t0 = time.monotonic()
        while time.monotonic() - t0 < 25.0:
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.intrinsics is not None and node.latest_img is not None and gz_tracker.get() is not None:
                break
        else:
            raise RuntimeError('Camera/GT pose did not arrive')

        fx, fy, cx, cy, img_w, img_h = node.intrinsics
        samples_saved = 0
        pos_counts = {0: 0, 1: 0, 2: 0}
        neg_count = 0

        def snap(include_gray_variant=True):
            nonlocal samples_saved, neg_count
            for _ in range(5):
                rclpy.spin_once(node, timeout_sec=0.05)
            bgr = node.latest_img
            gt = gz_tracker.get()
            t_base_from_cam = node.lookup_base_from_cam()
            if bgr is None or gt is None or t_base_from_cam is None:
                return
            t_world_from_base = _pose_to_mat(gt[0], gt[1], 0.0, gt[3])
            t_world_from_cam = t_world_from_base @ t_base_from_cam
            t_cam_from_world = np.linalg.inv(t_world_from_cam)
            proj = project_boxes_to_yolo(boxes, t_cam_from_world, fx, fy, cx, cy, img_w, img_h)

            variants = [bgr]
            if include_gray_variant and proj:
                variants.append(make_gray_metal_variant(bgr))

            for v_bgr in variants:
                split = 'val' if (samples_saved % 5 == 0) else 'train'
                save_sample(
                    out_dir, split, samples_saved, v_bgr, proj, img_w, img_h,
                    save_preview=(samples_saved < 16 or not proj),
                )
                samples_saved += 1
                if not proj:
                    neg_count += 1
                else:
                    for _, cls_id, *_ in proj:
                        pos_counts[cls_id] += 1

        def drive_to_yaw(target_yaw, max_s=45.0):
            t0 = time.monotonic()
            while time.monotonic() - t0 < max_s:
                gt = gz_tracker.get()
                if gt is None:
                    rclpy.spin_once(node, timeout_sec=0.05)
                    continue
                err = math.atan2(math.sin(target_yaw - gt[3]), math.cos(target_yaw - gt[3]))
                if abs(err) < 0.08:
                    break
                msg = TwistStamped()
                msg.header.frame_id = 'base_footprint'
                msg.twist.angular.z = float(np.clip(1.4 * err, -0.9, 0.9))
                node.cmd_pub.publish(msg)
                rclpy.spin_once(node, timeout_sec=0.05)
            node.drive(0.0, 0.0, 0.3)

        def drive_to_x(target_x, max_s=60.0):
            drive_to_yaw(0.0)
            t0 = time.monotonic()
            while time.monotonic() - t0 < max_s:
                gt = gz_tracker.get()
                if gt is None:
                    rclpy.spin_once(node, timeout_sec=0.05)
                    continue
                dx = target_x - gt[0]
                if dx <= 0.12:
                    break
                yaw_err = math.atan2(math.sin(-gt[3]), math.cos(-gt[3]))
                msg = TwistStamped()
                msg.header.frame_id = 'base_footprint'
                msg.twist.linear.x = float(min(0.45, max(0.18, 0.6 * dx)))
                msg.twist.angular.z = float(np.clip(1.2 * yaw_err, -0.4, 0.4))
                node.cmd_pub.publish(msg)
                rclpy.spin_once(node, timeout_sec=0.05)
            node.drive(0.0, 0.0, 0.3)

        pan_angles = [-0.95, -0.45, 0.0, 0.45, 0.95]

        # 1. Turn 180 deg at spawn (-4.5, 0) to capture blank west-wall NEGATIVE frames.
        drive_to_yaw(math.pi)
        for ang in (-0.45, -0.2, 0.0, 0.2, 0.45):
            node.set_mast(ang, hold_s=3.0)
            snap(include_gray_variant=False)

        # 2. Drive closed-loop down center aisle: racks -> cross-aisle -> pallets & cones -> east wall negatives.
        for target_x in (-4.4, -2.5, 0.0, 2.5, 3.6, 4.3):
            if target_x > -4.3:
                drive_to_x(target_x)
            else:
                drive_to_yaw(0.0)
            for ang in pan_angles:
                node.set_mast(ang, hold_s=3.2)
                snap(include_gray_variant=True)

        data_yaml = (
            'path: .\n'
            'train: images/train\n'
            'val: images/val\n'
            'nc: 3\n'
            'names:\n'
            '  - rack\n'
            '  - pallet\n'
            '  - cone\n'
        )
        with open(os.path.join(out_dir, 'data.yaml'), 'w') as f:
            f.write(data_yaml)

        with zipfile.ZipFile(args.out_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
            for root_d, _, files_d in os.walk(out_dir):
                for fn in sorted(files_d):
                    full = os.path.join(root_d, fn)
                    rel = os.path.relpath(full, out_dir)
                    zf.write(full, rel)

        print(
            f'[CAPTURE] DONE! Saved {samples_saved} images -> {args.out_zip} '
            f'(racks={pos_counts[0]}, pallets={pos_counts[1]}, cones={pos_counts[2]}, '
            f'negatives={neg_count})'
        )
        node.destroy_node()
        rclpy.shutdown()
    except Exception as exc:
        print(f'[CAPTURE] FAILED: {exc}')
        exit_code = 1
    finally:
        if gz_tracker is not None:
            gz_tracker.stop()
        kill_by_run_id(run_id)
        sim_log.close()
        os._exit(exit_code)


if __name__ == '__main__':
    main()
