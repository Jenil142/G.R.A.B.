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

"""Tests for grab_simulation SDF validity, YAML configs, and launch/RViz assets."""

import ast
import os
import subprocess

from ament_index_python.packages import get_package_share_directory
import cv2
import yaml


def test_required_assets_exist() -> None:
    """Verify all simulation config, world, model, RViz, and launch files exist."""
    pkg_share = get_package_share_directory('grab_simulation')
    expected_paths = [
        os.path.join(pkg_share, 'config', 'controllers.yaml'),
        os.path.join(pkg_share, 'config', 'same_bom_controllers.yaml'),
        os.path.join(pkg_share, 'config', 'usd_controllers.yaml'),
        os.path.join(pkg_share, 'config', 'gz_bridge.yaml'),
        os.path.join(pkg_share, 'worlds', 'warehouse.sdf'),
        os.path.join(pkg_share, 'models', 'qr_box', 'model.config'),
        os.path.join(pkg_share, 'models', 'qr_box', 'model.sdf'),
        os.path.join(pkg_share, 'models', 'qr_box', 'materials', 'textures', 'real_qrcode.png'),
        os.path.join(pkg_share, 'rviz', 'sim.rviz'),
        os.path.join(pkg_share, 'launch', 'sim.launch.py'),
    ]
    for path in expected_paths:
        assert os.path.isfile(path), f'Missing simulation asset: {path}'


def test_warehouse_sdf_valid() -> None:
    """Validate warehouse.sdf and qr_box/model.sdf using gz sdf -k."""
    pkg_share = get_package_share_directory('grab_simulation')
    models_dir = os.path.join(pkg_share, 'models')
    env = os.environ.copy()
    existing_sdf = env.get('SDF_PATH', '')
    env['SDF_PATH'] = f'{models_dir}:{existing_sdf}' if existing_sdf else models_dir

    for sdf_file in [
        os.path.join(models_dir, 'qr_box', 'model.sdf'),
        os.path.join(pkg_share, 'worlds', 'warehouse.sdf'),
    ]:
        res = subprocess.run(
            ['gz', 'sdf', '-k', sdf_file],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f'gz sdf -k failed for {sdf_file}:\n{res.stdout}\n{res.stderr}'


def _assert_controllers_yaml(filename: str, expected_wheel_separation: float) -> None:
    """Assert controller_manager, diff_drive, and manipulator params for a controller YAML."""
    pkg_share = get_package_share_directory('grab_simulation')
    with open(os.path.join(pkg_share, 'config', filename), 'r') as f:
        data = yaml.safe_load(f)

    cm = data['controller_manager']['ros__parameters']
    assert cm['update_rate'] == 50
    assert cm['use_sim_time'] is True
    assert cm['joint_state_broadcaster']['type'] == 'joint_state_broadcaster/JointStateBroadcaster'
    assert cm['diff_drive_controller']['type'] == 'diff_drive_controller/DiffDriveController'
    assert (
        cm['manipulator_controller']['type']
        == 'joint_trajectory_controller/JointTrajectoryController'
    )

    dd = data['diff_drive_controller']['ros__parameters']
    assert dd['left_wheel_names'] == ['left_wheel_joint']
    assert dd['right_wheel_names'] == ['right_wheel_joint']
    assert abs(dd['wheel_separation'] - expected_wheel_separation) < 1e-6
    assert abs(dd['wheel_radius'] - 0.0500) < 1e-6
    assert dd['odom_frame_id'] == 'odom'
    assert dd['base_frame_id'] == 'base_footprint'
    assert dd['enable_odom_tf'] is True
    assert dd['linear.x.max_deceleration'] <= 0.0

    mc = data['manipulator_controller']['ros__parameters']
    assert mc['joints'] == ['mast_rotation_joint', 'lift_joint', 'suction_slide_joint']
    assert mc['command_interfaces'] == ['position']
    assert mc['state_interfaces'] == ['position', 'velocity']


def test_controllers_yaml() -> None:
    """Verify controller_manager, diff_drive_controller, and manipulator_controller params."""
    _assert_controllers_yaml('controllers.yaml', 0.1611)


def test_same_bom_controllers_yaml() -> None:
    """Verify same_bom_controllers.yaml matches same_bom_dimensions and controller names."""
    _assert_controllers_yaml('same_bom_controllers.yaml', 0.2510)


def test_usd_controllers_yaml() -> None:
    """Verify usd_controllers.yaml matches USD wheel separation and controller names."""
    _assert_controllers_yaml('usd_controllers.yaml', 0.24402)


def test_gz_bridge_yaml_and_rviz() -> None:
    """Verify gz_bridge topics and sim.rviz configuration."""
    pkg_share = get_package_share_directory('grab_simulation')
    with open(os.path.join(pkg_share, 'config', 'gz_bridge.yaml'), 'r') as f:
        bridges = yaml.safe_load(f)

    topics = {entry['topic_name']: entry for entry in bridges}
    assert '/clock' in topics
    assert '/scan' in topics
    assert '/camera/image_raw' in topics
    assert '/camera/camera_info' in topics
    assert topics['/clock']['ros_type_name'] == 'rosgraph_msgs/msg/Clock'
    assert topics['/scan']['ros_type_name'] == 'sensor_msgs/msg/LaserScan'
    assert topics['/camera/image_raw']['ros_type_name'] == 'sensor_msgs/msg/Image'
    assert topics['/camera/camera_info']['ros_type_name'] == 'sensor_msgs/msg/CameraInfo'

    with open(os.path.join(pkg_share, 'rviz', 'sim.rviz'), 'r') as f:
        rviz_cfg = yaml.safe_load(f)
    assert rviz_cfg['Visualization Manager']['Global Options']['Fixed Frame'] == 'odom'

    launch_path = os.path.join(pkg_share, 'launch', 'sim.launch.py')
    with open(launch_path, 'r') as f:
        ast.parse(f.read(), filename=launch_path)

    playground_launch = os.path.join(pkg_share, 'launch', 'playground.launch.py')
    with open(playground_launch, 'r') as f:
        ast.parse(f.read(), filename=playground_launch)


def test_warehouse_playground_sdf_valid() -> None:
    """Validate warehouse_playground.sdf using gz sdf -k."""
    pkg_share = get_package_share_directory('grab_simulation')
    models_dir = os.path.join(pkg_share, 'models')
    sdf_file = os.path.join(pkg_share, 'worlds', 'warehouse_playground.sdf')
    assert os.path.isfile(sdf_file), f'Missing playground world: {sdf_file}'
    assert os.path.isfile(
        os.path.join(models_dir, 'qr_playground_textures', 'model.config')
    ), 'Missing qr_playground_textures/model.config'

    env = os.environ.copy()
    for var in ('SDF_PATH', 'GZ_SIM_RESOURCE_PATH'):
        existing = env.get(var, '')
        env[var] = f'{models_dir}:{existing}' if existing else models_dir

    res = subprocess.run(
        ['gz', 'sdf', '-k', sdf_file],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f'gz sdf -k failed for {sdf_file}:\n{res.stdout}\n{res.stderr}'


def test_playground_unique_qr_codes_and_aisles() -> None:
    """Verify 12 racks, aisle widths >= 1.60 m, and 100% unique OpenCV-decodable QR textures."""
    pkg_share = get_package_share_directory('grab_simulation')
    manifest_path = os.path.join(pkg_share, 'worlds', 'warehouse_playground_manifest.yaml')
    assert os.path.isfile(manifest_path), f'Missing playground manifest: {manifest_path}'

    with open(manifest_path, 'r') as f:
        manifest = yaml.safe_load(f)

    racks = manifest['racks']
    aisles = manifest['aisles']
    boxes = manifest['boxes']

    assert len(racks) == 12
    assert len(boxes) >= 36
    assert len(aisles) >= 6
    for aisle in aisles:
        assert aisle['clear_width_m'] >= 1.60, f'Aisle too narrow: {aisle}'

    counts_by_rack = {rack['name']: 0 for rack in racks}
    seen_payloads = set()
    detector = cv2.QRCodeDetector()

    for box in boxes:
        rack_name = box['rack_name']
        assert rack_name in counts_by_rack
        counts_by_rack[rack_name] += 1

        payload = box['qr_payload']
        assert payload not in seen_payloads, f'Duplicate QR payload: {payload}'
        seen_payloads.add(payload)

        tex_path = os.path.join(pkg_share, box['texture_relpath'])
        assert os.path.isfile(tex_path), f'Missing QR texture: {tex_path}'
        img = cv2.imread(tex_path)
        assert img is not None, f'Unable to read QR texture: {tex_path}'
        decoded, _, _ = detector.detectAndDecode(img)
        assert decoded == payload, (
            f'QR decode mismatch for {tex_path}: expected {payload!r}, got {decoded!r}'
        )

    for rack_name, count in counts_by_rack.items():
        assert count >= 3, f'Rack {rack_name} has only {count} boxes (expected >= 3)'
