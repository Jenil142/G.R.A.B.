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
import yaml


def test_required_assets_exist() -> None:
    """Verify all simulation config, world, model, RViz, and launch files exist."""
    pkg_share = get_package_share_directory('grab_simulation')
    expected_paths = [
        os.path.join(pkg_share, 'config', 'controllers.yaml'),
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


def test_controllers_yaml() -> None:
    """Verify controller_manager, diff_drive_controller, and manipulator_controller params."""
    pkg_share = get_package_share_directory('grab_simulation')
    with open(os.path.join(pkg_share, 'config', 'controllers.yaml'), 'r') as f:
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
    assert abs(dd['wheel_separation'] - 0.1611) < 1e-6
    assert abs(dd['wheel_radius'] - 0.0500) < 1e-6
    assert dd['odom_frame_id'] == 'odom'
    assert dd['base_frame_id'] == 'base_footprint'
    assert dd['enable_odom_tf'] is True
    assert dd['linear.x.max_deceleration'] <= 0.0

    mc = data['manipulator_controller']['ros__parameters']
    assert mc['joints'] == ['mast_rotation_joint', 'lift_joint', 'suction_slide_joint']
    assert mc['command_interfaces'] == ['position']
    assert mc['state_interfaces'] == ['position', 'velocity']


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
