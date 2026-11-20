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

"""Tests for grab_description xacro expansion, URDF validity, and geometry invariants."""

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import pytest
import yaml


def _expand_xacro(
    use_sim: str = 'false',
    enable_imu: str = 'false',
    controllers_file: str = '',
) -> str:
    pkg_share = get_package_share_directory('grab_description')
    xacro_path = os.path.join(pkg_share, 'urdf', 'grab.urdf.xacro')
    cmd = [
        'xacro',
        xacro_path,
        f'use_sim:={use_sim}',
        f'enable_imu:={enable_imu}',
    ]
    if controllers_file:
        cmd.append(f'controllers_file:={controllers_file}')
    proc = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _parse_xyz(joint_elem: ET.Element) -> list[float]:
    origin = joint_elem.find('origin')
    assert origin is not None, f"Joint {joint_elem.attrib['name']} missing <origin>"
    return [float(v) for v in origin.attrib['xyz'].split()]


@pytest.mark.parametrize(
    ('use_sim', 'enable_imu', 'expected_plugin'),
    [
        ('false', 'false', 'grab_hardware/GrabSystemHardware'),
        ('true', 'false', 'gz_ros2_control/GazeboSimSystem'),
        ('false', 'true', 'grab_hardware/GrabSystemHardware'),
    ],
)
def test_xacro_and_check_urdf(use_sim: str, enable_imu: str, expected_plugin: str) -> None:
    """Verify xacro expansion, ros2_control plugin switching, IMU flag, and check_urdf."""
    urdf_xml = _expand_xacro(use_sim=use_sim, enable_imu=enable_imu)
    root = ET.fromstring(urdf_xml)

    plugin_elem = root.find('.//ros2_control/hardware/plugin')
    assert plugin_elem is not None
    assert plugin_elem.text == expected_plugin

    link_names = {el.attrib['name'] for el in root.findall('link')}
    if enable_imu == 'true':
        assert 'imu_link' in link_names
    else:
        assert 'imu_link' not in link_names

    with tempfile.NamedTemporaryFile('w', suffix='.urdf', delete=False) as tmp:
        tmp.write(urdf_xml)
        tmp_path = tmp.name

    try:
        res = subprocess.run(
            ['check_urdf', tmp_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f'check_urdf failed:\n{res.stdout}\n{res.stderr}'
    finally:
        os.unlink(tmp_path)


def test_required_links_joints_and_geometry() -> None:
    """Verify required links/joints, exact wheel separation, and lift/LiDAR Z clearance."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='false')
    root = ET.fromstring(urdf_xml)

    links = {el.attrib['name']: el for el in root.findall('link')}
    joints = {el.attrib['name']: el for el in root.findall('joint')}

    required_links = {
        'base_footprint',
        'base_link',
        'laser_frame',
        'camera_link',
        'camera_optical_frame',
        'mast_rotator_link',
        'lift_carriage_link',
        'suction_head_link',
        'suction_tcp_link',
        'rear_rack_bay_1_link',
        'rear_rack_bay_2_link',
    }
    assert required_links.issubset(links.keys())

    required_joints = {
        'left_wheel_joint',
        'right_wheel_joint',
        'mast_rotation_joint',
        'lift_joint',
        'suction_slide_joint',
    }
    assert required_joints.issubset(joints.keys())

    y_left = _parse_xyz(joints['left_wheel_joint'])[1]
    y_right = _parse_xyz(joints['right_wheel_joint'])[1]
    assert abs((y_left - y_right) - 0.1611) < 1e-6

    pkg_share = get_package_share_directory('grab_description')
    with open(os.path.join(pkg_share, 'config', 'cad_dimensions.yaml'), 'r') as f:
        cad = yaml.safe_load(f)['cad_measured']

    base_z = _parse_xyz(joints['base_footprint_joint'])[2]
    mast_z = _parse_xyz(joints['mast_rotation_joint'])[2]
    lift_z = _parse_xyz(joints['lift_joint'])[2]
    lift_min_z_footprint = base_z + mast_z + lift_z + cad['lift_carriage']['mesh_min_z']
    lidar_top_z = cad['lidar']['top_z_footprint']

    assert abs(lidar_top_z - 0.2438) < 1e-6
    assert lift_min_z_footprint > lidar_top_z, (
        f'lift_carriage min Z ({lift_min_z_footprint:.4f}) must clear '
        f'laser_frame top ({lidar_top_z:.4f})'
    )


def test_gz_ros2_control_plugin_hook() -> None:
    """Verify gz_ros2_control plugin emits only when use_sim=true and controllers_file set."""
    urdf_with_plugin = _expand_xacro(
        use_sim='true',
        controllers_file='/tmp/controllers.yaml',
    )
    root_with = ET.fromstring(urdf_with_plugin)
    plugins = root_with.findall('.//gazebo/plugin')
    matching = [
        p for p in plugins
        if p.attrib.get('name') == 'gz_ros2_control::GazeboSimROS2ControlPlugin'
    ]
    assert len(matching) == 1
    assert matching[0].attrib.get('filename') == 'libgz_ros2_control-system.so'
    params_el = matching[0].find('parameters')
    assert params_el is not None
    assert params_el.text == '/tmp/controllers.yaml'

    urdf_without_file = _expand_xacro(use_sim='true', controllers_file='')
    assert 'GazeboSimROS2ControlPlugin' not in urdf_without_file

    urdf_real_hw = _expand_xacro(use_sim='false', controllers_file='/tmp/controllers.yaml')
    assert 'GazeboSimROS2ControlPlugin' not in urdf_real_hw


def test_rplidar_a1m8_datasheet_specs():
    """Simulated gpu_lidar must match SLAMTEC RPLIDAR A1M8 rev.3.0 datasheet parameters."""
    urdf = _expand_xacro(use_sim='true')
    root = ET.fromstring(urdf)
    sensor = root.find('.//sensor[@name="lidar_sensor"]')
    assert sensor is not None
    assert float(sensor.find('update_rate').text) == pytest.approx(5.5)
    assert int(sensor.find('.//horizontal/samples').text) == 1450
    assert float(sensor.find('.//range/min').text) == pytest.approx(0.15)
    assert float(sensor.find('.//range/max').text) == pytest.approx(12.0)
    assert float(sensor.find('.//range/resolution').text) == pytest.approx(0.001)
    noise = sensor.find('.//lidar/noise')
    assert noise is not None
    assert noise.find('type').text == 'gaussian'
    assert float(noise.find('stddev').text) == pytest.approx(0.01)
