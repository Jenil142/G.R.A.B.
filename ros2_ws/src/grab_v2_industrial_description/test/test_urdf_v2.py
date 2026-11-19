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

"""Tests for grab_v2_industrial_description xacro, URDF validity, ZMP stability, and isolation."""

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import pytest
import yaml


def _expand_xacro(
    use_sim: str = 'false',
    enable_imu: str = 'true',
    controllers_file: str = '',
) -> str:
    pkg_share = get_package_share_directory('grab_v2_industrial_description')
    xacro_path = os.path.join(pkg_share, 'urdf', 'grab_v2.urdf.xacro')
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
        ('true', 'true', 'gz_ros2_control/GazeboSimSystem'),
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


def test_required_v2_links_joints_and_zmp_stability() -> None:
    """Verify v2 industrial links, wide track, support polygon, and 2 kg ZMP margins."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='true')
    root = ET.fromstring(urdf_xml)

    links = {el.attrib['name']: el for el in root.findall('link')}
    joints = {el.attrib['name']: el for el in root.findall('joint')}

    required_links = {
        'base_footprint',
        'base_link',
        'laser_frame',
        'rear_laser_frame',
        'imu_link',
        'portal_gantry_bridge_link',
        'mast_rotator_link',
        'lift_carriage_link',
        'support_tray_link',
        'camera_link',
        'camera_optical_frame',
        'suction_head_link',
        'suction_tcp_link',
        'rear_rack_bay_1_link',
        'rear_rack_bay_2_link',
    }
    assert required_links.issubset(links.keys())

    required_joints = {
        'left_wheel_joint',
        'right_wheel_joint',
        'portal_gantry_bridge_joint',
        'mast_rotation_joint',
        'lift_joint',
        'support_tray_joint',
        'suction_slide_joint',
    }
    assert required_joints.issubset(joints.keys())

    y_left = _parse_xyz(joints['left_wheel_joint'])[1]
    y_right = _parse_xyz(joints['right_wheel_joint'])[1]
    wheel_separation = y_left - y_right
    assert abs(wheel_separation - 0.3300) < 1e-6

    pkg_share = get_package_share_directory('grab_v2_industrial_description')
    with open(os.path.join(pkg_share, 'config', 'v2_cad_dimensions.yaml'), 'r') as f:
        cad = yaml.safe_load(f)['cad_measured']
    with open(os.path.join(pkg_share, 'config', 'v2_inertial_params.yaml'), 'r') as f:
        inertials = yaml.safe_load(f)['inertial_estimates']

    fl_xyz = cad['casters']['front_left_xyz']
    rl_xyz = cad['casters']['rear_left_xyz']
    fr_xyz = cad['casters']['front_right_xyz']
    wheelbase = fl_xyz[0] - rl_xyz[0]
    caster_track = fl_xyz[1] - fr_xyz[1]
    polygon_area = wheelbase * caster_track
    assert polygon_area >= 0.120

    base_z = _parse_xyz(joints['base_footprint_joint'])[2]
    mast_z = _parse_xyz(joints['mast_rotation_joint'])[2]
    lift_z = _parse_xyz(joints['lift_joint'])[2]
    lift_min_z_footprint = base_z + mast_z + lift_z + cad['lift_carriage']['mesh_min_z']
    lidar_top_z = cad['lidar']['top_z_footprint']
    assert abs(lidar_top_z - 0.1060) < 1e-6
    assert lift_min_z_footprint > lidar_top_z

    for link_name, link_el in links.items():
        mat_names = {
            mat.attrib['name']
            for vis in link_el.findall('visual')
            for mat in vis.findall('material')
            if 'name' in mat.attrib
        }
        assert len(mat_names) <= 1, (
            f'Link {link_name} has multiple materials {mat_names}; '
            'RViz2 collapses multiple materials per link.'
        )

    m_robot = (
        inertials['base_link']['mass']
        + inertials['rear_rack_link']['mass']
        + inertials['portal_gantry_bridge_link']['mass']
        + 2.0 * inertials['wheel']['mass']
        + 4.0 * inertials['caster']['mass']
        + inertials['laser_frame']['mass']
        + inertials['rear_laser_frame']['mass']
        + inertials['mast_rotator_link']['mass']
        + inertials['lift_carriage_link']['mass']
        + inertials['camera_link']['mass']
        + inertials['suction_head_link']['mass']
    )
    assert abs(m_robot - 13.00) < 1e-3

    m_box = 2.0
    unloaded_cx = -0.00865
    mast_x = cad['mast_rotator']['origin_xyz'][0]
    r_ext = cad['lift_carriage']['extended_box_radius_m']
    r_stowed = cad['lift_carriage']['stowed_box_radius_m']

    x_com_extended = (m_robot * unloaded_cx + m_box * (mast_x + r_ext)) / (m_robot + m_box)
    x_com_stowed = (m_robot * unloaded_cx + m_box * (mast_x + r_stowed)) / (m_robot + m_box)
    y_com_lat_90 = (m_box * r_stowed) / (m_robot + m_box)

    front_margin_extended_m = fl_xyz[0] - x_com_extended
    front_margin_stowed_m = fl_xyz[0] - x_com_stowed
    lat_margin_caster_m = fl_xyz[1] - y_com_lat_90

    assert front_margin_extended_m > 0.150
    assert front_margin_stowed_m > 0.170
    assert lat_margin_caster_m > 0.140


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


def test_v1_packages_untouched() -> None:
    """Verify zero original files in grab_description or grab_simulation were modified."""
    repo_root = '/home/jenil/GRAB-ROBOT'
    if os.path.isdir(os.path.join(repo_root, '.git')):
        res = subprocess.run(
            [
                'git',
                '-C',
                repo_root,
                'status',
                '--porcelain',
                'ros2_ws/src/grab_description',
                'ros2_ws/src/grab_simulation',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout.strip() == ''
