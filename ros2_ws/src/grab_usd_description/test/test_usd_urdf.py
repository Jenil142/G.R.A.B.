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

"""Tests for grab_usd_description exported URDF/Xacro, meshes, and Gazebo SDF conversion."""

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import pytest


def _expand_xacro(
    use_sim: str = 'false',
    enable_imu: str = 'false',
    controllers_file: str = '',
) -> str:
    pkg_share = get_package_share_directory('grab_usd_description')
    xacro_path = os.path.join(pkg_share, 'urdf', 'grab_usd_robot.urdf.xacro')
    cmd = [
        'xacro',
        xacro_path,
        f'use_sim:={use_sim}',
        f'enable_imu:={enable_imu}',
    ]
    if controllers_file:
        cmd.append(f'controllers_file:={controllers_file}')
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return proc.stdout


@pytest.mark.parametrize(
    ('use_sim', 'enable_imu', 'expected_plugin'),
    [
        ('false', 'false', 'grab_hardware/GrabSystemHardware'),
        ('true', 'false', 'gz_ros2_control/GazeboSimSystem'),
        ('true', 'true', 'gz_ros2_control/GazeboSimSystem'),
    ],
)
def test_xacro_check_urdf_and_gz_sdf(
    use_sim: str,
    enable_imu: str,
    expected_plugin: str,
) -> None:
    """Verify xacro expansion, check_urdf, gz sdf -p, and IMU sensor gating."""
    pkg_share = get_package_share_directory('grab_usd_description')
    urdf_xml = _expand_xacro(
        use_sim=use_sim,
        enable_imu=enable_imu,
        controllers_file='/tmp/dummy_controllers.yaml' if use_sim == 'true' else '',
    )
    root = ET.fromstring(urdf_xml)

    plugin_el = root.find('.//ros2_control/hardware/plugin')
    assert plugin_el is not None
    assert plugin_el.text == expected_plugin

    imu_sensors = [
        s for s in root.findall('.//gazebo/sensor')
        if s.attrib.get('type') == 'imu'
    ]
    assert len(imu_sensors) == (1 if enable_imu == 'true' else 0)

    with tempfile.NamedTemporaryFile('w', suffix='.urdf', delete=False) as tmp:
        tmp.write(urdf_xml)
        tmp_path = tmp.name

    try:
        res_urdf = subprocess.run(
            ['check_urdf', tmp_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_urdf.returncode == 0, f'check_urdf failed:\n{res_urdf.stderr}'

        env = os.environ.copy()
        parent_share = os.path.dirname(pkg_share)
        existing_res = env.get('GZ_SIM_RESOURCE_PATH', '')
        env['GZ_SIM_RESOURCE_PATH'] = (
            f'{parent_share}:{existing_res}' if existing_res else parent_share
        )
        res_sdf = subprocess.run(
            ['gz', 'sdf', '-p', tmp_path],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_sdf.returncode == 0, f'gz sdf -p failed:\n{res_sdf.stderr}'
        if use_sim == 'true':
            assert res_sdf.stdout.count('<mu>1</mu>') == 2
            assert res_sdf.stdout.count('<mu>0.01</mu>') == 4
    finally:
        os.unlink(tmp_path)


def test_exported_kinematics_meshes_and_mass() -> None:
    """Verify exported OBJ/MTL files, wheel separation, joint limits, and mass."""
    pkg_share = get_package_share_directory('grab_usd_description')
    urdf_xml = _expand_xacro(use_sim='true', controllers_file='/tmp/dummy.yaml')
    root = ET.fromstring(urdf_xml)

    links = {el.attrib['name']: el for el in root.findall('link')}
    expected_rigid_links = [
        'base_link',
        'left_wheel_link',
        'right_wheel_link',
        'mast_rotator_link',
        'lift_carriage_link',
        'suction_head_link',
        'caster_front_left_bracket_link',
        'caster_front_left_wheel_link',
        'caster_front_right_bracket_link',
        'caster_front_right_wheel_link',
        'caster_rear_left_bracket_link',
        'caster_rear_left_wheel_link',
        'caster_rear_right_bracket_link',
        'caster_rear_right_wheel_link',
    ]
    for lname in expected_rigid_links:
        assert lname in links
        assert os.path.isfile(os.path.join(pkg_share, 'meshes', f'{lname}.obj'))
        assert os.path.isfile(os.path.join(pkg_share, 'meshes', f'{lname}.mtl'))

    total_mass = sum(
        float(m.attrib['value']) for m in root.findall('.//link/inertial/mass')
    )
    assert total_mass == pytest.approx(11.8867, abs=1e-3)

    joints = {el.attrib['name']: el for el in root.findall('joint')}
    y_l = float(joints['left_wheel_joint'].find('origin').attrib['xyz'].split()[1])
    y_r = float(joints['right_wheel_joint'].find('origin').attrib['xyz'].split()[1])
    assert (y_l - y_r) == pytest.approx(0.24402, abs=1e-5)

    lift_lim = joints['lift_joint'].find('limit')
    assert float(lift_lim.attrib['lower']) == pytest.approx(-0.171874, abs=1e-4)
    assert float(lift_lim.attrib['upper']) == pytest.approx(0.139426, abs=1e-4)

    suc_lim = joints['suction_slide_joint'].find('limit')
    assert float(suc_lim.attrib['lower']) == pytest.approx(0.0, abs=1e-6)
    assert float(suc_lim.attrib['upper']) == pytest.approx(0.165, abs=1e-5)

    assert joints['mast_rotation_joint'].attrib['type'] == 'continuous'
    mast_lim = joints['mast_rotation_joint'].find('limit')
    assert float(mast_lim.attrib['effort']) == pytest.approx(0.412, abs=1e-4)
    assert float(mast_lim.attrib['velocity']) == pytest.approx(1.57079633, abs=1e-4)

    for frame_name in (
        'base_footprint',
        'laser_frame',
        'imu_link',
        'camera_frame',
        'camera_optical_frame',
        'suction_tcp_frame',
        'rear_rack_bay_1_frame',
        'rear_rack_bay_2_frame',
    ):
        assert frame_name in links
