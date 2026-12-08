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

"""Tests for grab_usd_description 92 cm URDF/Xacro, inertials, and Gazebo SDF conversion."""

import math
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import pytest


def _jacobi_eigenvalues(
    ixx: float,
    ixy: float,
    ixz: float,
    iyy: float,
    iyz: float,
    izz: float,
) -> list[float]:
    """Compute sorted eigenvalues of a 3x3 symmetric inertia matrix."""
    a = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]
    for _ in range(50):
        p, q = 0, 1
        max_val = abs(a[0][1])
        for i, j in ((0, 2), (1, 2)):
            if abs(a[i][j]) > max_val:
                max_val = abs(a[i][j])
                p, q = i, j
        if max_val < 1e-15:
            break
        diff = a[q][q] - a[p][p]
        if abs(a[p][q]) < abs(diff) * 1e-18:
            t = a[p][q] / diff
        else:
            phi = diff / (2.0 * a[p][q])
            t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
            if phi < 0.0:
                t = -t
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        tau = s / (1.0 + c)
        h = t * a[p][q]
        a[p][p] -= h
        a[q][q] += h
        a[p][q] = 0.0
        a[q][p] = 0.0
        for r in range(3):
            if r != p and r != q:
                arp = a[r][p]
                arq = a[r][q]
                a[r][p] = a[p][r] = arp - s * (arq + tau * arp)
                a[r][q] = a[q][r] = arq + s * (arp - tau * arq)
    return sorted([a[0][0], a[1][1], a[2][2]])


def test_standalone_urdf_isaac_lab_ready() -> None:
    """Verify standalone grab_usd_robot.urdf has zero package:// refs and passes check_urdf."""
    pkg_share = get_package_share_directory('grab_usd_description')
    urdf_path = os.path.join(pkg_share, 'urdf', 'grab_usd_robot.urdf')
    assert os.path.isfile(urdf_path)
    with open(urdf_path, 'r', encoding='utf-8') as f:
        urdf_text = f.read()

    assert 'package://' not in urdf_text
    assert '<gazebo' not in urdf_text
    assert '<ros2_control' not in urdf_text

    res_urdf = subprocess.run(
        ['check_urdf', urdf_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_urdf.returncode == 0, f'check_urdf failed on standalone URDF:\n{res_urdf.stderr}'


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


def test_exported_kinematics_inertials_and_92cm_rack() -> None:
    """Verify 92 cm mast/rack geometry, 4 bays, joint limits, mass, and inertia tensors."""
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
        inert = links[lname].find('inertial')
        assert inert is not None
        mass = float(inert.find('mass').attrib['value'])
        assert mass > 0.0
        i_el = inert.find('inertia')
        eigs = _jacobi_eigenvalues(
            float(i_el.attrib['ixx']),
            float(i_el.attrib['ixy']),
            float(i_el.attrib['ixz']),
            float(i_el.attrib['iyy']),
            float(i_el.attrib['iyz']),
            float(i_el.attrib['izz']),
        )
        assert eigs[0] > 0.0, f'{lname} inertia not positive-definite: {eigs}'
        assert eigs[0] + eigs[1] >= eigs[2] - 1e-9, (
            f'{lname} inertia violates triangle inequality: {eigs}'
        )

    # Verify 92 cm rear-rack pillar collisions and 92 cm mast column collision
    base_cyl_lengths = [
        float(cyl.attrib['length'])
        for cyl in links['base_link'].findall('./collision/geometry/cylinder')
    ]
    assert len(base_cyl_lengths) == 4
    for length in base_cyl_lengths:
        assert length == pytest.approx(0.92, abs=1e-5)

    mast_box_sizes = [
        [float(v) for v in box.attrib['size'].split()]
        for box in links['mast_rotator_link'].findall('./collision/geometry/box')
    ]
    assert any(abs(sz[2] - 0.92) < 1e-5 for sz in mast_box_sizes)

    total_mass = sum(
        float(m.attrib['value']) for m in root.findall('.//link/inertial/mass')
    )
    assert total_mass == pytest.approx(13.6736, abs=1e-3)

    joints = {el.attrib['name']: el for el in root.findall('joint')}
    y_l = float(joints['left_wheel_joint'].find('origin').attrib['xyz'].split()[1])
    y_r = float(joints['right_wheel_joint'].find('origin').attrib['xyz'].split()[1])
    assert (y_l - y_r) == pytest.approx(0.24402, abs=1e-5)

    lift_lim = joints['lift_joint'].find('limit')
    assert float(lift_lim.attrib['lower']) == pytest.approx(-0.171874, abs=1e-4)
    assert float(lift_lim.attrib['upper']) == pytest.approx(0.597426, abs=1e-4)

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
        'rear_rack_bay_3_frame',
        'rear_rack_bay_4_frame',
    ):
        assert frame_name in links
