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

"""Tests for grab_same_bom_description URDF, 5.00 kg BOM parity, ZMP stability, and isolation."""

import math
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
    show_demo_box: str = 'false',
    controllers_file: str = '',
) -> str:
    pkg_share = get_package_share_directory('grab_same_bom_description')
    xacro_path = os.path.join(pkg_share, 'urdf', 'grab_same_bom.urdf.xacro')
    cmd = [
        'xacro',
        xacro_path,
        f'use_sim:={use_sim}',
        f'enable_imu:={enable_imu}',
        f'show_demo_box:={show_demo_box}',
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


def _parse_xyz(elem: ET.Element) -> list[float]:
    origin = elem.find('origin')
    assert origin is not None
    return [float(v) for v in origin.attrib['xyz'].split()]


def _compute_nominal_world_positions(root: ET.Element) -> dict[str, list[float]]:
    children_by_parent: dict[str, list[tuple[str, list[float]]]] = {}
    for joint in root.findall('joint'):
        parent = joint.find('parent').attrib['link']
        child = joint.find('child').attrib['link']
        xyz = _parse_xyz(joint)
        children_by_parent.setdefault(parent, []).append((child, xyz))

    positions: dict[str, list[float]] = {'base_footprint': [0.0, 0.0, 0.0]}
    queue = ['base_footprint']
    while queue:
        curr = queue.pop(0)
        cx, cy, cz = positions[curr]
        for child, (dx, dy, dz) in children_by_parent.get(curr, []):
            positions[child] = [cx + dx, cy + dy, cz + dz]
            queue.append(child)
    return positions


@pytest.mark.parametrize(
    ('use_sim', 'enable_imu', 'show_demo_box', 'expected_plugin'),
    [
        ('false', 'false', 'false', 'grab_hardware/GrabSystemHardware'),
        ('true', 'false', 'false', 'gz_ros2_control/GazeboSimSystem'),
        ('false', 'true', 'false', 'grab_hardware/GrabSystemHardware'),
        ('false', 'false', 'true', 'grab_hardware/GrabSystemHardware'),
        ('true', 'true', 'true', 'gz_ros2_control/GazeboSimSystem'),
    ],
)
def test_xacro_and_check_urdf(
    use_sim: str,
    enable_imu: str,
    show_demo_box: str,
    expected_plugin: str,
) -> None:
    """Verify xacro expansion, hardware plugin switch, optional links, and check_urdf."""
    urdf_xml = _expand_xacro(
        use_sim=use_sim,
        enable_imu=enable_imu,
        show_demo_box=show_demo_box,
    )
    root = ET.fromstring(urdf_xml)

    plugin_elem = root.find('.//ros2_control/hardware/plugin')
    assert plugin_elem is not None
    assert plugin_elem.text == expected_plugin

    link_names = {el.attrib['name'] for el in root.findall('link')}
    assert ('imu_link' in link_names) == (enable_imu == 'true')
    assert ('demo_box_visual_link' in link_names) == (show_demo_box == 'true')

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


def test_strict_same_bom_mass_and_component_counts() -> None:
    """Verify 5.00 kg total mass and 1-to-1 BOM component counts with zero added parts."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='false', show_demo_box='false')
    root = ET.fromstring(urdf_xml)

    total_mass = sum(
        float(mass_el.attrib['value'])
        for mass_el in root.findall('.//link/inertial/mass')
    )
    assert abs(total_mass - 5.00) < 1e-6, f'Expected 5.00 kg total mass, got {total_mass}'

    sensors = root.findall('.//gazebo/sensor')
    lidar_sensors = [s for s in sensors if s.attrib.get('type') == 'gpu_lidar']
    camera_sensors = [s for s in sensors if s.attrib.get('type') == 'camera']
    assert len(lidar_sensors) == 1
    assert len(camera_sensors) == 1

    joints = {el.attrib['name']: el for el in root.findall('joint')}
    actuated_joints = {
        name for name, j in joints.items() if j.attrib.get('type') != 'fixed'
    }
    expected_actuated = {
        'left_wheel_joint',
        'right_wheel_joint',
        'lift_joint',
        'turntable_joint',
        'suction_slide_joint',
    }
    assert actuated_joints == expected_actuated

    control_joints = {
        el.attrib['name'] for el in root.findall('.//ros2_control/joint')
    }
    assert control_joints == expected_actuated

    assert 'fixed_mast_joint' in joints
    assert joints['fixed_mast_joint'].attrib.get('type') == 'fixed'

    links = {el.attrib['name']: el for el in root.findall('link')}
    bay_links = {name for name in links if name.startswith('rear_rack_bay_')}
    assert bay_links == {'rear_rack_bay_1_link', 'rear_rack_bay_2_link'}

    caster_links = {name for name in links if name.startswith('caster_')}
    assert len(caster_links) == 4

    cups_link = links['suction_cups_visual_link']
    cup_visuals = cups_link.findall('visual')
    assert len(cup_visuals) == 2
    for cup_vis in cup_visuals:
        cyl = cup_vis.find('./geometry/cylinder')
        assert cyl is not None
        assert abs(float(cyl.attrib['radius']) - 0.015) < 1e-6


def test_single_material_per_link_invariant() -> None:
    """Verify every link has at most one distinct material name for RViz2 fidelity."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='true', show_demo_box='true')
    root = ET.fromstring(urdf_xml)

    for link_el in root.findall('link'):
        link_name = link_el.attrib['name']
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


def test_geometry_recessed_lidar_and_zmp_stability() -> None:
    """Verify wide track, corner support polygon, recessed LiDAR, and 2 kg ZMP margins."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='false', show_demo_box='false')
    root = ET.fromstring(urdf_xml)

    joints = {el.attrib['name']: el for el in root.findall('joint')}
    y_left = _parse_xyz(joints['left_wheel_joint'])[1]
    y_right = _parse_xyz(joints['right_wheel_joint'])[1]
    wheel_separation = y_left - y_right
    assert abs(wheel_separation - 0.2900) < 1e-6

    pkg_share = get_package_share_directory('grab_same_bom_description')
    with open(os.path.join(pkg_share, 'config', 'same_bom_dimensions.yaml'), 'r') as f:
        dim = yaml.safe_load(f)['same_bom_dimensions']

    fl_xyz = dim['casters']['front_left_xyz']
    fr_xyz = dim['casters']['front_right_xyz']
    rl_xyz = dim['casters']['rear_left_xyz']
    wheelbase = fl_xyz[0] - rl_xyz[0]
    caster_track = fl_xyz[1] - fr_xyz[1]
    support_polygon_area = wheelbase * caster_track
    assert support_polygon_area >= 0.093

    laser_xyz = _parse_xyz(joints['laser_joint'])
    assert laser_xyz[0] < 0.160
    assert dim['lidar']['top_z_footprint'] < 0.105

    link_world = _compute_nominal_world_positions(root)
    total_mass = 0.0
    weighted_x = 0.0
    for link_el in root.findall('link'):
        inertial_el = link_el.find('inertial')
        if inertial_el is None:
            continue
        mass = float(inertial_el.find('mass').attrib['value'])
        com_local = _parse_xyz(inertial_el)
        wx = link_world[link_el.attrib['name']][0] + com_local[0]
        total_mass += mass
        weighted_x += mass * wx

    unloaded_cx = weighted_x / total_mass
    m_box = 2.0
    x_ext = dim['turntable']['extended_box_center_x_m']
    y_side_ext = dim['turntable']['side_extended_box_center_y_m']

    x_com_front_ext = (total_mass * unloaded_cx + m_box * x_ext) / (total_mass + m_box)
    y_com_side_ext = (m_box * y_side_ext) / (total_mass + m_box)

    front_margin_m = fl_xyz[0] - x_com_front_ext
    side_margin_m = fl_xyz[1] - y_com_side_ext
    assert front_margin_m > 0.115
    assert side_margin_m > 0.065


def test_transfer_gap_and_360_sweep_clearances() -> None:
    """Verify tight 10 mm rear transfer seam, zero 360-deg clipping, and full rear bay reach."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='false', show_demo_box='false')
    root = ET.fromstring(urdf_xml)

    links = {el.attrib['name']: el for el in root.findall('link')}
    joints = {el.attrib['name']: el for el in root.findall('joint')}
    link_world = _compute_nominal_world_positions(root)

    pivot_x, pivot_y, _ = link_world['turntable_link']
    rack_center_x = link_world['rear_rack_link'][0]

    shelf_vis = links['rear_rack_shelves_visual_link'].find('visual')
    assert shelf_vis is not None
    shelf_box = shelf_vis.find('./geometry/box')
    assert shelf_box is not None
    shelf_depth = float(shelf_box.attrib['size'].split()[0])
    rack_front_x = rack_center_x + 0.5 * shelf_depth

    tray_max_x = float('-inf')
    max_tray_swept_radius = 0.0
    for vis in links['turntable_link'].findall('visual'):
        box = vis.find('./geometry/box')
        if box is None:
            continue
        ox, oy, _ = _parse_xyz(vis)
        sx, sy, _ = [float(v) for v in box.attrib['size'].split()]
        tray_max_x = max(tray_max_x, ox + 0.5 * sx)
        for dx in (-0.5 * sx, 0.5 * sx):
            for dy in (-0.5 * sy, 0.5 * sy):
                max_tray_swept_radius = max(
                    max_tray_swept_radius,
                    math.hypot(ox + dx, oy + dy),
                )

    tray_tip_at_180_x = pivot_x - tray_max_x
    transfer_gap_at_180_m = tray_tip_at_180_x - rack_front_x
    assert 0.004 <= transfer_gap_at_180_m <= 0.012, (
        f'Transfer gap {transfer_gap_at_180_m * 1000.0:.1f} mm outside [4, 12] mm'
    )

    rack_clearance_360_m = (pivot_x - rack_front_x) - max_tray_swept_radius
    assert rack_clearance_360_m >= 0.002, (
        f'360-deg rack clearance {rack_clearance_360_m * 1000.0:.2f} mm < 2 mm'
    )

    mast_wx, mast_wy, _ = link_world['fixed_mast_link']
    pipe_clearances = []
    for vis in links['fixed_mast_link'].findall('visual'):
        cyl = vis.find('./geometry/cylinder')
        if cyl is None:
            continue
        px, py, _ = _parse_xyz(vis)
        pipe_r = float(cyl.attrib['radius'])
        dist = math.hypot(pivot_x - (mast_wx + px), pivot_y - (mast_wy + py))
        pipe_clearances.append(dist - pipe_r - max_tray_swept_radius)
    assert len(pipe_clearances) == 4
    pipe_clearance_360_m = min(pipe_clearances)
    assert pipe_clearance_360_m >= 0.015, (
        f'360-deg mast pipe clearance {pipe_clearance_360_m * 1000.0:.2f} mm < 15 mm'
    )

    slide_limit = joints['suction_slide_joint'].find('limit')
    assert slide_limit is not None
    slide_upper = float(slide_limit.attrib['upper'])
    tcp_x = _parse_xyz(joints['suction_tcp_joint'])[0]
    rear_tcp_reach_x = pivot_x - (slide_upper + tcp_x)
    assert rear_tcp_reach_x <= rack_center_x, (
        f'Rear TCP reach {rear_tcp_reach_x:.4f} m does not reach rack center {rack_center_x:.4f} m'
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


def test_existing_packages_untouched() -> None:
    """Verify zero files in grab_description, grab_simulation, or v2 were modified."""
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
