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

"""Tests for grab_same_bom_description URDF, datasheet BOM packaging, ZMP, and clearances."""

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


def _load_dimensions() -> dict:
    pkg_share = get_package_share_directory('grab_same_bom_description')
    with open(os.path.join(pkg_share, 'config', 'same_bom_dimensions.yaml'), 'r') as f:
        return yaml.safe_load(f)


def _aabb_bounds(origin_xyz: list[float], size: list[float]) -> tuple[list[float], list[float]]:
    mins = [origin_xyz[i] - 0.5 * size[i] for i in range(3)]
    maxs = [origin_xyz[i] + 0.5 * size[i] for i in range(3)]
    return mins, maxs


def _aabbs_overlap(
    a_min: list[float],
    a_max: list[float],
    b_min: list[float],
    b_max: list[float],
    eps: float = 1e-6,
) -> bool:
    return all(a_min[i] < b_max[i] - eps and b_min[i] < a_max[i] - eps for i in range(3))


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


def test_original_dimensions_and_datasheet_bom_packaging() -> None:
    """Verify exact envelope dimensions, 5.00 kg mass, and 16 BOM parts."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='false', show_demo_box='false')
    root = ET.fromstring(urdf_xml)
    dim_all = _load_dimensions()
    dim = dim_all['same_bom_dimensions']

    total_mass = sum(
        float(mass_el.attrib['value'])
        for mass_el in root.findall('.//link/inertial/mass')
    )
    assert abs(total_mass - 5.00) < 1e-6, f'Expected 5.00 kg total mass, got {total_mass}'

    sensors = root.findall('.//gazebo/sensor')
    assert sum(1 for s in sensors if s.attrib.get('type') == 'gpu_lidar') == 1
    assert sum(1 for s in sensors if s.attrib.get('type') == 'camera') == 1

    joints = {el.attrib['name']: el for el in root.findall('joint')}
    actuated_joints = {
        name for name, j in joints.items() if j.attrib.get('type') != 'fixed'
    }
    expected_actuated = {
        'left_wheel_joint',
        'right_wheel_joint',
        'mast_rotation_joint',
        'lift_joint',
        'suction_slide_joint',
    }
    assert actuated_joints == expected_actuated

    control_joints = {
        el.attrib['name'] for el in root.findall('.//ros2_control/joint')
    }
    assert control_joints == expected_actuated

    links = {el.attrib['name']: el for el in root.findall('link')}

    enclosure_box = links['base_enclosure_visual_link'].find('./visual/geometry/box')
    assert enclosure_box is not None
    assert [float(v) for v in enclosure_box.attrib['size'].split()] == pytest.approx(
        [0.320, 0.280, 0.140]
    )

    rack_col_box = links['rear_rack_link'].find('./collision/geometry/box')
    assert rack_col_box is not None
    assert [float(v) for v in rack_col_box.attrib['size'].split()] == pytest.approx(
        [0.120, 0.280, 0.470]
    )

    mast_cyls = [
        vis.find('./geometry/cylinder')
        for vis in links['mast_rotator_link'].findall('visual')
        if vis.find('./geometry/cylinder') is not None
    ]
    assert any(
        abs(float(c.attrib['radius']) - 0.055) < 1e-6
        and abs(float(c.attrib['length']) - 0.0235) < 1e-6
        for c in mast_cyls
    )
    pipe_cyls = [
        c for c in mast_cyls
        if abs(float(c.attrib['radius']) - 0.0075) < 1e-6
        and abs(float(c.attrib['length']) - 0.4650) < 1e-6
    ]
    assert len(pipe_cyls) == 4

    assert dim['lift_carriage']['plate_width'] == pytest.approx(0.1200)
    assert dim['lift_carriage']['front_projection_from_pipe'] == pytest.approx(0.0835)
    assert dim['lidar']['shelf_size'] == pytest.approx([0.1000, 0.0700, 0.0050])

    bom = dim['internal_bom_components']
    assert len(bom) == 16

    expected_bom_sizes = {
        'motor_drive_left': [0.0360, 0.1150, 0.0360],
        'motor_drive_right': [0.0360, 0.1150, 0.0360],
        'battery_lifepo4': [0.1350, 0.1400, 0.0700],
        'stepper_nema17_rot': [0.0420, 0.0420, 0.0400],
        'stepper_nema23_lift': [0.0570, 0.0570, 0.0510],
        'vacuum_pump_555': [0.1180, 0.0600, 0.0600],
        'inline_air_filter': [0.0600, 0.0350, 0.0350],
        'vacuum_check_valve': [0.0520, 0.0220, 0.0220],
        'driver_bts7960_left': [0.0500, 0.0500, 0.0430],
        'driver_bts7960_right': [0.0500, 0.0500, 0.0430],
        'driver_tb6600_lift': [0.0960, 0.0710, 0.0370],
        'driver_tb6600_rot': [0.0960, 0.0710, 0.0370],
        'rpi4_heatsink': [0.0900, 0.0620, 0.0250],
        'esp32_devkit_v1': [0.0514, 0.0283, 0.0130],
        'irf520_mosfet': [0.0335, 0.0255, 0.0200],
        'dcdc_buck_conv': [0.0580, 0.0400, 0.0220],
    }
    bom_boxes: dict[str, tuple[list[float], list[float]]] = {}
    for name, exp_size in expected_bom_sizes.items():
        assert name in bom
        assert bom[name]['size'] == pytest.approx(exp_size)
        bom_boxes[name] = _aabb_bounds(bom[name]['origin_xyz'], bom[name]['size'])

    bom_names = list(bom_boxes.keys())
    for i, name_a in enumerate(bom_names):
        for name_b in bom_names[i + 1:]:
            assert not _aabbs_overlap(*bom_boxes[name_a], *bom_boxes[name_b]), (
                f'Internal BOM overlap between {name_a} and {name_b}'
            )

    w_r = dim['wheels']['radius']
    w_len = dim['wheels']['tyre_width']
    wheel_boxes = {
        'left_wheel': _aabb_bounds(
            dim['wheels']['left_origin_xyz'], [2.0 * w_r, w_len, 2.0 * w_r]
        ),
        'right_wheel': _aabb_bounds(
            dim['wheels']['right_origin_xyz'], [2.0 * w_r, w_len, 2.0 * w_r]
        ),
    }
    for comp_name, comp_box in bom_boxes.items():
        if comp_name == 'motor_drive_left':
            assert not _aabbs_overlap(*comp_box, *wheel_boxes['right_wheel'])
            assert comp_box[1][1] <= dim['wheels']['left_origin_xyz'][1]
            continue
        if comp_name == 'motor_drive_right':
            assert not _aabbs_overlap(*comp_box, *wheel_boxes['left_wheel'])
            assert comp_box[0][1] >= dim['wheels']['right_origin_xyz'][1]
            continue
        for wheel_name, wheel_box in wheel_boxes.items():
            assert not _aabbs_overlap(*comp_box, *wheel_box), (
                f'Internal BOM {comp_name} overlaps {wheel_name}'
            )

    cups_link = links['suction_cups_visual_link']
    cup_visuals = cups_link.findall('visual')
    assert len(cup_visuals) == 2
    for cup_vis in cup_visuals:
        cyl = cup_vis.find('./geometry/cylinder')
        assert cyl is not None
        assert abs(float(cyl.attrib['radius']) - 0.0125) < 1e-6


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


def test_zmp_stability_and_support_polygon() -> None:
    """Verify wheel separation, caster support polygon, and positive 2 kg ZMP margins."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='false', show_demo_box='false')
    root = ET.fromstring(urdf_xml)

    joints = {el.attrib['name']: el for el in root.findall('joint')}
    y_left = _parse_xyz(joints['left_wheel_joint'])[1]
    y_right = _parse_xyz(joints['right_wheel_joint'])[1]
    wheel_separation = y_left - y_right
    assert abs(wheel_separation - 0.2510) < 1e-6

    dim = _load_dimensions()['same_bom_dimensions']
    fl_xyz = dim['casters']['front_left_xyz']
    fr_xyz = dim['casters']['front_right_xyz']
    rl_xyz = dim['casters']['rear_left_xyz']
    wheelbase = fl_xyz[0] - rl_xyz[0]
    caster_track = fl_xyz[1] - fr_xyz[1]
    support_polygon_area = wheelbase * caster_track
    assert abs(support_polygon_area - 0.0525) < 1e-6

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
    x_ext = dim['lift_carriage']['extended_box_center_x_m']
    y_side_ext = dim['lift_carriage']['side_extended_box_center_y_m']

    x_com_front_ext = (total_mass * unloaded_cx + m_box * x_ext) / (total_mass + m_box)
    y_com_side_ext = (m_box * y_side_ext) / (total_mass + m_box)

    front_margin_m = fl_xyz[0] - x_com_front_ext
    side_margin_m = fl_xyz[1] - y_com_side_ext
    assert front_margin_m > 0.055
    assert side_margin_m > 0.055


def test_top_portal_support_bridge_and_360_sweep_clearances() -> None:
    """Verify Top Portal Bridge reach, 360-deg tray sweep, 16.1 mm seam, and rear reach."""
    urdf_xml = _expand_xacro(use_sim='false', enable_imu='false', show_demo_box='false')
    root = ET.fromstring(urdf_xml)

    links = {el.attrib['name']: el for el in root.findall('link')}
    joints = {el.attrib['name']: el for el in root.findall('joint')}
    link_world = _compute_nominal_world_positions(root)

    pivot_x, pivot_y, _ = link_world['mast_rotator_link']
    rack_center_x = link_world['rear_rack_link'][0]

    max_bridge_x = float('-inf')
    for vis in links['rear_rack_link'].findall('visual'):
        box = vis.find('./geometry/box')
        cyl = vis.find('./geometry/cylinder')
        ox, _, _ = _parse_xyz(vis)
        if box is not None:
            sx = float(box.attrib['size'].split()[0])
            max_bridge_x = max(max_bridge_x, rack_center_x + ox + 0.5 * sx)
        elif cyl is not None:
            r = float(cyl.attrib['radius'])
            max_bridge_x = max(max_bridge_x, rack_center_x + ox + r)
    assert max_bridge_x >= pivot_x

    shelf_vis = links['rear_rack_shelves_visual_link'].find('visual')
    assert shelf_vis is not None
    shelf_box = shelf_vis.find('./geometry/box')
    assert shelf_box is not None
    shelf_depth = float(shelf_box.attrib['size'].split()[0])
    rack_front_x = rack_center_x + 0.5 * shelf_depth

    tray_max_x = float('-inf')
    max_tray_swept_radius = 0.0
    for vis in links['lift_carriage_link'].findall('visual'):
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

    assert max_tray_swept_radius <= 0.1275, (
        f'Tray swept radius {max_tray_swept_radius:.4f} m exceeds 0.1275 m'
    )

    rack_clearance_360_m = (pivot_x - rack_front_x) - max_tray_swept_radius
    assert rack_clearance_360_m >= 0.0075, (
        f'360-deg rack clearance {rack_clearance_360_m * 1000.0:.2f} mm < 7.5 mm'
    )

    tray_tip_at_180_x = pivot_x - tray_max_x
    transfer_gap_at_180_m = tray_tip_at_180_x - rack_front_x
    assert abs(transfer_gap_at_180_m - 0.0161) < 1e-4, (
        f'Transfer gap at 180 deg is {transfer_gap_at_180_m * 1000.0:.2f} mm, expected 16.1 mm'
    )

    mast_wx, mast_wy, _ = link_world['mast_rotator_link']
    pipe_cyls = []
    for vis in links['mast_rotator_link'].findall('visual'):
        cyl = vis.find('./geometry/cylinder')
        if cyl is not None and abs(float(cyl.attrib['radius']) - 0.0075) < 1e-6:
            px, py, _ = _parse_xyz(vis)
            pipe_r = float(cyl.attrib['radius'])
            pipe_cyls.append((mast_wx + px, mast_wy + py, pipe_r))
    assert len(pipe_cyls) == 4
    for px, py, pr in pipe_cyls:
        assert math.hypot(px - pivot_x, py - pivot_y) + pr < 0.0380

    slide_limit = joints['suction_slide_joint'].find('limit')
    assert slide_limit is not None
    slide_upper = float(slide_limit.attrib['upper'])
    tcp_x = _parse_xyz(joints['suction_tcp_joint'])[0]
    rear_tcp_reach_x = pivot_x - (slide_upper + tcp_x)
    assert abs(rear_tcp_reach_x - (-0.0879)) < 1e-4, (
        f'Rear TCP reach {rear_tcp_reach_x:.4f} m, expected -0.0879 m'
    )
    assert rear_tcp_reach_x <= rack_front_x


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
    """Verify zero files in grab_description or grab_simulation were modified."""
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
