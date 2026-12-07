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
import importlib.util
import os
import subprocess
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import cv2
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
import yaml


def test_required_assets_exist() -> None:
    """Verify all simulation config, world, model, RViz, and launch files exist."""
    pkg_share = get_package_share_directory('grab_simulation')
    expected_paths = [
        os.path.join(pkg_share, 'config', 'same_bom_controllers.yaml'),
        os.path.join(pkg_share, 'config', 'usd_controllers.yaml'),
        os.path.join(pkg_share, 'config', 'gz_bridge.yaml'),
        os.path.join(pkg_share, 'worlds', 'warehouse.sdf'),
        os.path.join(pkg_share, 'models', 'qr_box', 'model.config'),
        os.path.join(pkg_share, 'models', 'qr_box', 'model.sdf'),
        os.path.join(pkg_share, 'models', 'qr_box', 'materials', 'textures', 'real_qrcode.png'),
        os.path.join(pkg_share, 'models', 'dynamic_amr_obstacle', 'model.config'),
        os.path.join(pkg_share, 'models', 'dynamic_amr_obstacle', 'model.sdf'),
        os.path.join(pkg_share, 'scripts', 'dynamic_obstacle_patrol.py'),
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
        os.path.join(models_dir, 'dynamic_amr_obstacle', 'model.sdf'),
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


def test_dynamic_amr_obstacle_sdf_and_patrol_logic() -> None:
    """Verify dynamic AMR obstacle SDF structure, patrol velocity math, and launch args."""
    pkg_share = get_package_share_directory('grab_simulation')
    sdf_path = os.path.join(pkg_share, 'models', 'dynamic_amr_obstacle', 'model.sdf')
    root = ET.parse(sdf_path).getroot()

    mass_el = root.find('.//inertial/mass')
    assert mass_el is not None and abs(float(mass_el.text) - 40.0) < 1e-6
    box_size = root.find('.//collision/geometry/box/size')
    assert box_size is not None and box_size.text.strip() == '0.38 0.30 0.45'
    mu = root.find('.//collision/surface/friction/ode/mu')
    mu2 = root.find('.//collision/surface/friction/ode/mu2')
    assert mu is not None and abs(float(mu.text)) < 1e-6
    assert mu2 is not None and abs(float(mu2.text)) < 1e-6

    plugin = root.find('.//model/plugin')
    assert plugin is not None
    assert plugin.attrib['filename'] == 'gz-sim-velocity-control-system'
    assert plugin.attrib['name'] == 'gz::sim::systems::VelocityControl'
    topic_el = plugin.find('topic')
    assert topic_el is not None and topic_el.text.strip() == '__TOPIC__'

    script_path = os.path.join(pkg_share, 'scripts', 'dynamic_obstacle_patrol.py')
    spec = importlib.util.spec_from_file_location('_dynamic_patrol_test', script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    vel = mod.compute_patrol_velocity
    assert abs(vel(0.0, 0.30, 6.0, 1.0, 0.0) - 0.30) < 1e-9
    assert abs(vel(5.9, 0.30, 6.0, 1.0, 0.0) - 0.30) < 1e-9
    assert abs(vel(6.0, 0.30, 6.0, 1.0, 0.0)) < 1e-9
    assert abs(vel(6.5, 0.30, 6.0, 1.0, 0.0)) < 1e-9
    assert abs(vel(7.0, 0.30, 6.0, 1.0, 0.0) + 0.30) < 1e-9
    assert abs(vel(12.9, 0.30, 6.0, 1.0, 0.0) + 0.30) < 1e-9
    assert abs(vel(13.0, 0.30, 6.0, 1.0, 0.0)) < 1e-9
    assert abs(vel(14.0, 0.30, 6.0, 1.0, 0.0) - 0.30) < 1e-9

    assert abs(vel(0.0, 0.30, 6.0, 1.0, 7.0) + 0.30) < 1e-9
    assert abs(vel(6.5, 0.30, 6.0, 1.0, 7.0)) < 1e-9
    assert abs(vel(7.0, 0.30, 6.0, 1.0, 7.0) - 0.30) < 1e-9
    assert abs(vel(13.5, 0.30, 6.0, 1.0, 7.0)) < 1e-9

    for launch_name in ('sim.launch.py', 'playground.launch.py'):
        launch_path = os.path.join(pkg_share, 'launch', launch_name)
        lspec = importlib.util.spec_from_file_location(f'_sim_launch_{launch_name}', launch_path)
        lmod = importlib.util.module_from_spec(lspec)
        lspec.loader.exec_module(lmod)
        ld = lmod.generate_launch_description()
        ctx = LaunchContext()
        for entity in ld.entities:
            if isinstance(entity, DeclareLaunchArgument):
                entity.execute(ctx)
        assert ctx.launch_configurations['dynamic_obstacles'] == 'false'

    sim_path = os.path.join(pkg_share, 'launch', 'sim.launch.py')
    sspec = importlib.util.spec_from_file_location('_sim_dyn_obs_test', sim_path)
    smod = importlib.util.module_from_spec(sspec)
    sspec.loader.exec_module(smod)

    models_dir = os.path.join(pkg_share, 'models')
    ctx_off = LaunchContext()
    ctx_off.launch_configurations['dynamic_obstacles'] = 'false'
    assert smod._launch_dynamic_obstacles(ctx_off, models_dir) == []

    ctx_on = LaunchContext()
    ctx_on.launch_configurations['dynamic_obstacles'] = 'true'
    actions = smod._launch_dynamic_obstacles(ctx_on, models_dir)
    assert len(actions) == 4


def test_warehouse_unknown_world_valid_and_distinct() -> None:
    """Validate warehouse_unknown.sdf, its QR boxes, and that it differs from the playground."""
    pkg_share = get_package_share_directory('grab_simulation')
    models_dir = os.path.join(pkg_share, 'models')
    sdf_file = os.path.join(pkg_share, 'worlds', 'warehouse_unknown.sdf')
    manifest_path = os.path.join(pkg_share, 'worlds', 'warehouse_unknown_manifest.yaml')
    assert os.path.isfile(sdf_file), f'Missing unknown world: {sdf_file}'

    env = os.environ.copy()
    for var in ('SDF_PATH', 'GZ_SIM_RESOURCE_PATH'):
        existing = env.get(var, '')
        env[var] = f'{models_dir}:{existing}' if existing else models_dir
    res = subprocess.run(
        ['gz', 'sdf', '-k', sdf_file], env=env, capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, f'gz sdf -k failed:\n{res.stdout}\n{res.stderr}'

    with open(manifest_path, 'r') as f:
        manifest = yaml.safe_load(f)
    racks = manifest['racks']
    boxes = manifest['boxes']
    assert 3 <= len(racks) <= 5

    payloads = [b['qr_payload'] for b in boxes]
    assert len(set(payloads)) == len(payloads)
    assert 'BOX-C-005' in payloads
    detector = cv2.QRCodeDetector()
    for box in boxes:
        assert box['qr_payload'].startswith(f"BOX-{box['rack_letter']}-")
        img = cv2.imread(os.path.join(pkg_share, box['texture_relpath']))
        assert img is not None
        decoded, _, _ = detector.detectAndDecode(img)
        assert decoded == box['qr_payload']

    with open(os.path.join(pkg_share, 'worlds', 'warehouse_playground_manifest.yaml')) as f:
        playground = yaml.safe_load(f)
    unknown_centers = {tuple(r['center']) for r in racks}
    playground_centers = {tuple(r['center_pose'][:2]) for r in playground['racks']}
    assert not unknown_centers & playground_centers
    assert manifest['arena']['x_max'] < playground['arena_size']['x_max']
