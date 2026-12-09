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

"""Tests for grab_navigation SLAM, Nav2, warehouse map, launch, and RViz assets."""

import ast
import importlib.util
import json
import math
import os
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, TimerAction
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml
import yaml


EXPECTED_FOOTPRINT = '[[0.260, 0.140], [0.260, -0.140], [-0.160, -0.140], [-0.160, 0.140]]'


def test_required_assets_exist() -> None:
    """Verify all navigation config, map, RViz, script, and launch files exist."""
    pkg_share = get_package_share_directory('grab_navigation')
    expected_paths = [
        os.path.join(pkg_share, 'behavior_trees', 'navigate_90deg_dynamic_avoidance.xml'),
        os.path.join(pkg_share, 'config', 'slam_params.yaml'),
        os.path.join(pkg_share, 'config', 'nav2_params.yaml'),
        os.path.join(pkg_share, 'config', 'manhattan_90deg_lattice.json'),
        os.path.join(pkg_share, 'maps', 'warehouse_map.yaml'),
        os.path.join(pkg_share, 'maps', 'warehouse_map.pgm'),
        os.path.join(pkg_share, 'maps', 'slam_generated_map.yaml'),
        os.path.join(pkg_share, 'maps', 'slam_generated_map_keepout.yaml'),
        os.path.join(pkg_share, 'maps', 'slam_generated_map_keepout.pgm'),
        os.path.join(pkg_share, 'scripts', 'generate_keepout_mask.py'),
        os.path.join(pkg_share, 'maps', 'warehouse_playground_map.yaml'),
        os.path.join(pkg_share, 'maps', 'warehouse_playground_map.pgm'),
        os.path.join(pkg_share, 'rviz', 'nav2.rviz'),
        os.path.join(pkg_share, 'launch', 'localization.launch.py'),
        os.path.join(pkg_share, 'launch', 'mapping.launch.py'),
        os.path.join(pkg_share, 'launch', 'navigation.launch.py'),
        os.path.join(pkg_share, 'launch', 'slam_navigation.launch.py'),
        os.path.join(pkg_share, 'scripts', 'save_slam_map.sh'),
    ]
    for path in expected_paths:
        assert os.path.isfile(path), f'Missing navigation asset: {path}'


def test_slam_params_yaml() -> None:
    """Verify slam_toolbox online async parameters match GRAB frame and LiDAR contracts."""
    pkg_share = get_package_share_directory('grab_navigation')
    with open(os.path.join(pkg_share, 'config', 'slam_params.yaml'), 'r') as f:
        data = yaml.safe_load(f)

    params = data['slam_toolbox']['ros__parameters']
    assert params['odom_frame'] == 'odom'
    assert params['map_frame'] == 'map'
    assert params['base_frame'] == 'base_footprint'
    assert params['scan_topic'] == '/scan'
    assert params['mode'] == 'mapping'
    assert params['use_map_saver'] is True
    assert abs(params['resolution'] - 0.05) < 1e-6
    assert abs(params['min_laser_range'] - 0.25) < 1e-6
    assert abs(params['max_laser_range'] - 6.0) < 1e-6
    assert abs(params['minimum_travel_distance'] - 0.15) < 1e-6
    assert abs(params['minimum_travel_heading'] - 0.15) < 1e-6
    assert abs(params['transform_publish_period'] - 0.02) < 1e-6
    assert abs(params['map_update_interval'] - 1.0) < 1e-6


def test_nav2_params_yaml() -> None:
    """Verify Nav2 parameters use base_footprint, CAD footprint, and dynamic SLAM costmap."""
    pkg_share = get_package_share_directory('grab_navigation')
    with open(os.path.join(pkg_share, 'config', 'nav2_params.yaml'), 'r') as f:
        data = yaml.safe_load(f)

    amcl = data['amcl']['ros__parameters']
    assert amcl['base_frame_id'] == 'base_footprint'
    assert amcl['odom_frame_id'] == 'odom'
    assert amcl['global_frame_id'] == 'map'
    assert abs(amcl['laser_max_range'] - 6.0) < 1e-6
    assert amcl['set_initial_pose'] is True
    assert amcl['initial_pose']['x'] == 0.0
    assert amcl['initial_pose']['y'] == 0.0
    assert amcl['initial_pose']['yaw'] == 0.0
    assert abs((amcl['z_hit'] + amcl['z_short'] + amcl['z_max'] + amcl['z_rand']) - 1.0) < 1e-6
    assert amcl['recovery_alpha_slow'] > 0.0
    assert amcl['recovery_alpha_fast'] > 0.0

    assert data['bt_navigator']['ros__parameters']['robot_base_frame'] == 'base_footprint'
    assert data['behavior_server']['ros__parameters']['robot_base_frame'] == 'base_footprint'
    cm = data['collision_monitor']['ros__parameters']
    assert cm['enabled'] is True
    assert cm['cmd_vel_in_topic'] == 'cmd_vel_smoothed'
    assert cm['cmd_vel_out_topic'] == 'cmd_vel'
    assert cm['base_frame_id'] == 'base_footprint'
    assert cm['scan']['enabled'] is True
    assert 'scan' in cm['observation_sources']
    assert 'semantic_obstacles' in cm['observation_sources']
    assert cm['semantic_obstacles']['type'] == 'pointcloud'
    assert cm['semantic_obstacles']['topic'] == '/semantic_obstacles'
    assert cm['semantic_obstacles']['enabled'] is True
    assert 'PolygonStop' in cm['polygons']
    assert 'PolygonSlowdown' in cm['polygons']
    assert 'FootprintApproach' in cm['polygons']
    assert cm['PolygonStop']['action_type'] == 'stop'
    assert cm['PolygonStop']['min_points'] == 3
    assert cm['PolygonStop']['visualize'] is True
    assert cm['PolygonStop']['enabled'] is True
    stop_pts = ast.literal_eval(cm['PolygonStop']['points'])
    assert len(stop_pts) >= 4
    assert abs(max(p[0] for p in stop_pts) - 0.38) < 1e-6
    assert cm['PolygonSlowdown']['action_type'] == 'slowdown'
    assert abs(cm['PolygonSlowdown']['slowdown_ratio'] - 0.4) < 1e-6
    assert cm['PolygonSlowdown']['min_points'] == 3
    assert cm['PolygonSlowdown']['visualize'] is True
    assert cm['PolygonSlowdown']['enabled'] is True
    slow_pts = ast.literal_eval(cm['PolygonSlowdown']['points'])
    assert len(slow_pts) >= 4
    assert abs(max(p[0] for p in slow_pts) - 0.75) < 1e-6
    assert max(p[0] for p in slow_pts) > max(p[0] for p in stop_pts)
    assert cm['FootprintApproach']['min_points'] == 3
    assert cm['FootprintApproach']['visualize'] is True

    bt_path = os.path.join(pkg_share, 'behavior_trees', 'navigate_90deg_dynamic_avoidance.xml')
    bt_root = ET.parse(bt_path).getroot()
    rate_ctrl = bt_root.find(".//RateController[@name='RateControllerComputePathToPose']")
    assert rate_ctrl is not None
    assert abs(float(rate_ctrl.attrib['hz']) - 1.0) < 1e-6
    validate_path = rate_ctrl.find('.//ValidatePath')
    assert validate_path is not None
    assert validate_path.attrib.get('max_cost') == '254'

    stamped_servers = [
        'controller_server',
        'behavior_server',
        'velocity_smoother',
        'collision_monitor',
    ]
    for server in stamped_servers:
        assert data[server]['ros__parameters']['enable_stamped_cmd_vel'] is True

    cs = data['controller_server']['ros__parameters']
    assert cs['PathHandler']['enforce_path_rotation'] is False
    assert cs['PathHandler']['inversion_yaw_tolerance'] >= 3.14
    assert cs['PathHandler']['inversion_xy_tolerance'] <= 0.05
    assert abs(cs['PathHandler']['prune_distance'] - 1.5) < 1e-6
    follow_path = cs['FollowPath']
    assert (
        follow_path['plugin']
        == 'nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController'
    )
    assert follow_path['desired_linear_vel'] == 0.35
    assert follow_path['use_collision_detection'] is True
    assert follow_path['use_rotate_to_heading'] is True
    assert follow_path['allow_reversing'] is False
    assert follow_path['use_cost_regulated_linear_velocity_scaling'] is True

    ps = data['planner_server']['ros__parameters']
    assert ps['GridBased']['plugin'] == 'nav2_smac_planner::SmacPlannerLattice'
    assert ps['GridBased']['allow_unknown'] is True
    assert ps['GridBased']['smooth_path'] is True
    assert ps['GridBased']['rotation_penalty'] >= 2.0
    assert abs(ps['GridBased']['tolerance'] - 0.10) < 1e-6

    lattice_path = os.path.join(pkg_share, 'config', 'manhattan_90deg_lattice.json')
    assert os.path.isfile(lattice_path)
    with open(lattice_path, 'r') as f:
        lattice = json.load(f)
    meta = lattice['lattice_metadata']
    assert meta['motion_model'] == 'diff'
    assert meta['num_of_headings'] == 4
    expected_headings = [0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0]
    assert len(meta['heading_angles']) == 4
    for actual, expected in zip(meta['heading_angles'], expected_headings):
        assert abs(actual - expected) < 1e-9
    assert meta['number_of_trajectories'] == len(lattice['primitives'])
    assert len(lattice['primitives']) >= 4
    start_indices = [p['start_angle_index'] for p in lattice['primitives']]
    assert start_indices == sorted(start_indices)
    assert set(start_indices) == {0, 1, 2, 3}

    local_cm = data['local_costmap']['local_costmap']['ros__parameters']
    global_cm = data['global_costmap']['global_costmap']['ros__parameters']
    assert local_cm['robot_base_frame'] == 'base_footprint'
    assert global_cm['robot_base_frame'] == 'base_footprint'
    assert local_cm['footprint'] == EXPECTED_FOOTPRINT
    assert global_cm['footprint'] == EXPECTED_FOOTPRINT
    assert 'filters' not in local_cm or not local_cm.get('filters')
    assert global_cm['keepout_filter']['enabled'] is True
    assert local_cm['inflation_layer']['inflation_radius'] >= 0.45
    assert abs(global_cm['inflation_layer']['inflation_radius'] - 0.35) < 1e-6
    assert global_cm['rolling_window'] is False
    assert global_cm['track_unknown_space'] is True
    assert local_cm['update_frequency'] >= 10.0
    local_obs = local_cm['obstacle_layer']
    global_obs = global_cm['obstacle_layer']
    assert local_obs['footprint_clearing_enabled'] is True
    assert global_obs['footprint_clearing_enabled'] is True
    assert local_obs['scan']['inf_is_valid'] is True
    assert global_obs['scan']['inf_is_valid'] is True
    assert abs(local_obs['scan']['raytrace_max_range'] - 6.0) < 1e-6
    assert abs(global_obs['scan']['raytrace_max_range'] - 6.0) < 1e-6
    assert abs(local_obs['scan']['raytrace_min_range']) < 1e-6
    assert abs(global_obs['scan']['raytrace_min_range']) < 1e-6
    assert abs(local_obs['scan']['observation_persistence']) < 1e-6
    assert abs(global_obs['scan']['observation_persistence']) < 1e-6
    local_sources = local_obs['observation_sources'].split()
    assert local_obs['scan']['topic'] == '/scan'
    assert 'dynamic_obstacles' in local_sources
    dyn = local_obs['dynamic_obstacles']
    assert dyn['topic'] == '/dynamic_obstacles'
    assert dyn['data_type'] == 'PointCloud2'
    assert dyn['marking'] is True
    assert dyn['clearing'] is False
    assert abs(dyn['observation_persistence'] - 0.35) < 1e-6
    assert abs(dyn['obstacle_max_range'] - 5.5) < 1e-6

    global_sources = global_obs['observation_sources'].split()
    assert global_obs['scan']['topic'] == '/scan_static'
    assert 'dynamic_obstacles' not in global_sources
    assert global_cm['static_layer']['map_topic'] == '/map'
    assert global_cm['static_layer']['subscribe_to_updates'] is True
    assert global_cm['static_layer']['map_subscribe_transient_local'] is True


def test_slam_navigation_launch_contract() -> None:
    """Verify slam_navigation.launch.py combines SLAM Toolbox + Nav2 without AMCL/map_server."""
    pkg_share = get_package_share_directory('grab_navigation')
    launch_path = os.path.join(pkg_share, 'launch', 'slam_navigation.launch.py')
    with open(launch_path, 'r') as f:
        source = f.read()

    tree = ast.parse(source, filename=launch_path)
    string_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }

    assert 'async_slam_toolbox_node' in string_literals
    assert 'dynamic_obstacle_tracker_node' in string_literals
    assert 'use_dynamic_tracker' in string_literals
    assert 'frontier_explorer_node' in string_literals
    assert 'auto_explore' in string_literals
    assert 'lifecycle_manager_navigation' in string_literals
    assert 'controller_server' in string_literals
    assert 'planner_server' in string_literals
    assert 'bt_navigator' in string_literals
    assert 'map_server' not in string_literals
    assert 'amcl' not in string_literals
    assert 'nav2_map_server' not in string_literals
    assert 'nav2_amcl' not in string_literals


def test_warehouse_map_and_launch_files() -> None:
    """Verify warehouse_map.yaml, warehouse_map.pgm dimensions, RViz, and launch syntax."""
    pkg_share = get_package_share_directory('grab_navigation')
    map_yaml_path = os.path.join(pkg_share, 'maps', 'warehouse_map.yaml')
    with open(map_yaml_path, 'r') as f:
        map_meta = yaml.safe_load(f)

    assert map_meta['image'] == 'warehouse_map.pgm'
    assert abs(map_meta['resolution'] - 0.05) < 1e-6
    assert map_meta['origin'] == [-3.5, -3.5, 0.0]

    pgm_path = os.path.join(pkg_share, 'maps', 'warehouse_map.pgm')
    with open(pgm_path, 'rb') as f:
        magic = f.readline().strip()
        dims = f.readline().strip().split()
        maxval = int(f.readline().strip())
        payload = f.read()

    assert magic == b'P5'
    assert [int(d) for d in dims] == [140, 140]
    assert maxval == 255
    assert len(payload) == 140 * 140
    assert 0 in payload
    assert 254 in payload

    with open(os.path.join(pkg_share, 'rviz', 'nav2.rviz'), 'r') as f:
        rviz_cfg = yaml.safe_load(f)
    assert rviz_cfg['Visualization Manager']['Global Options']['Fixed Frame'] == 'map'
    displays = {d['Name']: d for d in rviz_cfg['Visualization Manager']['Displays']}
    assert 'Keepout Mask' in displays
    assert displays['Keepout Mask']['Topic']['Value'] == '/keepout_filter_mask'
    assert displays['Keepout Mask']['Topic']['Durability Policy'] == 'Transient Local'
    assert 'Dynamic Obstacles' in displays
    assert displays['Dynamic Obstacles']['Topic']['Value'] == '/dynamic_obstacles/markers'
    assert 'Dynamic Obstacle Cloud' in displays
    assert displays['Dynamic Obstacle Cloud']['Topic']['Value'] == '/dynamic_obstacles'
    assert 'Collision Slowdown Zone' in displays
    assert displays['Collision Slowdown Zone']['Topic']['Value'] == '/polygon_slowdown'
    assert 'Collision Stop Zone' in displays
    assert displays['Collision Stop Zone']['Topic']['Value'] == '/polygon_stop'

    for launch_name in ['mapping.launch.py', 'navigation.launch.py', 'slam_navigation.launch.py']:
        launch_path = os.path.join(pkg_share, 'launch', launch_name)
        with open(launch_path, 'r') as f:
            ast.parse(f.read(), filename=launch_path)


def _read_pgm(path: str) -> tuple:
    """Return (width, height, payload) of a binary P5 PGM."""
    with open(path, 'rb') as f:
        assert f.readline().strip() == b'P5'
        line = f.readline()
        while line.startswith(b'#'):
            line = f.readline()
        width, height = (int(v) for v in line.split())
        assert int(f.readline().strip()) == 255
        return width, height, f.read()


def _mask_pixel(mask_meta: dict, width: int, height: int, payload: bytes,
                map_x: float, map_y: float) -> int:
    """Return the mask pixel value at a map frame position."""
    res = mask_meta['resolution']
    col = int((map_x - mask_meta['origin'][0]) / res)
    row = height - 1 - int((map_y - mask_meta['origin'][1]) / res)
    assert 0 <= col < width and 0 <= row < height
    return payload[row * width + col]


def test_keepout_filter_params() -> None:
    """Verify KeepoutFilter is wired into global_costmap with its mask and info servers."""
    pkg_share = get_package_share_directory('grab_navigation')
    with open(os.path.join(pkg_share, 'config', 'nav2_params.yaml'), 'r') as f:
        data = yaml.safe_load(f)

    local_cm = data['local_costmap']['local_costmap']['ros__parameters']
    global_cm = data['global_costmap']['global_costmap']['ros__parameters']
    assert 'filters' not in local_cm or not local_cm.get('filters')
    assert 'keepout_filter' not in local_cm
    assert local_cm['footprint'] == EXPECTED_FOOTPRINT

    assert global_cm['filters'] == ['keepout_filter']
    assert global_cm['keepout_filter']['plugin'] == 'nav2_costmap_2d::KeepoutFilter'
    assert global_cm['keepout_filter']['filter_info_topic'] == 'keepout_costmap_filter_info'
    assert global_cm['keepout_filter']['override_lethal_cost'] is True
    assert global_cm['footprint'] == EXPECTED_FOOTPRINT

    mask_server = data['keepout_filter_mask_server']['ros__parameters']
    assert mask_server['topic_name'] == 'keepout_filter_mask'
    info = data['keepout_costmap_filter_info_server']['ros__parameters']
    assert info['type'] == 0
    assert info['base'] == 0.0
    assert info['multiplier'] == 1.0
    assert info['mask_topic'] == 'keepout_filter_mask'
    assert info['filter_info_topic'] == 'keepout_costmap_filter_info'


def test_keepout_mask_matches_slam_map_grid() -> None:
    """Verify the keepout mask shares resolution, origin, and size with the SLAM map."""
    pkg_share = get_package_share_directory('grab_navigation')
    maps = os.path.join(pkg_share, 'maps')
    with open(os.path.join(maps, 'slam_generated_map.yaml'), 'r') as f:
        slam_meta = yaml.safe_load(f)
    with open(os.path.join(maps, 'slam_generated_map_keepout.yaml'), 'r') as f:
        mask_meta = yaml.safe_load(f)

    assert mask_meta['image'] == 'slam_generated_map_keepout.pgm'
    assert mask_meta['mode'] == 'trinary'
    assert mask_meta['resolution'] == slam_meta['resolution']
    assert mask_meta['origin'] == slam_meta['origin']

    slam_w, slam_h, _ = _read_pgm(os.path.join(maps, slam_meta['image']))
    width, height, payload = _read_pgm(os.path.join(maps, mask_meta['image']))
    assert (width, height) == (slam_w, slam_h)
    assert len(payload) == width * height
    assert 0 in payload
    assert 254 in payload
    assert set(payload) <= {0, 254}


def test_keepout_mask_known_cells() -> None:
    """Verify rack and prop footprints are keepout while aisles and zones stay free."""
    pkg_share = get_package_share_directory('grab_navigation')
    maps = os.path.join(pkg_share, 'maps')
    with open(os.path.join(maps, 'slam_generated_map_keepout.yaml'), 'r') as f:
        mask_meta = yaml.safe_load(f)
    width, height, payload = _read_pgm(os.path.join(maps, 'slam_generated_map_keepout.pgm'))

    def at(world_x: float, world_y: float) -> int:
        return _mask_pixel(mask_meta, width, height, payload, world_x + 4.5, world_y)

    assert at(-1.8, 1.2) == 0, 'rack_c_north_w center'
    assert at(1.8, -1.2) == 0, 'rack_c_south_e center'
    assert at(-1.8, 1.2 - 0.225 - 0.18) == 0, 'inside 0.20 m rack inflation'
    assert at(-1.8, -1.475) == 0, 'back-to-back rack gap merged into keepout'
    assert at(5.4, 1.6) == 0, 'staging_pallet_2'
    assert at(5.2, -3.2) == 0, 'safety_cone_1'
    assert at(-6.25, 0.0) == 0, 'charging_dock'
    assert at(-1.8, 0.425) == 254, 'rack_c_north_w dock_pose'
    assert at(-1.8, 0.736) == 254, 'rack_c_north_w final grasp standoff'
    assert at(-1.8, 2.925) == 254, 'north aisle centerline'
    assert at(1.8, 2.925) == 254, 'north aisle east centerline'
    assert at(-1.8, -2.925) == 254, 'south aisle centerline'
    assert at(1.8, -2.925) == 254, 'south aisle east centerline'
    assert at(0.0, 0.0) == 254, 'center cross-aisle origin'
    assert at(0.0, 1.5) == 254, 'center cross-aisle north'
    assert at(0.0, -1.5) == 254, 'center cross-aisle south'
    assert at(-4.5, 0.0) == 254, 'robot spawn and home zone'
    assert at(4.8, 0.0) == 254, 'dispatch zone'
    assert at(-1.8, 0.0) == 254, 'center aisle between racks'


def test_navigation_launch_keepout_defaults() -> None:
    """Verify navigation.launch.py defaults to the SLAM map with keepout enabled."""
    pkg_share = get_package_share_directory('grab_navigation')
    launch_path = os.path.join(pkg_share, 'launch', 'navigation.launch.py')
    with open(launch_path, 'r') as f:
        tree = ast.parse(f.read(), filename=launch_path)

    defaults = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, 'id', '') == 'DeclareLaunchArgument'
                and isinstance(node.args[0], ast.Constant)):
            for kw in node.keywords:
                if kw.arg == 'default_value' and isinstance(kw.value, ast.Constant):
                    defaults[node.args[0].value] = kw.value.value
    assert defaults['use_keepout'] == 'true'
    assert defaults['use_lidar_rack_detector'] == 'true'
    assert defaults['initial_pose_x'] == '0.0'
    assert defaults['initial_pose_y'] == '0.0'
    assert defaults['initial_pose_yaw'] == '0.0'

    string_literals = {
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert 'slam_generated_map.yaml' in string_literals
    assert 'slam_generated_map_keepout.yaml' in string_literals
    assert 'keepout_filter_mask_server' in string_literals
    assert 'costmap_filter_info_server' in string_literals
    assert 'lifecycle_manager_costmap_filters' in string_literals
    assert 'semantic_keepout_mapper_node' in string_literals
    assert 'rack_aligner_node' in string_literals


def _eval_launch_rewritten_yaml(launch_path: str, overrides: dict) -> tuple:
    """Load a launch file, evaluate its RewrittenYaml, and return (data, nodes)."""
    spec = importlib.util.spec_from_file_location('_grab_nav_launch_test', launch_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()

    context = LaunchContext()
    context.launch_configurations.update(overrides)
    rewritten = None
    nodes = {}
    for entity in ld.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
        elif isinstance(entity, Node):
            params = getattr(entity, '_Node__parameters', None) or []
            node_name = getattr(entity, '_Node__node_name', None)
            if isinstance(node_name, str) and node_name:
                nodes[node_name] = params
            elif node_name:
                nodes[''.join(sub.perform(context) for sub in node_name)] = params
            if rewritten is None:
                for param in params:
                    if isinstance(param, ParameterFile):
                        for sub in param.param_file:
                            if isinstance(sub, RewrittenYaml):
                                rewritten = sub
                                break

    assert rewritten is not None, f'No RewrittenYaml found in {launch_path}'
    out_path = rewritten.perform(context)
    try:
        with open(out_path, 'r') as f:
            return yaml.safe_load(f), nodes
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


def test_rewritten_yaml_overrides() -> None:
    """Verify RewrittenYaml writes typed absolute overrides for navigation and SLAM launches."""
    pkg_share = get_package_share_directory('grab_navigation')
    nav_launch = os.path.join(pkg_share, 'launch', 'navigation.launch.py')
    slam_launch = os.path.join(pkg_share, 'launch', 'slam_navigation.launch.py')
    expected_map = os.path.join(pkg_share, 'maps', 'slam_generated_map.yaml')
    expected_mask = os.path.join(pkg_share, 'maps', 'slam_generated_map_keepout.yaml')
    expected_lattice = os.path.join(pkg_share, 'config', 'manhattan_90deg_lattice.json')
    expected_bt = os.path.join(
        pkg_share, 'behavior_trees', 'navigate_90deg_dynamic_avoidance.xml'
    )
    legacy_map = os.path.join(pkg_share, 'maps', 'warehouse_playground_map.yaml')

    default_data, nav_nodes = _eval_launch_rewritten_yaml(nav_launch, {})
    for node_name in ('map_server', 'amcl', 'keepout_filter_mask_server'):
        assert len(nav_nodes[node_name]) == 1
        assert isinstance(nav_nodes[node_name][0], ParameterFile)

    lattice_file = (
        default_data['planner_server']['ros__parameters']['GridBased']['lattice_filepath']
    )
    assert isinstance(lattice_file, str) and lattice_file == expected_lattice
    bt_file = default_data['bt_navigator']['ros__parameters']['default_nav_to_pose_bt_xml']
    assert isinstance(bt_file, str) and bt_file == expected_bt

    amcl_pose = default_data['amcl']['ros__parameters']['initial_pose']
    assert isinstance(amcl_pose['x'], float) and amcl_pose['x'] == 0.0
    assert isinstance(amcl_pose['y'], float) and amcl_pose['y'] == 0.0
    assert isinstance(amcl_pose['yaw'], float) and amcl_pose['yaw'] == 0.0

    map_yaml = default_data['map_server']['ros__parameters']['yaml_filename']
    mask_yaml = default_data['keepout_filter_mask_server']['ros__parameters']['yaml_filename']
    assert isinstance(map_yaml, str) and map_yaml == expected_map
    assert isinstance(mask_yaml, str) and mask_yaml == expected_mask

    global_en = (
        default_data['global_costmap']['global_costmap']['ros__parameters']
        ['keepout_filter']['enabled']
    )
    assert isinstance(global_en, bool) and global_en is True

    legacy_data, _ = _eval_launch_rewritten_yaml(
        nav_launch,
        {
            'map': legacy_map,
            'initial_pose_x': '-4.5',
            'initial_pose_y': '0.25',
            'initial_pose_yaw': '1.57',
            'use_keepout': 'false',
        },
    )
    legacy_pose = legacy_data['amcl']['ros__parameters']['initial_pose']
    assert isinstance(legacy_pose['x'], float) and legacy_pose['x'] == -4.5
    assert isinstance(legacy_pose['y'], float) and legacy_pose['y'] == 0.25
    assert isinstance(legacy_pose['yaw'], float) and abs(legacy_pose['yaw'] - 1.57) < 1e-6
    legacy_map_yaml = legacy_data['map_server']['ros__parameters']['yaml_filename']
    assert isinstance(legacy_map_yaml, str) and legacy_map_yaml == legacy_map
    legacy_global_en = (
        legacy_data['global_costmap']['global_costmap']['ros__parameters']
        ['keepout_filter']['enabled']
    )
    assert isinstance(legacy_global_en, bool) and legacy_global_en is False

    slam_data, _ = _eval_launch_rewritten_yaml(slam_launch, {})
    slam_global_en = (
        slam_data['global_costmap']['global_costmap']['ros__parameters']
        ['keepout_filter']['enabled']
    )
    assert isinstance(slam_global_en, bool) and slam_global_en is False
    slam_bt_file = slam_data['bt_navigator']['ros__parameters']['default_nav_to_pose_bt_xml']
    assert isinstance(slam_bt_file, str) and slam_bt_file == expected_bt


def test_navigation_launch_staggered_lifecycle_managers() -> None:
    """Verify lifecycle managers start in staggered TimerActions after managed nodes."""
    pkg_share = get_package_share_directory('grab_navigation')
    launch_path = os.path.join(pkg_share, 'launch', 'navigation.launch.py')
    spec = importlib.util.spec_from_file_location('_grab_nav_stagger_test', launch_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()

    periods = {}
    for entity in ld.entities:
        if isinstance(entity, TimerAction):
            for action in entity.actions:
                if isinstance(action, Node):
                    name = getattr(action, '_Node__node_name', None)
                    if isinstance(name, str):
                        periods[name] = entity.period

    assert periods['lifecycle_manager_localization'] > 0.0
    assert periods['lifecycle_manager_costmap_filters'] > periods['lifecycle_manager_localization']
    assert periods['lifecycle_manager_navigation'] > periods['lifecycle_manager_costmap_filters']


def test_localization_launch_structure() -> None:
    """Verify localization.launch.py declares required args and starts only localization nodes."""
    pkg_share = get_package_share_directory('grab_navigation')
    launch_path = os.path.join(pkg_share, 'launch', 'localization.launch.py')
    spec = importlib.util.spec_from_file_location('_grab_loc_launch_test', launch_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()

    declared_args = set()
    node_names = set()
    timer_nodes = {}
    for entity in ld.entities:
        if isinstance(entity, DeclareLaunchArgument):
            declared_args.add(entity.name)
        elif isinstance(entity, Node):
            name = getattr(entity, '_Node__node_name', None)
            if isinstance(name, str) and name:
                node_names.add(name)
        elif isinstance(entity, TimerAction):
            for action in entity.actions:
                if isinstance(action, Node):
                    name = getattr(action, '_Node__node_name', None)
                    if isinstance(name, str) and name:
                        timer_nodes[name] = entity.period

    for arg in (
        'map',
        'params_file',
        'initial_pose_x',
        'initial_pose_y',
        'initial_pose_yaw',
        'rviz',
    ):
        assert arg in declared_args

    assert 'map_server' in node_names
    assert 'amcl' in node_names
    assert 'lifecycle_manager_localization' in timer_nodes
    assert timer_nodes['lifecycle_manager_localization'] > 0.0
    assert 'planner_server' not in node_names
    assert 'controller_server' not in node_names
    assert 'planner_server' not in timer_nodes
    assert 'controller_server' not in timer_nodes
