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

"""Tests for grab_bringup controller YAML, hardware params YAML, xacro, and launch files."""

import ast
import importlib.util
import os
import subprocess
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from grab_mission_manager.mission_state_machine import load_mission_config
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
import pytest
import yaml


def test_real_controllers_yaml() -> None:
    """Verify real_controllers.yaml matches same_bom kinematics and non-sim time."""
    pkg_share = get_package_share_directory('grab_bringup')
    cfg_path = os.path.join(pkg_share, 'config', 'real_controllers.yaml')
    with open(cfg_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    cm = data['controller_manager']['ros__parameters']
    assert cm['update_rate'] == 50
    assert cm['use_sim_time'] is False

    dd = data['diff_drive_controller']['ros__parameters']
    assert dd['left_wheel_names'] == ['left_wheel_joint']
    assert dd['right_wheel_names'] == ['right_wheel_joint']
    assert dd['wheel_separation'] == pytest.approx(0.2510)
    assert dd['wheel_radius'] == pytest.approx(0.0500)
    assert dd['odom_frame_id'] == 'odom'
    assert dd['base_frame_id'] == 'base_footprint'
    assert dd['enable_odom_tf'] is True
    assert dd['cmd_vel_timeout'] == pytest.approx(0.5)

    manip = data['manipulator_controller']['ros__parameters']
    assert manip['joints'] == [
        'mast_rotation_joint',
        'lift_joint',
        'suction_slide_joint',
    ]
    assert manip['command_interfaces'] == ['position']
    assert manip['state_interfaces'] == ['position', 'velocity']


def test_hardware_params_yaml() -> None:
    """Verify hardware_params.yaml configures RPLiDAR A1M8, Pi Camera V2, and diagnostics."""
    pkg_share = get_package_share_directory('grab_bringup')
    cfg_path = os.path.join(pkg_share, 'config', 'hardware_params.yaml')
    with open(cfg_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    lidar = data['rplidar_node']['ros__parameters']
    assert lidar['serial_port'] == '/dev/grab_lidar'
    assert lidar['serial_baudrate'] == 115200
    assert lidar['frame_id'] == 'laser_frame'
    assert lidar['angle_compensate'] is True
    assert lidar['scan_mode'] == 'Standard'

    cam = data['camera']['ros__parameters']
    assert cam['width'] == 1280
    assert cam['height'] == 720
    assert cam['frame_id'] == 'camera_optical_frame'

    diag = data['health_monitor']['ros__parameters']
    assert diag['use_sim_time'] is False
    assert diag['odom_timeout_sec'] == pytest.approx(2.0)
    assert diag['scan_timeout_sec'] == pytest.approx(2.0)
    assert diag['joint_states_timeout_sec'] == pytest.approx(2.0)


def test_xacro_expands_real_hardware_plugin_and_params() -> None:
    """Verify grab_same_bom.urdf.xacro expands with use_sim:=false and GrabSystemHardware."""
    desc_share = get_package_share_directory('grab_same_bom_description')
    xacro_path = os.path.join(desc_share, 'urdf', 'grab_same_bom.urdf.xacro')

    proc = subprocess.run(
        [
            'xacro',
            xacro_path,
            'use_sim:=false',
            'use_mock_hardware:=true',
            'serial_port:=/dev/ttyUSB9',
            'baud_rate:=115200',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    root = ET.fromstring(proc.stdout)

    hw_el = root.find('.//ros2_control/hardware')
    assert hw_el is not None
    plugin_el = hw_el.find('plugin')
    assert plugin_el is not None
    assert plugin_el.text == 'grab_hardware/GrabSystemHardware'

    params = {p.attrib['name']: p.text for p in hw_el.findall('param')}
    assert params['serial_port'] == '/dev/ttyUSB9'
    assert params['baud_rate'] == '115200'
    assert params['use_mock_hardware'].lower() == 'true'


def test_launch_files_syntax_and_declarations() -> None:
    """Verify robot_bringup, pi_navigation, and sim_full_mission launch files."""
    pkg_share = get_package_share_directory('grab_bringup')
    for fname in (
        'robot_bringup.launch.py',
        'pi_navigation.launch.py',
        'sim_full_mission.launch.py',
    ):
        path = os.path.join(pkg_share, 'launch', fname)
        assert os.path.isfile(path)
        with open(path, 'r', encoding='utf-8') as f:
            tree = ast.parse(f.read(), filename=path)
        string_literals = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        assert 'use_qr_decoder' in string_literals
        assert 'use_mission_manager' in string_literals
        assert 'qr_decoder_node' in string_literals or fname == 'pi_navigation.launch.py'
        assert 'mission_manager_node' in string_literals or fname == 'pi_navigation.launch.py'
        if fname != 'sim_full_mission.launch.py':
            assert 'use_mock_hardware' in string_literals
            assert 'serial_port' in string_literals
            assert 'use_lidar' in string_literals
            assert 'use_camera' in string_literals
        else:
            assert 'world_launch' in string_literals
            assert 'nav_mode' in string_literals
            assert 'sim.launch.py' in string_literals
            assert 'playground.launch.py' in string_literals
            assert 'navigation.launch.py' in string_literals
            assert 'slam_navigation.launch.py' in string_literals
            assert 'dynamic_obstacles' in string_literals


def _eval_declared_defaults(launch_path: str, overrides: dict[str, str]) -> dict[str, str]:
    spec = importlib.util.spec_from_file_location('_grab_bringup_launch_test', launch_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()
    ctx = LaunchContext()
    ctx.launch_configurations.update(overrides)
    for entity in ld.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(ctx)
    return dict(ctx.launch_configurations)


def test_bringup_qr_and_mission_defaults() -> None:
    """Verify use_qr_decoder follows use_camera and mission_manager defaults per launch."""
    pkg_share = get_package_share_directory('grab_bringup')
    robot_launch = os.path.join(pkg_share, 'launch', 'robot_bringup.launch.py')
    pi_nav_launch = os.path.join(pkg_share, 'launch', 'pi_navigation.launch.py')

    rb_default = _eval_declared_defaults(robot_launch, {})
    assert rb_default['use_camera'] == 'true'
    assert rb_default['use_qr_decoder'] == 'true'
    assert rb_default['enable_manipulation'] == 'true'
    assert rb_default['use_mission_manager'] == 'false'

    rb_no_cam = _eval_declared_defaults(robot_launch, {'use_camera': 'false'})
    assert rb_no_cam['use_qr_decoder'] == 'false'

    rb_override = _eval_declared_defaults(
        robot_launch, {'use_camera': 'false', 'use_qr_decoder': 'true'}
    )
    assert rb_override['use_qr_decoder'] == 'true'

    pi_default = _eval_declared_defaults(pi_nav_launch, {})
    assert pi_default['use_camera'] == 'false'
    assert pi_default['use_qr_decoder'] == 'false'
    assert pi_default['use_mission_manager'] == 'true'

    pi_with_cam = _eval_declared_defaults(pi_nav_launch, {'use_camera': 'true'})
    assert pi_with_cam['use_qr_decoder'] == 'true'

    sim_mission_launch = os.path.join(pkg_share, 'launch', 'sim_full_mission.launch.py')
    sim_default = _eval_declared_defaults(sim_mission_launch, {})
    assert sim_default['dynamic_obstacles'] == 'false'

    unknown_launch = os.path.join(pkg_share, 'launch', 'sim_unknown_mission.launch.py')
    assert os.path.isfile(unknown_launch)
    unknown_default = _eval_declared_defaults(unknown_launch, {})
    assert unknown_default['world'] == 'warehouse_unknown.sdf'
    assert unknown_default['world_name'] == 'warehouse_unknown'
    assert unknown_default['auto_explore'] == 'true'
    assert unknown_default['use_manipulation_skills'] == 'true'


def test_robot_bringup_declares_manipulation_skill_server() -> None:
    """Verify robot_bringup.launch.py launches manipulation_skill_server with params."""
    pkg_share = get_package_share_directory('grab_bringup')
    robot_launch = os.path.join(pkg_share, 'launch', 'robot_bringup.launch.py')
    with open(robot_launch, 'r', encoding='utf-8') as f:
        tree = ast.parse(f.read(), filename=robot_launch)
    string_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert 'grab_manipulation' in string_literals
    assert 'manipulation_skill_server' in string_literals
    assert 'manipulation_params.yaml' in string_literals
    assert 'enable_manipulation' in string_literals


def test_mission_waypoints_yaml_integration() -> None:
    """Verify grab_mission_manager mission_waypoints.yaml is installed and valid."""
    mission_share = get_package_share_directory('grab_mission_manager')
    waypoints_path = os.path.join(mission_share, 'config', 'mission_waypoints.yaml')
    assert os.path.isfile(waypoints_path)
    cfg = load_mission_config(waypoints_path)
    assert cfg.default_rack in cfg.racks
    assert cfg.max_retries >= 1
    assert 'stow' in cfg.manipulator_waypoints
