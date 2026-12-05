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

"""Headless Raspberry Pi 4B bringup + SLAM/Nav2 navigation launch for GRAB-ROBOT."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Generate launch description combining hardware bringup with SLAM or Nav2."""
    bringup_share = FindPackageShare('grab_bringup')
    nav_share = FindPackageShare('grab_navigation')

    default_map = PathJoinSubstitution([nav_share, 'maps', 'slam_generated_map.yaml'])

    mode = LaunchConfiguration('mode')
    use_mock_hardware = LaunchConfiguration('use_mock_hardware')
    serial_port = LaunchConfiguration('serial_port')
    baud_rate = LaunchConfiguration('baud_rate')
    lidar_port = LaunchConfiguration('lidar_port')
    use_lidar = LaunchConfiguration('use_lidar')
    use_camera = LaunchConfiguration('use_camera')
    use_qr_decoder = LaunchConfiguration('use_qr_decoder')
    use_mission_manager = LaunchConfiguration('use_mission_manager')
    dry_run_mode = LaunchConfiguration('dry_run_mode')
    require_qr_verification = LaunchConfiguration('require_qr_verification')
    rviz = LaunchConfiguration('rviz')
    map_yaml = LaunchConfiguration('map')

    hardware_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([bringup_share, 'launch', 'robot_bringup.launch.py'])
        ),
        launch_arguments={
            'use_mock_hardware': use_mock_hardware,
            'serial_port': serial_port,
            'baud_rate': baud_rate,
            'lidar_port': lidar_port,
            'use_lidar': use_lidar,
            'use_camera': use_camera,
            'use_qr_decoder': use_qr_decoder,
            'use_mission_manager': use_mission_manager,
            'dry_run_mode': dry_run_mode,
            'require_qr_verification': require_qr_verification,
        }.items(),
    )

    slam_navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([nav_share, 'launch', 'slam_navigation.launch.py'])
        ),
        launch_arguments={
            'use_sim_time': 'false',
            'rviz': rviz,
            'use_camera': use_camera,
        }.items(),
        condition=IfCondition(
            PythonExpression(["'", mode, "'.strip().lower() == 'slam'"])
        ),
    )

    localization_navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([nav_share, 'launch', 'navigation.launch.py'])
        ),
        launch_arguments={
            'use_sim_time': 'false',
            'rviz': rviz,
            'map': map_yaml,
        }.items(),
        condition=IfCondition(
            PythonExpression(["'", mode, "'.strip().lower() == 'nav'"])
        ),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'mode',
            default_value='slam',
            description='Navigation mode: "slam" for slam_navigation or "nav" for AMCL Nav2.',
        ),
        DeclareLaunchArgument(
            'use_mock_hardware',
            default_value='false',
            description='Use simulated mock wheel integration instead of ESP32 serial.',
        ),
        DeclareLaunchArgument(
            'serial_port',
            default_value='/dev/grab_esp32',
            description='ESP32 serial device path.',
        ),
        DeclareLaunchArgument(
            'baud_rate',
            default_value='115200',
            description='ESP32 serial baud rate.',
        ),
        DeclareLaunchArgument(
            'lidar_port',
            default_value='/dev/grab_lidar',
            description='RPLiDAR A1M8 serial device path.',
        ),
        DeclareLaunchArgument(
            'use_lidar',
            default_value='true',
            description='Launch rplidar_ros driver node.',
        ),
        DeclareLaunchArgument(
            'use_camera',
            default_value='false',
            description='Launch camera_ros Pi Camera V2 driver node.',
        ),
        DeclareLaunchArgument(
            'use_qr_decoder',
            default_value=LaunchConfiguration('use_camera'),
            description='Launch grab_perception qr_decoder_node (defaults to use_camera).',
        ),
        DeclareLaunchArgument(
            'use_mission_manager',
            default_value='true',
            description='Launch grab_mission_manager autonomous mission state machine.',
        ),
        DeclareLaunchArgument(
            'dry_run_mode',
            default_value='false',
            description='Run mission_manager_node without live Nav2/Gazebo actions.',
        ),
        DeclareLaunchArgument(
            'require_qr_verification',
            default_value='true',
            description='Require valid /grab/qr_detection during DETECT_AND_VERIFY.',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='false',
            description='Launch RViz2 (disabled by default for headless Pi 4B).',
        ),
        DeclareLaunchArgument(
            'map',
            default_value=default_map,
            description='Map YAML path when mode:=nav.',
        ),
        hardware_bringup,
        slam_navigation,
        localization_navigation,
    ])
