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

"""Real-robot hardware bringup launch for GRAB-ROBOT."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Generate launch description for ros2_control, sensors, and health monitor."""
    bringup_share = FindPackageShare('grab_bringup')
    desc_share = FindPackageShare('grab_same_bom_description')
    manip_share = FindPackageShare('grab_manipulation')

    xacro_file = PathJoinSubstitution([desc_share, 'urdf', 'grab_same_bom.urdf.xacro'])
    controllers_file = PathJoinSubstitution([bringup_share, 'config', 'real_controllers.yaml'])
    hardware_params_file = PathJoinSubstitution([bringup_share, 'config', 'hardware_params.yaml'])
    manip_params_file = PathJoinSubstitution([manip_share, 'config', 'manipulation_params.yaml'])

    use_mock_hardware = LaunchConfiguration('use_mock_hardware')
    serial_port = LaunchConfiguration('serial_port')
    baud_rate = LaunchConfiguration('baud_rate')
    lidar_port = LaunchConfiguration('lidar_port')
    use_lidar = LaunchConfiguration('use_lidar')
    use_camera = LaunchConfiguration('use_camera')
    use_qr_decoder = LaunchConfiguration('use_qr_decoder')
    enable_manipulation = LaunchConfiguration('enable_manipulation')
    use_mission_manager = LaunchConfiguration('use_mission_manager')
    dry_run_mode = LaunchConfiguration('dry_run_mode')
    require_qr_verification = LaunchConfiguration('require_qr_verification')
    enable_imu = LaunchConfiguration('enable_imu')

    robot_description = ParameterValue(
        Command([
            FindExecutable(name='xacro'),
            ' ',
            xacro_file,
            ' use_sim:=false',
            ' use_mock_hardware:=',
            use_mock_hardware,
            ' serial_port:=',
            serial_port,
            ' baud_rate:=',
            baud_rate,
            ' enable_imu:=',
            enable_imu,
        ]),
        value_type=str,
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': False,
        }],
    )

    ros2_control_node = Node(
        package='controller_manager',
        executable='ros2_control_node',
        parameters=[controllers_file],
        remappings=[
            ('/diff_drive_controller/cmd_vel', '/cmd_vel'),
            ('/diff_drive_controller/odom', '/odom'),
        ],
        output='screen',
    )

    joint_state_broadcaster_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'joint_state_broadcaster',
            '--controller-manager', '/controller_manager',
            '--param-file', controllers_file,
            '--controller-manager-timeout', '30',
            '--switch-timeout', '20',
        ],
        output='screen',
    )

    diff_drive_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'diff_drive_controller',
            '--controller-manager', '/controller_manager',
            '--param-file', controllers_file,
            '--controller-ros-args', '-r ~/odom:=/odom -r ~/cmd_vel:=/cmd_vel',
            '--controller-manager-timeout', '30',
            '--switch-timeout', '20',
        ],
        output='screen',
    )

    manipulator_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'manipulator_controller',
            '--controller-manager', '/controller_manager',
            '--param-file', controllers_file,
            '--controller-manager-timeout', '30',
            '--switch-timeout', '20',
        ],
        output='screen',
    )

    spawn_motion_controllers = RegisterEventHandler(
        OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[diff_drive_spawner, manipulator_spawner],
        )
    )

    health_monitor_node = Node(
        package='grab_diagnostics',
        executable='health_monitor_node',
        name='health_monitor',
        output='screen',
        parameters=[
            hardware_params_file,
            {'require_scan': ParameterValue(use_lidar, value_type=bool)},
        ],
    )

    rplidar_node = Node(
        package='rplidar_ros',
        executable='rplidar_composition',
        name='rplidar_node',
        output='screen',
        parameters=[
            hardware_params_file,
            {'serial_port': lidar_port},
        ],
        condition=IfCondition(use_lidar),
    )

    camera_env = (
        {
            'LD_LIBRARY_PATH': (
                '/usr/local/lib/aarch64-linux-gnu:'
                + os.environ.get('LD_LIBRARY_PATH', '')
            ).rstrip(':')
        }
        if os.path.isdir('/usr/local/lib/aarch64-linux-gnu')
        else {}
    )

    camera_node = Node(
        package='camera_ros',
        executable='camera_node',
        name='camera',
        output='screen',
        parameters=[hardware_params_file],
        additional_env=camera_env,
        remappings=[
            ('~/image_raw', '/camera/image_raw'),
            ('~/camera_info', '/camera/camera_info'),
        ],
        condition=IfCondition(use_camera),
    )

    qr_decoder_node = Node(
        package='grab_perception',
        executable='qr_decoder_node',
        name='qr_decoder',
        output='screen',
        parameters=[hardware_params_file, {'use_sim_time': False}],
        condition=IfCondition(use_qr_decoder),
    )

    manipulation_skill_server_node = Node(
        package='grab_manipulation',
        executable='manipulation_skill_server',
        name='manipulation_skill_server',
        output='screen',
        parameters=[
            manip_params_file,
            {'use_sim_time': False},
        ],
        condition=IfCondition(enable_manipulation),
    )

    mission_manager_node = Node(
        package='grab_mission_manager',
        executable='mission_manager_node',
        name='mission_manager',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'dry_run_mode': ParameterValue(dry_run_mode, value_type=bool),
            'require_qr_verification': ParameterValue(
                require_qr_verification, value_type=bool
            ),
        }],
        condition=IfCondition(use_mission_manager),
    )

    return LaunchDescription([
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
            default_value='true',
            description='Launch camera_ros Pi Camera V2 driver node.',
        ),
        DeclareLaunchArgument(
            'use_qr_decoder',
            default_value=LaunchConfiguration('use_camera'),
            description='Launch grab_perception qr_decoder_node (defaults to use_camera).',
        ),
        DeclareLaunchArgument(
            'enable_manipulation',
            default_value='true',
            description='Launch grab_manipulation manipulation_skill_server node.',
        ),
        DeclareLaunchArgument(
            'use_mission_manager',
            default_value='false',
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
            'enable_imu',
            default_value='false',
            description='Include optional IMU link in URDF.',
        ),
        robot_state_publisher,
        ros2_control_node,
        joint_state_broadcaster_spawner,
        spawn_motion_controllers,
        health_monitor_node,
        rplidar_node,
        camera_node,
        qr_decoder_node,
        manipulation_skill_server_node,
        mission_manager_node,
    ])
