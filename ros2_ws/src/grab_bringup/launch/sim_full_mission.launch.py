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

"""Full Gazebo + Nav2/SLAM + RViz2 + QR decoder + mission manager simulation launch."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Generate launch description for full autonomous mission in Gazebo Sim."""
    sim_share = FindPackageShare('grab_simulation')
    nav_share = FindPackageShare('grab_navigation')
    mission_share = FindPackageShare('grab_mission_manager')

    default_map = PathJoinSubstitution([nav_share, 'maps', 'slam_generated_map.yaml'])
    default_keepout = PathJoinSubstitution(
        [nav_share, 'maps', 'slam_generated_map_keepout.yaml']
    )
    default_waypoints = PathJoinSubstitution(
        [mission_share, 'config', 'mission_waypoints.yaml']
    )

    world_launch = LaunchConfiguration('world_launch')
    robot_model = LaunchConfiguration('robot_model')
    nav_mode = LaunchConfiguration('nav_mode')
    headless = LaunchConfiguration('headless')
    rviz = LaunchConfiguration('rviz')
    enable_imu = LaunchConfiguration('enable_imu')
    dynamic_obstacles = LaunchConfiguration('dynamic_obstacles')
    map_yaml = LaunchConfiguration('map')
    keepout_mask = LaunchConfiguration('keepout_mask')
    use_keepout = LaunchConfiguration('use_keepout')
    initial_pose_x = LaunchConfiguration('initial_pose_x')
    initial_pose_y = LaunchConfiguration('initial_pose_y')
    initial_pose_yaw = LaunchConfiguration('initial_pose_yaw')
    use_qr_decoder = LaunchConfiguration('use_qr_decoder')
    use_mission_manager = LaunchConfiguration('use_mission_manager')
    dry_run_mode = LaunchConfiguration('dry_run_mode')
    require_qr_verification = LaunchConfiguration('require_qr_verification')
    waypoints_file = LaunchConfiguration('waypoints_file')

    sim_world = GroupAction(
        scoped=True,
        condition=IfCondition(
            PythonExpression(["'", world_launch, "'.strip().lower() == 'sim'"])
        ),
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([sim_share, 'launch', 'sim.launch.py'])
                ),
                launch_arguments={
                    'robot_model': robot_model,
                    'headless': headless,
                    'rviz': 'false',
                    'enable_imu': enable_imu,
                    'dynamic_obstacles': dynamic_obstacles,
                }.items(),
            ),
        ],
    )

    playground_world = GroupAction(
        scoped=True,
        condition=IfCondition(
            PythonExpression(["'", world_launch, "'.strip().lower() == 'playground'"])
        ),
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([sim_share, 'launch', 'playground.launch.py'])
                ),
                launch_arguments={
                    'robot_model': robot_model,
                    'headless': headless,
                    'rviz': 'false',
                    'enable_imu': enable_imu,
                    'dynamic_obstacles': dynamic_obstacles,
                }.items(),
            ),
        ],
    )

    localization_nav = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([nav_share, 'launch', 'navigation.launch.py'])
        ),
        launch_arguments={
            'use_sim_time': 'true',
            'rviz': rviz,
            'map': map_yaml,
            'keepout_mask': keepout_mask,
            'use_keepout': use_keepout,
            'initial_pose_x': initial_pose_x,
            'initial_pose_y': initial_pose_y,
            'initial_pose_yaw': initial_pose_yaw,
        }.items(),
        condition=IfCondition(
            PythonExpression(["'", nav_mode, "'.strip().lower() == 'nav'"])
        ),
    )

    slam_nav = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([nav_share, 'launch', 'slam_navigation.launch.py'])
        ),
        launch_arguments={
            'use_sim_time': 'true',
            'rviz': rviz,
            'use_camera': 'true',
        }.items(),
        condition=IfCondition(
            PythonExpression(["'", nav_mode, "'.strip().lower() == 'slam'"])
        ),
    )

    qr_decoder_node = Node(
        package='grab_perception',
        executable='qr_decoder_node',
        name='qr_decoder',
        output='screen',
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(use_qr_decoder),
    )

    mission_manager_node = Node(
        package='grab_mission_manager',
        executable='mission_manager_node',
        name='mission_manager',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'waypoints_file': waypoints_file,
            'dry_run_mode': ParameterValue(dry_run_mode, value_type=bool),
            'require_qr_verification': ParameterValue(
                require_qr_verification, value_type=bool
            ),
        }],
        condition=IfCondition(use_mission_manager),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'world_launch',
            default_value='playground',
            description='Gazebo world launcher: "playground" or "sim".',
        ),
        DeclareLaunchArgument(
            'robot_model',
            default_value='usd',
            description='Robot URDF model: "usd", "same_bom", or "legacy".',
        ),
        DeclareLaunchArgument(
            'nav_mode',
            default_value='nav',
            description='Navigation stack: "nav" (navigation.launch) or "slam" (slam_navigation).',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo Sim server-only without GUI (-s).',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz2 via navigation launch.',
        ),
        DeclareLaunchArgument(
            'enable_imu',
            default_value='false',
            description='Include optional IMU link and Gazebo IMU sensor.',
        ),
        DeclareLaunchArgument(
            'dynamic_obstacles',
            default_value='false',
            description='Spawn patrolling dynamic AMR obstacles in warehouse aisles.',
        ),
        DeclareLaunchArgument(
            'map',
            default_value=default_map,
            description='Localization map YAML path when nav_mode:=nav.',
        ),
        DeclareLaunchArgument(
            'keepout_mask',
            default_value=default_keepout,
            description='Keepout filter mask YAML path when nav_mode:=nav.',
        ),
        DeclareLaunchArgument(
            'use_keepout',
            default_value='true',
            description='Enable Nav2 keepout filter when nav_mode:=nav.',
        ),
        DeclareLaunchArgument(
            'initial_pose_x',
            default_value='0.0',
            description='AMCL initial pose X in map frame (m).',
        ),
        DeclareLaunchArgument(
            'initial_pose_y',
            default_value='0.0',
            description='AMCL initial pose Y in map frame (m).',
        ),
        DeclareLaunchArgument(
            'initial_pose_yaw',
            default_value='0.0',
            description='AMCL initial pose yaw in map frame (rad).',
        ),
        DeclareLaunchArgument(
            'use_qr_decoder',
            default_value='true',
            description='Launch grab_perception qr_decoder_node.',
        ),
        DeclareLaunchArgument(
            'use_mission_manager',
            default_value='true',
            description='Launch grab_mission_manager mission_manager_node.',
        ),
        DeclareLaunchArgument(
            'dry_run_mode',
            default_value='false',
            description='Run mission_manager_node in dry-run simulation mode.',
        ),
        DeclareLaunchArgument(
            'require_qr_verification',
            default_value='true',
            description='Require valid /grab/qr_detection during DETECT_AND_VERIFY.',
        ),
        DeclareLaunchArgument(
            'waypoints_file',
            default_value=default_waypoints,
            description='Path to mission_waypoints.yaml.',
        ),
        sim_world,
        playground_world,
        localization_nav,
        slam_nav,
        qr_decoder_node,
        mission_manager_node,
    ])
