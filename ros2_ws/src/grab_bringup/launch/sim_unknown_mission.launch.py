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

"""End-to-end unknown-warehouse mission launch: Gazebo + SLAM + explorer + coordinator."""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Generate launch description for autonomous mission in warehouse_unknown.sdf."""
    sim_share = FindPackageShare('grab_simulation')
    nav_share = FindPackageShare('grab_navigation')
    manip_share = FindPackageShare('grab_manipulation')

    default_manip_params = PathJoinSubstitution(
        [manip_share, 'config', 'manipulation_params.yaml']
    )

    world = LaunchConfiguration('world')
    world_name = LaunchConfiguration('world_name')
    robot_model = LaunchConfiguration('robot_model')
    headless = LaunchConfiguration('headless')
    rviz = LaunchConfiguration('rviz')
    auto_explore = LaunchConfiguration('auto_explore')
    start_in_idle = LaunchConfiguration('start_in_idle')
    save_map_path = LaunchConfiguration('save_map_path')
    max_exploration_sec = LaunchConfiguration('max_exploration_sec')
    use_semantic_camera = LaunchConfiguration('use_semantic_camera')
    use_manipulation_skills = LaunchConfiguration('use_manipulation_skills')
    spawn_x = LaunchConfiguration('x')
    spawn_y = LaunchConfiguration('y')
    spawn_z = LaunchConfiguration('z')
    spawn_yaw = LaunchConfiguration('yaw')

    sim_include = GroupAction(
        scoped=True,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([sim_share, 'launch', 'sim.launch.py'])
                ),
                launch_arguments={
                    'robot_model': robot_model,
                    'world': world,
                    'headless': headless,
                    'rviz': 'false',
                    'enable_imu': 'false',
                    'dynamic_obstacles': 'false',
                    'x': spawn_x,
                    'y': spawn_y,
                    'z': spawn_z,
                    'yaw': spawn_yaw,
                }.items(),
            )
        ],
    )

    slam_nav_include = TimerAction(
        period=8.0,
        actions=[
            GroupAction(
                scoped=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(
                            PathJoinSubstitution([
                                nav_share, 'launch', 'slam_navigation.launch.py'
                            ])
                        ),
                        launch_arguments={
                            'use_sim_time': 'true',
                            'rviz': rviz,
                            'auto_explore': auto_explore,
                            'use_dynamic_tracker': 'true',
                            'use_semantic_mapper': 'true',
                            'live_scan_posts': 'false',
                            'defer_rack_naming': 'true',
                            'use_camera': use_semantic_camera,
                            'save_map_path': save_map_path,
                            'max_exploration_sec': max_exploration_sec,
                        }.items(),
                    )
                ],
            )
        ],
    )

    qr_decoder_node = Node(
        package='grab_perception',
        executable='qr_decoder_node',
        name='qr_decoder',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    manipulation_skill_server_node = Node(
        package='grab_manipulation',
        executable='manipulation_skill_server',
        name='manipulation_skill_server',
        output='screen',
        parameters=[
            default_manip_params,
            {'use_sim_time': True},
        ],
        condition=IfCondition(use_manipulation_skills),
    )

    gazebo_vacuum_bridge_node = Node(
        package='grab_manipulation',
        executable='gazebo_vacuum_bridge',
        name='gazebo_vacuum_bridge',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'world_name': ParameterValue(world_name, value_type=str),
            'robot_model_name': 'grab_robot',
            'robot_base_frame': 'base_footprint',
            'tcp_frame': 'suction_tcp_frame',
            'world_frame': 'odom',
            'attach_radius_m': 0.14,
            'box_depth_offset_m': 0.062,
            'box_prefix': 'qr_box',
            'update_rate_hz': 25.0,
        }],
        condition=IfCondition(use_manipulation_skills),
    )

    dynamic_pose_bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_dynamic_pose_bridge',
        arguments=[
            [
                '/world/',
                world_name,
                '/set_pose@ros_gz_interfaces/srv/SetEntityPose',
            ],
        ],
        parameters=[{'use_sim_time': True}],
        output='screen',
        condition=IfCondition(use_manipulation_skills),
    )

    coordinator_node = Node(
        package='grab_mission_manager',
        executable='unknown_warehouse_coordinator_node',
        name='unknown_warehouse_coordinator',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'save_map_path': save_map_path,
            'start_in_idle': ParameterValue(start_in_idle, value_type=bool),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'world',
            default_value='warehouse_unknown.sdf',
            description='Unknown warehouse SDF world filename or path.',
        ),
        DeclareLaunchArgument(
            'world_name',
            default_value='warehouse_unknown',
            description='Gazebo <world name=...> for vacuum bridge and set_pose.',
        ),
        DeclareLaunchArgument(
            'robot_model',
            default_value='usd',
            description='Robot URDF model: "usd" or "same_bom".',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo Sim server-only without GUI (-s).',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='false',
            description='Launch RViz2 via slam_navigation.',
        ),
        DeclareLaunchArgument(
            'auto_explore',
            default_value='true',
            description='Launch frontier_explorer_node for autonomous mapping.',
        ),
        DeclareLaunchArgument(
            'start_in_idle',
            default_value='false',
            description='Start coordinator in IDLE instead of EXPLORING.',
        ),
        DeclareLaunchArgument(
            'save_map_path',
            default_value='/home/jenil/GRAB-ROBOT/docs/testing/artifacts/unknown_warehouse_map',
            description='Output map path prefix without extension.',
        ),
        DeclareLaunchArgument(
            'max_exploration_sec',
            default_value='360.0',
            description='Maximum autonomous exploration duration (sim sec).',
        ),
        DeclareLaunchArgument(
            'use_semantic_camera',
            default_value='false',
            description='Enable camera fusion in semantic_keepout_mapper (LiDAR-only default).',
        ),
        DeclareLaunchArgument(
            'use_manipulation_skills',
            default_value='true',
            description='Launch manipulation_skill_server and gazebo_vacuum_bridge.',
        ),
        DeclareLaunchArgument(
            'x', default_value='-4.2', description='Robot spawn X in world (m).'
        ),
        DeclareLaunchArgument(
            'y', default_value='-2.4', description='Robot spawn Y in world (m).'
        ),
        DeclareLaunchArgument(
            'z', default_value='0.02', description='Robot spawn Z in world (m).'
        ),
        DeclareLaunchArgument(
            'yaw', default_value='0.0', description='Robot spawn yaw in world (rad).'
        ),
        sim_include,
        slam_nav_include,
        qr_decoder_node,
        manipulation_skill_server_node,
        gazebo_vacuum_bridge_node,
        dynamic_pose_bridge_node,
        coordinator_node,
    ])
