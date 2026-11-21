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

"""Launch isolated Nav2 map_server, AMCL localization, and optional RViz2."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    """Generate launch description for isolated GRAB-ROBOT AMCL localization."""
    nav_share = get_package_share_directory('grab_navigation')
    default_map = os.path.join(nav_share, 'maps', 'slam_generated_map.yaml')
    default_params = os.path.join(nav_share, 'config', 'nav2_params.yaml')
    default_rviz = os.path.join(nav_share, 'rviz', 'nav2.rviz')

    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    map_yaml_file = LaunchConfiguration('map')
    params_file = LaunchConfiguration('params_file')
    log_level = LaunchConfiguration('log_level')
    rviz = LaunchConfiguration('rviz')
    rviz_config = LaunchConfiguration('rviz_config')
    initial_pose_x = LaunchConfiguration('initial_pose_x')
    initial_pose_y = LaunchConfiguration('initial_pose_y')
    initial_pose_yaw = LaunchConfiguration('initial_pose_yaw')

    localization_lifecycle_nodes = ['map_server', 'amcl']

    remappings = [('/tf', 'tf'), ('/tf_static', 'tf_static')]

    configured_params = ParameterFile(
        RewrittenYaml(
            source_file=params_file,
            root_key='',
            param_rewrites={
                'autostart': autostart,
                'map_server.ros__parameters.yaml_filename': map_yaml_file,
                'amcl.ros__parameters.initial_pose.x': initial_pose_x,
                'amcl.ros__parameters.initial_pose.y': initial_pose_y,
                'amcl.ros__parameters.initial_pose.yaw': initial_pose_yaw,
            },
            convert_types=True,
        ),
        allow_substs=True,
    )

    stdout_linebuf_envvar = SetEnvironmentVariable(
        'RCUTILS_LOGGING_BUFFERED_STREAM', '1'
    )

    map_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    amcl_node = Node(
        package='nav2_amcl',
        executable='amcl',
        name='amcl',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    lifecycle_manager_localization = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        arguments=['--ros-args', '--log-level', log_level],
        parameters=[
            configured_params,
            {
                'autostart': autostart,
                'node_names': localization_lifecycle_nodes,
            },
        ],
    )

    lifecycle_manager_localization_delayed = TimerAction(
        period=2.0,
        actions=[lifecycle_manager_localization],
    )

    rviz2_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': use_sim_time}],
        additional_env={'QT_ENABLE_HIGHDPI_SCALING': '0'},
        output='screen',
        condition=IfCondition(rviz),
    )

    return LaunchDescription([
        stdout_linebuf_envvar,
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation clock.',
        ),
        DeclareLaunchArgument(
            'autostart',
            default_value='true',
            description='Automatically start lifecycle nodes.',
        ),
        DeclareLaunchArgument(
            'map',
            default_value=default_map,
            description='Full path to the localization map YAML file.',
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='Full path to Nav2 parameters YAML file.',
        ),
        DeclareLaunchArgument(
            'log_level',
            default_value='info',
            description='ROS 2 logging level.',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz2 with nav2.rviz.',
        ),
        DeclareLaunchArgument(
            'rviz_config',
            default_value=default_rviz,
            description='Full path to RViz2 config file.',
        ),
        DeclareLaunchArgument(
            'initial_pose_x',
            default_value='0.0',
            description=(
                'AMCL initial pose X in map frame (m). The SLAM map origin is the world '
                'spawn pose (-4.5, 0), so (0, 0) in map is where the robot spawns. '
                'Use -4.5 with the hand-made warehouse_playground_map.yaml.'
            ),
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
        SetParameter('use_sim_time', use_sim_time),
        map_server_node,
        amcl_node,
        lifecycle_manager_localization_delayed,
        rviz2_node,
    ])
