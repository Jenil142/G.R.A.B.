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

"""Launch Nav2 localization, navigation stack, rack_aligner, and optional RViz2."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node, SetParameter
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    """Generate launch description for GRAB-ROBOT Nav2 stack and rack_aligner."""
    nav_share = get_package_share_directory('grab_navigation')
    default_map = os.path.join(nav_share, 'maps', 'slam_generated_map.yaml')
    default_keepout_mask = os.path.join(nav_share, 'maps', 'slam_generated_map_keepout.yaml')
    default_params = os.path.join(nav_share, 'config', 'nav2_params.yaml')
    default_lattice = os.path.join(nav_share, 'config', 'manhattan_90deg_lattice.json')
    bt_filename = (
        'navigate_90deg_dynamic_avoidance_jazzy.xml'
        if os.environ.get('ROS_DISTRO', '').strip().lower() == 'jazzy'
        else 'navigate_90deg_dynamic_avoidance.xml'
    )
    default_nav_to_pose_bt = os.path.join(nav_share, 'behavior_trees', bt_filename)
    default_rviz = os.path.join(nav_share, 'rviz', 'nav2.rviz')

    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    map_yaml_file = LaunchConfiguration('map')
    keepout_mask_yaml_file = LaunchConfiguration('keepout_mask')
    use_keepout = LaunchConfiguration('use_keepout')
    use_dynamic_tracker = LaunchConfiguration('use_dynamic_tracker')
    use_lidar_rack_detector = LaunchConfiguration('use_lidar_rack_detector')
    params_file = LaunchConfiguration('params_file')
    log_level = LaunchConfiguration('log_level')
    rviz = LaunchConfiguration('rviz')
    rviz_config = LaunchConfiguration('rviz_config')
    initial_pose_x = LaunchConfiguration('initial_pose_x')
    initial_pose_y = LaunchConfiguration('initial_pose_y')
    initial_pose_yaw = LaunchConfiguration('initial_pose_yaw')

    localization_lifecycle_nodes = ['map_server', 'amcl']
    navigation_lifecycle_nodes = [
        'controller_server',
        'smoother_server',
        'planner_server',
        'behavior_server',
        'velocity_smoother',
        'collision_monitor',
        'bt_navigator',
        'waypoint_follower',
    ]

    costmap_filter_nodes = ['keepout_filter_mask_server', 'keepout_costmap_filter_info_server']

    remappings = [('/tf', 'tf'), ('/tf_static', 'tf_static')]

    configured_params = ParameterFile(
        RewrittenYaml(
            source_file=params_file,
            root_key='',
            param_rewrites={
                'autostart': autostart,
                'map_server.ros__parameters.yaml_filename': map_yaml_file,
                'keepout_filter_mask_server.ros__parameters.yaml_filename': (
                    keepout_mask_yaml_file
                ),
                'amcl.ros__parameters.initial_pose.x': initial_pose_x,
                'amcl.ros__parameters.initial_pose.y': initial_pose_y,
                'amcl.ros__parameters.initial_pose.yaw': initial_pose_yaw,
                'global_costmap.global_costmap.ros__parameters.keepout_filter.enabled': (
                    use_keepout
                ),
                'global_costmap.global_costmap.ros__parameters.obstacle_layer.scan.topic': (
                    PythonExpression([
                        "'/scan_static' if '",
                        use_dynamic_tracker,
                        "'.strip().lower() == 'true' else '/scan'",
                    ])
                ),
                'planner_server.ros__parameters.GridBased.lattice_filepath': default_lattice,
                'bt_navigator.ros__parameters.default_nav_to_pose_bt_xml': (
                    default_nav_to_pose_bt
                ),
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

    keepout_mask_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        name='keepout_filter_mask_server',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
        condition=IfCondition(use_keepout),
    )

    keepout_filter_info_node = Node(
        package='nav2_map_server',
        executable='costmap_filter_info_server',
        name='keepout_costmap_filter_info_server',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
        condition=IfCondition(use_keepout),
    )

    lifecycle_manager_costmap_filters = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_costmap_filters',
        output='screen',
        arguments=['--ros-args', '--log-level', log_level],
        parameters=[
            configured_params,
            {
                'autostart': autostart,
                'node_names': costmap_filter_nodes,
            },
        ],
        condition=IfCondition(use_keepout),
    )

    lifecycle_manager_costmap_filters_delayed = TimerAction(
        period=3.0,
        actions=[lifecycle_manager_costmap_filters],
        condition=IfCondition(use_keepout),
    )

    controller_server_node = Node(
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings + [('cmd_vel', 'cmd_vel_nav')],
    )

    smoother_server_node = Node(
        package='nav2_smoother',
        executable='smoother_server',
        name='smoother_server',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    planner_server_node = Node(
        package='nav2_planner',
        executable='planner_server',
        name='planner_server',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    behavior_server_node = Node(
        package='nav2_behaviors',
        executable='behavior_server',
        name='behavior_server',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings + [('cmd_vel', 'cmd_vel_nav')],
    )

    bt_navigator_node = Node(
        package='nav2_bt_navigator',
        executable='bt_navigator',
        name='bt_navigator',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    waypoint_follower_node = Node(
        package='nav2_waypoint_follower',
        executable='waypoint_follower',
        name='waypoint_follower',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    velocity_smoother_node = Node(
        package='nav2_velocity_smoother',
        executable='velocity_smoother',
        name='velocity_smoother',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings + [('cmd_vel', 'cmd_vel_nav')],
    )

    collision_monitor_node = Node(
        package='nav2_collision_monitor',
        executable='collision_monitor',
        name='collision_monitor',
        output='screen',
        parameters=[configured_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    lifecycle_manager_navigation = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        output='screen',
        arguments=['--ros-args', '--log-level', log_level],
        parameters=[
            configured_params,
            {
                'autostart': autostart,
                'node_names': navigation_lifecycle_nodes,
            },
        ],
    )

    lifecycle_manager_navigation_delayed = TimerAction(
        period=5.0,
        actions=[lifecycle_manager_navigation],
    )

    dynamic_tracker_node = Node(
        package='grab_perception',
        executable='dynamic_obstacle_tracker_node',
        name='dynamic_obstacle_tracker',
        output='screen',
        parameters=[
            {
                'use_sim_time': use_sim_time,
                'track_frame': 'odom',
            }
        ],
        condition=IfCondition(use_dynamic_tracker),
    )

    semantic_keepout_mapper_node = Node(
        package='grab_perception',
        executable='semantic_keepout_mapper_node',
        name='semantic_keepout_mapper',
        output='screen',
        parameters=[
            {
                'use_sim_time': use_sim_time,
                'use_camera': False,
                'require_camera_for_racks': False,
                'rack_width_m': 0.0,
                'rack_length_m': 0.0,
                'live_scan_posts': True,
                'scan_topic': PythonExpression([
                    "'/scan_static' if '",
                    use_dynamic_tracker,
                    "'.strip().lower() == 'true' else '/scan'",
                ]),
            }
        ],
        condition=IfCondition(use_lidar_rack_detector),
    )

    rack_aligner_node = Node(
        package='grab_navigation',
        executable='rack_aligner_node',
        name='rack_aligner',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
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
            'keepout_mask',
            default_value=default_keepout_mask,
            description='Full path to the keepout mask YAML file (same grid as map).',
        ),
        DeclareLaunchArgument(
            'use_keepout',
            default_value='true',
            description='Enable the Nav2 keepout filter for racks, pallets, and props.',
        ),
        DeclareLaunchArgument(
            'use_dynamic_tracker',
            default_value='true',
            description='Launch 2D LiDAR dynamic obstacle tracker for Nav2 costmaps.',
        ),
        DeclareLaunchArgument(
            'use_lidar_rack_detector',
            default_value='true',
            description='Launch camera-free 2D LiDAR rack detector and keepout mapper.',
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
        keepout_mask_server_node,
        keepout_filter_info_node,
        lifecycle_manager_costmap_filters_delayed,
        controller_server_node,
        smoother_server_node,
        planner_server_node,
        behavior_server_node,
        bt_navigator_node,
        waypoint_follower_node,
        velocity_smoother_node,
        collision_monitor_node,
        lifecycle_manager_navigation_delayed,
        dynamic_tracker_node,
        semantic_keepout_mapper_node,
        rack_aligner_node,
        rviz2_node,
    ])
