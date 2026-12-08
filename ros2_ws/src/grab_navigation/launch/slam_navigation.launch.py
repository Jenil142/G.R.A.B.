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

"""Launch SLAM Toolbox, Nav2 navigation stack, optional frontier explorer, and RViz2."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    LogInfo,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.events import matches_action
from launch.substitutions import (
    AndSubstitution,
    LaunchConfiguration,
    NotSubstitution,
    PythonExpression,
)
from launch_ros.actions import LifecycleNode, Node, SetParameter
from launch_ros.descriptions import ParameterFile, ParameterValue
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    """Generate launch description for world-agnostic SLAM plus Nav2 exploration."""
    nav_share = get_package_share_directory('grab_navigation')
    perception_share = get_package_share_directory('grab_perception')
    default_slam_params = os.path.join(nav_share, 'config', 'slam_params.yaml')
    default_nav2_params = os.path.join(nav_share, 'config', 'nav2_params.yaml')
    default_lattice = os.path.join(nav_share, 'config', 'manhattan_90deg_lattice.json')
    bt_filename = (
        'navigate_90deg_dynamic_avoidance_jazzy.xml'
        if os.environ.get('ROS_DISTRO', '').strip().lower() == 'jazzy'
        else 'navigate_90deg_dynamic_avoidance.xml'
    )
    default_nav_to_pose_bt = os.path.join(nav_share, 'behavior_trees', bt_filename)
    default_rviz = os.path.join(nav_share, 'rviz', 'nav2.rviz')
    default_yolo_model = os.path.join(
        perception_share, 'models', 'warehouse_yolo11n.onnx'
    )
    default_save_map_path = (
        '/home/jenil/GRAB-ROBOT/ros2_ws/src/grab_navigation/maps/slam_generated_map'
    )

    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    use_lifecycle_manager = LaunchConfiguration('use_lifecycle_manager')
    slam_params_file = LaunchConfiguration('slam_params_file')
    params_file = LaunchConfiguration('params_file')
    log_level = LaunchConfiguration('log_level')
    auto_explore = LaunchConfiguration('auto_explore')
    use_dynamic_tracker = LaunchConfiguration('use_dynamic_tracker')
    use_semantic_mapper = LaunchConfiguration('use_semantic_mapper')
    live_scan_posts = LaunchConfiguration('live_scan_posts')
    defer_rack_naming = LaunchConfiguration('defer_rack_naming')
    use_camera = LaunchConfiguration('use_camera')
    require_camera_for_racks = LaunchConfiguration('require_camera_for_racks')
    rack_width_m = LaunchConfiguration('rack_width_m')
    rack_length_m = LaunchConfiguration('rack_length_m')
    detector_type = LaunchConfiguration('detector_type')
    yolo_model_path = LaunchConfiguration('yolo_model_path')
    save_map_path = LaunchConfiguration('save_map_path')
    max_exploration_sec = LaunchConfiguration('max_exploration_sec')
    rviz = LaunchConfiguration('rviz')
    rviz_config = LaunchConfiguration('rviz_config')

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

    remappings = [('/tf', 'tf'), ('/tf_static', 'tf_static')]

    slam_params = ParameterFile(slam_params_file, allow_substs=True)
    configured_nav2_params = ParameterFile(
        RewrittenYaml(
            source_file=params_file,
            root_key='',
            param_rewrites={
                'autostart': autostart,
                'global_costmap.global_costmap.ros__parameters.keepout_filter.enabled': 'false',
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

    slam_scan_topic = PythonExpression([
        "'/scan_static' if '",
        use_dynamic_tracker,
        "'.lower() == 'true' else '/scan'",
    ])

    slam_toolbox_node = LifecycleNode(
        parameters=[
            slam_params,
            {
                'use_lifecycle_manager': use_lifecycle_manager,
                'use_sim_time': use_sim_time,
            },
        ],
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        output='screen',
        namespace='',
        remappings=[('/scan', slam_scan_topic)],
    )

    slam_configure_event = TimerAction(
        period=2.0,
        actions=[
            EmitEvent(
                event=ChangeState(
                    lifecycle_node_matcher=matches_action(slam_toolbox_node),
                    transition_id=Transition.TRANSITION_CONFIGURE,
                ),
            ),
        ],
        condition=IfCondition(
            AndSubstitution(autostart, NotSubstitution(use_lifecycle_manager))
        ),
    )

    slam_activate_event = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=slam_toolbox_node,
            start_state='configuring',
            goal_state='inactive',
            entities=[
                LogInfo(msg='[grab_navigation] Activating slam_toolbox node.'),
                EmitEvent(
                    event=ChangeState(
                        lifecycle_node_matcher=matches_action(slam_toolbox_node),
                        transition_id=Transition.TRANSITION_ACTIVATE,
                    )
                ),
            ],
        ),
        condition=IfCondition(
            AndSubstitution(autostart, NotSubstitution(use_lifecycle_manager))
        ),
    )

    controller_server_node = Node(
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        output='screen',
        parameters=[configured_nav2_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings + [('cmd_vel', 'cmd_vel_nav')],
    )

    smoother_server_node = Node(
        package='nav2_smoother',
        executable='smoother_server',
        name='smoother_server',
        output='screen',
        parameters=[configured_nav2_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    planner_server_node = Node(
        package='nav2_planner',
        executable='planner_server',
        name='planner_server',
        output='screen',
        parameters=[configured_nav2_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    behavior_server_node = Node(
        package='nav2_behaviors',
        executable='behavior_server',
        name='behavior_server',
        output='screen',
        parameters=[configured_nav2_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings + [('cmd_vel', 'cmd_vel_nav')],
    )

    bt_navigator_node = Node(
        package='nav2_bt_navigator',
        executable='bt_navigator',
        name='bt_navigator',
        output='screen',
        parameters=[configured_nav2_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    waypoint_follower_node = Node(
        package='nav2_waypoint_follower',
        executable='waypoint_follower',
        name='waypoint_follower',
        output='screen',
        parameters=[configured_nav2_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings,
    )

    velocity_smoother_node = Node(
        package='nav2_velocity_smoother',
        executable='velocity_smoother',
        name='velocity_smoother',
        output='screen',
        parameters=[configured_nav2_params],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=remappings + [('cmd_vel', 'cmd_vel_nav')],
    )

    collision_monitor_node = Node(
        package='nav2_collision_monitor',
        executable='collision_monitor',
        name='collision_monitor',
        output='screen',
        parameters=[configured_nav2_params],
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
            configured_nav2_params,
            {
                'autostart': autostart,
                'node_names': navigation_lifecycle_nodes,
                'attempt_respawn_reconnection': True,
                'bond_timeout': 45.0,
            },
        ],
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

    semantic_mapper_node = Node(
        package='grab_perception',
        executable='semantic_keepout_mapper_node',
        name='semantic_keepout_mapper',
        output='screen',
        parameters=[
            {
                'use_sim_time': use_sim_time,
                'slam_map_yaml': [save_map_path, '.yaml'],
                'keepout_output_prefix': [save_map_path, '_keepout'],
                'live_scan_posts': ParameterValue(live_scan_posts, value_type=bool),
                'defer_rack_naming': ParameterValue(defer_rack_naming, value_type=bool),
                'use_camera': ParameterValue(use_camera, value_type=bool),
                'require_camera_for_racks': ParameterValue(
                    require_camera_for_racks, value_type=bool
                ),
                'rack_width_m': ParameterValue(rack_width_m, value_type=float),
                'rack_length_m': ParameterValue(rack_length_m, value_type=float),
                'detector_type': detector_type,
                'yolo_model_path': yolo_model_path,
            }
        ],
        condition=IfCondition(use_semantic_mapper),
    )

    frontier_explorer_node = Node(
        package='grab_navigation',
        executable='frontier_explorer_node',
        name='frontier_explorer',
        output='screen',
        parameters=[
            {
                'use_sim_time': use_sim_time,
                'save_map_path': save_map_path,
                'max_exploration_sec': ParameterValue(
                    max_exploration_sec, value_type=float
                ),
            }
        ],
        condition=IfCondition(auto_explore),
    )

    rack_aligner_node = Node(
        package='grab_navigation',
        executable='rack_aligner_node',
        name='rack_aligner',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    lifecycle_manager_delayed = TimerAction(
        period=8.0,
        actions=[lifecycle_manager_navigation],
    )

    frontier_explorer_delayed = TimerAction(
        period=14.0,
        actions=[frontier_explorer_node],
        condition=IfCondition(auto_explore),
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
            description='Automatically configure and activate SLAM and Nav2 nodes.',
        ),
        DeclareLaunchArgument(
            'use_lifecycle_manager',
            default_value='false',
            description='Use external lifecycle manager for slam_toolbox.',
        ),
        DeclareLaunchArgument(
            'slam_params_file',
            default_value=default_slam_params,
            description='Full path to SLAM Toolbox parameters YAML file.',
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=default_nav2_params,
            description='Full path to Nav2 parameters YAML file.',
        ),
        DeclareLaunchArgument(
            'log_level',
            default_value='info',
            description='ROS 2 logging level.',
        ),
        DeclareLaunchArgument(
            'auto_explore',
            default_value='false',
            description='Launch frontier_explorer_node for autonomous SLAM mapping.',
        ),
        DeclareLaunchArgument(
            'use_dynamic_tracker',
            default_value='true',
            description='Launch 2D LiDAR dynamic obstacle tracker and /scan_static filter.',
        ),
        DeclareLaunchArgument(
            'use_semantic_mapper',
            default_value='true',
            description='Launch camera + LiDAR semantic obstacle and keepout mapper.',
        ),
        DeclareLaunchArgument(
            'live_scan_posts',
            default_value='true',
            description='Accumulate moving-scan post centroids in semantic_keepout_mapper.',
        ),
        DeclareLaunchArgument(
            'defer_rack_naming',
            default_value='false',
            description='Defer A/B/C rack naming until /grab/finalize_rack_table is called.',
        ),
        DeclareLaunchArgument(
            'use_camera',
            default_value='false',
            description='Enable optional camera/YOLO fusion for low pallets and rack voting.',
        ),
        DeclareLaunchArgument(
            'require_camera_for_racks',
            default_value='false',
            description='Require camera confirmation before filling 4-post LiDAR rack rectangles.',
        ),
        DeclareLaunchArgument(
            'rack_width_m',
            default_value='0.0',
            description='First-run calibration: physical rack depth/width in meters (0.0 = auto).',
        ),
        DeclareLaunchArgument(
            'rack_length_m',
            default_value='0.0',
            description='First-run calibration: physical rack length in meters (0.0 = auto).',
        ),
        DeclareLaunchArgument(
            'detector_type',
            default_value='auto',
            description='Obstacle detector backend: auto, yolo_onnx, or color.',
        ),
        DeclareLaunchArgument(
            'yolo_model_path',
            default_value=default_yolo_model,
            description='Path to fine-tuned YOLO11n/YOLOv8n ONNX warehouse model.',
        ),
        DeclareLaunchArgument(
            'save_map_path',
            default_value=default_save_map_path,
            description='Output map path prefix without extension for auto-save.',
        ),
        DeclareLaunchArgument(
            'max_exploration_sec',
            default_value='600.0',
            description='Maximum autonomous exploration duration in seconds.',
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
        SetParameter('use_sim_time', use_sim_time),
        slam_toolbox_node,
        slam_configure_event,
        slam_activate_event,
        controller_server_node,
        smoother_server_node,
        planner_server_node,
        behavior_server_node,
        bt_navigator_node,
        waypoint_follower_node,
        velocity_smoother_node,
        collision_monitor_node,
        lifecycle_manager_delayed,
        dynamic_tracker_node,
        semantic_mapper_node,
        frontier_explorer_delayed,
        rack_aligner_node,
        rviz2_node,
    ])
