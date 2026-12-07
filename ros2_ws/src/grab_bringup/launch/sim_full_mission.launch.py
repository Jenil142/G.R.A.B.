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
    manip_share = FindPackageShare('grab_manipulation')

    default_map = PathJoinSubstitution([nav_share, 'maps', 'slam_generated_map.yaml'])
    default_keepout = PathJoinSubstitution(
        [nav_share, 'maps', 'slam_generated_map_keepout.yaml']
    )
    default_sim_waypoints = PathJoinSubstitution(
        [mission_share, 'config', 'mission_waypoints.yaml']
    )
    default_playground_waypoints = PathJoinSubstitution(
        [mission_share, 'config', 'playground_mission_waypoints.yaml']
    )
    default_manip_params = PathJoinSubstitution(
        [manip_share, 'config', 'manipulation_params.yaml']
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
    target_qr = LaunchConfiguration('target_qr')
    use_manipulation_skills = LaunchConfiguration('use_manipulation_skills')
    policy_type = LaunchConfiguration('policy_type')
    policy_path = LaunchConfiguration('policy_path')
    rear_slab_height_m = LaunchConfiguration('rear_slab_height_m')

    resolved_waypoints_file = PythonExpression([
        "'",
        waypoints_file,
        "'.strip() if '",
        waypoints_file,
        "'.strip() else ('",
        default_playground_waypoints,
        "' if '",
        world_launch,
        "'.strip().lower() == 'playground' else '",
        default_sim_waypoints,
        "')",
    ])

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
            'waypoints_file': resolved_waypoints_file,
            'target_qr': target_qr,
            'dry_run_mode': ParameterValue(dry_run_mode, value_type=bool),
            'require_qr_verification': ParameterValue(
                require_qr_verification, value_type=bool
            ),
            'use_manipulation_skills': ParameterValue(
                use_manipulation_skills, value_type=bool
            ),
            'rear_slab_height_m': ParameterValue(rear_slab_height_m, value_type=float),
        }],
        condition=IfCondition(use_mission_manager),
    )

    gz_world_name = PythonExpression([
        "'warehouse_playground' if '",
        world_launch,
        "'.strip().lower() == 'playground' else 'warehouse'",
    ])

    manipulation_skill_server_node = Node(
        package='grab_manipulation',
        executable='manipulation_skill_server',
        name='manipulation_skill_server',
        output='screen',
        parameters=[
            default_manip_params,
            {
                'use_sim_time': True,
                'policy_type': policy_type,
                'policy_path': policy_path,
                'rear_slab_height_m': ParameterValue(rear_slab_height_m, value_type=float),
            },
        ],
        condition=IfCondition(use_manipulation_skills),
    )

    gazebo_vacuum_bridge_node = Node(
        package='grab_manipulation',
        executable='gazebo_vacuum_bridge',
        name='gazebo_vacuum_bridge',
        output='screen',
        parameters=[
            default_manip_params,
            {
                'use_sim_time': True,
                'world_name': gz_world_name,
            },
        ],
        condition=IfCondition(use_manipulation_skills),
    )

    dynamic_pose_bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_dynamic_pose_bridge',
        arguments=[
            PythonExpression([
                "'/world/' + ('warehouse_playground' if '",
                world_launch,
                "'.strip().lower() == 'playground' else 'warehouse') + "
                "'/set_pose@ros_gz_interfaces/srv/SetEntityPose'"
            ]),
        ],
        parameters=[{'use_sim_time': True}],
        output='screen',
        condition=IfCondition(use_manipulation_skills),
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
            description='Robot URDF model: "usd" or "same_bom".',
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
            default_value='',
            description=(
                'Path to mission waypoints YAML (defaults to playground_mission_waypoints.yaml '
                'for playground world or mission_waypoints.yaml for sim world).'
            ),
        ),
        DeclareLaunchArgument(
            'target_qr',
            default_value='',
            description='Optional target QR box ID override (e.g. GRAB-BOX-028).',
        ),
        DeclareLaunchArgument(
            'use_manipulation_skills',
            default_value='true',
            description='Launch RL-ready grab_manipulation skill server and Gazebo vacuum bridge.',
        ),
        DeclareLaunchArgument(
            'policy_type',
            default_value='kinematic_baseline',
            description=(
                'Manipulation policy for mast_rotation_joint & lift_joint: '
                '"kinematic_baseline" or "onnx_rl".'
            ),
        ),
        DeclareLaunchArgument(
            'policy_path',
            default_value='',
            description='Path to Isaac Lab exported .onnx policy when policy_type:=onnx_rl.',
        ),
        DeclareLaunchArgument(
            'rear_slab_height_m',
            default_value='0.335',
            description='Robot rear slab surface height in base_footprint (m).',
        ),
        sim_world,
        playground_world,
        localization_nav,
        slam_nav,
        qr_decoder_node,
        manipulation_skill_server_node,
        gazebo_vacuum_bridge_node,
        dynamic_pose_bridge_node,
        mission_manager_node,
    ])
