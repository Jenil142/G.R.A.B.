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

"""Launch GRAB-ROBOT inside Gazebo Sim warehouse with ros2_control and ROS-Gz bridge."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    RegisterEventHandler,
)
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


def _launch_gazebo(context, worlds_dir, models_dir, desc_parent_shares):
    """Build Gazebo Sim ExecuteProcess with resource paths and optional headless flag."""
    headless_val = LaunchConfiguration('headless').perform(context).lower() == 'true'
    world_arg = LaunchConfiguration('world').perform(context)
    world_file = (
        world_arg if os.path.isabs(world_arg) else os.path.join(worlds_dir, world_arg)
    )

    resource_entries = [*desc_parent_shares, models_dir]
    existing_resource = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    if existing_resource:
        resource_entries.append(existing_resource)

    sdf_entries = [models_dir]
    existing_sdf = os.environ.get('SDF_PATH', '')
    if existing_sdf:
        sdf_entries.append(existing_sdf)

    cmd = ['gz', 'sim', '-r']
    if headless_val:
        cmd.append('-s')
    cmd.append(world_file)

    return [
        ExecuteProcess(
            cmd=cmd,
            output='screen',
            additional_env={
                'GZ_SIM_RESOURCE_PATH': os.pathsep.join(resource_entries),
                'SDF_PATH': os.pathsep.join(sdf_entries),
                'QT_ENABLE_HIGHDPI_SCALING': '0',
            },
        )
    ]


def _launch_robot_and_controllers(
    context, sim_share, usd_desc_share, same_bom_desc_share, legacy_desc_share
):
    """Build robot_state_publisher, entity spawn, and controllers for selected robot_model."""
    robot_model = LaunchConfiguration('robot_model').perform(context).strip().lower()
    if robot_model == 'usd':
        xacro_file = os.path.join(
            usd_desc_share, 'urdf', 'grab_usd_robot.urdf.xacro'
        )
        controllers_file = os.path.join(
            sim_share, 'config', 'usd_controllers.yaml'
        )
    elif robot_model == 'same_bom':
        xacro_file = os.path.join(
            same_bom_desc_share, 'urdf', 'grab_same_bom.urdf.xacro'
        )
        controllers_file = os.path.join(
            sim_share, 'config', 'same_bom_controllers.yaml'
        )
    elif robot_model == 'legacy':
        xacro_file = os.path.join(legacy_desc_share, 'urdf', 'grab.urdf.xacro')
        controllers_file = os.path.join(sim_share, 'config', 'controllers.yaml')
    else:
        raise ValueError(
            f"Unsupported robot_model '{robot_model}'. "
            "Expected 'usd', 'same_bom', or 'legacy'."
        )

    enable_imu = LaunchConfiguration('enable_imu')
    x = LaunchConfiguration('x')
    y = LaunchConfiguration('y')
    z = LaunchConfiguration('z')
    yaw = LaunchConfiguration('yaw')

    robot_description = ParameterValue(
        Command([
            FindExecutable(name='xacro'),
            ' ',
            xacro_file,
            ' use_sim:=true',
            ' enable_imu:=',
            enable_imu,
            ' controllers_file:=',
            controllers_file,
        ]),
        value_type=str,
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }],
    )

    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'grab_robot',
            '-topic', 'robot_description',
            '-x', x,
            '-y', y,
            '-z', z,
            '-Y', yaw,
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

    spawn_controllers_after_entity = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_entity,
            on_exit=[joint_state_broadcaster_spawner],
        )
    )

    spawn_motion_controllers = RegisterEventHandler(
        OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[diff_drive_spawner, manipulator_spawner],
        )
    )

    actions = [
        robot_state_publisher,
        spawn_entity,
        spawn_controllers_after_entity,
        spawn_motion_controllers,
    ]
    if robot_model == 'usd':
        actions.append(
            Node(
                package='ros_gz_bridge',
                executable='parameter_bridge',
                arguments=['/caster_joint_states@sensor_msgs/msg/JointState[gz.msgs.Model'],
                remappings=[('/caster_joint_states', '/joint_states')],
                parameters=[{'use_sim_time': True}],
                output='screen',
            )
        )
    return actions


def _launch_dynamic_obstacles(context, models_dir):
    """Spawn patrolling dynamic AMR obstacles, bridge cmd_vel, and start patrol node."""
    enabled = LaunchConfiguration('dynamic_obstacles').perform(context).strip().lower() == 'true'
    if not enabled:
        return []

    template_path = os.path.join(models_dir, 'dynamic_amr_obstacle', 'model.sdf')
    with open(template_path, 'r', encoding='utf-8') as f:
        template_sdf = f.read()

    bots = [
        ('dynamic_bot_1', '/dynamic_bot_1/cmd_vel', '-3.0', '-0.9', '0.23'),
        ('dynamic_bot_2', '/dynamic_bot_2/cmd_vel', '0.0', '0.9', '0.23'),
    ]

    actions = []
    bridge_args = []
    for name, topic, bx, by, bz in bots:
        bot_sdf = template_sdf.replace('dynamic_amr_obstacle', name).replace('__TOPIC__', topic)
        actions.append(
            Node(
                package='ros_gz_sim',
                executable='create',
                arguments=[
                    '-name', name,
                    '-string', bot_sdf,
                    '-x', bx,
                    '-y', by,
                    '-z', bz,
                ],
                output='screen',
            )
        )
        bridge_args.append(f'{topic}@geometry_msgs/msg/Twist]gz.msgs.Twist')

    actions.append(
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='dynamic_obstacles_bridge',
            arguments=bridge_args,
            parameters=[{'use_sim_time': True}],
            output='screen',
        )
    )
    actions.append(
        Node(
            package='grab_simulation',
            executable='dynamic_obstacle_patrol.py',
            name='dynamic_obstacle_patrol',
            parameters=[{'use_sim_time': True}],
            output='screen',
        )
    )
    return actions


def generate_launch_description():
    """Generate launch description for Gazebo Sim, robot spawn, controllers, bridge, and RViz."""
    usd_desc_share = get_package_share_directory('grab_usd_description')
    legacy_desc_share = get_package_share_directory('grab_description')
    same_bom_desc_share = get_package_share_directory('grab_same_bom_description')
    sim_share = get_package_share_directory('grab_simulation')

    desc_parent_shares = list(dict.fromkeys([
        os.path.dirname(usd_desc_share),
        os.path.dirname(same_bom_desc_share),
        os.path.dirname(legacy_desc_share),
    ]))
    models_dir = os.path.join(sim_share, 'models')
    worlds_dir = os.path.join(sim_share, 'worlds')

    bridge_config = PathJoinSubstitution(
        [FindPackageShare('grab_simulation'), 'config', 'gz_bridge.yaml']
    )
    rviz_config = PathJoinSubstitution(
        [FindPackageShare('grab_simulation'), 'rviz', 'sim.rviz']
    )

    rviz = LaunchConfiguration('rviz')

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{
            'config_file': bridge_config,
            'use_sim_time': True,
        }],
        output='screen',
    )

    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        additional_env={'QT_ENABLE_HIGHDPI_SCALING': '0'},
        output='screen',
        condition=IfCondition(rviz),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_model',
            default_value='usd',
            description=(
                'Robot URDF model: "usd" (exported from Isaac Lab grab_robot.usd), '
                '"same_bom" (procedural hardware BOM), or "legacy" (grab_description).'
            ),
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo Sim server-only without GUI (-s).',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz2 with sim.rviz.',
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
            'world',
            default_value='warehouse.sdf',
            description='SDF world filename inside worlds/ or an absolute path.',
        ),
        DeclareLaunchArgument('x', default_value='0.0', description='Initial X position (m).'),
        DeclareLaunchArgument('y', default_value='0.0', description='Initial Y position (m).'),
        DeclareLaunchArgument('z', default_value='0.02', description='Initial Z position (m).'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Initial yaw (rad).'),
        OpaqueFunction(
            function=_launch_gazebo,
            args=[worlds_dir, models_dir, desc_parent_shares],
        ),
        OpaqueFunction(
            function=_launch_robot_and_controllers,
            args=[sim_share, usd_desc_share, same_bom_desc_share, legacy_desc_share],
        ),
        OpaqueFunction(
            function=_launch_dynamic_obstacles,
            args=[models_dir],
        ),
        bridge,
        rviz2,
    ])
