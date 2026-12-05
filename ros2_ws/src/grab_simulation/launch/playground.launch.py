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

"""Launch GRAB-ROBOT inside the multi-aisle warehouse playground."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Generate launch description for the GRAB-ROBOT multi-aisle warehouse playground."""
    sim_share = get_package_share_directory('grab_simulation')
    sim_launch_path = os.path.join(sim_share, 'launch', 'sim.launch.py')

    sim_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(sim_launch_path),
        launch_arguments={
            'robot_model': LaunchConfiguration('robot_model'),
            'world': LaunchConfiguration('world'),
            'headless': LaunchConfiguration('headless'),
            'rviz': LaunchConfiguration('rviz'),
            'enable_imu': LaunchConfiguration('enable_imu'),
            'dynamic_obstacles': LaunchConfiguration('dynamic_obstacles'),
            'x': LaunchConfiguration('x'),
            'y': LaunchConfiguration('y'),
            'z': LaunchConfiguration('z'),
            'yaw': LaunchConfiguration('yaw'),
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_model',
            default_value='usd',
            description='Robot URDF model: "usd", "same_bom", or "legacy".',
        ),
        DeclareLaunchArgument(
            'world',
            default_value='warehouse_playground.sdf',
            description='SDF world filename inside worlds/ or an absolute path.',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo Sim server-only without GUI (-s).',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='false',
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
        DeclareLaunchArgument('x', default_value='-4.5', description='Initial X position (m).'),
        DeclareLaunchArgument('y', default_value='0.0', description='Initial Y position (m).'),
        DeclareLaunchArgument('z', default_value='0.02', description='Initial Z position (m).'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Initial yaw (rad).'),
        sim_include,
    ])
