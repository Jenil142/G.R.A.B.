"""ROS 2 launch file to display the USD-exported GRAB-ROBOT URDF in RViz2."""

from pathlib import Path

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Launch robot_state_publisher, joint_state_publisher_gui, and rviz2."""
    urdf_path = Path(__file__).resolve().parent / "grab_robot.urdf"
    robot_description = urdf_path.read_text(encoding="utf-8")
    rviz_config = "/home/jenil/GRAB-ROBOT/ros2_ws/src/grab_description/rviz/view_robot.rviz"

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description}],
    )

    joint_state_publisher_gui = Node(
        package="joint_state_publisher_gui",
        executable="joint_state_publisher_gui",
        output="screen",
    )

    rviz2 = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", rviz_config],
        additional_env={"QT_ENABLE_HIGHDPI_SCALING": "0"},
        output="screen",
    )

    return LaunchDescription([
        robot_state_publisher,
        joint_state_publisher_gui,
        rviz2,
    ])
