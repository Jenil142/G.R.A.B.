#!/usr/bin/env python3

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

"""Publish periodic Y-axis patrol velocities for Gazebo dynamic AMR obstacles."""

from geometry_msgs.msg import Twist
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


def compute_patrol_velocity(
    elapsed_sec: float,
    speed: float,
    leg_sec: float,
    pause_sec: float,
    phase_offset_sec: float = 0.0,
) -> float:
    """Compute signed linear.y patrol velocity for a periodic back-and-forth cycle."""
    half_cycle = leg_sec + pause_sec
    cycle = 2.0 * half_cycle
    if leg_sec <= 0.0 or cycle <= 0.0 or speed == 0.0:
        return 0.0

    t = (elapsed_sec + phase_offset_sec) % cycle
    if t < leg_sec:
        return speed
    if t < half_cycle:
        return 0.0
    if t < half_cycle + leg_sec:
        return -speed
    return 0.0


class DynamicObstaclePatrolNode(Node):
    """Drive patrolling Gazebo AMR obstacles along linear.y using ROS clock time."""

    def __init__(self) -> None:
        """Initialize patrol parameters, velocity publishers, and control timer."""
        super().__init__('dynamic_obstacle_patrol')
        self.declare_parameter(
            'bot_topics',
            ['/dynamic_bot_1/cmd_vel', '/dynamic_bot_2/cmd_vel'],
        )
        self.declare_parameter('patrol_speed', 0.30)
        self.declare_parameter('patrol_leg_sec', 6.0)
        self.declare_parameter('pause_sec', 1.0)

        topics = list(self.get_parameter('bot_topics').value)
        self._speed = float(self.get_parameter('patrol_speed').value)
        self._leg_sec = float(self.get_parameter('patrol_leg_sec').value)
        self._pause_sec = float(self.get_parameter('pause_sec').value)
        self._half_cycle = self._leg_sec + self._pause_sec

        self._bot_pubs = [
            (
                self.create_publisher(Twist, topic, 10),
                float(idx % 2) * self._half_cycle,
            )
            for idx, topic in enumerate(topics)
        ]
        self._start_time_ns = None
        self._timer = self.create_timer(0.1, self._on_timer)

    def _on_timer(self) -> None:
        """Compute current patrol velocities from ROS clock and publish Twist commands."""
        now_ns = self.get_clock().now().nanoseconds
        if now_ns <= 0:
            return
        if self._start_time_ns is None or now_ns < self._start_time_ns:
            self._start_time_ns = now_ns

        elapsed_sec = (now_ns - self._start_time_ns) * 1e-9
        for pub, phase_offset_sec in self._bot_pubs:
            msg = Twist()
            msg.linear.y = compute_patrol_velocity(
                elapsed_sec=elapsed_sec,
                speed=self._speed,
                leg_sec=self._leg_sec,
                pause_sec=self._pause_sec,
                phase_offset_sec=phase_offset_sec,
            )
            pub.publish(msg)


def main(args=None) -> None:
    """Entry point for dynamic_obstacle_patrol node."""
    rclpy.init(args=args)
    node = DynamicObstaclePatrolNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
