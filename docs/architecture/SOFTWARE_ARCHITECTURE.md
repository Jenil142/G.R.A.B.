# Software Architecture

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Compute Partition

- High-level compute: ROS 2 Lyrical nodes for perception, SLAM, Nav2, mission management, and diagnostics
- Low-level real-time control: ESP32 firmware for motor velocity loops, actuator PWM, encoder sampling, and safety interlocks

## 2. Package Responsibilities

- `grab_interfaces`: Custom ROS 2 messages, services, and actions
- `grab_description`: URDF/Xacro model, collision/visual meshes, and RViz configs
- `grab_hardware`: ROS 2 hardware bridge communicating with ESP32
- `grab_perception`: Camera ingestion, box detection, and QR decoding
- `grab_navigation`: SLAM, localization, and Nav2 configuration
- `grab_mission_manager`: Behavior trees and task execution coordinator
- `grab_diagnostics`: Health aggregation and fault reporting
- `grab_simulation`: Simulation worlds, models, and launch files
- `grab_bringup`: Top-level system launch and parameter loading

## 3. Data and Control Flow

1. Perception and sensors publish observations and robot state.
2. Navigation computes localization and velocity commands.
3. Mission manager sequences navigation, perception, and manipulation actions.
4. Hardware bridge translates ROS 2 commands to ESP32 packets and publishes telemetry.
