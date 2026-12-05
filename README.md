# GRAB-ROBOT

Autonomous mobile warehouse robot software stack built on ROS 2 Lyrical.

## Project Purpose

`GRAB-ROBOT` provides the high-level robotics stack for autonomous warehouse navigation, obstacle avoidance, box and QR perception, mission orchestration, simulation, and hardware bridging to an ESP32 real-time controller.

## Repository Layout

```text
GRAB-ROBOT/
├── docs/                          # Architecture, interfaces, mechanical, safety, and test docs
├── firmware/
│   └── grab_esp32/                # ESP32 real-time motor, encoder, and actuator firmware
├── ros2_ws/
│   └── src/
│       ├── grab_bringup/          # Top-level simulation and real-robot launch files and configs
│       ├── grab_diagnostics/      # Health aggregation and fault monitoring
│       ├── grab_hardware/         # ROS 2 hardware bridge to ESP32 controller
│       ├── grab_interfaces/       # Custom ROS 2 msg, srv, and action definitions
│       ├── grab_mission_manager/  # Mission state machine and waypoint configs
│       ├── grab_navigation/       # SLAM, Nav2, localization, and rack alignment
│       ├── grab_perception/       # Camera pipeline, box detection, and QR decoding
│       ├── grab_same_bom_description/ # Procedural hardware-BOM URDF/Xacro robot model
│       ├── grab_simulation/       # Gazebo Sim worlds, models, controllers, and launch files
│       └── grab_usd_description/  # Exported CAD mesh URDF/Xacro robot model
├── tools/
│   └── pi_deploy/                 # Raspberry Pi provisioning, sync, udev rules, and demo scripts
└── README.md
```

## Build and Test (ROS 2 Lyrical)

Build all packages from `ros2_ws`:

```bash
cd /home/jenil/GRAB-ROBOT/ros2_ws
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
```

Run tests and linters:

```bash
cd /home/jenil/GRAB-ROBOT/ros2_ws
source install/setup.bash
colcon test
colcon test-result --verbose
```

Verify package discovery:

```bash
ros2 pkg list | grep ^grab_
```
