# ROS 2 Interfaces

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Custom Interface Package (`grab_interfaces`)

- `msg/`: Custom state, detection, and telemetry messages
- `srv/`: Synchronous configuration and query services
- `action/`: Preemptible navigation, perception, and manipulation actions

## 2. Standard Topic Contracts (Planned)

- `/cmd_vel`: Base velocity commands
- `/odom`: Wheel/fused odometry
- `/scan`: Planar LiDAR scan
- `/tf` and `/tf_static`: Coordinate transforms
- `/diagnostics`: Aggregated node health

## 3. Freeze Criteria

- Message fields, units, and action feedback/result schemas must be frozen before cross-package implementation.
