# TF Tree

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Frame Hierarchy

- `map` -> `odom` -> `base_footprint` -> `base_link`
- `base_link` -> sensor frames (LiDAR, camera, IMU)
- `base_link` -> manipulation/actuator frames (gripper/lift links)

## 2. Conventions

- REP-103 coordinate conventions (X forward, Y left, Z up)
- REP-105 mobile base frame conventions (`map`, `odom`, `base_link`)

## 3. Open Measurements

- Exact static transform offsets and rotations (pending CAD freeze)
- Joint limits and kinematic chain definitions for manipulator (pending CAD freeze)
