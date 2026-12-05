# TF Tree

Status: CAD-DERIVED (SolidWorks REP-103 assembly export). Actuator limits and optional IMU pose remain ASSUMED pending hardware characterization.

## 1. Conventions

- Coordinate convention: REP-103 (+X forward, +Y left, +Z up)
- Navigation frame chain: `map` -> `odom` -> `base_footprint` -> `base_link` (REP-105)
- Optical camera frame convention: +Z forward out of lens, +X right, +Y down (`rpy = [-pi/2, 0, -pi/2]`)
- Source of truth: `ros2_ws/src/grab_same_bom_description/config/same_bom_dimensions.yaml` and `same_bom_inertial_params.yaml` (real-robot BOM kinematics), and `ros2_ws/src/grab_usd_description/urdf/grab_usd_robot.urdf.xacro` (simulation CAD model). The table below records the baseline CAD frame hierarchy.

## 2. Frame Hierarchy

```text
map (Nav2 / SLAM, external)
  +-- odom (odometry, external)
        +-- base_footprint (virtual ground frame, Z = 0.0000 m)
              +-- base_link [fixed: xyz=(0.0, 0.0, 0.0500)]
                    |-- left_wheel_link [continuous, axis=(0, 1, 0): xyz=(0.0, 0.08055, 0.0)]
                    |-- right_wheel_link [continuous, axis=(0, 1, 0): xyz=(0.0, -0.08055, 0.0)]
                    |-- caster_rear_left_link [fixed: xyz=(-0.1182, 0.0899, -0.0290)]
                    |-- caster_rear_right_link [fixed: xyz=(-0.1182, -0.0869, -0.0290)]
                    |-- caster_front_left_link [fixed: xyz=(0.1145, 0.0899, -0.0290)]
                    |-- caster_front_right_link [fixed: xyz=(0.1145, -0.0869, -0.0290)]
                    |-- rear_rack_link [fixed: xyz=(-0.0999, 0.0, 0.1403)]
                    |     |-- rear_rack_bay_1_link [fixed: xyz=(0.0, 0.0, 0.1755)]
                    |     +-- rear_rack_bay_2_link [fixed: xyz=(0.0, 0.0, 0.3251)]
                    |-- laser_frame [fixed: xyz=(0.2229, 0.0, 0.1841)]
                    |-- imu_link [fixed, optional enable_imu=true: xyz=(0.0, 0.0, 0.0700)] (ASSUMED)
                    +-- mast_rotator_link [revolute, axis=(0, 0, 1): xyz=(0.0951, 0.0, 0.1403)]
                          +-- lift_carriage_link [prismatic, axis=(0, 0, 1): xyz=(0.0, 0.0, 0.1600)]
                                |-- camera_link [fixed: xyz=(0.0454, 0.0011, 0.0011)]
                                |     +-- camera_optical_frame [fixed: xyz=(0,0,0), rpy=(-1.57079632679, 0, -1.57079632679)]
                                +-- suction_head_link [prismatic, axis=(1, 0, 0): xyz=(0.0, 0.0, 0.0)]
                                      +-- suction_tcp_link [fixed: xyz=(0.0637, 0.0019, 0.0219)]
```

## 3. Joint Origins and Kinematic Bounds

| Joint | Parent -> Child | Type | Axis | Origin XYZ (m) | Origin RPY (rad) | Limits / Notes | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `base_footprint_joint` | `base_footprint` -> `base_link` | `fixed` | - | `0.0, 0.0, 0.0500` | `0, 0, 0` | Axle height equals wheel radius `0.0500 m` | CAD-MEASURED |
| `left_wheel_joint` | `base_link` -> `left_wheel_link` | `continuous` | `0 1 0` | `0.0, 0.08055, 0.0` | `0, 0, 0` | Wheel separation `0.1611 m`, radius `0.0500 m`, width `0.0265 m` | CAD-MEASURED (vel/eff ASSUMED: `12.0 rad/s`, `5.0 N*m`) |
| `right_wheel_joint` | `base_link` -> `right_wheel_link` | `continuous` | `0 1 0` | `0.0, -0.08055, 0.0` | `0, 0, 0` | Symmetric with `left_wheel_joint` | CAD-MEASURED (vel/eff ASSUMED: `12.0 rad/s`, `5.0 N*m`) |
| `caster_*_joint` (4x) | `base_link` -> `caster_*_link` | `fixed` | - | See tree above | `0, 0, 0` | Sphere `r = 0.0210 m`, bottom at `Z_footprint = 0.0000 m` | CAD-MEASURED (`mu1/mu2 = 0.01` ASSUMED) |
| `rear_rack_joint` | `base_link` -> `rear_rack_link` | `fixed` | - | `-0.0999, 0.0, 0.1403` | `0, 0, 0` | Top plate at `Z_footprint = 0.6603 m` | CAD-MEASURED |
| `rear_rack_bay_1_joint` | `rear_rack_link` -> `rear_rack_bay_1_link` | `fixed` | - | `0.0, 0.0, 0.1755` | `0, 0, 0` | Lower tote bay (`Z_footprint = 0.3658 m`) | CAD-MEASURED |
| `rear_rack_bay_2_joint` | `rear_rack_link` -> `rear_rack_bay_2_link` | `fixed` | - | `0.0, 0.0, 0.3251` | `0, 0, 0` | Upper tote bay (`Z_footprint = 0.5154 m`) | CAD-MEASURED |
| `laser_joint` | `base_link` -> `laser_frame` | `fixed` | - | `0.2229, 0.0, 0.1841` | `0, 0, 0` | Scan plane `Z_footprint = 0.2341 m`, LiDAR top `0.2438 m` | CAD-MEASURED |
| `imu_joint` | `base_link` -> `imu_link` | `fixed` | - | `0.0, 0.0, 0.0700` | `0, 0, 0` | Only emitted when `enable_imu:=true` (`Z_footprint = 0.1200 m`) | ASSUMED |
| `mast_rotation_joint` | `base_link` -> `mast_rotator_link` | `revolute` | `0 0 1` | `0.0951, 0.0, 0.1403` | `0, 0, 0` | `[-3.1416, 3.1416]` rad (`cap_bottom = 0.6503 m`) | CAD-MEASURED pose; ASSUMED vel/eff (`1.5 rad/s`, `10.0 N*m`) |
| `lift_joint` | `mast_rotator_link` -> `lift_carriage_link` | `prismatic` | `0 0 1` | `0.0, 0.0, 0.1600` | `0, 0, 0` | `[0.0, 0.2700]` m; at `0.0`, min Z is `0.2578 m` (clears LiDAR top `0.2438 m`) | CAD clearance bounds; ASSUMED vel/eff (`0.15 m/s`, `40.0 N`) |
| `camera_joint` | `lift_carriage_link` -> `camera_link` | `fixed` | - | `0.0454, 0.0011, 0.0011` | `0, 0, 0` | Pi Camera NoIR V2 (`640x480`, `hfov = 1.0856 rad` / 62.2 deg) | CAD-MEASURED |
| `camera_optical_joint` | `camera_link` -> `camera_optical_frame` | `fixed` | - | `0.0, 0.0, 0.0` | `-1.57079632679, 0.0, -1.57079632679` | REP-103 optical frame (+Z forward) | CAD-MEASURED / REP-103 |
| `suction_slide_joint` | `lift_carriage_link` -> `suction_head_link` | `prismatic` | `1 0 0` | `0.0, 0.0, 0.0` | `0, 0, 0` | `[0.0, 0.1150]` m forward reach stroke | ASSUMED (`0.20 m/s`, `15.0 N`) |
| `suction_tcp_joint` | `suction_head_link` -> `suction_tcp_link` | `fixed` | - | `0.0637, 0.0019, 0.0219` | `0, 0, 0` | Suction cup contact face TCP | CAD-MEASURED |

## 4. CAD-vs-Assumed Summary

- **CAD-MEASURED**: All link mesh geometries (`meshes/visual/*.stl`), `base_footprint` height, wheel track (`0.1611 m`) and radius (`0.0500 m`), caster coordinates and sphere radius (`0.0210 m`), rear rack and bay heights, LiDAR mounting pose and `0.2438 m` top clearance boundary, mast/lift/camera/suction TCP offsets, and lift vertical clearance envelope (`[0.0, 0.2700] m`).
- **ASSUMED**: Optional `imu_link` pose (`[0.0, 0.0, 0.0700]`), `suction_slide_joint` stroke (`0.1150 m`), all joint velocity/effort/damping/friction parameters, wheel/caster Gazebo friction (`mu1/mu2`), and BOM-derived link masses and primitive inertia boxes in `inertial_params.yaml` (nominal `5.00 kg` total when `enable_imu=false`).
