# ROS 2 Interfaces

Status: ACTIVE (Phase 3 Navigation and Rack Alignment Freeze).

See [ROS2_INTERFACES.md](ROS2_INTERFACES.md) for the complete specification.

## 1. Custom Interface Package (`grab_interfaces`)

### 1.1 `grab_interfaces/action/AlignToRack.action`

Action endpoint: `/grab/align_to_rack`

```
string rack_id
float32 target_standoff_m
float32 lateral_offset_m
float32 distance_tolerance_m
float32 yaw_tolerance_rad
float32 timeout_sec
---
bool success
float32 final_standoff_error_m
float32 final_yaw_error_rad
string message
---
float32 current_standoff_m
float32 standoff_error_m
float32 yaw_error_rad
string phase
```

## 2. Navigation Package (`grab_navigation`) Contracts

- **Frames:** `map` -> `odom` -> `base_footprint` -> `base_link` -> `laser_frame` (`(+0.2229, 0.0000, +0.2341) m`).
- **Footprint:** `[[0.260, 0.140], [0.260, -0.140], [-0.160, -0.140], [-0.160, 0.140]]`.
- **Topics:**
  - `/scan` (`sensor_msgs/msg/LaserScan`)
  - `/map` (`nav_msgs/msg/OccupancyGrid`)
  - `/cmd_vel` (`geometry_msgs/msg/TwistStamped`)
  - `/odom` (`nav_msgs/msg/Odometry`)
- **Actions:**
  - `/navigate_to_pose` (`nav2_msgs/action/NavigateToPose`)
  - `/grab/align_to_rack` (`grab_interfaces/action/AlignToRack`)
