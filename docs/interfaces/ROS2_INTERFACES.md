# ROS 2 Interfaces

Status: ACTIVE (Phase 3 Navigation and Rack Alignment Freeze).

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

- **Goal:**
  - `rack_id`: Target rack identifier (`"rack_a"` or `"rack_b"`).
  - `target_standoff_m`: Target perpendicular distance from `laser_frame` to the rack front plane in meters (default `0.45 m` if `<= 0.05 m`).
  - `lateral_offset_m`: Optional lateral offset in meters from visual barcode alignment (`0.0 m` during LiDAR squaring).
  - `distance_tolerance_m`: Acceptable standoff error band in meters (default `0.02 m`).
  - `yaw_tolerance_rad`: Acceptable yaw error band in radians (default `0.03 rad`).
  - `timeout_sec`: Maximum duration in seconds before aborting (default `15.0 s`).
- **Result:**
  - `success`: `true` if the robot settled within `distance_tolerance_m` and `yaw_tolerance_rad`.
  - `final_standoff_error_m`: Measured standoff error at termination (`current_standoff_m - target_standoff_m`).
  - `final_yaw_error_rad`: Measured yaw alignment error at termination in radians.
  - `message`: Diagnostic result summary.
- **Feedback:**
  - `current_standoff_m`: Current estimated perpendicular standoff from `laser_frame` to the rack front plane.
  - `standoff_error_m`: Current standoff error in meters.
  - `yaw_error_rad`: Current yaw error in radians.
  - `phase`: Active controller phase (`"ACQUIRING_SCAN"`, `"ALIGNING_YAW"`, `"ADJUSTING_STANDOFF"`, `"SETTLED"`).

## 2. Navigation Package (`grab_navigation`) Contracts

### 2.1 Coordinate Frames & Footprint
- Global frame: `map`
- Odometry frame: `odom`
- Base frame: `base_footprint`
- Planar LiDAR frame: `laser_frame` at `(+0.2229, 0.0000, +0.2341) m` relative to `base_footprint`
- Exact polygonal CAD footprint in `base_footprint`:
  `[[0.260, 0.140], [0.260, -0.140], [-0.160, -0.140], [-0.160, 0.140]]`

### 2.2 Nodes, Topics, and Actions
- `slam_toolbox` (`mapping.launch.py`): Subscribes to `/scan` (`sensor_msgs/msg/LaserScan`) and `/tf`, publishes `/map` (`nav_msgs/msg/OccupancyGrid`) and `map -> odom` TF.
- `map_server` (`navigation.launch.py`): Serves `maps/warehouse_map.yaml` (`0.05 m/px`, `140 x 140`) on `/map`.
- `amcl` (`navigation.launch.py`): Subscribes to `/scan` and `/map`, initializes at `(0.0, 0.0, 0.0)` in `map`, and broadcasts `map -> odom` TF.
- `bt_navigator`, `planner_server` (`nav2_navfn_planner::NavfnPlanner`), `controller_server` (`nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController`), `behavior_server`, `velocity_smoother`, `collision_monitor`:
  - Expose `/navigate_to_pose` (`nav2_msgs/action/NavigateToPose`) and `/navigate_through_poses`.
  - Velocity pipeline uses `geometry_msgs/msg/TwistStamped` (`enable_stamped_cmd_vel: true`): `controller_server` / `behavior_server` -> `/cmd_vel_nav` -> `velocity_smoother` -> `/cmd_vel_smoothed` -> `collision_monitor` -> `/cmd_vel` (`diff_drive_controller`).
- `rack_aligner` (`rack_aligner_node`):
  - Action server: `/grab/align_to_rack` (`grab_interfaces/action/AlignToRack`).
  - Subscribes to `/scan` (`sensor_msgs/msg/LaserScan`).
  - Publishes `geometry_msgs/msg/TwistStamped` on `/cmd_vel` during terminal rack alignment.

## 3. Manipulation & Isaac Lab RL Contracts (`grab_manipulation`)

### 3.1 Manipulation Action Servers
- `/grab/pick_box` (`grab_interfaces/action/PickBox`):
  - Approaches perceived 3D box pose (from `/grab/qr_target_pose` or goal), extends `suction_slide_joint`, engages vacuum (`/grab/vacuum/set`), retracts, rotates `mast_rotation_joint` 180°, lowers to the robot's rear slab (`rear_slab_height_m = 0.3331 m`), releases vacuum, and stows.
- `/grab/place_box` (`grab_interfaces/action/PlaceBox`):
  - Rotates to the rear slab (`0.3331 m`), picks the stowed box, rotates forward, extends to `dropoff_height_m`, releases vacuum, and stows.

### 3.2 Vacuum & RViz2 Topics
- `/grab/vacuum/set` (`std_srvs/srv/SetBool`): Engage (`true`) or release (`false`) suction.
- `/grab/vacuum/state` (`std_msgs/msg/Bool`): Commanded vacuum state.
- `/grab/vacuum/attached` (`std_msgs/msg/Bool`): Box attachment confirmation (Gazebo bridge).
- `/grab/qr_target_pose` (`geometry_msgs/msg/PoseStamped`): 3D QR target pose in `camera_optical_frame`.
- `/grab/manipulation_markers` (`visualization_msgs/msg/MarkerArray`): RViz2 markers for rear slab (`0.3331 m`), TCP vacuum state, and active target box.

### 3.3 Isaac Lab RL Policy Interface (`policy_interface.py`)
- **RL-Controlled DOFs (`ACT_DIM = 2`, normalized `[-1, 1]`):**
  1. `mast_rotation_joint` (rad)
  2. `lift_joint` (m)
- **Observation Vector (`OBS_DIM = 12`, `float32`):**
  `[mast_pos_rad, mast_vel_rad_s, lift_pos_m, lift_vel_m_s, slide_pos_m, target_mast_rad, target_lift_m, mast_error_rad, lift_error_m, vacuum_engaged, box_attached, phase_norm]`
- **Policy Selection (`sim_full_mission.launch.py`):**
  - Default: `policy_type:=kinematic_baseline` (non-hardcoded proportional kinematic tracker)
  - Isaac Lab RL: `policy_type:=onnx_rl policy_path:=/path/to/policy.onnx`
