# Navigation Configuration

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Localization and Mapping

- SLAM backend configuration (map generation mode)
- Localization mode (known warehouse map)
- Wheel odometry and IMU fusion strategy

## 2. Nav2 Stack

- Global planner and costmap layers
- Local controller and collision avoidance parameters
- Recovery behaviors and timeout thresholds

## 3. Robot Footprint and Kinematics

- Drive kinematics model and velocity/acceleration limits (pending CAD and motor spec freeze)
- Footprint polygon and inflation radius (pending CAD freeze)

## 4. Keepout Mask (Nav2 KeepoutFilter)

Status: IMPLEMENTED in simulation, not yet run on hardware.

The 2D LiDAR scan plane sits at Z = 0.234 m, but the robot mast is 0.66 m tall.
In a rack aisle the scan sees only the rack legs. It passes under the L1 shelf
at 0.34 m, and it passes over staging pallets that are only 0.14 m tall. Neither
the SLAM map nor the obstacle layer therefore shows these volumes as occupied,
and the planner would happily drive the mast into a shelf or over a pallet.

`maps/slam_generated_map_keepout.{pgm,yaml}` closes that gap. It has the same
grid (resolution, origin, size) as `slam_generated_map.yaml` and marks as keepout
(pixel 0, published as occupancy 100):

- every rack footprint (1.80 x 0.45 m) inflated by 0.10 m per side,
- both staging pallets, both safety cones, and the charging dock (each inflated by 0.10 m).

`navigation.launch.py` publishes the mask through `keepout_filter_mask_server` and
`keepout_costmap_filter_info_server` (type 0, base 0.0, multiplier 1.0), managed by
`lifecycle_manager_costmap_filters`, which starts about 3 s before the navigation
lifecycle manager. Both costmaps load `nav2_costmap_2d::KeepoutFilter`, so goals inside
a keepout cell are refused and paths route around it. Disable with `use_keepout:=false`.

Regenerate after the world changes (run from `ros2_ws`, then rebuild):

```bash
python3 src/grab_navigation/scripts/generate_keepout_mask.py \
  src/grab_simulation/worlds/warehouse_playground_manifest.yaml \
  --world-to-map-offset 4.5 0.0
```

The offset exists because SLAM Toolbox starts its `map` frame at the robot start pose
(world -4.5, 0), so map = world + (4.5, 0). Measured against rack post pixels in the
saved SLAM map, the offset is correct to about 1 cm with zero rotation.

This applies to real warehouses too. Any obstacle that the scan plane cannot see
(overhanging shelves, low pallets, forklift tines, floor cables) needs a mask region
drawn from the facility layout, or a 3D sensor, because the 2D LiDAR will not report it.
