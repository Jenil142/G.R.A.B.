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

- every rack footprint (1.80 x 0.45 m) inflated by 0.20 m per side,
- both staging pallets, both safety cones, and the charging dock (each inflated by 0.20 m).

`navigation.launch.py` publishes the mask through `keepout_filter_mask_server` and
`keepout_costmap_filter_info_server` (type 0, base 0.0, multiplier 1.0), managed by
`lifecycle_manager_costmap_filters`, which starts 2 s before the navigation
lifecycle manager. `global_costmap` loads `nav2_costmap_2d::KeepoutFilter`, so goals inside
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

## 5. Two-Mode Warehouse Operations: Mapping vs. Navigation

Status: IMPLEMENTING in simulation (`grab_perception` + `slam_navigation.launch.py`).

To handle unknown or changing warehouses with the frozen BOM (single horizontal
RPLIDAR A1 at Z = 0.234 m + IMX219 monocular camera on `lift_carriage_link`),
operations split into two modes:

1. **Mapping Mode (optional daily morning run, `slam_navigation.launch.py`).**
   - Runs SLAM Toolbox, Nav2, `frontier_explorer_node`, and `semantic_keepout_mapper_node`
     (`grab_perception`).
   - `semantic_keepout_mapper_node` fuses IMX219 detections with `/scan` leg ranges
     (for open-bottom racks) and monocular ground-plane projection (for low pallets
     and cones), publishing live `/semantic_obstacles` (`PointCloud2`) into Nav2's
     `obstacle_layer` so the robot avoids shelves and pallets while mapping.
   - At mapping completion, SLAM saves `slam_generated_map.{pgm,yaml}` and
     `/grab/export_keepout_mask` rasterizes `slam_generated_map_keepout.{pgm,yaml}`
     on the exact same grid. New maps are validated in staging before replacing the
     active map pair.
2. **Navigation Mode (all-day production, `navigation.launch.py`).**
   - Static warehouses skip Mapping Mode and load the stored active map + keepout
     mask directly into AMCL and Nav2 `KeepoutFilter`, keeping Raspberry Pi 4 CPU
     free of continuous navigation vision inference.

