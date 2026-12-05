# Test Plan

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Build and Static Verification

- `colcon build --symlink-install` succeeds with zero errors
- `colcon test` (`ament_lint_auto` and package unit tests) passes with zero failures

## 2. Simulation Verification

- URDF/TF tree validation in RViz and simulation
- Autonomous navigation and obstacle avoidance in `ros2_ws/src/grab_simulation/worlds/`
- End-to-end perception and mission workflow dry runs

## 3. Hardware Integration Tests

- Bench test of ESP32 protocol link, watchdog timeout, and e-stop cut
- Closed-loop odometry calibration and drive verification
- Stationary perception and pickup verification before full warehouse run
