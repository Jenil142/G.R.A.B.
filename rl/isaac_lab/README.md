# GRAB-ROBOT Isaac Lab RL Setup (Windows)

This directory prepares the 92 cm GRAB-ROBOT URDF for reinforcement learning in Isaac Lab on Windows without requiring ROS 2 on the training PC.

## Robot Model Summary
- **Standalone URDF:** `ros2_ws/src/grab_usd_description/urdf/grab_usd_robot.urdf` (pure primitive visuals and collisions, zero `package://` dependencies, zero Gazebo plugins).
- **Generator:** `ros2_ws/src/grab_usd_description/scripts/generate_grab_urdf.py` (single source of truth for dimensions and parallel-axis-theorem inertials).
- **Total mass:** `13.6736 kg`, combined floor CoM `(-0.0064, -0.0006, 0.2672) m`, static tipping acceleration `4.169 m/s^2`.
- **Dimensions:** Same base/wheels/casters (`r = 0.05 m`, track `0.24402 m`), `0.92 m` rear rack (4 storage bays + top plate) and `0.92 m` lift mast above chassis deck (`1.0963 m` total height).
- **Actuated joints:**
  - `left_wheel_joint`, `right_wheel_joint` (continuous, velocity control, `±10.472 rad/s`, `25.0 N*m`)
  - `mast_rotation_joint` (continuous, position control, `1.571 rad/s`, `0.412 N*m`)
  - `lift_joint` (prismatic, `[-0.171874, 0.597426] m`, `0.7693 m` stroke, `0.15 m/s`, `150 N`)
  - `suction_slide_joint` (prismatic, `[0.0, 0.165] m`, `0.20 m/s`, `30 N`)

## Quick Start on Windows (PowerShell)

1. Clone the repo:
   ```powershell
   git clone https://github.com/Jenil142/G.R.A.B.
   cd G.R.A.B.
   ```

2. Verify the URDF and physics (pure Python standard library, no ROS 2 needed):
   ```powershell
   python ros2_ws\src\grab_usd_description\scripts\generate_grab_urdf.py --verify
   ```

3. Option A (Direct URDF import in Isaac Lab):
   ```python
   from rl.isaac_lab.grab_robot_cfg import build_grab_robot_cfg
   robot_cfg = build_grab_robot_cfg(use_usd=False)
   ```

4. Option B (Pre-convert to USD for faster multi-env startup):
   ```powershell
   .\rl\isaac_lab\convert_to_usd.ps1 -IsaacLabDir "C:\IsaacLab"
   ```
   Then load with `build_grab_robot_cfg(use_usd=True)`.
