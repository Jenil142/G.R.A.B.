# Copyright 2026 Jenil Bhanderi
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Pure CAD-aligned kinematics for GRAB-ROBOT 3-DOF manipulator and rear slab."""

from dataclasses import dataclass
import math


MANIPULATOR_JOINTS: tuple[str, ...] = (
    'mast_rotation_joint',
    'lift_joint',
    'suction_slide_joint',
)


@dataclass(frozen=True)
class ManipulatorGeometry:
    """Kinematic constants matching grab_usd_robot.urdf.xacro (overridable via YAML)."""

    mast_x_m: float = 0.09392237
    lift_zero_tcp_z_m: float = 0.48400
    tcp_base_radial_m: float = 0.048
    rear_slab_x_m: float = -0.12107321
    rear_slab_y_m: float = 0.00003599
    rear_slab_height_m: float = 0.3331
    mast_continuous: bool = True
    mast_unidirectional: bool = True
    mast_min_rad: float = -math.pi
    mast_max_rad: float = math.pi
    lift_min_m: float = -0.171874
    lift_max_m: float = 0.139426
    slide_min_m: float = 0.0
    slide_max_m: float = 0.165
    camera_x_offset_m: float = 0.041
    camera_z_offset_m: float = 0.00082566
    lift_zero_carriage_z_m: float = 0.46387433
    carriage_plate_top_z_offset_m: float = -0.023
    carriage_plate_thickness_m: float = 0.004
    qr_label_vertical_bias_m: float = 0.0045

    @property
    def lift_zero_plate_top_z_m(self) -> float:
        """Return carriage support plate top surface Z in base_footprint at lift_joint=0."""
        return self.lift_zero_carriage_z_m + self.carriage_plate_top_z_offset_m

    @property
    def tcp_above_plate_m(self) -> float:
        """Return vertical distance from carriage plate top surface up to suction TCP."""
        return self.lift_zero_tcp_z_m - self.lift_zero_plate_top_z_m

    def clamp_mast(self, angle_rad: float) -> float:
        """Clamp mast_rotation_joint angle (unbounded when mast_continuous is True)."""
        if self.mast_continuous:
            return float(angle_rad)
        return max(self.mast_min_rad, min(self.mast_max_rad, float(angle_rad)))

    def forward_mast_target(
        self,
        current_rad: float,
        desired_heading_rad: float,
        tolerance_rad: float = 0.04,
    ) -> float:
        """Compute next forward mast angle >= current_rad matching desired_heading (mod 2*pi).

        Prevents reversing the mast motor: e.g., 0 -> +pi (rear slab) -> +2*pi (front).
        """
        if not self.mast_continuous or not self.mast_unidirectional:
            return self.clamp_mast(desired_heading_rad)

        two_pi = 2.0 * math.pi
        delta = (float(desired_heading_rad) - float(current_rad)) % two_pi
        if delta <= float(tolerance_rad) or (two_pi - delta) <= float(tolerance_rad):
            return float(current_rad)
        return float(current_rad) + delta

    def clamp_lift(self, lift_m: float) -> float:
        """Clamp lift_joint position to URDF limits."""
        return max(self.lift_min_m, min(self.lift_max_m, float(lift_m)))

    def clamp_slide(self, slide_m: float) -> float:
        """Clamp suction_slide_joint extension to URDF limits."""
        return max(self.slide_min_m, min(self.slide_max_m, float(slide_m)))

    def tcp_z_from_lift(self, lift_m: float) -> float:
        """Compute suction_tcp_frame height Z in base_footprint for a lift_joint value."""
        return self.lift_zero_tcp_z_m + float(lift_m)

    def lift_from_tcp_z(self, target_tcp_z_m: float) -> float:
        """Compute clamped lift_joint setpoint to place suction_tcp_frame at target Z."""
        return self.clamp_lift(float(target_tcp_z_m) - self.lift_zero_tcp_z_m)

    def plate_top_z_from_lift(self, lift_m: float) -> float:
        """Compute carriage support plate top Z in base_footprint for a lift_joint value."""
        return self.lift_zero_plate_top_z_m + float(lift_m)

    def lift_from_plate_top_z(self, target_plate_top_z_m: float) -> float:
        """Compute clamped lift_joint setpoint to place carriage plate top at target Z."""
        return self.clamp_lift(
            float(target_plate_top_z_m) - self.lift_zero_plate_top_z_m
        )

    def lift_for_box_pick(
        self,
        box_center_z_m: float,
        box_height_m: float = 0.12,
        plate_clearance_below_base_m: float = 0.002,
    ) -> float:
        """Compute lift_joint so the carriage plate top sits flush/below the box base.

        Aligning the support plate top to (box_base_z - plate_clearance_below_base_m)
        ensures the box slides smoothly onto the carriage plate when pulled by suction,
        rather than catching the front edge of an overly high plate and falling.
        """
        box_base_z = float(box_center_z_m) - 0.5 * float(box_height_m)
        desired_plate_top_z = box_base_z - max(0.0, float(plate_clearance_below_base_m))
        return self.lift_from_plate_top_z(desired_plate_top_z)

    def lift_for_slab_drop(
        self,
        slab_height_m: float | None = None,
        clearance_above_slab_m: float = 0.008,
    ) -> float:
        """Compute lift_joint so carriage plate clears the rear slab for dropping a box."""
        slab_z = (
            self.rear_slab_height_m
            if slab_height_m is None or slab_height_m <= 0.0
            else float(slab_height_m)
        )
        return self.lift_from_plate_top_z(slab_z + float(clearance_above_slab_m))

    def lift_for_slab_pick(
        self,
        slab_height_m: float | None = None,
        plate_bottom_clearance_m: float = 0.001,
    ) -> float:
        """Compute lift_joint so carriage plate bottom clears rear slab when retrieving."""
        slab_z = (
            self.rear_slab_height_m
            if slab_height_m is None or slab_height_m <= 0.0
            else float(slab_height_m)
        )
        # Keep bottom of carriage plate >= slab_z + plate_bottom_clearance_m
        target_plate_top_z = (
            slab_z + self.carriage_plate_thickness_m + max(0.0, float(plate_bottom_clearance_m))
        )
        return self.lift_from_plate_top_z(target_plate_top_z)

    def box_center_z_above_tcp(
        self,
        box_height_m: float = 0.12,
        plate_margin_m: float = 0.002,
    ) -> float:
        """Return box center Z offset above suction_tcp_frame when seated on the plate."""
        return max(
            0.0,
            0.5 * float(box_height_m) - self.tcp_above_plate_m + float(plate_margin_m),
        )

    def slab_box_center_z(
        self,
        slab_height_m: float | None = None,
        box_height_m: float = 0.12,
        clearance_m: float = 0.0,
    ) -> float:
        """Compute target TCP Z to hold/release a box resting on the robot's rear slab."""
        slab_z = (
            self.rear_slab_height_m
            if slab_height_m is None or slab_height_m <= 0.0
            else float(slab_height_m)
        )
        return slab_z + 0.5 * float(box_height_m) + float(clearance_m)

    def rear_slab_mast_angle(self) -> float:
        """Compute mast_rotation_joint angle pointing from mast origin to rear slab."""
        dx = self.rear_slab_x_m - self.mast_x_m
        dy = self.rear_slab_y_m
        return self.clamp_mast(math.atan2(dy, dx))

    def rear_slab_slide_extension(self, box_depth_m: float = 0.12) -> float:
        """Compute suction_slide_joint extension to center a box over the rear slab."""
        radial_center = math.hypot(
            self.rear_slab_x_m - self.mast_x_m, self.rear_slab_y_m
        )
        front_face_radial = radial_center - 0.5 * float(box_depth_m)
        return self.clamp_slide(front_face_radial - self.tcp_base_radial_m)

    def mast_angle_for_base_point(self, target_x_m: float, target_y_m: float) -> float:
        """Compute mast_rotation_joint yaw to face a point (x, y) in base_footprint."""
        dx = float(target_x_m) - self.mast_x_m
        dy = float(target_y_m)
        if math.hypot(dx, dy) < 1e-6:
            return 0.0
        return self.clamp_mast(math.atan2(dy, dx))

    def slide_for_base_point(
        self,
        target_x_m: float,
        target_y_m: float,
        box_depth_m: float = 0.12,
        contact_margin_m: float = 0.005,
    ) -> float:
        """Compute suction_slide_joint extension to reach a box front face at (x, y)."""
        radial_center = math.hypot(
            float(target_x_m) - self.mast_x_m, float(target_y_m)
        )
        front_face_radial = radial_center - 0.5 * float(box_depth_m) + float(contact_margin_m)
        return self.clamp_slide(front_face_radial - self.tcp_base_radial_m)

    def camera_optical_to_base_footprint(
        self,
        x_opt: float,
        y_opt: float,
        z_opt: float,
        mast_rad: float,
        lift_m: float,
    ) -> tuple[float, float, float]:
        """Transform a 3D point from camera_optical_frame to base_footprint analytically.

        In camera_optical_frame: +X right, +Y down, +Z forward.
        In camera_frame (attached to lift_carriage_link): +X forward, +Y left, +Z up.
        """
        cam_x = float(z_opt)
        cam_y = -float(x_opt)
        cam_z = -float(y_opt)

        # In lift_carriage_link frame
        carriage_x = self.camera_x_offset_m + cam_x
        carriage_y = cam_y
        carriage_z = self.camera_z_offset_m + cam_z

        # Rotate by mast_rotation_joint around Z and translate to base_footprint
        c = math.cos(float(mast_rad))
        s = math.sin(float(mast_rad))
        base_x = self.mast_x_m + c * carriage_x - s * carriage_y
        base_y = s * carriage_x + c * carriage_y
        base_z = self.lift_zero_carriage_z_m + float(lift_m) + carriage_z
        return base_x, base_y, base_z


def shortest_angular_diff(target_rad: float, current_rad: float) -> float:
    """Compute signed shortest angular difference (target - current) in [-pi, pi]."""
    diff = float(target_rad) - float(current_rad)
    return math.atan2(math.sin(diff), math.cos(diff))
