#!/usr/bin/env python3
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
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Deterministic URDF/Xacro generator for the 92 cm GRAB-ROBOT platform."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


Vec3 = tuple[float, float, float]
Inertia6 = tuple[float, float, float, float, float, float]


def _fmt(val: float) -> str:
    """Format a float cleanly without scientific notation noise."""
    if abs(val) < 1e-12:
        return '0'
    text = f'{val:.8f}'.rstrip('0').rstrip('.')
    return '0' if text == '-0' else text


def _fmt_inertia(val: float) -> str:
    """Format an inertia tensor component with 10 decimal digits."""
    if abs(val) < 1e-12:
        return '0'
    text = f'{val:.10f}'.rstrip('0').rstrip('.')
    return '0' if text == '-0' else text


def _vec_str(v: Vec3) -> str:
    return f'{_fmt(v[0])} {_fmt(v[1])} {_fmt(v[2])}'


@dataclass(frozen=True)
class RigidBody:
    """Rigid body inertial properties in a link frame."""

    mass: float
    com: Vec3
    inertia: Inertia6  # (ixx, ixy, ixz, iyy, iyz, izz) about com

    def as_matrix_at_origin(self) -> list[list[float]]:
        """Shift inertia tensor from CoM to link origin via parallel-axis theorem."""
        ixx, ixy, ixz, iyy, iyz, izz = self.inertia
        cx, cy, cz = self.com
        m = self.mass
        return [
            [ixx + m * (cy * cy + cz * cz), ixy - m * cx * cy, ixz - m * cx * cz],
            [ixy - m * cx * cy, iyy + m * (cx * cx + cz * cz), iyz - m * cy * cz],
            [ixz - m * cx * cz, iyz - m * cy * cz, izz + m * (cx * cx + cy * cy)],
        ]

    def eigenvalues(self) -> list[float]:
        """Compute eigenvalues of the 3x3 symmetric inertia tensor (Jacobi)."""
        ixx, ixy, ixz, iyy, iyz, izz = self.inertia
        a = [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ]
        for _ in range(50):
            # Find largest off-diagonal entry
            p, q = 0, 1
            max_val = abs(a[0][1])
            for i, j in ((0, 2), (1, 2)):
                if abs(a[i][j]) > max_val:
                    max_val = abs(a[i][j])
                    p, q = i, j
            if max_val < 1e-15:
                break
            diff = a[q][q] - a[p][p]
            if abs(a[p][q]) < abs(diff) * 1e-18:
                t = a[p][q] / diff
            else:
                phi = diff / (2.0 * a[p][q])
                t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
                if phi < 0.0:
                    t = -t
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c
            tau = s / (1.0 + c)
            h = t * a[p][q]
            a[p][p] -= h
            a[q][q] += h
            a[p][q] = 0.0
            a[q][p] = 0.0
            for r in range(3):
                if r != p and r != q:
                    arp = a[r][p]
                    arq = a[r][q]
                    a[r][p] = a[p][r] = arp - s * (arq + tau * arp)
                    a[r][q] = a[q][r] = arq + s * (arp - tau * arq)
        return sorted([a[0][0], a[1][1], a[2][2]])


@dataclass(frozen=True)
class BoxComponent:
    """Solid rectangular prism component aligned with link axes."""

    size: Vec3
    center: Vec3
    density: float

    def to_rigid_body(self) -> RigidBody:
        """Compute mass and principal inertia tensor about component center."""
        sx, sy, sz = self.size
        m = self.density * sx * sy * sz
        ixx = (1.0 / 12.0) * m * (sy * sy + sz * sz)
        iyy = (1.0 / 12.0) * m * (sx * sx + sz * sz)
        izz = (1.0 / 12.0) * m * (sx * sx + sy * sy)
        return RigidBody(mass=m, com=self.center, inertia=(ixx, 0.0, 0.0, iyy, 0.0, izz))


@dataclass(frozen=True)
class CylinderComponent:
    """Solid or hollow cylinder component aligned with link Z axis."""

    outer_radius: float
    length: float
    center: Vec3
    density: float
    inner_radius: float = 0.0

    def to_rigid_body(self) -> RigidBody:
        """Compute mass and principal inertia tensor about component center."""
        ro = self.outer_radius
        ri = self.inner_radius
        L = self.length
        area = math.pi * (ro * ro - ri * ri)
        m = self.density * area * L
        r_sq_sum = ro * ro + ri * ri
        ixx = (1.0 / 12.0) * m * (3.0 * r_sq_sum + L * L)
        iyy = ixx
        izz = 0.5 * m * r_sq_sum
        return RigidBody(mass=m, com=self.center, inertia=(ixx, 0.0, 0.0, iyy, 0.0, izz))


def combine_rigid_bodies(terms: list[tuple[float, RigidBody]]) -> RigidBody:
    """Combine signed RigidBody terms (+1 add, -1 remove) via parallel-axis theorem."""
    total_mass = sum(sign * body.mass for sign, body in terms)
    if total_mass <= 0.0:
        raise ValueError(f'Composite mass must be positive, got {total_mass}')

    cx = sum(sign * body.mass * body.com[0] for sign, body in terms) / total_mass
    cy = sum(sign * body.mass * body.com[1] for sign, body in terms) / total_mass
    cz = sum(sign * body.mass * body.com[2] for sign, body in terms) / total_mass

    i0 = [[0.0, 0.0, 0.0] for _ in range(3)]
    for sign, body in terms:
        bm = body.as_matrix_at_origin()
        for r in range(3):
            for c in range(3):
                i0[r][c] += sign * bm[r][c]

    # Shift from link origin back to composite CoM
    shift = [
        [total_mass * (cy * cy + cz * cz), -total_mass * cx * cy, -total_mass * cx * cz],
        [-total_mass * cx * cy, total_mass * (cx * cx + cz * cz), -total_mass * cy * cz],
        [-total_mass * cx * cz, -total_mass * cy * cz, total_mass * (cx * cx + cy * cy)],
    ]
    ic = [[i0[r][c] - shift[r][c] for c in range(3)] for r in range(3)]
    return RigidBody(
        mass=total_mass,
        com=(cx, cy, cz),
        inertia=(ic[0][0], ic[0][1], ic[0][2], ic[1][1], ic[1][2], ic[2][2]),
    )


@dataclass(frozen=True)
class RobotSpec:
    """Single source of truth for the 92 cm GRAB-ROBOT geometry and physics."""

    robot_name: str = 'grab_usd_robot'

    # Base / chassis
    wheel_radius_m: float = 0.05
    wheel_width_m: float = 0.0265
    wheel_half_track_m: float = 0.12201
    chassis_size_m: Vec3 = (0.31999999, 0.30000001, 0.14)
    chassis_origin_m: Vec3 = (-0.00107763, 0.00003377, 0.0563001)
    deck_top_z_m: float = 0.1263001

    # Rear rack (92 cm above chassis deck)
    rack_height_m: float = 0.92
    old_rack_height_m: float = 0.47
    pillar_radius_m: float = 0.01065
    pillar_wall_m: float = 0.002
    pillar_xy_m: tuple[tuple[float, float], ...] = (
        (-0.14357321, -0.12746401),
        (-0.14357321, 0.12753599),
        (-0.05857321, 0.12753599),
        (-0.05857321, -0.12746401),
    )
    shelf_size_m: Vec3 = (0.16, 0.28, 0.006)
    shelf_xy_m: tuple[float, float] = (-0.12107321, 0.00003599)
    bay_1_frame_z_m: float = 0.28476034
    bay_pitch_z_m: float = 0.1896
    old_bay_2_center_z_m: float = 0.43139625
    top_plate_size_m: Vec3 = (0.12, 0.28, 0.006)
    top_plate_xy_m: tuple[float, float] = (-0.10107321, 0.00003599)
    old_top_plate_z_m: float = 0.5763001
    top_plate_z_m: float = 1.0433001

    # Material densities (kg / m^3)
    al_6061_density: float = 2700.0
    steel_density: float = 7850.0
    shelf_density: float = 1300.0

    # Mast & lift (92 cm column)
    mast_origin_m: Vec3 = (0.09392237, 0.0, 0.1263001)
    mast_height_m: float = 0.92
    old_mast_height_m: float = 0.459
    mast_col_xy_m: float = 0.0753
    mast_guide_rod_radius_m: float = 0.0045
    mast_guide_rod_offset_m: float = 0.028
    mast_leadscrew_radius_m: float = 0.004
    mast_top_cap_size_m: Vec3 = (0.0753, 0.0753, 0.012)
    mast_top_cap_density: float = 1200.0

    # Joint limits & dynamics
    wheel_effort_nm: float = 25.0
    wheel_velocity_rad_s: float = 10.47197551
    mast_effort_nm: float = 0.412
    mast_velocity_rad_s: float = 1.57079633
    mast_damping: float = 0.1
    mast_friction: float = 0.05
    lift_origin_z_m: float = 0.28757423
    lift_lower_m: float = -0.17187434
    lift_upper_m: float = 0.59742577
    lift_effort_n: float = 150.0
    lift_velocity_m_s: float = 0.15000001
    lift_damping: float = 0.2
    lift_friction: float = 0.1
    slide_origin_m: Vec3 = (0.024, 0.0, 0.02012566)
    slide_lower_m: float = 0.0
    slide_upper_m: float = 0.16500001
    slide_effort_n: float = 30.0
    slide_velocity_m_s: float = 0.2
    slide_damping: float = 0.2
    slide_friction: float = 0.05

    # Casters
    caster_wheel_radius_m: float = 0.0108
    caster_swivel_z_m: float = -0.0149
    caster_wheel_offset_z_m: float = -0.0240999
    caster_positions_xy: tuple[tuple[str, float, float], ...] = (
        ('caster_front_left', 0.12, 0.122),
        ('caster_front_right', 0.12, -0.122),
        ('caster_rear_left', -0.12, 0.122),
        ('caster_rear_right', -0.12, -0.122),
    )

    # Sensors & TCP
    imu_origin_m: Vec3 = (0.0, 0.0, 0.07)
    laser_origin_m: Vec3 = (0.21, 0.0, 0.1841)
    camera_origin_m: Vec3 = (0.041, 0.0, 0.00082566)
    suction_tcp_origin_m: Vec3 = (0.024, 0.0, 0.0)

    def bay_frame_zs(self) -> tuple[float, float, float, float]:
        """Return Z coordinates of the 4 rear rack bay top surfaces in base_link."""
        return tuple(
            self.bay_1_frame_z_m + i * self.bay_pitch_z_m for i in range(4)
        )  # type: ignore[return-value]

    def shelf_center_zs(self) -> tuple[float, float, float, float]:
        """Return Z coordinates of the 4 shelf collision/visual centers in base_link."""
        half_t = 0.5 * self.shelf_size_m[2]
        return tuple(z - half_t for z in self.bay_frame_zs())  # type: ignore[return-value]

    def compute_base_link_inertial(self) -> RigidBody:
        """Compute exact composite base_link inertial via parallel-axis theorem."""
        baseline = RigidBody(
            mass=9.54065228,
            com=(-0.01952922, -0.00083553, 0.08800935),
            inertia=(
                0.252286606,
                -0.0003979817,
                0.0282076174,
                0.2799879521,
                -0.0007990311,
                0.1972222636,
            ),
        )
        terms: list[tuple[float, RigidBody]] = [(1.0, baseline)]

        # Remove old Bay 2 shelf and old top plate
        sx, sy = self.shelf_xy_m
        tx, ty = self.top_plate_xy_m
        terms.append((
            -1.0,
            BoxComponent(
                size=self.shelf_size_m,
                center=(sx, sy, self.old_bay_2_center_z_m),
                density=self.shelf_density,
            ).to_rigid_body(),
        ))
        terms.append((
            -1.0,
            BoxComponent(
                size=self.top_plate_size_m,
                center=(tx, ty, self.old_top_plate_z_m),
                density=self.shelf_density,
            ).to_rigid_body(),
        ))

        # Add 4 extended 6061-T6 aluminum tube segments (+0.45 m each)
        ext_len = self.rack_height_m - self.old_rack_height_m
        ext_center_z = self.deck_top_z_m + self.old_rack_height_m + 0.5 * ext_len
        inner_r = self.pillar_radius_m - self.pillar_wall_m
        for px, py in self.pillar_xy_m:
            terms.append((
                1.0,
                CylinderComponent(
                    outer_radius=self.pillar_radius_m,
                    inner_radius=inner_r,
                    length=ext_len,
                    center=(px, py, ext_center_z),
                    density=self.al_6061_density,
                ).to_rigid_body(),
            ))

        # Add new Bay 2, Bay 3, Bay 4 shelves (Bay 1 is unchanged in baseline)
        for shelf_z in self.shelf_center_zs()[1:]:
            terms.append((
                1.0,
                BoxComponent(
                    size=self.shelf_size_m,
                    center=(sx, sy, shelf_z),
                    density=self.shelf_density,
                ).to_rigid_body(),
            ))

        # Add relocated top plate
        terms.append((
            1.0,
            BoxComponent(
                size=self.top_plate_size_m,
                center=(tx, ty, self.top_plate_z_m),
                density=self.shelf_density,
            ).to_rigid_body(),
        ))
        return combine_rigid_bodies(terms)

    def compute_mast_rotator_inertial(self) -> RigidBody:
        """Compute exact composite mast_rotator_link inertial via parallel-axis theorem."""
        baseline = RigidBody(
            mass=1.47044468,
            com=(0.00000958, 0.00000605, 0.10773686),
            inertia=(
                0.029683884,
                0.0000000007,
                0.0000011792,
                0.0296838825,
                -0.000001782,
                0.0013981387,
            ),
        )
        terms: list[tuple[float, RigidBody]] = [(1.0, baseline)]

        ext_len = self.mast_height_m - self.old_mast_height_m
        ext_center_z = self.old_mast_height_m + 0.5 * ext_len

        # Remove old top cap, add relocated top cap at 92 cm top
        old_cap_z = self.old_mast_height_m - 0.5 * self.mast_top_cap_size_m[2]
        new_cap_z = self.mast_height_m - 0.5 * self.mast_top_cap_size_m[2]
        terms.append((
            -1.0,
            BoxComponent(
                size=self.mast_top_cap_size_m,
                center=(0.0, 0.0, old_cap_z),
                density=self.mast_top_cap_density,
            ).to_rigid_body(),
        ))
        terms.append((
            1.0,
            BoxComponent(
                size=self.mast_top_cap_size_m,
                center=(0.0, 0.0, new_cap_z),
                density=self.mast_top_cap_density,
            ).to_rigid_body(),
        ))

        # Add 4 extended 6061-T6 guide rod segments
        off = self.mast_guide_rod_offset_m
        for gx, gy in ((off, 0.0), (-off, 0.0), (0.0, off), (0.0, -off)):
            terms.append((
                1.0,
                CylinderComponent(
                    outer_radius=self.mast_guide_rod_radius_m,
                    length=ext_len,
                    center=(gx, gy, ext_center_z),
                    density=self.al_6061_density,
                ).to_rigid_body(),
            ))

        # Add extended steel T8 leadscrew segment
        terms.append((
            1.0,
            CylinderComponent(
                outer_radius=self.mast_leadscrew_radius_m,
                length=ext_len,
                center=(0.0, 0.0, ext_center_z),
                density=self.steel_density,
            ).to_rigid_body(),
        ))
        return combine_rigid_bodies(terms)


MATERIALS: tuple[tuple[str, str], ...] = (
    ('chassis_dark', '0.16 0.18 0.21 1.0'),
    ('aluminum_silver', '0.76 0.78 0.81 1.0'),
    ('steel_dark', '0.35 0.37 0.40 1.0'),
    ('shelf_slate', '0.28 0.33 0.38 1.0'),
    ('rubber_black', '0.10 0.10 0.11 1.0'),
    ('accent_orange', '0.90 0.42 0.10 1.0'),
    ('sensor_blue', '0.12 0.38 0.72 1.0'),
)


def _inertial_xml(body: RigidBody, indent: str = '    ') -> list[str]:
    ixx, ixy, ixz, iyy, iyz, izz = body.inertia
    return [
        f'{indent}<inertial>',
        f'{indent}  <origin xyz="{_vec_str(body.com)}" rpy="0 0 0"/>',
        f'{indent}  <mass value="{_fmt(body.mass)}"/>',
        (
            f'{indent}  <inertia ixx="{_fmt_inertia(ixx)}" ixy="{_fmt_inertia(ixy)}" '
            f'ixz="{_fmt_inertia(ixz)}" iyy="{_fmt_inertia(iyy)}" '
            f'iyz="{_fmt_inertia(iyz)}" izz="{_fmt_inertia(izz)}"/>'
        ),
        f'{indent}</inertial>',
    ]


def _box_geom(
    tag: str,
    origin: Vec3,
    size: Vec3,
    rpy: Vec3 = (0.0, 0.0, 0.0),
    material: str | None = None,
    indent: str = '    ',
) -> list[str]:
    lines = [
        f'{indent}<{tag}>',
        f'{indent}  <origin xyz="{_vec_str(origin)}" rpy="{_vec_str(rpy)}"/>',
        f'{indent}  <geometry>',
        f'{indent}    <box size="{_vec_str(size)}"/>',
        f'{indent}  </geometry>',
    ]
    if material is not None:
        lines.append(f'{indent}  <material name="{material}"/>')
    lines.append(f'{indent}</{tag}>')
    return lines


def _cyl_geom(
    tag: str,
    origin: Vec3,
    radius: float,
    length: float,
    rpy: Vec3 = (0.0, 0.0, 0.0),
    material: str | None = None,
    indent: str = '    ',
) -> list[str]:
    lines = [
        f'{indent}<{tag}>',
        f'{indent}  <origin xyz="{_vec_str(origin)}" rpy="{_vec_str(rpy)}"/>',
        f'{indent}  <geometry>',
        f'{indent}    <cylinder radius="{_fmt(radius)}" length="{_fmt(length)}"/>',
        f'{indent}  </geometry>',
    ]
    if material is not None:
        lines.append(f'{indent}  <material name="{material}"/>')
    lines.append(f'{indent}</{tag}>')
    return lines


def _sphere_geom(
    tag: str,
    origin: Vec3,
    radius: float,
    rpy: Vec3 = (0.0, 0.0, 0.0),
    material: str | None = None,
    indent: str = '    ',
) -> list[str]:
    lines = [
        f'{indent}<{tag}>',
        f'{indent}  <origin xyz="{_vec_str(origin)}" rpy="{_vec_str(rpy)}"/>',
        f'{indent}  <geometry>',
        f'{indent}    <sphere radius="{_fmt(radius)}"/>',
        f'{indent}  </geometry>',
    ]
    if material is not None:
        lines.append(f'{indent}  <material name="{material}"/>')
    lines.append(f'{indent}</{tag}>')
    return lines


def render_urdf(spec: RobotSpec, *, is_xacro: bool) -> str:
    """Render either standalone Isaac Lab URDF or ROS 2 / Gazebo Xacro."""
    p = '${prefix}' if is_xacro else ''
    lines: list[str] = ['<?xml version="1.0"?>']
    if is_xacro:
        lines.append(
            f'<robot name="{spec.robot_name}" xmlns:xacro="http://www.ros.org/wiki/xacro">'
        )
        lines.extend([
            '  <xacro:arg name="prefix" default=""/>',
            '  <xacro:arg name="use_sim" default="false"/>',
            '  <xacro:arg name="enable_imu" default="false"/>',
            '  <xacro:arg name="controllers_file" default=""/>',
            '  <xacro:arg name="serial_port" default="/dev/grab_esp32"/>',
            '  <xacro:arg name="baud_rate" default="115200"/>',
            '  <xacro:arg name="use_mock_hardware" default="false"/>',
            '  <xacro:property name="prefix" value="$(arg prefix)"/>',
            '  <xacro:property name="use_sim" value="$(arg use_sim)"/>',
            '  <xacro:property name="enable_imu" value="$(arg enable_imu)"/>',
            '  <xacro:property name="controllers_file" value="$(arg controllers_file)"/>',
            '  <xacro:property name="serial_port" value="$(arg serial_port)"/>',
            '  <xacro:property name="baud_rate" value="$(arg baud_rate)"/>',
            '  <xacro:property name="use_mock_hardware" value="$(arg use_mock_hardware)"/>',
        ])
    else:
        lines.append(f'<robot name="{spec.robot_name}">')

    # Named materials (top-level URDF material definitions)
    for mat_name, rgba in MATERIALS:
        lines.extend([
            f'  <material name="{mat_name}">',
            f'    <color rgba="{rgba}"/>',
            '  </material>',
        ])

    # base_footprint & base_footprint_joint
    lines.extend([
        f'  <link name="{p}base_footprint"/>',
        f'  <joint name="{p}base_footprint_joint" type="fixed">',
        f'    <parent link="{p}base_footprint"/>',
        f'    <child link="{p}base_link"/>',
        f'    <origin xyz="0 0 {_fmt(spec.wheel_radius_m)}" rpy="0 0 0"/>',
        '  </joint>',
    ])

    # base_link
    base_body = spec.compute_base_link_inertial()
    pillar_center_z = spec.deck_top_z_m + 0.5 * spec.rack_height_m
    shelf_zs = spec.shelf_center_zs()
    sx, sy = spec.shelf_xy_m
    tx, ty = spec.top_plate_xy_m

    lines.append(f'  <link name="{p}base_link">')
    lines.extend(_inertial_xml(base_body))
    # Visuals: chassis body + 4 pillars + top plate + 4 shelves
    lines.extend(_box_geom('visual', spec.chassis_origin_m, spec.chassis_size_m,
                           material='chassis_dark'))
    for px, py in spec.pillar_xy_m:
        lines.extend(_cyl_geom('visual', (px, py, pillar_center_z),
                               spec.pillar_radius_m, spec.rack_height_m,
                               material='aluminum_silver'))
    lines.extend(_box_geom('visual', (tx, ty, spec.top_plate_z_m), spec.top_plate_size_m,
                           material='shelf_slate'))
    for sz in shelf_zs:
        lines.extend(_box_geom('visual', (sx, sy, sz), spec.shelf_size_m,
                               material='shelf_slate'))
    # Collisions: chassis body + 4 pillars + top plate + 4 shelves
    lines.extend(_box_geom('collision', spec.chassis_origin_m, spec.chassis_size_m))
    for px, py in spec.pillar_xy_m:
        lines.extend(_cyl_geom('collision', (px, py, pillar_center_z),
                               spec.pillar_radius_m, spec.rack_height_m))
    lines.extend(_box_geom('collision', (tx, ty, spec.top_plate_z_m), spec.top_plate_size_m))
    for sz in shelf_zs:
        lines.extend(_box_geom('collision', (sx, sy, sz), spec.shelf_size_m))
    lines.append('  </link>')

    # Drive wheels
    wheel_body = RigidBody(
        mass=0.15945596,
        com=(0.0, 0.0, 0.0),
        inertia=(0.0001339774, 0.0, 0.0, 0.0002502943, 0.0, 0.0001339774),
    )
    half_pi = 1.57079633
    for wname in ('left_wheel_link', 'right_wheel_link'):
        lines.append(f'  <link name="{p}{wname}">')
        lines.extend(_inertial_xml(wheel_body))
        lines.extend(_cyl_geom('visual', (0.0, 0.0, 0.0), spec.wheel_radius_m,
                               spec.wheel_width_m, rpy=(half_pi, 0.0, 0.0),
                               material='rubber_black'))
        lines.extend(_cyl_geom('visual', (0.0, 0.0, 0.0), 0.028,
                               spec.wheel_width_m + 0.002, rpy=(half_pi, 0.0, 0.0),
                               material='aluminum_silver'))
        lines.extend(_sphere_geom('collision', (0.0, 0.0, 0.0), spec.wheel_radius_m))
        lines.append('  </link>')

    # mast_rotator_link (92 cm column)
    mast_body = spec.compute_mast_rotator_inertial()
    rod_len = spec.mast_height_m - 0.016
    rod_center_z = 0.016 + 0.5 * rod_len
    cap_z = spec.mast_height_m - 0.5 * spec.mast_top_cap_size_m[2]
    off = spec.mast_guide_rod_offset_m

    lines.append(f'  <link name="{p}mast_rotator_link">')
    lines.extend(_inertial_xml(mast_body))
    # Visuals: base rotary disc + hub + 4 diamond guide rods + central T8 leadscrew + top cap
    lines.extend(_cyl_geom('visual', (0.0, 0.0, 0.008), 0.045, 0.016,
                           material='steel_dark'))
    lines.extend(_box_geom('visual', (0.0, 0.0, 0.0237499), (0.0573, 0.0573, 0.0495),
                           rpy=(0.0, 0.0, 0.78539831), material='chassis_dark'))
    for gx, gy in ((off, 0.0), (-off, 0.0), (0.0, off), (0.0, -off)):
        lines.extend(_cyl_geom('visual', (gx, gy, rod_center_z),
                               spec.mast_guide_rod_radius_m, rod_len,
                               material='aluminum_silver'))
    lines.extend(_cyl_geom('visual', (0.0, 0.0, rod_center_z),
                           spec.mast_leadscrew_radius_m, rod_len,
                           material='steel_dark'))
    lines.extend(_box_geom('visual', (0.0, 0.0, cap_z), spec.mast_top_cap_size_m,
                           material='chassis_dark'))
    # Collisions: 92 cm column bounding box + base rotary hub
    lines.extend(_box_geom('collision', (0.0, 0.0, 0.5 * spec.mast_height_m),
                           (spec.mast_col_xy_m, spec.mast_col_xy_m, spec.mast_height_m)))
    lines.extend(_box_geom('collision', (0.0, 0.0, 0.0237499), (0.0573, 0.0573, 0.0495),
                           rpy=(0.0, 0.0, 0.78539831)))
    lines.append('  </link>')

    # lift_carriage_link
    carriage_body = RigidBody(
        mass=0.35487881,
        com=(0.03374236, 0.00002519, -0.01071038),
        inertia=(
            0.0007872385,
            0.0000000411,
            0.000067508,
            0.0006250129,
            -0.0000000335,
            0.0012476734,
        ),
    )
    lines.append(f'  <link name="{p}lift_carriage_link">')
    lines.extend(_inertial_xml(carriage_body))
    lines.extend(_box_geom('visual', (0.03375, 0.00003377, 0.0), (0.17749999, 0.12, 0.054),
                           material='accent_orange'))
    lines.extend(_box_geom('visual', (0.0975, 0.0, -0.025), (0.115, 0.148, 0.004),
                           material='aluminum_silver'))
    lines.extend(_box_geom('collision', (0.03375, 0.00003377, 0.0), (0.17749999, 0.12, 0.054)))
    lines.extend(_box_geom('collision', (0.0975, 0.0, -0.025), (0.115, 0.148, 0.004)))
    lines.append('  </link>')

    # suction_head_link
    suction_body = RigidBody(
        mass=0.12,
        com=(-0.015, 0.0, 0.0),
        inertia=(0.00016301, 0.0, 0.0, 0.00020276, 0.0, 0.00035225),
    )
    lines.append(f'  <link name="{p}suction_head_link">')
    lines.extend(_inertial_xml(suction_body))
    # Manifold bar + dual suction cups
    lines.extend(_box_geom('visual', (-0.012, 0.0, 0.0), (0.024, 0.126, 0.026),
                           material='aluminum_silver'))
    lines.extend(_cyl_geom('visual', (0.012, 0.05, 0.0), 0.013, 0.024,
                           rpy=(0.0, half_pi, 0.0), material='rubber_black'))
    lines.extend(_cyl_geom('visual', (0.012, -0.05, 0.0), 0.013, 0.024,
                           rpy=(0.0, half_pi, 0.0), material='rubber_black'))
    lines.extend(_box_geom('collision', (0.012, 0.05, 0.0), (0.024, 0.026, 0.026)))
    lines.extend(_box_geom('collision', (0.012, -0.05, 0.0), (0.024, 0.026, 0.026)))
    lines.append('  </link>')

    # 4 Swivel casters (bracket + wheel)
    bracket_body = RigidBody(
        mass=0.01587057,
        com=(0.0, 0.0, -0.01618233),
        inertia=(0.0000021445, 0.0, 0.0, 0.0000017737, 0.0, 0.0000016424),
    )
    caster_wheel_body = RigidBody(
        mass=0.00459274,
        com=(0.0, 0.0, 0.0),
        inertia=(0.000001, 0.0, 0.0, 0.000001, 0.0, 0.000001),
    )
    for cname, _, _ in spec.caster_positions_xy:
        lines.append(f'  <link name="{p}{cname}_bracket_link">')
        lines.extend(_inertial_xml(bracket_body))
        lines.extend(_cyl_geom('visual', (0.0, 0.0, -0.002), 0.012, 0.004,
                               material='steel_dark'))
        lines.extend(_box_geom('visual', (0.0, 0.0, -0.014), (0.014, 0.016, 0.022),
                               material='steel_dark'))
        lines.append('  </link>')

        lines.append(f'  <link name="{p}{cname}_wheel_link">')
        lines.extend(_inertial_xml(caster_wheel_body))
        lines.extend(_cyl_geom('visual', (0.0, 0.0, 0.0), spec.caster_wheel_radius_m,
                               0.012, rpy=(half_pi, 0.0, 0.0), material='rubber_black'))
        lines.extend(_sphere_geom('collision', (0.0, 0.0, 0.0), spec.caster_wheel_radius_m,
                                  rpy=(half_pi, 0.0, 0.0)))
        lines.append('  </link>')

    # Sensor & reference frame links
    lines.append(f'  <link name="{p}imu_link"/>')
    lines.append(f'  <link name="{p}laser_frame">')
    lines.extend(_cyl_geom('visual', (0.0, 0.0, 0.0), 0.035, 0.026, material='sensor_blue'))
    lines.append('  </link>')
    for idx in range(1, 5):
        lines.append(f'  <link name="{p}rear_rack_bay_{idx}_frame"/>')
    lines.append(f'  <link name="{p}camera_frame">')
    lines.extend(_box_geom('visual', (0.0, 0.0, 0.0), (0.018, 0.056, 0.022),
                           material='sensor_blue'))
    lines.append('  </link>')
    lines.append(f'  <link name="{p}camera_optical_frame"/>')
    lines.append(f'  <link name="{p}suction_tcp_frame"/>')

    # Actuated joints
    lines.extend([
        f'  <joint name="{p}left_wheel_joint" type="continuous">',
        f'    <parent link="{p}base_link"/>',
        f'    <child link="{p}left_wheel_link"/>',
        f'    <origin xyz="0 {_fmt(spec.wheel_half_track_m)} 0" rpy="0 0 0"/>',
        '    <axis xyz="0 1 0"/>',
        (
            f'    <limit effort="{_fmt(spec.wheel_effort_nm)}" '
            f'velocity="{_fmt(spec.wheel_velocity_rad_s)}"/>'
        ),
        '    <dynamics damping="0" friction="0"/>',
        '  </joint>',
        f'  <joint name="{p}right_wheel_joint" type="continuous">',
        f'    <parent link="{p}base_link"/>',
        f'    <child link="{p}right_wheel_link"/>',
        f'    <origin xyz="0 {_fmt(-spec.wheel_half_track_m)} 0" rpy="0 0 0"/>',
        '    <axis xyz="0 1 0"/>',
        (
            f'    <limit effort="{_fmt(spec.wheel_effort_nm)}" '
            f'velocity="{_fmt(spec.wheel_velocity_rad_s)}"/>'
        ),
        '    <dynamics damping="0" friction="0"/>',
        '  </joint>',
        f'  <joint name="{p}mast_rotation_joint" type="continuous">',
        f'    <parent link="{p}base_link"/>',
        f'    <child link="{p}mast_rotator_link"/>',
        f'    <origin xyz="{_vec_str(spec.mast_origin_m)}" rpy="0 0 0"/>',
        '    <axis xyz="0 0 1"/>',
        (
            f'    <limit effort="{_fmt(spec.mast_effort_nm)}" '
            f'velocity="{_fmt(spec.mast_velocity_rad_s)}"/>'
        ),
        (
            f'    <dynamics damping="{_fmt(spec.mast_damping)}" '
            f'friction="{_fmt(spec.mast_friction)}"/>'
        ),
        '  </joint>',
        f'  <joint name="{p}lift_joint" type="prismatic">',
        f'    <parent link="{p}mast_rotator_link"/>',
        f'    <child link="{p}lift_carriage_link"/>',
        f'    <origin xyz="0 0 {_fmt(spec.lift_origin_z_m)}" rpy="0 0 0"/>',
        '    <axis xyz="0 0 1"/>',
        (
            f'    <limit lower="{_fmt(spec.lift_lower_m)}" upper="{_fmt(spec.lift_upper_m)}" '
            f'effort="{_fmt(spec.lift_effort_n)}" velocity="{_fmt(spec.lift_velocity_m_s)}"/>'
        ),
        (
            f'    <dynamics damping="{_fmt(spec.lift_damping)}" '
            f'friction="{_fmt(spec.lift_friction)}"/>'
        ),
        '  </joint>',
        f'  <joint name="{p}suction_slide_joint" type="prismatic">',
        f'    <parent link="{p}lift_carriage_link"/>',
        f'    <child link="{p}suction_head_link"/>',
        f'    <origin xyz="{_vec_str(spec.slide_origin_m)}" rpy="0 0 0"/>',
        '    <axis xyz="1 0 0"/>',
        (
            f'    <limit lower="{_fmt(spec.slide_lower_m)}" upper="{_fmt(spec.slide_upper_m)}" '
            f'effort="{_fmt(spec.slide_effort_n)}" velocity="{_fmt(spec.slide_velocity_m_s)}"/>'
        ),
        (
            f'    <dynamics damping="{_fmt(spec.slide_damping)}" '
            f'friction="{_fmt(spec.slide_friction)}"/>'
        ),
        '  </joint>',
    ])

    # Caster joints
    for cname, cx, cy in spec.caster_positions_xy:
        lines.extend([
            f'  <joint name="{p}{cname}_swivel_joint" type="continuous">',
            f'    <parent link="{p}base_link"/>',
            f'    <child link="{p}{cname}_bracket_link"/>',
            (
                f'    <origin xyz="{_fmt(cx)} {_fmt(cy)} '
                f'{_fmt(spec.caster_swivel_z_m)}" rpy="0 0 0"/>'
            ),
            '    <axis xyz="0 0 1"/>',
            '    <dynamics damping="0" friction="0.001"/>',
            '  </joint>',
            f'  <joint name="{p}{cname}_wheel_joint" type="continuous">',
            f'    <parent link="{p}{cname}_bracket_link"/>',
            f'    <child link="{p}{cname}_wheel_link"/>',
            f'    <origin xyz="0 0 {_fmt(spec.caster_wheel_offset_z_m)}" rpy="0 0 0"/>',
            '    <axis xyz="0 1 0"/>',
            '    <dynamics damping="0" friction="0.0005"/>',
            '  </joint>',
        ])

    # Fixed sensor & bay frame joints
    lines.extend([
        f'  <joint name="{p}imu_joint" type="fixed">',
        f'    <parent link="{p}base_link"/>',
        f'    <child link="{p}imu_link"/>',
        f'    <origin xyz="{_vec_str(spec.imu_origin_m)}" rpy="0 0 0"/>',
        '  </joint>',
        f'  <joint name="{p}laser_joint" type="fixed">',
        f'    <parent link="{p}base_link"/>',
        f'    <child link="{p}laser_frame"/>',
        f'    <origin xyz="{_vec_str(spec.laser_origin_m)}" rpy="0 0 0"/>',
        '  </joint>',
    ])
    for idx, bay_z in enumerate(spec.bay_frame_zs(), start=1):
        lines.extend([
            f'  <joint name="{p}rear_rack_bay_{idx}_joint" type="fixed">',
            f'    <parent link="{p}base_link"/>',
            f'    <child link="{p}rear_rack_bay_{idx}_frame"/>',
            f'    <origin xyz="{_fmt(sx)} {_fmt(sy)} {_fmt(bay_z)}" rpy="0 0 0"/>',
            '  </joint>',
        ])
    lines.extend([
        f'  <joint name="{p}camera_joint" type="fixed">',
        f'    <parent link="{p}lift_carriage_link"/>',
        f'    <child link="{p}camera_frame"/>',
        f'    <origin xyz="{_vec_str(spec.camera_origin_m)}" rpy="0 0 0"/>',
        '  </joint>',
        f'  <joint name="{p}camera_optical_joint" type="fixed">',
        f'    <parent link="{p}camera_frame"/>',
        f'    <child link="{p}camera_optical_frame"/>',
        '    <origin xyz="0 0 0" rpy="-1.57079633 0 -1.57079633"/>',
        '  </joint>',
        f'  <joint name="{p}suction_tcp_joint" type="fixed">',
        f'    <parent link="{p}suction_head_link"/>',
        f'    <child link="{p}suction_tcp_frame"/>',
        f'    <origin xyz="{_vec_str(spec.suction_tcp_origin_m)}" rpy="0 0 0"/>',
        '  </joint>',
    ])

    if is_xacro:
        lines.extend(_gazebo_and_ros2_control_xml(p))

    lines.append('</robot>')
    return '\n'.join(lines) + '\n'


def _gazebo_and_ros2_control_xml(p: str) -> list[str]:
    """Emit Gazebo friction/sensors and ros2_control blocks for the xacro."""
    return [
        f'  <gazebo reference="{p}left_wheel_link">',
        '    <mu1>1.0</mu1>',
        '    <mu2>1.0</mu2>',
        '  </gazebo>',
        f'  <gazebo reference="{p}right_wheel_link">',
        '    <mu1>1.0</mu1>',
        '    <mu2>1.0</mu2>',
        '  </gazebo>',
        f'  <gazebo reference="{p}caster_front_left_wheel_link">',
        '    <mu1>0.01</mu1>',
        '    <mu2>0.01</mu2>',
        '  </gazebo>',
        f'  <gazebo reference="{p}caster_front_right_wheel_link">',
        '    <mu1>0.01</mu1>',
        '    <mu2>0.01</mu2>',
        '  </gazebo>',
        f'  <gazebo reference="{p}caster_rear_left_wheel_link">',
        '    <mu1>0.01</mu1>',
        '    <mu2>0.01</mu2>',
        '  </gazebo>',
        f'  <gazebo reference="{p}caster_rear_right_wheel_link">',
        '    <mu1>0.01</mu1>',
        '    <mu2>0.01</mu2>',
        '  </gazebo>',
        f'  <gazebo reference="{p}laser_frame">',
        f'    <sensor name="{p}lidar_sensor" type="gpu_lidar">',
        '      <topic>scan</topic>',
        '      <update_rate>5.5</update_rate>',
        '      <always_on>true</always_on>',
        '      <visualize>true</visualize>',
        f'      <gz_frame_id>{p}laser_frame</gz_frame_id>',
        '      <lidar>',
        '        <scan>',
        '          <horizontal>',
        '            <samples>880</samples>',
        '            <resolution>1</resolution>',
        '            <min_angle>-1.90</min_angle>',
        '            <max_angle>1.90</max_angle>',
        '          </horizontal>',
        '        </scan>',
        '        <range>',
        '          <min>0.15</min>',
        '          <max>6.0</max>',
        '          <resolution>0.001</resolution>',
        '        </range>',
        '        <noise>',
        '          <type>gaussian</type>',
        '          <mean>0.0</mean>',
        '          <stddev>0.01</stddev>',
        '        </noise>',
        '      </lidar>',
        '    </sensor>',
        '  </gazebo>',
        f'  <gazebo reference="{p}camera_frame">',
        f'    <sensor name="{p}camera_sensor" type="camera">',
        '      <topic>camera/image_raw</topic>',
        '      <update_rate>15</update_rate>',
        '      <always_on>true</always_on>',
        '      <visualize>true</visualize>',
        f'      <gz_frame_id>{p}camera_optical_frame</gz_frame_id>',
        '      <camera>',
        '        <camera_info_topic>camera/camera_info</camera_info_topic>',
        '        <horizontal_fov>1.0856</horizontal_fov>',
        '        <image>',
        '          <width>1280</width>',
        '          <height>720</height>',
        '          <format>R8G8B8</format>',
        '        </image>',
        '        <clip>',
        '          <near>0.03</near>',
        '          <far>10.0</far>',
        '        </clip>',
        '      </camera>',
        '    </sensor>',
        '  </gazebo>',
        '  <xacro:if value="${enable_imu in [True, \'true\', \'True\', \'1\', 1]}">',
        f'    <gazebo reference="{p}imu_link">',
        f'      <sensor name="{p}imu_sensor" type="imu">',
        '        <topic>imu</topic>',
        '        <update_rate>100</update_rate>',
        '        <always_on>true</always_on>',
        f'        <gz_frame_id>{p}imu_link</gz_frame_id>',
        '      </sensor>',
        '    </gazebo>',
        '  </xacro:if>',
        '  <ros2_control name="GrabUsdSystem" type="system">',
        '    <hardware>',
        '      <xacro:if value="${use_sim in [True, \'true\', \'True\', \'1\', 1]}">',
        '        <plugin>gz_ros2_control/GazeboSimSystem</plugin>',
        '      </xacro:if>',
        '      <xacro:unless value="${use_sim in [True, \'true\', \'True\', \'1\', 1]}">',
        '        <plugin>grab_hardware/GrabSystemHardware</plugin>',
        '        <param name="serial_port">${serial_port}</param>',
        '        <param name="baud_rate">${baud_rate}</param>',
        '        <param name="use_mock_hardware">${use_mock_hardware}</param>',
        '      </xacro:unless>',
        '    </hardware>',
        f'    <joint name="{p}left_wheel_joint">',
        '      <command_interface name="velocity"/>',
        '      <state_interface name="position"/>',
        '      <state_interface name="velocity"/>',
        '    </joint>',
        f'    <joint name="{p}right_wheel_joint">',
        '      <command_interface name="velocity"/>',
        '      <state_interface name="position"/>',
        '      <state_interface name="velocity"/>',
        '    </joint>',
        f'    <joint name="{p}mast_rotation_joint">',
        '      <command_interface name="position"/>',
        '      <state_interface name="position"/>',
        '      <state_interface name="velocity"/>',
        '    </joint>',
        f'    <joint name="{p}lift_joint">',
        '      <command_interface name="position"/>',
        '      <state_interface name="position"/>',
        '      <state_interface name="velocity"/>',
        '    </joint>',
        f'    <joint name="{p}suction_slide_joint">',
        '      <command_interface name="position"/>',
        '      <state_interface name="position"/>',
        '      <state_interface name="velocity"/>',
        '    </joint>',
        '  </ros2_control>',
        (
            '  <xacro:if value="${(use_sim in [True, \'true\', \'True\', \'1\', 1]) '
            'and (controllers_file != \'\')}">'
        ),
        '    <gazebo>',
        (
            '      <plugin filename="libgz_ros2_control-system.so" '
            'name="gz_ros2_control::GazeboSimROS2ControlPlugin">'
        ),
        '        <parameters>${controllers_file}</parameters>',
        '        <ros>',
        '          <remapping>/diff_drive_controller/odom:=/odom</remapping>',
        '          <remapping>/diff_drive_controller/cmd_vel:=/cmd_vel</remapping>',
        '        </ros>',
        '      </plugin>',
        '    </gazebo>',
        '  </xacro:if>',
        '  <xacro:if value="${use_sim in [True, \'true\', \'True\', \'1\', 1]}">',
        '    <gazebo>',
        (
            '      <plugin filename="gz-sim-joint-state-publisher-system" '
            'name="gz::sim::systems::JointStatePublisher">'
        ),
        '        <topic>caster_joint_states</topic>',
        f'        <joint_name>{p}caster_front_left_swivel_joint</joint_name>',
        f'        <joint_name>{p}caster_front_left_wheel_joint</joint_name>',
        f'        <joint_name>{p}caster_front_right_swivel_joint</joint_name>',
        f'        <joint_name>{p}caster_front_right_wheel_joint</joint_name>',
        f'        <joint_name>{p}caster_rear_left_swivel_joint</joint_name>',
        f'        <joint_name>{p}caster_rear_left_wheel_joint</joint_name>',
        f'        <joint_name>{p}caster_rear_right_swivel_joint</joint_name>',
        f'        <joint_name>{p}caster_rear_right_wheel_joint</joint_name>',
        '      </plugin>',
        '    </gazebo>',
        '  </xacro:if>',
    ]


def verify_urdf(urdf_text: str, spec: RobotSpec) -> list[str]:
    """Run physical self-checks on the generated standalone URDF."""
    errors: list[str] = []

    if 'package://' in urdf_text:
        errors.append('Standalone URDF contains forbidden package:// reference')

    root = ET.fromstring(urdf_text)
    links = {el.attrib['name']: el for el in root.findall('link')}
    joints = {el.attrib['name']: el for el in root.findall('joint')}

    # 1. Positive mass, positive-definite inertia, triangle inequalities
    rigid_count = 0
    for lname, link_el in links.items():
        inert = link_el.find('inertial')
        if inert is None:
            continue
        rigid_count += 1
        mass = float(inert.find('mass').attrib['value'])
        if mass <= 0.0:
            errors.append(f'{lname}: non-positive mass {mass}')
        origin_xyz = tuple(
            float(v) for v in inert.find('origin').attrib['xyz'].split()
        )
        i_el = inert.find('inertia')
        inertia6 = (
            float(i_el.attrib['ixx']),
            float(i_el.attrib['ixy']),
            float(i_el.attrib['ixz']),
            float(i_el.attrib['iyy']),
            float(i_el.attrib['iyz']),
            float(i_el.attrib['izz']),
        )
        eigs = RigidBody(mass=mass, com=origin_xyz, inertia=inertia6).eigenvalues()
        if eigs[0] <= 0.0:
            errors.append(f'{lname}: inertia not positive-definite (eigs={eigs})')
        if eigs[0] + eigs[1] < eigs[2] - 1e-9:
            errors.append(f'{lname}: inertia violates triangle inequality (eigs={eigs})')

    # 2. Ground contact alignment
    def _joint_xyz(jname: str) -> Vec3:
        vals = [float(v) for v in joints[jname].find('origin').attrib['xyz'].split()]
        return (vals[0], vals[1], vals[2])

    base_z = _joint_xyz('base_footprint_joint')[2]
    left_w_z = base_z + _joint_xyz('left_wheel_joint')[2]
    if abs(left_w_z - spec.wheel_radius_m) > 1e-6:
        errors.append(
            f'Drive wheel z_floor={left_w_z:.6f} != radius {spec.wheel_radius_m:.6f}'
        )
    caster_z = (
        base_z
        + _joint_xyz('caster_front_left_swivel_joint')[2]
        + _joint_xyz('caster_front_left_wheel_joint')[2]
    )
    if abs(caster_z - 0.0110) > 5e-4:
        errors.append(
            f'Caster wheel z_floor={caster_z:.6f} misaligned with expected 0.0110 m'
        )

    # 3. Compute total mass & combined CoM in base_footprint (at zero joint state)
    link_pos: dict[str, Vec3] = {'base_footprint': (0.0, 0.0, 0.0)}
    # Resolve kinematic tree offsets (all joint origins have rpy=0 except optical frame)
    unresolved = list(joints.values())
    while unresolved:
        progressed = False
        remaining = []
        for j_el in unresolved:
            parent = j_el.find('parent').attrib['link']
            child = j_el.find('child').attrib['link']
            if parent in link_pos:
                ox, oy, oz = (float(v) for v in j_el.find('origin').attrib['xyz'].split())
                px, py, pz = link_pos[parent]
                link_pos[child] = (px + ox, py + oy, pz + oz)
                progressed = True
            else:
                remaining.append(j_el)
        if not progressed:
            break
        unresolved = remaining

    total_mass = 0.0
    weighted_com = [0.0, 0.0, 0.0]
    for lname, link_el in links.items():
        inert = link_el.find('inertial')
        if inert is None or lname not in link_pos:
            continue
        m = float(inert.find('mass').attrib['value'])
        cx, cy, cz = (float(v) for v in inert.find('origin').attrib['xyz'].split())
        lx, ly, lz = link_pos[lname]
        total_mass += m
        weighted_com[0] += m * (lx + cx)
        weighted_com[1] += m * (ly + cy)
        weighted_com[2] += m * (lz + cz)

    com_x = weighted_com[0] / total_mass
    com_y = weighted_com[1] / total_mass
    com_z = weighted_com[2] / total_mass

    # Support polygon spans x in [-0.12, +0.12], y in [-0.12201, +0.12201]
    margin_x_front = 0.12 - com_x
    margin_x_rear = com_x - (-0.12)
    margin_y = spec.wheel_half_track_m - abs(com_y)
    min_support_margin = min(margin_x_front, margin_x_rear, margin_y)
    g = 9.80665
    tipping_accel_m_s2 = g * min_support_margin / com_z
    if min_support_margin <= 0.0:
        errors.append(
            f'Combined CoM ({com_x:.4f}, {com_y:.4f}) falls outside support polygon'
        )

    base_b = spec.compute_base_link_inertial()
    mast_b = spec.compute_mast_rotator_inertial()
    print('=== GRAB-ROBOT 92 cm URDF Verification ===')
    print(f'Rigid links verified : {rigid_count}')
    print(f'package:// refs      : {urdf_text.count("package://")}')
    print(f'Drive wheel z_floor  : {left_w_z:.6f} m (r={spec.wheel_radius_m:.4f} m)')
    print(f'Caster wheel z_floor : {caster_z:.6f} m (r={spec.caster_wheel_radius_m:.4f} m)')
    print(
        f'base_link            : mass={base_b.mass:.6f} kg, '
        f'com=({base_b.com[0]:.5f}, {base_b.com[1]:.5f}, {base_b.com[2]:.5f}), '
        f'Ixx={base_b.inertia[0]:.6f}, Iyy={base_b.inertia[3]:.6f}, Izz={base_b.inertia[5]:.6f}'
    )
    print(
        f'mast_rotator_link    : mass={mast_b.mass:.6f} kg, '
        f'com=({mast_b.com[0]:.5f}, {mast_b.com[1]:.5f}, {mast_b.com[2]:.5f}), '
        f'Ixx={mast_b.inertia[0]:.6f}, Iyy={mast_b.inertia[3]:.6f}, Izz={mast_b.inertia[5]:.6f}'
    )
    print(f'Total robot mass     : {total_mass:.6f} kg')
    print(f'Combined CoM (floor) : ({com_x:.5f}, {com_y:.5f}, {com_z:.5f}) m')
    print(f'Min support margin   : {min_support_margin:.5f} m')
    print(f'Static tipping accel : {tipping_accel_m_s2:.3f} m/s^2')
    print(f'Status               : {"PASS" if not errors else "FAIL"}')
    return errors


def main() -> int:
    """Generate grab_usd_robot.urdf and grab_usd_robot.urdf.xacro."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Run physical self-checks after generating URDF and Xacro.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(__file__).resolve().parents[1] / 'urdf',
        help='Output directory for grab_usd_robot.urdf and grab_usd_robot.urdf.xacro.',
    )
    args = parser.parse_args()

    spec = RobotSpec()
    urdf_text = render_urdf(spec, is_xacro=False)
    xacro_text = render_urdf(spec, is_xacro=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    urdf_path = args.output_dir / 'grab_usd_robot.urdf'
    xacro_path = args.output_dir / 'grab_usd_robot.urdf.xacro'
    urdf_path.write_text(urdf_text, encoding='utf-8')
    xacro_path.write_text(xacro_text, encoding='utf-8')
    print(f'Wrote {urdf_path}')
    print(f'Wrote {xacro_path}')

    if args.verify:
        errors = verify_urdf(urdf_text, spec)
        if errors:
            for err in errors:
                print(f'ERROR: {err}', file=sys.stderr)
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
