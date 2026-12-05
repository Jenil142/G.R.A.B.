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
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Generate a 20m x 16m realistic asymmetric multi-zone warehouse SDF for GRAB-ROBOT."""

import math
import os
import random

OUT_SDF = (
    '/home/jenil/GRAB-ROBOT/ros2_ws/src/grab_simulation/worlds/big_warehouse_playground.sdf'
)

ARENA_LX = 20.0  # x in [-10.0, +10.0]
ARENA_LY = 16.0  # y in [-8.0, +8.0]

# Realistic asymmetric multi-zone warehouse layout (name, x, y, yaw_rad, style).
# All racks are standard 1.80 m x 0.45 m x 0.85 m legged industrial racking,
# arranged with mixed orientations (0, 90, angled), single + back-to-back rows,
# and guaranteed >= 1.8 m navigable aisles.
RACK_SPECS = [
    # Zone A: West Receiving / Staging (robot spawns at x=-8.0, y=0.0)
    ('rack_west_north', -6.0, 5.2, 0.0, 'steel'),
    ('rack_west_south', -5.8, -5.0, 0.35, 'orange'),

    # Zone B: North-Central High-Density Storage (paired + single + 90-deg end-cap)
    ('rack_nc_pair_1a', -2.4, 5.6, 0.0, 'orange'),
    ('rack_nc_pair_1b', -2.4, 5.05, 0.0, 'orange'),
    ('rack_nc_pair_2a', 1.8, 5.6, 0.0, 'steel'),
    ('rack_nc_pair_2b', 1.8, 5.05, 0.0, 'steel'),
    ('rack_nc_mid_w', -2.2, 2.3, 0.0, 'blue'),
    ('rack_nc_mid_e', 2.2, 2.1, -0.28, 'steel'),

    # Zone C: South-Central Mixed Storage (angled + horizontal + vertical)
    ('rack_sc_mid_w', -2.4, -2.3, 0.38, 'steel'),
    ('rack_sc_mid_e', 1.9, -2.2, 0.0, 'orange'),
    ('rack_sc_south_w', -2.0, -5.8, 0.0, 'blue'),
    ('rack_sc_south_e', 2.4, -5.6, -0.32, 'steel'),

    # Zone D: East Dispatch Wing (vertical 90-deg + horizontal L-wing)
    ('rack_east_n_vert', 6.4, 4.4, math.pi / 2.0, 'orange'),
    ('rack_east_s_vert', 6.4, -4.4, math.pi / 2.0, 'steel'),
    ('rack_east_center', 7.2, 0.0, math.pi / 2.0, 'blue'),
    ('rack_east_corner', 8.2, 6.2, 0.0, 'steel'),
]

# Structural warehouse columns (isolated 0.45 m x 0.45 m concrete pillars).
COLUMNS = [
    ('col_center_w', -5.5, 1.8),
    ('col_center_e', 4.6, -1.6),
]

STYLES = {
    'orange': {
        'upright_amb': '0.14 0.24 0.48 1',
        'upright_diff': '0.18 0.32 0.64 1',
        'beam_amb': '0.82 0.36 0.06 1',
        'beam_diff': '0.94 0.44 0.08 1',
    },
    'steel': {
        'upright_amb': '0.20 0.22 0.24 1',
        'upright_diff': '0.28 0.30 0.33 1',
        'beam_amb': '0.42 0.44 0.47 1',
        'beam_diff': '0.54 0.56 0.60 1',
    },
    'blue': {
        'upright_amb': '0.14 0.16 0.20 1',
        'upright_diff': '0.20 0.23 0.28 1',
        'beam_amb': '0.18 0.38 0.62 1',
        'beam_diff': '0.24 0.48 0.76 1',
    },
}


def make_rack_sdf(
    name: str, cx: float, cy: float, yaw: float, style_key: str, rng: random.Random
) -> str:
    """Emit a 1.80 m x 0.45 m x 0.85 m legged industrial rack with 6 steel posts and 3 shelves."""
    st = STYLES[style_key]
    posts = [
        ('post_wl', -0.88, 0.205), ('post_wr', -0.88, -0.205),
        ('post_ml', 0.0, 0.205), ('post_mr', 0.0, -0.205),
        ('post_el', 0.88, 0.205), ('post_er', 0.88, -0.205),
    ]
    parts = []
    for pname, px, py in posts:
        parts.append(f"""
        <collision name="{pname}">
          <pose>{px} {py} 0.425 0 0 0</pose>
          <geometry><box><size>0.04 0.04 0.85</size></box></geometry>
        </collision>
        <visual name="{pname}_v">
          <pose>{px} {py} 0.425 0 0 0</pose>
          <geometry><box><size>0.04 0.04 0.85</size></box></geometry>
          <material>
            <ambient>{st['upright_amb']}</ambient>
            <diffuse>{st['upright_diff']}</diffuse>
          </material>
        </visual>""")

    for sname, sz in (('shelf_low', 0.34), ('shelf_mid', 0.56), ('shelf_top', 0.80)):
        parts.append(f"""
        <collision name="{sname}">
          <pose>0 0 {sz} 0 0 0</pose>
          <geometry><box><size>1.80 0.45 0.02</size></box></geometry>
        </collision>
        <visual name="{sname}_deck_v">
          <pose>0 0 {sz} 0 0 0</pose>
          <geometry><box><size>1.76 0.40 0.018</size></box></geometry>
          <material>
            <ambient>0.62 0.64 0.67 1</ambient>
            <diffuse>0.74 0.76 0.79 1</diffuse>
          </material>
        </visual>
        <visual name="{sname}_fbeam_v">
          <pose>0 0.2125 {sz} 0 0 0</pose>
          <geometry><box><size>1.74 0.025 0.024</size></box></geometry>
          <material>
            <ambient>{st['beam_amb']}</ambient>
            <diffuse>{st['beam_diff']}</diffuse>
          </material>
        </visual>
        <visual name="{sname}_rbeam_v">
          <pose>0 -0.2125 {sz} 0 0 0</pose>
          <geometry><box><size>1.74 0.025 0.024</size></box></geometry>
          <material>
            <ambient>{st['beam_amb']}</ambient>
            <diffuse>{st['beam_diff']}</diffuse>
          </material>
        </visual>""")

    # Add 2-3 visual-only cardboard boxes on shelves for realistic warehouse look.
    for bidx in range(3):
        if rng.random() < 0.7:
            bx = -0.55 + bidx * 0.55 + rng.uniform(-0.08, 0.08)
            bz = rng.choice((0.43, 0.65))
            parts.append(f"""
        <visual name="cargo_{bidx}_v">
          <pose>{bx:.2f} 0 {bz:.2f} 0 0 0</pose>
          <geometry><box><size>0.24 0.26 0.16</size></box></geometry>
          <material>
            <ambient>0.52 0.40 0.28 1</ambient>
            <diffuse>0.66 0.52 0.36 1</diffuse>
          </material>
        </visual>""")

    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} 0 0 0 {yaw:.4f}</pose>
      <link name="structure">{''.join(parts)}
      </link>
    </model>"""


def make_walls_sdf() -> str:
    """Emit 20m x 16m perimeter walls with structural pilasters."""
    hx, hy = ARENA_LX / 2.0, ARENA_LY / 2.0
    wall_h = 2.6
    wall_t = 0.20
    segments = [
        ('wall_north', 0.0, hy + wall_t / 2.0, ARENA_LX + 2 * wall_t, wall_t),
        ('wall_south', 0.0, -hy - wall_t / 2.0, ARENA_LX + 2 * wall_t, wall_t),
        ('wall_east', hx + wall_t / 2.0, 0.0, wall_t, ARENA_LY),
        ('wall_west', -hx - wall_t / 2.0, 0.0, wall_t, ARENA_LY),
    ]
    parts = []
    for wname, wx, wy, sx, sy in segments:
        parts.append(f"""
        <collision name="{wname}">
          <pose>{wx} {wy} {wall_h / 2.0} 0 0 0</pose>
          <geometry><box><size>{sx} {sy} {wall_h}</size></box></geometry>
        </collision>
        <visual name="{wname}_v">
          <pose>{wx} {wy} {wall_h / 2.0} 0 0 0</pose>
          <geometry><box><size>{sx} {sy} {wall_h}</size></box></geometry>
          <material>
            <ambient>0.78 0.79 0.80 1</ambient>
            <diffuse>0.86 0.87 0.88 1</diffuse>
          </material>
        </visual>""")

    # Wall pilasters every 5 m along north/south walls.
    for px in (-5.0, 0.0, 5.0):
        for side, py in (('n', hy - 0.06), ('s', -hy + 0.06)):
            parts.append(f"""
        <collision name="pilaster_{side}_{int(px)}">
          <pose>{px} {py} {wall_h / 2.0} 0 0 0</pose>
          <geometry><box><size>0.18 0.12 {wall_h}</size></box></geometry>
        </collision>
        <visual name="pilaster_{side}_{int(px)}_v">
          <pose>{px} {py} {wall_h / 2.0} 0 0 0</pose>
          <geometry><box><size>0.18 0.12 {wall_h}</size></box></geometry>
          <material>
            <ambient>0.55 0.57 0.60 1</ambient>
            <diffuse>0.65 0.67 0.70 1</diffuse>
          </material>
        </visual>""")

    return f"""
    <model name="perimeter_walls">
      <static>true</static>
      <link name="walls">{''.join(parts)}
      </link>
    </model>"""


def make_column_sdf(name: str, cx: float, cy: float) -> str:
    """Emit a 0.45 m x 0.45 m structural concrete column."""
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} 0 0 0 0</pose>
      <link name="pillar">
        <collision name="col">
          <pose>0 0 1.3 0 0 0</pose>
          <geometry><box><size>0.45 0.45 2.6</size></box></geometry>
        </collision>
        <visual name="col_v">
          <pose>0 0 1.3 0 0 0</pose>
          <geometry><box><size>0.45 0.45 2.6</size></box></geometry>
          <material>
            <ambient>0.55 0.56 0.58 1</ambient>
            <diffuse>0.66 0.68 0.70 1</diffuse>
          </material>
        </visual>
      </link>
    </model>"""


def main() -> None:
    rng = random.Random(42)
    racks_xml = ''.join(make_rack_sdf(*spec, rng) for spec in RACK_SPECS)
    cols_xml = ''.join(make_column_sdf(*c) for c in COLUMNS)

    sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="warehouse_playground">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>

    <scene>
      <ambient>0.55 0.55 0.55 1</ambient>
      <background>0.78 0.82 0.86 1</background>
      <shadows>true</shadows>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 14 0 0 0</pose>
      <diffuse>0.85 0.85 0.85 1</diffuse>
      <specular>0.25 0.25 0.25 1</specular>
      <attenuation>
        <range>80</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.3 0.2 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>30 30</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <geometry>
            <plane><normal>0 0 1</normal><size>{ARENA_LX} {ARENA_LY}</size></plane>
          </geometry>
          <material>
            <ambient>0.74 0.75 0.77 1</ambient>
            <diffuse>0.82 0.83 0.85 1</diffuse>
          </material>
        </visual>
      </link>
    </model>
    {make_walls_sdf()}
    {racks_xml}
    {cols_xml}
  </world>
</sdf>
"""
    os.makedirs(os.path.dirname(OUT_SDF), exist_ok=True)
    with open(OUT_SDF, 'w') as f:
        f.write(sdf)
    print(
        f'Generated {OUT_SDF} ({ARENA_LX}m x {ARENA_LY}m, '
        f'{len(RACK_SPECS)} racks, {len(COLUMNS)} columns)'
    )


if __name__ == '__main__':
    main()
