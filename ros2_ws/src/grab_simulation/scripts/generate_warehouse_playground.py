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

"""Generate the multi-aisle GRAB-ROBOT warehouse playground SDF, QR textures, and manifest."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml


ARENA_X_MIN = -6.5
ARENA_X_MAX = 6.5
ARENA_Y_MIN = -5.0
ARENA_Y_MAX = 5.0
WALL_HEIGHT = 2.4
WALL_THICKNESS = 0.20

RACK_LENGTH_X = 1.80
RACK_DEPTH_Y = 0.45
RACK_HEIGHT_Z = 0.85
SHELF_THICKNESS = 0.02
SHELF_LEVELS = (
    ('L1', 0.34, 0.41),
    ('L2', 0.49, 0.56),
)
SHELF_TOP_Z = 0.80
SLOT_X_OFFSETS = (-0.63, -0.21, 0.21, 0.63)

BOX_SIZE = 0.12
BOX_MASS = 0.30
BOX_INERTIA = (BOX_MASS * BOX_SIZE * BOX_SIZE) / 6.0
BOX_Y_OFFSET = 0.13
DOCK_STANDOFF_M = 0.55
QR_IMAGE_PX = 256


@dataclass(frozen=True)
class RackSpec:
    """Immutable specification of a warehouse storage rack."""

    name: str
    wing: str
    aisle: str
    x: float
    y: float
    facing: str


RACK_SPECS = (
    RackSpec('rack_s_wall_w', 'west', 'south_aisle', -1.80, -4.15, '+Y'),
    RackSpec('rack_s_wall_e', 'east', 'south_aisle', 1.80, -4.15, '+Y'),
    RackSpec('rack_s_mid_w', 'west', 'south_aisle', -1.80, -1.75, '-Y'),
    RackSpec('rack_s_mid_e', 'east', 'south_aisle', 1.80, -1.75, '-Y'),
    RackSpec('rack_c_south_w', 'west', 'center_aisle', -1.80, -1.20, '+Y'),
    RackSpec('rack_c_south_e', 'east', 'center_aisle', 1.80, -1.20, '+Y'),
    RackSpec('rack_c_north_w', 'west', 'center_aisle', -1.80, 1.20, '-Y'),
    RackSpec('rack_c_north_e', 'east', 'center_aisle', 1.80, 1.20, '-Y'),
    RackSpec('rack_n_mid_w', 'west', 'north_aisle', -1.80, 1.75, '+Y'),
    RackSpec('rack_n_mid_e', 'east', 'north_aisle', 1.80, 1.75, '+Y'),
    RackSpec('rack_n_wall_w', 'west', 'north_aisle', -1.80, 4.15, '-Y'),
    RackSpec('rack_n_wall_e', 'east', 'north_aisle', 1.80, 4.15, '-Y'),
)

AISLE_SPECS = (
    {
        'name': 'south_aisle',
        'orientation': 'east_west',
        'clear_width_m': 1.95,
        'y_min': -3.925,
        'y_max': -1.975,
        'centerline_y': -2.925,
    },
    {
        'name': 'center_aisle',
        'orientation': 'east_west',
        'clear_width_m': 1.95,
        'y_min': -0.975,
        'y_max': 0.975,
        'centerline_y': 0.0,
    },
    {
        'name': 'north_aisle',
        'orientation': 'east_west',
        'clear_width_m': 1.95,
        'y_min': 1.975,
        'y_max': 3.925,
        'centerline_y': 2.925,
    },
    {
        'name': 'west_cross_aisle',
        'orientation': 'north_south',
        'clear_width_m': 3.80,
        'x_min': -6.50,
        'x_max': -2.70,
        'centerline_x': -4.60,
    },
    {
        'name': 'center_cross_aisle',
        'orientation': 'north_south',
        'clear_width_m': 1.80,
        'x_min': -0.90,
        'x_max': 0.90,
        'centerline_x': 0.0,
    },
    {
        'name': 'east_cross_aisle',
        'orientation': 'north_south',
        'clear_width_m': 3.80,
        'x_min': 2.70,
        'x_max': 6.50,
        'centerline_x': 4.60,
    },
)


def _fmt(val: float) -> str:
    """Format floating point values cleanly for SDF output."""
    return f'{val:.4f}'.rstrip('0').rstrip('.') if abs(val) >= 1e-6 else '0'


def _material_xml(
    ambient: tuple[float, float, float],
    diffuse: tuple[float, float, float],
    specular: tuple[float, float, float] = (0.08, 0.08, 0.08),
    indent: str = '          ',
) -> str:
    """Render an SDF material block."""
    a = f'{ambient[0]:.3f} {ambient[1]:.3f} {ambient[2]:.3f} 1'
    d = f'{diffuse[0]:.3f} {diffuse[1]:.3f} {diffuse[2]:.3f} 1'
    s = f'{specular[0]:.3f} {specular[1]:.3f} {specular[2]:.3f} 1'
    return (
        f'{indent}<material>\n'
        f'{indent}  <ambient>{a}</ambient>\n'
        f'{indent}  <diffuse>{d}</diffuse>\n'
        f'{indent}  <specular>{s}</specular>\n'
        f'{indent}</material>'
    )


def _box_visual(
    name: str,
    pose: tuple[float, float, float, float, float, float],
    size: tuple[float, float, float],
    ambient: tuple[float, float, float],
    diffuse: tuple[float, float, float],
    specular: tuple[float, float, float] = (0.08, 0.08, 0.08),
    indent: str = '        ',
) -> str:
    """Render a visual-only box element."""
    p_str = ' '.join(_fmt(v) for v in pose)
    s_str = ' '.join(_fmt(v) for v in size)
    mat = _material_xml(ambient, diffuse, specular, indent=f'{indent}  ')
    return (
        f'{indent}<visual name="{name}">\n'
        f'{indent}  <pose>{p_str}</pose>\n'
        f'{indent}  <geometry><box><size>{s_str}</size></box></geometry>\n'
        f'{mat}\n'
        f'{indent}</visual>'
    )


def _box_collision(
    name: str,
    pose: tuple[float, float, float, float, float, float],
    size: tuple[float, float, float],
    friction: float | None = None,
    indent: str = '        ',
) -> str:
    """Render a collision box element with optional ODE friction."""
    p_str = ' '.join(_fmt(v) for v in pose)
    s_str = ' '.join(_fmt(v) for v in size)
    surface = ''
    if friction is not None:
        f_str = _fmt(friction)
        surface = (
            f'\n{indent}  <surface>\n'
            f'{indent}    <friction>\n'
            f'{indent}      <ode><mu>{f_str}</mu><mu2>{f_str}</mu2></ode>\n'
            f'{indent}    </friction>\n'
            f'{indent}  </surface>'
        )
    return (
        f'{indent}<collision name="{name}">\n'
        f'{indent}  <pose>{p_str}</pose>\n'
        f'{indent}  <geometry><box><size>{s_str}</size></box></geometry>'
        f'{surface}\n'
        f'{indent}</collision>'
    )


def _generate_qr_texture(
    payload: str,
    caption: str,
    out_path: Path,
    encoder: Any,
    detector: Any,
) -> None:
    """Create a 256x256 QR PNG with white quiet zone and caption, then verify decoding."""
    qr_matrix = encoder.encode(payload)
    modules = int(qr_matrix.shape[0])
    scale = max(1, 200 // modules)
    qr_px = modules * scale
    qr_resized = cv2.resize(qr_matrix, (qr_px, qr_px), interpolation=cv2.INTER_NEAREST)
    qr_img = Image.fromarray(np.ascontiguousarray(qr_resized), mode='L').convert('RGB')

    canvas = Image.new('RGB', (QR_IMAGE_PX, QR_IMAGE_PX), (255, 255, 255))
    x0 = (QR_IMAGE_PX - qr_px) // 2
    y0 = 16
    canvas.paste(qr_img, (x0, y0))

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), caption, font=font)
    text_w = bbox[2] - bbox[0]
    text_y = min(QR_IMAGE_PX - 24, max(y0 + qr_px + 10, 224))
    draw.text(((QR_IMAGE_PX - text_w) // 2, text_y), caption, fill=(18, 18, 18), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format='PNG')

    loaded = cv2.imread(str(out_path))
    if loaded is None:
        raise RuntimeError(f'Failed to reload generated QR texture: {out_path}')
    decoded, _, _ = detector.detectAndDecode(loaded)
    if decoded != payload:
        raise RuntimeError(
            f'QR round-trip mismatch for {out_path}: expected {payload!r}, got {decoded!r}'
        )


def _write_texture_model_config(model_dir: Path) -> None:
    """Write minimal Gazebo model.config for the QR texture pack."""
    model_dir.mkdir(parents=True, exist_ok=True)
    config_xml = (
        '<?xml version="1.0"?>\n'
        '<model>\n'
        '  <name>qr_playground_textures</name>\n'
        '  <version>1.0</version>\n'
        '  <author>\n'
        '    <name>Jenil Bhanderi</name>\n'
        '    <email>jenilbhanderi@gmail.com</email>\n'
        '  </author>\n'
        '  <description>Unique OpenCV-verified QR textures for the warehouse playground.'
        '</description>\n'
        '</model>\n'
    )
    (model_dir / 'model.config').write_text(config_xml, encoding='utf-8')


def _build_perimeter_walls_xml() -> str:
    """Build 13m x 10m perimeter walls with baseboard trim and concrete pilasters."""
    wall_amb = (0.64, 0.66, 0.69)
    wall_dif = (0.76, 0.78, 0.81)
    base_amb = (0.24, 0.26, 0.29)
    base_dif = (0.30, 0.33, 0.37)
    pil_amb = (0.50, 0.53, 0.57)
    pil_dif = (0.60, 0.63, 0.67)

    half_h = WALL_HEIGHT / 2.0
    len_x = ARENA_X_MAX - ARENA_X_MIN + 2.0 * WALL_THICKNESS
    len_y = ARENA_Y_MAX - ARENA_Y_MIN

    wall_defs = (
        ('north_wall', (0.0, ARENA_Y_MAX + WALL_THICKNESS / 2.0, half_h),
         (len_x, WALL_THICKNESS, WALL_HEIGHT), (0.0, ARENA_Y_MAX - 0.005, 0.07),
         (ARENA_X_MAX - ARENA_X_MIN, 0.01, 0.14)),
        ('south_wall', (0.0, ARENA_Y_MIN - WALL_THICKNESS / 2.0, half_h),
         (len_x, WALL_THICKNESS, WALL_HEIGHT), (0.0, ARENA_Y_MIN + 0.005, 0.07),
         (ARENA_X_MAX - ARENA_X_MIN, 0.01, 0.14)),
        ('east_wall', (ARENA_X_MAX + WALL_THICKNESS / 2.0, 0.0, half_h),
         (WALL_THICKNESS, len_y, WALL_HEIGHT), (ARENA_X_MAX - 0.005, 0.0, 0.07),
         (0.01, len_y, 0.14)),
        ('west_wall', (ARENA_X_MIN - WALL_THICKNESS / 2.0, 0.0, half_h),
         (WALL_THICKNESS, len_y, WALL_HEIGHT), (ARENA_X_MIN + 0.005, 0.0, 0.07),
         (0.01, len_y, 0.14)),
    )

    parts = ['    <model name="perimeter_walls">', '      <static>true</static>']
    for name, pos, sz, trim_pos, trim_sz in wall_defs:
        parts.append(f'      <link name="{name}">')
        parts.append(_box_collision('collision', (*pos, 0, 0, 0), sz))
        parts.append(_box_visual('visual', (*pos, 0, 0, 0), sz, wall_amb, wall_dif))
        parts.append(_box_visual('baseboard_v', (*trim_pos, 0, 0, 0), trim_sz, base_amb, base_dif))
        parts.append('      </link>')

    pilasters = [
        ('pilaster_n_1', -4.5, ARENA_Y_MAX - 0.06),
        ('pilaster_n_2', -1.5, ARENA_Y_MAX - 0.06),
        ('pilaster_n_3', 1.5, ARENA_Y_MAX - 0.06),
        ('pilaster_n_4', 4.5, ARENA_Y_MAX - 0.06),
        ('pilaster_s_1', -4.5, ARENA_Y_MIN + 0.06),
        ('pilaster_s_2', -1.5, ARENA_Y_MIN + 0.06),
        ('pilaster_s_3', 1.5, ARENA_Y_MIN + 0.06),
        ('pilaster_s_4', 4.5, ARENA_Y_MIN + 0.06),
        ('pilaster_w_1', ARENA_X_MIN + 0.06, -2.5),
        ('pilaster_w_2', ARENA_X_MIN + 0.06, 2.5),
        ('pilaster_e_1', ARENA_X_MAX - 0.06, -2.5),
        ('pilaster_e_2', ARENA_X_MAX - 0.06, 2.5),
    ]
    parts.append('      <link name="pilasters">')
    for pname, px, py in pilasters:
        pose = (px, py, half_h, 0.0, 0.0, 0.0)
        size = (0.12, 0.12, WALL_HEIGHT)
        parts.append(_box_collision(f'{pname}_c', pose, size))
        parts.append(_box_visual(f'{pname}_v', pose, size, pil_amb, pil_dif))
    parts.append('      </link>')
    parts.append('    </model>')
    return '\n'.join(parts)


def _build_floor_markings_xml() -> str:
    """Build visual-only painted floor markings with zero collision elements."""
    yellow_a, yellow_d = (0.88, 0.72, 0.08), (0.96, 0.80, 0.10)
    blue_a, blue_d = (0.10, 0.36, 0.76), (0.14, 0.46, 0.88)
    blue_pad_a, blue_pad_d = (0.18, 0.25, 0.36), (0.24, 0.33, 0.46)
    green_a, green_d = (0.10, 0.62, 0.26), (0.14, 0.76, 0.32)
    green_pad_a, green_pad_d = (0.18, 0.32, 0.23), (0.24, 0.42, 0.30)

    parts = [
        '    <model name="floor_markings">',
        '      <static>true</static>',
        '      <link name="markings">',
    ]

    aisle_lines = (
        ('aisle_line_south', (0.0, -2.925, 0.001, 0, 0, 0), (7.6, 0.06, 0.002)),
        ('aisle_line_center', (0.0, 0.0, 0.001, 0, 0, 0), (7.6, 0.06, 0.002)),
        ('aisle_line_north', (0.0, 2.925, 0.001, 0, 0, 0), (7.6, 0.06, 0.002)),
        ('aisle_line_cross', (0.0, 0.0, 0.0012, 0, 0, 0), (0.06, 7.2, 0.002)),
    )
    for name, pose, size in aisle_lines:
        parts.append(_box_visual(name, pose, size, yellow_a, yellow_d, (0.04, 0.04, 0.04)))

    hx, hy, hw, hl = -4.8, 0.0, 1.6, 1.6
    bw = 0.08
    parts.append(_box_visual(
        'home_zone_pad', (hx, hy, 0.0008, 0, 0, 0), (hw - 2 * bw, hl - 2 * bw, 0.0015),
        blue_pad_a, blue_pad_d, (0.04, 0.04, 0.04),
    ))
    home_borders = (
        ('home_border_n', (hx, hy + hl / 2 - bw / 2, 0.0012, 0, 0, 0), (hw, bw, 0.002)),
        ('home_border_s', (hx, hy - hl / 2 + bw / 2, 0.0012, 0, 0, 0), (hw, bw, 0.002)),
        ('home_border_e', (hx + hw / 2 - bw / 2, hy, 0.0012, 0, 0, 0), (bw, hl - 2 * bw, 0.002)),
        ('home_border_w', (hx - hw / 2 + bw / 2, hy, 0.0012, 0, 0, 0), (bw, hl - 2 * bw, 0.002)),
    )
    for name, pose, size in home_borders:
        parts.append(_box_visual(name, pose, size, blue_a, blue_d, (0.04, 0.04, 0.04)))

    dx, dy, dw, dl = 4.8, 0.0, 1.8, 2.4
    parts.append(_box_visual(
        'dispatch_zone_pad', (dx, dy, 0.0008, 0, 0, 0), (dw - 2 * bw, dl - 2 * bw, 0.0015),
        green_pad_a, green_pad_d, (0.04, 0.04, 0.04),
    ))
    dispatch_borders = (
        ('dispatch_border_n', (dx, dy + dl / 2 - bw / 2, 0.0012, 0, 0, 0), (dw, bw, 0.002)),
        ('dispatch_border_s', (dx, dy - dl / 2 + bw / 2, 0.0012, 0, 0, 0), (dw, bw, 0.002)),
        ('dispatch_border_e', (dx + dw / 2 - bw / 2, dy, 0.0012, 0, 0, 0),
         (bw, dl - 2 * bw, 0.002)),
        ('dispatch_border_w', (dx - dw / 2 + bw / 2, dy, 0.0012, 0, 0, 0),
         (bw, dl - 2 * bw, 0.002)),
    )
    for name, pose, size in dispatch_borders:
        parts.append(_box_visual(name, pose, size, green_a, green_d, (0.04, 0.04, 0.04)))

    parts.extend(['      </link>', '    </model>'])
    return '\n'.join(parts)


def _build_rack_xml(rack: RackSpec) -> str:
    """Build an industrial storage rack with blue steel uprights, orange beams, and gray decks."""
    blue_a, blue_d = (0.14, 0.24, 0.48), (0.18, 0.32, 0.64)
    orange_a, orange_d = (0.82, 0.36, 0.06), (0.94, 0.44, 0.08)
    deck_a, deck_d = (0.62, 0.64, 0.67), (0.74, 0.76, 0.79)
    top_a, top_d = (0.20, 0.28, 0.48), (0.26, 0.36, 0.58)

    parts = [
        f'    <model name="{rack.name}">',
        '      <static>true</static>',
        f'      <pose>{_fmt(rack.x)} {_fmt(rack.y)} 0 0 0 0</pose>',
        '      <link name="structure">',
    ]

    post_positions = (
        ('post_wl', -0.88, 0.205),
        ('post_wr', -0.88, -0.205),
        ('post_ml', 0.0, 0.205),
        ('post_mr', 0.0, -0.205),
        ('post_el', 0.88, 0.205),
        ('post_er', 0.88, -0.205),
    )
    for pname, px, py in post_positions:
        pose = (px, py, RACK_HEIGHT_Z / 2.0, 0.0, 0.0, 0.0)
        size = (0.04, 0.04, RACK_HEIGHT_Z)
        parts.append(_box_collision(pname, pose, size))
        parts.append(_box_visual(f'{pname}_v', pose, size, blue_a, blue_d))

    for side_name, sx in (('w', -0.88), ('e', 0.88)):
        for idx, bz in enumerate((0.12, 0.65), start=1):
            pose = (sx, 0.0, bz, 0.0, 0.0, 0.0)
            size = (0.025, 0.37, 0.025)
            parts.append(_box_visual(f'brace_{side_name}_{idx}_v', pose, size, blue_a, blue_d))

    shelf_defs = (
        ('shelf_low', SHELF_LEVELS[0][1], deck_a, deck_d),
        ('shelf_high', SHELF_LEVELS[1][1], deck_a, deck_d),
        ('shelf_top', SHELF_TOP_Z, top_a, top_d),
    )
    for sname, sz_center, s_amb, s_dif in shelf_defs:
        parts.append(_box_collision(
            sname, (0.0, 0.0, sz_center, 0.0, 0.0, 0.0),
            (RACK_LENGTH_X, RACK_DEPTH_Y, SHELF_THICKNESS), friction=0.9,
        ))
        parts.append(_box_visual(
            f'{sname}_deck_v', (0.0, 0.0, sz_center, 0.0, 0.0, 0.0),
            (RACK_LENGTH_X - 0.04, RACK_DEPTH_Y - 0.05, SHELF_THICKNESS - 0.002),
            s_amb, s_dif,
        ))
        for bname, by in (('front', 0.2125), ('rear', -0.2125)):
            parts.append(_box_visual(
                f'{sname}_{bname}_beam_v', (0.0, by, sz_center, 0.0, 0.0, 0.0),
                (RACK_LENGTH_X - 0.08, 0.025, SHELF_THICKNESS), orange_a, orange_d,
            ))

    parts.extend(['      </link>', '    </model>'])
    return '\n'.join(parts)


def _build_box_xml(
    box_id: str,
    world_pose: tuple[float, float, float, float],
    color_rgb: tuple[float, float, float],
    texture_uri: str,
) -> str:
    """Build a dynamic cardboard parcel box with a unique PBR QR label on its +X face."""
    x, y, z, yaw = world_pose
    r, g, b = color_rgb
    body_mat = _material_xml((r, g, b), (r, g, b), (0.08, 0.08, 0.08), indent='          ')
    s = _fmt(BOX_SIZE)
    ine = f'{BOX_INERTIA:.5f}'
    return (
        f'    <model name="{box_id}">\n'
        '      <static>false</static>\n'
        f'      <pose>{_fmt(x)} {_fmt(y)} {_fmt(z)} 0 0 {_fmt(yaw)}</pose>\n'
        '      <link name="link">\n'
        '        <inertial>\n'
        f'          <mass>{_fmt(BOX_MASS)}</mass>\n'
        '          <inertia>\n'
        f'            <ixx>{ine}</ixx><ixy>0</ixy><ixz>0</ixz>\n'
        f'            <iyy>{ine}</iyy><iyz>0</iyz><izz>{ine}</izz>\n'
        '          </inertia>\n'
        '        </inertial>\n'
        '        <collision name="collision">\n'
        f'          <geometry><box><size>{s} {s} {s}</size></box></geometry>\n'
        '          <surface>\n'
        '            <friction>\n'
        '              <ode><mu>0.8</mu><mu2>0.8</mu2></ode>\n'
        '            </friction>\n'
        '          </surface>\n'
        '        </collision>\n'
        '        <visual name="body_visual">\n'
        f'          <geometry><box><size>{s} {s} {s}</size></box></geometry>\n'
        f'{body_mat}\n'
        '        </visual>\n'
        '        <visual name="qr_label_visual">\n'
        '          <pose>0.0605 0 0 0 0 0</pose>\n'
        '          <geometry><box><size>0.001 0.095 0.095</size></box></geometry>\n'
        '          <material>\n'
        '            <ambient>1 1 1 1</ambient>\n'
        '            <diffuse>1 1 1 1</diffuse>\n'
        '            <pbr>\n'
        '              <metal>\n'
        f'                <albedo_map>{texture_uri}</albedo_map>\n'
        '                <roughness>0.85</roughness>\n'
        '                <metalness>0.0</metalness>\n'
        '              </metal>\n'
        '            </pbr>\n'
        '          </material>\n'
        '        </visual>\n'
        '      </link>\n'
        '    </model>'
    )


def _build_props_xml() -> str:
    """Build wooden staging pallets, safety cones, and West Wall charging dock."""
    wood_a, wood_d = (0.58, 0.43, 0.25), (0.68, 0.52, 0.32)
    wood_dark_a, wood_dark_d = (0.46, 0.34, 0.20), (0.56, 0.42, 0.26)
    cone_a, cone_d = (0.92, 0.34, 0.04), (0.98, 0.40, 0.06)
    white_a, white_d = (0.92, 0.92, 0.92), (0.98, 0.98, 0.98)
    black_a, black_d = (0.12, 0.13, 0.15), (0.18, 0.19, 0.22)
    dock_a, dock_d = (0.18, 0.22, 0.28), (0.24, 0.29, 0.36)
    led_a, led_d = (0.12, 0.78, 0.92), (0.18, 0.88, 1.00)

    models = []

    for idx, py in enumerate((-1.6, 1.6), start=1):
        parts = [
            f'    <model name="staging_pallet_{idx}">',
            '      <static>true</static>',
            f'      <pose>5.4 {_fmt(py)} 0 0 0 0</pose>',
            '      <link name="link">',
            _box_collision('collision', (0.0, 0.0, 0.07, 0.0, 0.0, 0.0), (1.0, 0.8, 0.14), 0.9),
        ]
        for r_idx, ry in enumerate((-0.34, 0.0, 0.34), start=1):
            parts.append(_box_visual(
                f'runner_{r_idx}_v', (0.0, ry, 0.055, 0.0, 0.0, 0.0), (1.0, 0.08, 0.11),
                wood_dark_a, wood_dark_d,
            ))
        for s_idx, sx in enumerate((-0.42, -0.21, 0.0, 0.21, 0.42), start=1):
            parts.append(_box_visual(
                f'slat_{s_idx}_v', (sx, 0.0, 0.125, 0.0, 0.0, 0.0), (0.14, 0.80, 0.03),
                wood_a, wood_d,
            ))
        parts.extend(['      </link>', '    </model>'])
        models.append('\n'.join(parts))

    for idx, cy in enumerate((-3.2, 3.2), start=1):
        parts = [
            f'    <model name="safety_cone_{idx}">',
            '      <static>true</static>',
            f'      <pose>5.2 {_fmt(cy)} 0 0 0 0</pose>',
            '      <link name="link">',
            _box_collision('collision', (0.0, 0.0, 0.25, 0.0, 0.0, 0.0), (0.28, 0.28, 0.50)),
            _box_visual('base_v', (0.0, 0.0, 0.015, 0.0, 0.0, 0.0), (0.28, 0.28, 0.03),
                        black_a, black_d),
            '        <visual name="cone_lower_v">\n'
            '          <pose>0 0 0.13 0 0 0</pose>\n'
            '          <geometry><cylinder><radius>0.095</radius><length>0.20</length>'
            '</cylinder></geometry>\n'
            f'{_material_xml(cone_a, cone_d, (0.1, 0.1, 0.1))}\n'
            '        </visual>',
            '        <visual name="cone_stripe_v">\n'
            '          <pose>0 0 0.28 0 0 0</pose>\n'
            '          <geometry><cylinder><radius>0.072</radius><length>0.10</length>'
            '</cylinder></geometry>\n'
            f'{_material_xml(white_a, white_d, (0.2, 0.2, 0.2))}\n'
            '        </visual>',
            '        <visual name="cone_top_v">\n'
            '          <pose>0 0 0.415 0 0 0</pose>\n'
            '          <geometry><cylinder><radius>0.048</radius><length>0.17</length>'
            '</cylinder></geometry>\n'
            f'{_material_xml(cone_a, cone_d, (0.1, 0.1, 0.1))}\n'
            '        </visual>',
            '      </link>',
            '    </model>',
        ]
        models.append('\n'.join(parts))

    dock_parts = [
        '    <model name="charging_dock">',
        '      <static>true</static>',
        '      <pose>-6.25 0 0 0 0 0</pose>',
        '      <link name="link">',
        _box_collision('collision', (0.0, 0.0, 0.45, 0.0, 0.0, 0.0), (0.34, 0.60, 0.90)),
        _box_visual('cabinet_v', (0.0, 0.0, 0.45, 0.0, 0.0, 0.0), (0.34, 0.60, 0.90),
                    dock_a, dock_d),
        _box_visual('bumper_v', (0.19, 0.0, 0.10, 0.0, 0.0, 0.0), (0.06, 0.42, 0.12),
                    black_a, black_d),
        _box_visual('status_bar_v', (0.175, 0.0, 0.78, 0.0, 0.0, 0.0), (0.02, 0.44, 0.05),
                    led_a, led_d, (0.2, 0.2, 0.2)),
        '      </link>',
        '    </model>',
    ]
    models.append('\n'.join(dock_parts))
    return '\n\n'.join(models)


def _sample_rack_slots(rng: random.Random) -> list[tuple[str, float, float, int]]:
    """Select 3 to 5 unique (shelf, slot) pairs per rack, always covering L1 and L2."""
    count = rng.randint(3, 5)
    l1_slots = [(SHELF_LEVELS[0][0], SHELF_LEVELS[0][1], SHELF_LEVELS[0][2], idx)
                for idx in range(1, len(SLOT_X_OFFSETS) + 1)]
    l2_slots = [(SHELF_LEVELS[1][0], SHELF_LEVELS[1][1], SHELF_LEVELS[1][2], idx)
                for idx in range(1, len(SLOT_X_OFFSETS) + 1)]

    chosen = [rng.choice(l1_slots), rng.choice(l2_slots)]
    remaining = [s for s in l1_slots + l2_slots if s not in chosen]
    chosen.extend(rng.sample(remaining, count - len(chosen)))
    chosen.sort(key=lambda item: (item[0], item[3]))
    return chosen


def generate_warehouse_playground(package_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Generate QR textures, warehouse_playground.sdf, and warehouse_playground_manifest.yaml."""
    rng = random.Random(seed)
    encoder = cv2.QRCodeEncoder.create()
    detector = cv2.QRCodeDetector()

    tex_model_dir = package_dir / 'models' / 'qr_playground_textures'
    tex_dir = tex_model_dir / 'textures'
    _write_texture_model_config(tex_model_dir)
    tex_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in tex_dir.glob('qr_box_*.png'):
        stale_png.unlink()

    box_models_xml: list[str] = []
    manifest_boxes: list[dict[str, Any]] = []
    manifest_racks: list[dict[str, Any]] = []

    box_index = 0
    for rack in RACK_SPECS:
        sign_y = 1.0 if rack.facing == '+Y' else -1.0
        base_yaw = math.pi / 2.0 if rack.facing == '+Y' else -math.pi / 2.0
        dock_yaw = -math.pi / 2.0 if rack.facing == '+Y' else math.pi / 2.0
        dock_y = rack.y + sign_y * (RACK_DEPTH_Y / 2.0 + DOCK_STANDOFF_M)

        manifest_racks.append({
            'name': rack.name,
            'wing': rack.wing,
            'aisle': rack.aisle,
            'facing': rack.facing,
            'center_pose': [round(rack.x, 4), round(rack.y, 4), 0.0, 0.0],
            'dimensions': [RACK_LENGTH_X, RACK_DEPTH_Y, RACK_HEIGHT_Z],
            'shelf_top_z': {'L1': 0.35, 'L2': 0.50, 'top': 0.81},
        })

        for shelf_label, _, box_z, slot_idx in _sample_rack_slots(rng):
            box_index += 1
            box_id = f'qr_box_{box_index:03d}'
            payload = f'GRAB-BOX-{box_index:03d}|{rack.name}|{shelf_label}|S{slot_idx}'
            caption = f'GRAB-BOX-{box_index:03d}  {shelf_label}-S{slot_idx}'
            tex_relpath = f'models/qr_playground_textures/textures/{box_id}.png'
            tex_uri = f'model://qr_playground_textures/textures/{box_id}.png'

            _generate_qr_texture(
                payload=payload,
                caption=caption,
                out_path=package_dir / tex_relpath,
                encoder=encoder,
                detector=detector,
            )

            x_local = SLOT_X_OFFSETS[slot_idx - 1] + rng.uniform(-0.035, 0.035)
            world_x = round(rack.x + x_local, 4)
            world_y = round(rack.y + sign_y * BOX_Y_OFFSET, 4)
            world_z = round(box_z, 4)
            world_yaw = round(base_yaw + rng.uniform(-0.05, 0.05), 4)

            tint = rng.uniform(-0.06, 0.06)
            box_color = (
                max(0.55, min(0.82, 0.72 + tint)),
                max(0.42, min(0.66, 0.56 + tint * 0.85)),
                max(0.26, min(0.46, 0.36 + tint * 0.70)),
            )

            box_models_xml.append(_build_box_xml(
                box_id=box_id,
                world_pose=(world_x, world_y, world_z, world_yaw),
                color_rgb=box_color,
                texture_uri=tex_uri,
            ))

            manifest_boxes.append({
                'box_id': box_id,
                'qr_payload': payload,
                'texture_relpath': tex_relpath,
                'rack_name': rack.name,
                'shelf_level': shelf_label,
                'slot_index': slot_idx,
                'world_pose': [world_x, world_y, world_z, world_yaw],
                'dock_pose': [world_x, round(dock_y, 4), round(dock_yaw, 4)],
            })

    rack_blocks = '\n\n'.join(_build_rack_xml(rack) for rack in RACK_SPECS)
    box_blocks = '\n\n'.join(box_models_xml)

    sdf_content = (
        '<?xml version="1.0"?>\n'
        '<sdf version="1.9">\n'
        '  <world name="warehouse_playground">\n'
        '    <physics name="1ms" type="ignored">\n'
        '      <max_step_size>0.001</max_step_size>\n'
        '      <real_time_factor>1.0</real_time_factor>\n'
        '      <real_time_update_rate>1000</real_time_update_rate>\n'
        '    </physics>\n\n'
        '    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>\n'
        '    <plugin filename="gz-sim-user-commands-system"'
        ' name="gz::sim::systems::UserCommands"/>\n'
        '    <plugin filename="gz-sim-scene-broadcaster-system"'
        ' name="gz::sim::systems::SceneBroadcaster"/>\n'
        '    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">\n'
        '      <render_engine>ogre2</render_engine>\n'
        '    </plugin>\n'
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>\n\n'
        '    <scene>\n'
        '      <ambient>0.55 0.55 0.55 1</ambient>\n'
        '      <background>0.78 0.82 0.86 1</background>\n'
        '      <shadows>true</shadows>\n'
        '    </scene>\n\n'
        '    <light type="directional" name="sun">\n'
        '      <cast_shadows>true</cast_shadows>\n'
        '      <pose>0 0 10 0 0 0</pose>\n'
        '      <diffuse>0.85 0.85 0.85 1</diffuse>\n'
        '      <specular>0.25 0.25 0.25 1</specular>\n'
        '      <attenuation>\n'
        '        <range>60</range>\n'
        '        <constant>0.9</constant>\n'
        '        <linear>0.01</linear>\n'
        '        <quadratic>0.001</quadratic>\n'
        '      </attenuation>\n'
        '      <direction>-0.3 0.2 -0.9</direction>\n'
        '    </light>\n\n'
        '    <light type="point" name="warehouse_light_west">\n'
        '      <cast_shadows>false</cast_shadows>\n'
        '      <pose>-2.5 0 4.2 0 0 0</pose>\n'
        '      <diffuse>0.65 0.65 0.63 1</diffuse>\n'
        '      <specular>0.12 0.12 0.12 1</specular>\n'
        '      <attenuation>\n'
        '        <range>18</range>\n'
        '        <constant>0.6</constant>\n'
        '        <linear>0.02</linear>\n'
        '        <quadratic>0.002</quadratic>\n'
        '      </attenuation>\n'
        '    </light>\n\n'
        '    <light type="point" name="warehouse_light_east">\n'
        '      <cast_shadows>false</cast_shadows>\n'
        '      <pose>2.5 0 4.2 0 0 0</pose>\n'
        '      <diffuse>0.65 0.65 0.63 1</diffuse>\n'
        '      <specular>0.12 0.12 0.12 1</specular>\n'
        '      <attenuation>\n'
        '        <range>18</range>\n'
        '        <constant>0.6</constant>\n'
        '        <linear>0.02</linear>\n'
        '        <quadratic>0.002</quadratic>\n'
        '      </attenuation>\n'
        '    </light>\n\n'
        '    <model name="ground_plane">\n'
        '      <static>true</static>\n'
        '      <link name="link">\n'
        '        <collision name="collision">\n'
        '          <geometry>\n'
        '            <plane><normal>0 0 1</normal><size>24 24</size></plane>\n'
        '          </geometry>\n'
        '          <surface>\n'
        '            <friction>\n'
        '              <ode><mu>1.0</mu><mu2>1.0</mu2></ode>\n'
        '            </friction>\n'
        '          </surface>\n'
        '        </collision>\n'
        '        <visual name="visual">\n'
        '          <geometry>\n'
        '            <plane><normal>0 0 1</normal><size>24 24</size></plane>\n'
        '          </geometry>\n'
        '          <material>\n'
        '            <ambient>0.36 0.38 0.41 1</ambient>\n'
        '            <diffuse>0.48 0.50 0.53 1</diffuse>\n'
        '            <specular>0.05 0.05 0.05 1</specular>\n'
        '          </material>\n'
        '        </visual>\n'
        '      </link>\n'
        '    </model>\n\n'
        f'{_build_perimeter_walls_xml()}\n\n'
        f'{_build_floor_markings_xml()}\n\n'
        f'{rack_blocks}\n\n'
        f'{_build_props_xml()}\n\n'
        f'{box_blocks}\n'
        '  </world>\n'
        '</sdf>\n'
    )

    worlds_dir = package_dir / 'worlds'
    worlds_dir.mkdir(parents=True, exist_ok=True)
    sdf_path = worlds_dir / 'warehouse_playground.sdf'
    sdf_path.write_text(sdf_content, encoding='utf-8')

    manifest = {
        'seed': seed,
        'arena_size': {
            'length_x_m': ARENA_X_MAX - ARENA_X_MIN,
            'width_y_m': ARENA_Y_MAX - ARENA_Y_MIN,
            'x_min': ARENA_X_MIN,
            'x_max': ARENA_X_MAX,
            'y_min': ARENA_Y_MIN,
            'y_max': ARENA_Y_MAX,
        },
        'zones': {
            'home_charging': {'center': [-4.8, 0.0], 'size': [1.6, 1.6]},
            'dispatch_dropoff': {'center': [4.8, 0.0], 'size': [1.8, 2.4]},
        },
        'aisles': list(AISLE_SPECS),
        'racks': manifest_racks,
        'boxes': manifest_boxes,
    }
    manifest_path = worlds_dir / 'warehouse_playground_manifest.yaml'
    with manifest_path.open('w', encoding='utf-8') as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)

    return manifest


def main() -> None:
    """Parse CLI arguments and generate the warehouse playground assets."""
    default_pkg = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description='Generate the GRAB-ROBOT multi-aisle warehouse playground.'
    )
    parser.add_argument('--seed', type=int, default=42, help='Deterministic RNG seed.')
    parser.add_argument(
        '--package-dir',
        type=Path,
        default=default_pkg,
        help='Path to grab_simulation package root.',
    )
    args = parser.parse_args()
    manifest = generate_warehouse_playground(args.package_dir, seed=args.seed)
    print(
        f"Generated warehouse_playground (seed={manifest['seed']}): "
        f"{len(manifest['racks'])} racks, {len(manifest['boxes'])} unique QR boxes."
    )


if __name__ == '__main__':
    main()
