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

"""Generate warehouse_unknown.sdf: a compact 11 m x 8 m warehouse with 4 wall racks.

Racks reuse the playground rack model. Each rack has its back toward a wall (0.675 m gap,
too narrow for the robot) so its front face is the only reachable side. Boxes carry QR
textures encoding ``BOX-<RACK>-NNN`` where <RACK> is the letter the RackNameRegistry is
expected to assign (registry order: ascending rounded centroid y, then x).
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_warehouse_playground as pg  # noqa: E402


ARENA_X = 5.5
ARENA_Y = 4.0
WALL_H = 2.4
WALL_T = 0.20
TEXTURE_MODEL = 'qr_unknown_textures'


@dataclass(frozen=True)
class UnknownRack:
    """Rack placed in the unknown warehouse; yaw rotates the long axis about +Z."""

    letter: str
    x: float
    y: float
    yaw: float
    front_local_sign: float


# Registry order is ascending (round(y, 1), round(x, 1)): S=A, E=B, NW=C, NE=D.
RACKS = (
    UnknownRack('A', 0.5, -3.1, 0.0, +1.0),
    UnknownRack('B', 4.6, 0.3, math.pi / 2.0, -1.0),
    UnknownRack('C', -2.2, 3.1, 0.0, -1.0),
    UnknownRack('D', 1.9, 3.1, 0.0, -1.0),
)

# (rack letter, box number, shelf label, slot index 1..4)
BOXES = (
    ('A', 1, 'L1', 2),
    ('A', 2, 'L2', 3),
    ('B', 3, 'L1', 3),
    ('B', 4, 'L2', 2),
    ('C', 6, 'L1', 1),
    ('C', 5, 'L2', 2),
    ('C', 7, 'L1', 4),
    ('D', 8, 'L1', 2),
    ('D', 9, 'L2', 3),
)

SPAWN = (-4.2, -2.4, 0.0)


def _rack_xml(rack: UnknownRack) -> str:
    """Render the playground rack model at the requested position and yaw."""
    spec = pg.RackSpec(f'rack_{rack.letter.lower()}', 'unknown', 'unknown', rack.x, rack.y, '+Y')
    xml = pg._build_rack_xml(spec)
    old = f'<pose>{pg._fmt(rack.x)} {pg._fmt(rack.y)} 0 0 0 0</pose>'
    new = f'<pose>{pg._fmt(rack.x)} {pg._fmt(rack.y)} 0 0 0 {pg._fmt(rack.yaw)}</pose>'
    if old not in xml:
        raise RuntimeError(f'rack pose marker not found for rack {rack.letter}')
    return xml.replace(old, new)


def _box_world_pose(
    rack: UnknownRack, shelf: str, slot: int
) -> tuple[float, float, float, float]:
    """Return (x, y, z, yaw) of a box on the rack front side with its QR face outward."""
    z = pg.SHELF_LEVELS[0][2] if shelf == 'L1' else pg.SHELF_LEVELS[1][2]
    lx = pg.SLOT_X_OFFSETS[slot - 1]
    ly = rack.front_local_sign * pg.BOX_Y_OFFSET
    c, s = math.cos(rack.yaw), math.sin(rack.yaw)
    wx = rack.x + c * lx - s * ly
    wy = rack.y + s * lx + c * ly
    outward = rack.yaw + rack.front_local_sign * math.pi / 2.0
    return round(wx, 4), round(wy, 4), round(z, 4), round(outward, 4)


def _walls_xml() -> str:
    """Four perimeter walls as one static model."""
    amb, dif = (0.64, 0.66, 0.69), (0.76, 0.78, 0.81)
    h = WALL_H / 2.0
    defs = (
        ('north', (0.0, ARENA_Y + WALL_T / 2, h), (2 * ARENA_X + 2 * WALL_T, WALL_T, WALL_H)),
        ('south', (0.0, -ARENA_Y - WALL_T / 2, h), (2 * ARENA_X + 2 * WALL_T, WALL_T, WALL_H)),
        ('east', (ARENA_X + WALL_T / 2, 0.0, h), (WALL_T, 2 * ARENA_Y, WALL_H)),
        ('west', (-ARENA_X - WALL_T / 2, 0.0, h), (WALL_T, 2 * ARENA_Y, WALL_H)),
    )
    parts = ['    <model name="perimeter_walls">', '      <static>true</static>', '      <link name="walls">']
    for name, pos, size in defs:
        pose = (*pos, 0, 0, 0)
        parts.append(pg._box_collision(f'{name}_c', pose, size))
        parts.append(pg._box_visual(f'{name}_v', pose, size, amb, dif))
    parts.extend(['      </link>', '    </model>'])
    return '\n'.join(parts)


def _world_xml(rack_blocks: str, box_blocks: str) -> str:
    """Assemble the world document (same physics/sensor plugins as the playground)."""
    return (
        '<?xml version="1.0"?>\n'
        '<sdf version="1.9">\n'
        '  <world name="warehouse_unknown">\n'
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
        '      <direction>-0.3 0.2 -0.9</direction>\n'
        '    </light>\n'
        '    <light type="point" name="warehouse_light_center">\n'
        '      <cast_shadows>false</cast_shadows>\n'
        '      <pose>0 0 4.0 0 0 0</pose>\n'
        '      <diffuse>0.65 0.65 0.63 1</diffuse>\n'
        '      <specular>0.12 0.12 0.12 1</specular>\n'
        '      <attenuation>\n'
        '        <range>20</range>\n'
        '        <constant>0.6</constant>\n'
        '        <linear>0.02</linear>\n'
        '        <quadratic>0.002</quadratic>\n'
        '      </attenuation>\n'
        '    </light>\n\n'
        '    <model name="ground_plane">\n'
        '      <static>true</static>\n'
        '      <link name="link">\n'
        '        <collision name="collision">\n'
        '          <geometry><plane><normal>0 0 1</normal><size>24 24</size></plane></geometry>\n'
        '          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>\n'
        '        </collision>\n'
        '        <visual name="visual">\n'
        '          <geometry><plane><normal>0 0 1</normal><size>24 24</size></plane></geometry>\n'
        '          <material>\n'
        '            <ambient>0.36 0.38 0.41 1</ambient>\n'
        '            <diffuse>0.48 0.50 0.53 1</diffuse>\n'
        '            <specular>0.05 0.05 0.05 1</specular>\n'
        '          </material>\n'
        '        </visual>\n'
        '      </link>\n'
        '    </model>\n\n'
        f'{_walls_xml()}\n\n'
        f'{rack_blocks}\n\n'
        f'{box_blocks}\n'
        '  </world>\n'
        '</sdf>\n'
    )


def generate_warehouse_unknown(package_dir: Path) -> dict[str, Any]:
    """Write textures, warehouse_unknown.sdf, and warehouse_unknown_manifest.yaml."""
    params = cv2.QRCodeEncoder.Params()
    params.version = 2  # version 1 encodings were not reliably round-trip decodable
    params.correction_level = 2
    encoder = cv2.QRCodeEncoder.create(params)
    detector = cv2.QRCodeDetector()

    tex_model_dir = package_dir / 'models' / TEXTURE_MODEL
    tex_dir = tex_model_dir / 'textures'
    tex_dir.mkdir(parents=True, exist_ok=True)
    (tex_model_dir / 'model.config').write_text(
        '<?xml version="1.0"?>\n<model>\n  <name>' + TEXTURE_MODEL + '</name>\n'
        '  <version>1.0</version>\n  <author>\n    <name>Jenil Bhanderi</name>\n'
        '    <email>jenilbhanderi@gmail.com</email>\n  </author>\n'
        '  <description>OpenCV-verified QR textures for warehouse_unknown.</description>\n'
        '</model>\n',
        encoding='utf-8',
    )
    for stale in tex_dir.glob('qr_box_*.png'):
        stale.unlink()

    racks_by_letter = {r.letter: r for r in RACKS}
    box_xml: list[str] = []
    manifest_boxes: list[dict[str, Any]] = []
    for letter, number, shelf, slot in BOXES:
        rack = racks_by_letter[letter]
        payload = f'BOX-{letter}-{number:03d}'
        model_name = f'qr_box_{letter}_{number:03d}'
        rel = f'models/{TEXTURE_MODEL}/textures/{model_name}.png'
        pg._generate_qr_texture(
            payload, f'{payload}  {shelf}-S{slot}', package_dir / rel, encoder, detector
        )
        x, y, z, yaw = _box_world_pose(rack, shelf, slot)
        box_xml.append(pg._build_box_xml(
            model_name, (x, y, z, yaw), (0.72, 0.56, 0.36),
            f'model://{TEXTURE_MODEL}/textures/{model_name}.png',
        ))
        manifest_boxes.append({
            'box_id': model_name,
            'qr_payload': payload,
            'texture_relpath': rel,
            'rack_letter': letter,
            'shelf_level': shelf,
            'slot_index': slot,
            'world_pose': [x, y, z, yaw],
        })

    worlds_dir = package_dir / 'worlds'
    worlds_dir.mkdir(parents=True, exist_ok=True)
    (worlds_dir / 'warehouse_unknown.sdf').write_text(
        _world_xml('\n\n'.join(_rack_xml(r) for r in RACKS), '\n\n'.join(box_xml)),
        encoding='utf-8',
    )
    manifest = {
        'arena': {'x_min': -ARENA_X, 'x_max': ARENA_X, 'y_min': -ARENA_Y, 'y_max': ARENA_Y},
        'spawn_pose': list(SPAWN),
        'registry_order_note': 'letters assume ascending (round(y,1), round(x,1)) naming',
        'racks': [
            {
                'letter': r.letter, 'center': [r.x, r.y], 'yaw': round(r.yaw, 4),
                'front_local_sign': r.front_local_sign,
            }
            for r in RACKS
        ],
        'boxes': manifest_boxes,
    }
    with (worlds_dir / 'warehouse_unknown_manifest.yaml').open('w', encoding='utf-8') as fh:
        yaml.safe_dump(manifest, fh, sort_keys=False)
    return manifest


def main() -> None:
    """Parse CLI arguments and generate the unknown warehouse assets."""
    default_pkg = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description='Generate the warehouse_unknown world.')
    parser.add_argument('--package-dir', type=Path, default=default_pkg)
    args = parser.parse_args()
    manifest = generate_warehouse_unknown(args.package_dir)
    print(
        f"Generated warehouse_unknown: {len(manifest['racks'])} racks, "
        f"{len(manifest['boxes'])} QR boxes."
    )


if __name__ == '__main__':
    main()
