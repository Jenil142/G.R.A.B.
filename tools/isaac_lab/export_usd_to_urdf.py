#!/usr/bin/env python3
"""Deterministic exporter from Isaac Lab USD (grab_robot.usd) to ROS 2 URDF + OBJ/MTL."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

DEFAULT_USD_PATH = Path("/home/jenil/GRAB-ROBOT/simulation/isaac_lab/grab_robot.usd")
DEFAULT_OUT_DIR = Path("/home/jenil/GRAB-ROBOT/ros2_ws/src/grab_usd_description")
PACKAGE_NAME = "grab_usd_description"
ROBOT_NAME = "grab_usd_robot"
MIN_INERTIA_DIAGONAL = 1.0e-6
CAMERA_OPTICAL_RPY = "-1.57079632679 0.0 -1.57079632679"


@dataclass(frozen=True)
class MaterialProps:
    name: str
    rgb: tuple[float, float, float]
    metallic: float
    roughness: float


@dataclass(frozen=True)
class SubMeshData:
    name: str
    material: MaterialProps
    points: list[tuple[float, float, float]]
    normals: list[tuple[float, float, float]] | None
    triangles: list[tuple[int, int, int]]


@dataclass(frozen=True)
class InertialData:
    mass: float
    com_xyz: tuple[float, float, float]
    ixx: float
    ixy: float
    ixz: float
    iyy: float
    iyz: float
    izz: float


@dataclass(frozen=True)
class CollisionData:
    name: str
    shape_kind: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    size: tuple[float, float, float] | None = None
    radius: float | None = None
    length: float | None = None


@dataclass(frozen=True)
class LinkData:
    name: str
    world_pos: tuple[float, float, float]
    inertial: InertialData
    collisions: list[CollisionData]
    has_mesh: bool


@dataclass(frozen=True)
class JointData:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float] | None = None
    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None
    damping: float | None = None
    friction: float | None = None


def _fmt(val: float, digits: int = 8) -> str:
    if abs(val) < 1.0e-12:
        val = 0.0
    text = f"{val:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", "-0.0", ""):
        return "0"
    return text


def _fmt_vec(vec: Iterable[float], digits: int = 8) -> str:
    return " ".join(_fmt(float(v), digits=digits) for v in vec)


def _sanitize_name(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("_")
    return cleaned or "material"


def _matmul3(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _matvec3(m: list[list[float]], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _rot_x(angle: float) -> list[list[float]]:
    c, s = math.cos(angle), math.sin(angle)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _rot_y(angle: float) -> list[list[float]]:
    c, s = math.cos(angle), math.sin(angle)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _gf_quat_to_rot_col(quat: Gf.Quatf | Gf.Quatd) -> list[list[float]]:
    w = float(quat.GetReal())
    x, y, z = (float(v) for v in quat.GetImaginary())
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 0.0:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _gf_mat4_to_rot_col(mat: Gf.Matrix4d) -> list[list[float]]:
    clean = mat.RemoveScaleShear()
    return [[float(clean[c][r]) for c in range(3)] for r in range(3)]


def _rpy_from_rot(rot: list[list[float]]) -> tuple[float, float, float]:
    cp = math.sqrt(rot[0][0] ** 2 + rot[1][0] ** 2)
    if cp > 1.0e-6:
        roll = math.atan2(rot[2][1], rot[2][2])
        pitch = math.atan2(-rot[2][0], cp)
        yaw = math.atan2(rot[1][0], rot[0][0])
    else:
        pitch = math.copysign(math.pi / 2.0, -rot[2][0])
        roll = math.atan2(-rot[1][2], rot[1][1])
        yaw = 0.0
    return (
        0.0 if abs(roll) < 1.0e-12 else roll,
        0.0 if abs(pitch) < 1.0e-12 else pitch,
        0.0 if abs(yaw) < 1.0e-12 else yaw,
    )


def _decompose_relative_transform(
    prim: Usd.Prim,
    ancestor_prim: Usd.Prim,
    xform_cache: UsdGeom.XformCache,
) -> tuple[tuple[float, float, float], list[list[float]], tuple[float, float, float]]:
    rel_mat, _ = xform_cache.ComputeRelativeTransform(prim, ancestor_prim)
    ok, _, scale_vec, u_rot, trans_vec, _ = rel_mat.Factor()
    if ok:
        pos = (float(trans_vec[0]), float(trans_vec[1]), float(trans_vec[2]))
        scale = (float(scale_vec[0]), float(scale_vec[1]), float(scale_vec[2]))
        rot_col = [[float(u_rot[c][r]) for c in range(3)] for r in range(3)]
    else:
        t = rel_mat.ExtractTranslation()
        pos = (float(t[0]), float(t[1]), float(t[2]))
        scale = (1.0, 1.0, 1.0)
        rot_col = _gf_mat4_to_rot_col(rel_mat)
    return pos, rot_col, scale


def _resolve_mesh_material(mesh_prim: Usd.Prim) -> MaterialProps:
    fallback = MaterialProps(
        name="default_material",
        rgb=(0.7, 0.7, 0.7),
        metallic=0.0,
        roughness=0.5,
    )
    bound = UsdShade.MaterialBindingAPI(mesh_prim).ComputeBoundMaterial()
    mat = bound[0] if isinstance(bound, tuple) else bound
    if not mat or not mat.GetPrim().IsValid():
        return fallback

    mat_name = _sanitize_name(mat.GetPrim().GetName())
    shader: UsdShade.Shader | None = None
    surface_out = mat.GetSurfaceOutput()
    if surface_out:
        connected = surface_out.GetConnectedSource()
        if connected and connected[0].GetPrim().IsValid():
            candidate = UsdShade.Shader(connected[0].GetPrim())
            if candidate:
                shader = candidate

    if shader is None:
        for child in mat.GetPrim().GetChildren():
            if child.IsA(UsdShade.Shader):
                candidate = UsdShade.Shader(child)
                if candidate.GetIdAttr().Get() == "UsdPreviewSurface":
                    shader = candidate
                    break

    if shader is None:
        return MaterialProps(name=mat_name, rgb=(0.7, 0.7, 0.7), metallic=0.0, roughness=0.5)

    rgb = (0.7, 0.7, 0.7)
    dc_in = shader.GetInput("diffuseColor")
    if dc_in:
        dc_val = dc_in.Get()
        if dc_val is not None:
            rgb = (float(dc_val[0]), float(dc_val[1]), float(dc_val[2]))

    metallic = 0.0
    met_in = shader.GetInput("metallic")
    if met_in and met_in.Get() is not None:
        metallic = float(met_in.Get())

    roughness = 0.5
    rgh_in = shader.GetInput("roughness")
    if rgh_in and rgh_in.Get() is not None:
        roughness = float(rgh_in.Get())

    return MaterialProps(
        name=mat_name,
        rgb=rgb,
        metallic=metallic,
        roughness=roughness,
    )


def _extract_submeshes(
    link_prim: Usd.Prim,
    xform_cache: UsdGeom.XformCache,
) -> list[SubMeshData]:
    submeshes: list[SubMeshData] = []
    mesh_prims = sorted(
        (p for p in Usd.PrimRange(link_prim) if p.IsA(UsdGeom.Mesh)),
        key=lambda p: str(p.GetPath()),
    )
    for mesh_prim in mesh_prims:
        usd_mesh = UsdGeom.Mesh(mesh_prim)
        raw_pts = usd_mesh.GetPointsAttr().Get()
        face_counts = usd_mesh.GetFaceVertexCountsAttr().Get()
        face_indices = usd_mesh.GetFaceVertexIndicesAttr().Get()
        if not raw_pts or not face_counts or not face_indices:
            continue

        rel_mat, _ = xform_cache.ComputeRelativeTransform(mesh_prim, link_prim)
        rot_col = _gf_mat4_to_rot_col(rel_mat)
        flip_winding = (usd_mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) ^ (
            rel_mat.GetDeterminant3() < 0.0
        )

        points: list[tuple[float, float, float]] = []
        for pt in raw_pts:
            p_link = rel_mat.Transform(Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2])))
            points.append((float(p_link[0]), float(p_link[1]), float(p_link[2])))

        raw_normals = usd_mesh.GetNormalsAttr().Get()
        normals_interp = usd_mesh.GetNormalsInterpolation()
        normals: list[tuple[float, float, float]] | None = None
        if (
            raw_normals is not None
            and len(raw_normals) == len(raw_pts)
            and normals_interp == UsdGeom.Tokens.vertex
        ):
            normals = []
            for nrm in raw_normals:
                nx, ny, nz = _matvec3(rot_col, (float(nrm[0]), float(nrm[1]), float(nrm[2])))
                n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
                if n_len > 1.0e-12:
                    normals.append((nx / n_len, ny / n_len, nz / n_len))
                else:
                    normals.append((0.0, 0.0, 1.0))

        triangles: list[tuple[int, int, int]] = []
        cursor = 0
        for count in face_counts:
            c_int = int(count)
            poly = [int(face_indices[cursor + k]) for k in range(c_int)]
            cursor += c_int
            if c_int < 3:
                continue
            for k in range(1, c_int - 1):
                tri = (poly[0], poly[k + 1], poly[k]) if flip_winding else (poly[0], poly[k], poly[k + 1])
                triangles.append(tri)

        if not triangles:
            continue

        submeshes.append(
            SubMeshData(
                name=_sanitize_name(mesh_prim.GetName()),
                material=_resolve_mesh_material(mesh_prim),
                points=points,
                normals=normals,
                triangles=triangles,
            )
        )
    return submeshes


def _write_link_obj_and_mtl(
    link_name: str,
    submeshes: list[SubMeshData],
    meshes_dir: Path,
) -> None:
    mtl_path = meshes_dir / f"{link_name}.mtl"
    obj_path = meshes_dir / f"{link_name}.obj"

    unique_materials: dict[str, MaterialProps] = {}
    for sub in submeshes:
        unique_materials.setdefault(sub.material.name, sub.material)

    mtl_lines = [f"# Material library for {link_name} exported from grab_robot.usd"]
    for mat_name, mat in unique_materials.items():
        r, g, b = mat.rgb
        mtl_lines.extend(
            [
                f"newmtl {mat_name}",
                "Ka 0.2 0.2 0.2",
                f"Kd {r:.6f} {g:.6f} {b:.6f}",
                "Ks 0.2 0.2 0.2",
                "Ns 32.0",
                "d 1.0",
                "",
            ]
        )
    mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")

    obj_lines = [
        f"# Visual mesh for {link_name} exported from grab_robot.usd",
        f"mtllib {link_name}.mtl",
    ]
    v_offset = 0
    vn_offset = 0
    for sub in submeshes:
        obj_lines.append(f"o {sub.name}")
        obj_lines.append(f"usemtl {sub.material.name}")
        for x, y, z in sub.points:
            obj_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        if sub.normals is not None:
            for nx, ny, nz in sub.normals:
                obj_lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
            for i0, i1, i2 in sub.triangles:
                v0, v1, v2 = v_offset + i0 + 1, v_offset + i1 + 1, v_offset + i2 + 1
                n0, n1, n2 = vn_offset + i0 + 1, vn_offset + i1 + 1, vn_offset + i2 + 1
                obj_lines.append(f"f {v0}//{n0} {v1}//{n1} {v2}//{n2}")
            vn_offset += len(sub.normals)
        else:
            for i0, i1, i2 in sub.triangles:
                v0, v1, v2 = v_offset + i0 + 1, v_offset + i1 + 1, v_offset + i2 + 1
                obj_lines.append(f"f {v0} {v1} {v2}")
        v_offset += len(sub.points)

    obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")


def _extract_inertial(link_prim: Usd.Prim) -> InertialData:
    mass_api = UsdPhysics.MassAPI(link_prim)
    mass = float(mass_api.GetMassAttr().Get())
    com = mass_api.GetCenterOfMassAttr().Get()
    diag = mass_api.GetDiagonalInertiaAttr().Get()
    principal_axes = mass_api.GetPrincipalAxesAttr().Get()

    diag_floored = [max(float(diag[i]), MIN_INERTIA_DIAGONAL) for i in range(3)]
    rot = _gf_quat_to_rot_col(principal_axes)
    inertia = [
        [sum(rot[i][k] * diag_floored[k] * rot[j][k] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]
    for idx in range(3):
        if inertia[idx][idx] < MIN_INERTIA_DIAGONAL:
            inertia[idx][idx] = MIN_INERTIA_DIAGONAL

    return InertialData(
        mass=mass,
        com_xyz=(float(com[0]), float(com[1]), float(com[2])),
        ixx=inertia[0][0],
        ixy=0.5 * (inertia[0][1] + inertia[1][0]),
        ixz=0.5 * (inertia[0][2] + inertia[2][0]),
        iyy=inertia[1][1],
        iyz=0.5 * (inertia[1][2] + inertia[2][1]),
        izz=inertia[2][2],
    )


def _extract_collisions(
    link_prim: Usd.Prim,
    xform_cache: UsdGeom.XformCache,
) -> list[CollisionData]:
    collisions: list[CollisionData] = []
    col_prims = sorted(
        (p for p in Usd.PrimRange(link_prim) if p.HasAPI(UsdPhysics.CollisionAPI)),
        key=lambda p: str(p.GetPath()),
    )
    for col_prim in col_prims:
        pos, rot_col, scale = _decompose_relative_transform(col_prim, link_prim, xform_cache)
        sx, sy, sz = (abs(scale[0]), abs(scale[1]), abs(scale[2]))
        type_name = col_prim.GetTypeName()

        if type_name == "Cube":
            size_attr = col_prim.GetAttribute("size")
            cube_size = float(size_attr.Get()) if (size_attr and size_attr.Get() is not None) else 1.0
            collisions.append(
                CollisionData(
                    name=_sanitize_name(col_prim.GetName()),
                    shape_kind="box",
                    xyz=pos,
                    rpy=_rpy_from_rot(rot_col),
                    size=(cube_size * sx, cube_size * sy, cube_size * sz),
                )
            )
        elif type_name == "Cylinder":
            rad_attr = col_prim.GetAttribute("radius")
            hgt_attr = col_prim.GetAttribute("height")
            ax_attr = col_prim.GetAttribute("axis")
            radius = float(rad_attr.Get()) if (rad_attr and rad_attr.Get() is not None) else 1.0
            height = float(hgt_attr.Get()) if (hgt_attr and hgt_attr.Get() is not None) else 2.0
            axis = str(ax_attr.Get()) if (ax_attr and ax_attr.Get() is not None) else "Z"
            if axis == "Y":
                radius *= 0.5 * (sx + sz)
                height *= sy
                rot_urdf = _matmul3(rot_col, _rot_x(math.pi / 2.0))
            elif axis == "X":
                radius *= 0.5 * (sy + sz)
                height *= sx
                rot_urdf = _matmul3(rot_col, _rot_y(math.pi / 2.0))
            else:
                radius *= 0.5 * (sx + sy)
                height *= sz
                rot_urdf = rot_col
            collisions.append(
                CollisionData(
                    name=_sanitize_name(col_prim.GetName()),
                    shape_kind="cylinder",
                    xyz=pos,
                    rpy=_rpy_from_rot(rot_urdf),
                    radius=radius,
                    length=height,
                )
            )
        elif type_name == "Sphere":
            rad_attr = col_prim.GetAttribute("radius")
            radius = float(rad_attr.Get()) if (rad_attr and rad_attr.Get() is not None) else 1.0
            radius *= (sx + sy + sz) / 3.0
            collisions.append(
                CollisionData(
                    name=_sanitize_name(col_prim.GetName()),
                    shape_kind="sphere",
                    xyz=pos,
                    rpy=_rpy_from_rot(rot_col),
                    radius=radius,
                )
            )
        else:
            raise ValueError(f"Unsupported collider type '{type_name}' on {col_prim.GetPath()}")
    return collisions


def _axis_token_to_vec(axis_token: str) -> tuple[float, float, float]:
    mapping = {
        "X": (1.0, 0.0, 0.0),
        "Y": (0.0, 1.0, 0.0),
        "Z": (0.0, 0.0, 1.0),
    }
    if axis_token not in mapping:
        raise ValueError(f"Unsupported USD joint axis '{axis_token}'")
    return mapping[axis_token]


def _extract_joints(stage: Usd.Stage, root_path: str) -> list[JointData]:
    joints_scope = stage.GetPrimAtPath(f"{root_path}/joints")
    if not joints_scope.IsValid():
        return []

    joints: list[JointData] = []
    for prim in joints_scope.GetChildren():
        tname = prim.GetTypeName()
        if tname not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            continue

        usd_joint = UsdPhysics.Joint(prim)
        body0_targets = usd_joint.GetBody0Rel().GetTargets()
        body1_targets = usd_joint.GetBody1Rel().GetTargets()
        if len(body0_targets) != 1 or len(body1_targets) != 1:
            raise ValueError(f"Joint {prim.GetPath()} must bind exactly one body0 and one body1")

        parent = Path(str(body0_targets[0])).name
        child = Path(str(body1_targets[0])).name

        pos0 = usd_joint.GetLocalPos0Attr().Get() or Gf.Vec3f(0.0, 0.0, 0.0)
        rot0 = usd_joint.GetLocalRot0Attr().Get()
        rpy0 = _rpy_from_rot(_gf_quat_to_rot_col(rot0)) if rot0 is not None else (0.0, 0.0, 0.0)

        axis_attr = prim.GetAttribute("physics:axis")
        axis_token = str(axis_attr.Get()) if (axis_attr and axis_attr.Get()) else "X"
        axis_vec = _axis_token_to_vec(axis_token)

        low_attr = prim.GetAttribute("physics:lowerLimit")
        high_attr = prim.GetAttribute("physics:upperLimit")
        low_raw = float(low_attr.Get()) if (low_attr and low_attr.HasAuthoredValue()) else -math.inf
        high_raw = float(high_attr.Get()) if (high_attr and high_attr.HasAuthoredValue()) else math.inf

        max_vel_attr = prim.GetAttribute("physxJoint:maxJointVelocity")
        max_vel_raw = float(max_vel_attr.Get()) if (max_vel_attr and max_vel_attr.HasAuthoredValue()) else None

        friction_attr = prim.GetAttribute("physxJoint:jointFriction")
        friction = float(friction_attr.Get()) if (friction_attr and friction_attr.HasAuthoredValue()) else None

        if tname == "PhysicsRevoluteJoint":
            drive_force_attr = prim.GetAttribute("drive:angular:physics:maxForce")
            effort = float(drive_force_attr.Get()) if (drive_force_attr and drive_force_attr.HasAuthoredValue()) else None
            velocity = math.radians(max_vel_raw) if max_vel_raw is not None else None
            if math.isfinite(low_raw) and math.isfinite(high_raw):
                joint_type = "revolute"
                lower = math.radians(low_raw)
                upper = math.radians(high_raw)
                damping = 0.1
            else:
                joint_type = "continuous"
                lower = None
                upper = None
                damping = 0.0
        else:
            drive_force_attr = prim.GetAttribute("drive:linear:physics:maxForce")
            effort = float(drive_force_attr.Get()) if (drive_force_attr and drive_force_attr.HasAuthoredValue()) else None
            velocity = max_vel_raw
            joint_type = "prismatic"
            lower = low_raw if math.isfinite(low_raw) else None
            upper = high_raw if math.isfinite(high_raw) else None
            damping = 0.2

        if prim.GetName() in ("left_wheel_joint", "right_wheel_joint"):
            effort = max(effort or 0.0, 25.0)
            friction = 0.0

        joints.append(
            JointData(
                name=prim.GetName(),
                joint_type=joint_type,
                parent=parent,
                child=child,
                xyz=(float(pos0[0]), float(pos0[1]), float(pos0[2])),
                rpy=rpy0,
                axis=axis_vec,
                lower=lower,
                upper=upper,
                effort=effort,
                velocity=velocity,
                damping=damping,
                friction=friction,
            )
        )
    return joints


def _frame_joint_name(frame_name: str) -> str:
    if frame_name.endswith("_frame"):
        return f"{frame_name[:-len('_frame')]}_joint"
    if frame_name.endswith("_link"):
        return f"{frame_name[:-len('_link')]}_joint"
    return f"{frame_name}_joint"


def _extract_reference_frames(
    link_prims: list[Usd.Prim],
    xform_cache: UsdGeom.XformCache,
) -> tuple[list[str], list[JointData]]:
    frame_links: list[str] = []
    frame_joints: list[JointData] = []
    ignored_names = {"visuals", "collisions"}

    for link_prim in link_prims:
        link_name = link_prim.GetName()
        children = sorted(
            (
                c
                for c in link_prim.GetChildren()
                if c.IsA(UsdGeom.Xform)
                and c.GetName() not in ignored_names
                and not c.HasAPI(UsdPhysics.RigidBodyAPI)
            ),
            key=lambda p: p.GetName(),
        )
        for frame_prim in children:
            fname = frame_prim.GetName()
            pos, rot_col, _ = _decompose_relative_transform(frame_prim, link_prim, xform_cache)
            frame_links.append(fname)
            frame_joints.append(
                JointData(
                    name=_frame_joint_name(fname),
                    joint_type="fixed",
                    parent=link_name,
                    child=fname,
                    xyz=pos,
                    rpy=_rpy_from_rot(rot_col),
                )
            )
            if fname == "camera_frame":
                frame_links.append("camera_optical_frame")
                frame_joints.append(
                    JointData(
                        name="camera_optical_joint",
                        joint_type="fixed",
                        parent="camera_frame",
                        child="camera_optical_frame",
                        xyz=(0.0, 0.0, 0.0),
                        rpy=tuple(float(v) for v in CAMERA_OPTICAL_RPY.split()),
                    )
                )

    return frame_links, frame_joints


def _render_links_and_joints_xml(
    links: list[LinkData],
    joints: list[JointData],
    frame_links: list[str],
    frame_joints: list[JointData],
    prefix: str,
) -> list[str]:
    lines: list[str] = [f'  <link name="{prefix}base_footprint"/>']

    base_link = next(link for link in links if link.name == "base_link")
    base_z = base_link.world_pos[2]
    lines.extend(
        [
            f'  <joint name="{prefix}base_footprint_joint" type="fixed">',
            f'    <parent link="{prefix}base_footprint"/>',
            f'    <child link="{prefix}base_link"/>',
            f'    <origin xyz="0 0 {_fmt(base_z)}" rpy="0 0 0"/>',
            "  </joint>",
        ]
    )

    for link in links:
        iner = link.inertial
        lines.extend(
            [
                f'  <link name="{prefix}{escape(link.name)}">',
                "    <inertial>",
                f'      <origin xyz="{_fmt_vec(iner.com_xyz)}" rpy="0 0 0"/>',
                f'      <mass value="{_fmt(iner.mass)}"/>',
                "      <inertia "
                f'ixx="{_fmt(iner.ixx, 10)}" ixy="{_fmt(iner.ixy, 10)}" ixz="{_fmt(iner.ixz, 10)}" '
                f'iyy="{_fmt(iner.iyy, 10)}" iyz="{_fmt(iner.iyz, 10)}" izz="{_fmt(iner.izz, 10)}"/>',
                "    </inertial>",
            ]
        )
        if link.has_mesh:
            lines.extend(
                [
                    "    <visual>",
                    '      <origin xyz="0 0 0" rpy="0 0 0"/>',
                    "      <geometry>",
                    f'        <mesh filename="package://{PACKAGE_NAME}/meshes/{escape(link.name)}.obj"/>',
                    "      </geometry>",
                    "    </visual>",
                ]
            )
        for col in link.collisions:
            lines.extend(
                [
                    "    <collision>",
                    f'      <origin xyz="{_fmt_vec(col.xyz)}" rpy="{_fmt_vec(col.rpy)}"/>',
                    "      <geometry>",
                ]
            )
            if col.shape_kind == "box" and col.size is not None:
                lines.append(f'        <box size="{_fmt_vec(col.size)}"/>')
            elif col.shape_kind == "cylinder" and col.radius is not None and col.length is not None:
                lines.append(f'        <cylinder radius="{_fmt(col.radius)}" length="{_fmt(col.length)}"/>')
            elif col.shape_kind == "sphere" and col.radius is not None:
                lines.append(f'        <sphere radius="{_fmt(col.radius)}"/>')
            lines.extend(["      </geometry>", "    </collision>"])
        lines.append("  </link>")

    for fname in frame_links:
        lines.append(f'  <link name="{prefix}{escape(fname)}"/>')

    for joint in joints + frame_joints:
        lines.extend(
            [
                f'  <joint name="{prefix}{escape(joint.name)}" type="{joint.joint_type}">',
                f'    <parent link="{prefix}{escape(joint.parent)}"/>',
                f'    <child link="{prefix}{escape(joint.child)}"/>',
                f'    <origin xyz="{_fmt_vec(joint.xyz)}" rpy="{_fmt_vec(joint.rpy)}"/>',
            ]
        )
        if joint.axis is not None:
            lines.append(f'    <axis xyz="{_fmt_vec(joint.axis)}"/>')
        if joint.joint_type in ("revolute", "prismatic"):
            effort = joint.effort if joint.effort is not None else 10.0
            velocity = joint.velocity if joint.velocity is not None else 1.0
            lower = joint.lower if joint.lower is not None else 0.0
            upper = joint.upper if joint.upper is not None else 0.0
            lines.append(
                f'    <limit lower="{_fmt(lower)}" upper="{_fmt(upper)}" '
                f'effort="{_fmt(effort)}" velocity="{_fmt(velocity)}"/>'
            )
        elif joint.joint_type == "continuous" and joint.effort is not None and joint.velocity is not None:
            lines.append(
                f'    <limit effort="{_fmt(joint.effort)}" velocity="{_fmt(joint.velocity)}"/>'
            )
        if joint.joint_type != "fixed" and (joint.damping is not None or joint.friction is not None):
            d_val = joint.damping if joint.damping is not None else 0.0
            f_val = joint.friction if joint.friction is not None else 0.0
            lines.append(f'    <dynamics damping="{_fmt(d_val)}" friction="{_fmt(f_val)}"/>')
        lines.append("  </joint>")

    return lines


def _build_urdf_xml(
    links: list[LinkData],
    joints: list[JointData],
    frame_links: list[str],
    frame_joints: list[JointData],
) -> str:
    body = _render_links_and_joints_xml(links, joints, frame_links, frame_joints, prefix="")
    return "\n".join(
        [
            '<?xml version="1.0"?>',
            f'<robot name="{ROBOT_NAME}">',
            *body,
            "</robot>",
            "",
        ]
    )


def _build_xacro_xml(
    links: list[LinkData],
    joints: list[JointData],
    frame_links: list[str],
    frame_joints: list[JointData],
) -> str:
    body = _render_links_and_joints_xml(links, joints, frame_links, frame_joints, prefix="${prefix}")
    caster_wheel_links = [
        link.name
        for link in links
        if link.name.startswith("caster_") and link.name.endswith("_wheel_link")
    ]
    caster_joint_names = [
        joint.name
        for joint in joints
        if joint.name.startswith("caster_")
    ]

    extra_lines: list[str] = [
        '  <gazebo reference="${prefix}left_wheel_link">',
        "    <mu1>1.0</mu1>",
        "    <mu2>1.0</mu2>",
        "  </gazebo>",
        '  <gazebo reference="${prefix}right_wheel_link">',
        "    <mu1>1.0</mu1>",
        "    <mu2>1.0</mu2>",
        "  </gazebo>",
    ]
    for cw in caster_wheel_links:
        extra_lines.extend(
            [
                f'  <gazebo reference="${{prefix}}{cw}">',
                "    <mu1>0.01</mu1>",
                "    <mu2>0.01</mu2>",
                "  </gazebo>",
            ]
        )

    extra_lines.extend(
        [
            '  <gazebo reference="${prefix}laser_frame">',
            '    <sensor name="${prefix}lidar_sensor" type="gpu_lidar">',
            "      <topic>scan</topic>",
            "      <update_rate>5.5</update_rate>",
            "      <always_on>true</always_on>",
            "      <visualize>true</visualize>",
            '      <gz_frame_id>${prefix}laser_frame</gz_frame_id>',
            "      <lidar>",
            "        <scan>",
            "          <horizontal>",
            "            <samples>880</samples>",
            "            <resolution>1</resolution>",
            "            <min_angle>-1.90</min_angle>",
            "            <max_angle>1.90</max_angle>",
            "          </horizontal>",
            "        </scan>",
            "        <range>",
            "          <min>0.15</min>",
            "          <max>12.0</max>",
            "          <resolution>0.001</resolution>",
            "        </range>",
            "        <noise>",
            "          <type>gaussian</type>",
            "          <mean>0.0</mean>",
            "          <stddev>0.01</stddev>",
            "        </noise>",
            "      </lidar>",
            "    </sensor>",
            "  </gazebo>",
            '  <gazebo reference="${prefix}camera_frame">',
            '    <sensor name="${prefix}camera_sensor" type="camera">',
            "      <topic>camera/image_raw</topic>",
            "      <update_rate>15</update_rate>",
            "      <always_on>true</always_on>",
            "      <visualize>true</visualize>",
            '      <gz_frame_id>${prefix}camera_optical_frame</gz_frame_id>',
            "      <camera>",
            "        <camera_info_topic>camera/camera_info</camera_info_topic>",
            "        <horizontal_fov>1.0856</horizontal_fov>",
            "        <image>",
            "          <width>640</width>",
            "          <height>480</height>",
            "          <format>R8G8B8</format>",
            "        </image>",
            "        <clip>",
            "          <near>0.03</near>",
            "          <far>10.0</far>",
            "        </clip>",
            "      </camera>",
            "    </sensor>",
            "  </gazebo>",
            '  <xacro:if value="${enable_imu in [True, \'true\', \'True\', \'1\', 1]}">',
            '    <gazebo reference="${prefix}imu_link">',
            '      <sensor name="${prefix}imu_sensor" type="imu">',
            "        <topic>imu</topic>",
            "        <update_rate>100</update_rate>",
            "        <always_on>true</always_on>",
            '        <gz_frame_id>${prefix}imu_link</gz_frame_id>',
            "      </sensor>",
            "    </gazebo>",
            "  </xacro:if>",
            '  <ros2_control name="GrabUsdSystem" type="system">',
            "    <hardware>",
            '      <xacro:if value="${use_sim in [True, \'true\', \'True\', \'1\', 1]}">',
            "        <plugin>gz_ros2_control/GazeboSimSystem</plugin>",
            "      </xacro:if>",
            '      <xacro:unless value="${use_sim in [True, \'true\', \'True\', \'1\', 1]}">',
            "        <plugin>grab_hardware/GrabSystemHardware</plugin>",
            '        <param name="serial_port">${serial_port}</param>',
            '        <param name="baud_rate">${baud_rate}</param>',
            '        <param name="use_mock_hardware">${use_mock_hardware}</param>',
            "      </xacro:unless>",
            "    </hardware>",
            '    <joint name="${prefix}left_wheel_joint">',
            '      <command_interface name="velocity"/>',
            '      <state_interface name="position"/>',
            '      <state_interface name="velocity"/>',
            "    </joint>",
            '    <joint name="${prefix}right_wheel_joint">',
            '      <command_interface name="velocity"/>',
            '      <state_interface name="position"/>',
            '      <state_interface name="velocity"/>',
            "    </joint>",
            '    <joint name="${prefix}mast_rotation_joint">',
            '      <command_interface name="position"/>',
            '      <state_interface name="position"/>',
            '      <state_interface name="velocity"/>',
            "    </joint>",
            '    <joint name="${prefix}lift_joint">',
            '      <command_interface name="position"/>',
            '      <state_interface name="position"/>',
            '      <state_interface name="velocity"/>',
            "    </joint>",
            '    <joint name="${prefix}suction_slide_joint">',
            '      <command_interface name="position"/>',
            '      <state_interface name="position"/>',
            '      <state_interface name="velocity"/>',
            "    </joint>",
            "  </ros2_control>",
            '  <xacro:if value="${(use_sim in [True, \'true\', \'True\', \'1\', 1]) and (controllers_file != \'\')}">',
            "    <gazebo>",
            '      <plugin filename="libgz_ros2_control-system.so" name="gz_ros2_control::GazeboSimROS2ControlPlugin">',
            "        <parameters>${controllers_file}</parameters>",
            "        <ros>",
            "          <remapping>/diff_drive_controller/odom:=/odom</remapping>",
            "          <remapping>/diff_drive_controller/cmd_vel:=/cmd_vel</remapping>",
            "        </ros>",
            "      </plugin>",
            "    </gazebo>",
            "  </xacro:if>",
        ]
    )

    if caster_joint_names:
        extra_lines.extend(
            [
                '  <xacro:if value="${use_sim in [True, \'true\', \'True\', \'1\', 1]}">',
                "    <gazebo>",
                '      <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">',
                "        <topic>caster_joint_states</topic>",
            ]
        )
        for jname in caster_joint_names:
            extra_lines.append(f"        <joint_name>${{prefix}}{jname}</joint_name>")
        extra_lines.extend(
            [
                "      </plugin>",
                "    </gazebo>",
                "  </xacro:if>",
            ]
        )

    header = [
        '<?xml version="1.0"?>',
        f'<robot name="{ROBOT_NAME}" xmlns:xacro="http://www.ros.org/wiki/xacro">',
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
    ]
    return "\n".join([*header, *body, *extra_lines, "</robot>", ""])


def export_usd_to_urdf(usd_path: Path, out_dir: Path) -> None:
    if not usd_path.is_file():
        raise FileNotFoundError(f"USD file not found: {usd_path}")

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    root_prim = stage.GetPrimAtPath("/GRAB_Robot")
    if not root_prim.IsValid():
        root_prim = stage.GetDefaultPrim()
    if not root_prim.IsValid():
        raise RuntimeError("No valid /GRAB_Robot or default prim found in USD stage")

    root_path = str(root_prim.GetPath())
    xform_cache = UsdGeom.XformCache()

    meshes_dir = out_dir / "meshes"
    urdf_dir = out_dir / "urdf"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    urdf_dir.mkdir(parents=True, exist_ok=True)

    link_prims = [
        child for child in root_prim.GetChildren() if child.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if not link_prims:
        raise RuntimeError(f"No RigidBodyAPI children found under {root_path}")

    links: list[LinkData] = []
    for link_prim in link_prims:
        link_name = link_prim.GetName()
        world_xform = xform_cache.GetLocalToWorldTransform(link_prim)
        world_t = world_xform.ExtractTranslation()
        submeshes = _extract_submeshes(link_prim, xform_cache)
        if submeshes:
            _write_link_obj_and_mtl(link_name, submeshes, meshes_dir)

        links.append(
            LinkData(
                name=link_name,
                world_pos=(float(world_t[0]), float(world_t[1]), float(world_t[2])),
                inertial=_extract_inertial(link_prim),
                collisions=_extract_collisions(link_prim, xform_cache),
                has_mesh=bool(submeshes),
            )
        )

    joints = _extract_joints(stage, root_path)
    frame_links, frame_joints = _extract_reference_frames(link_prims, xform_cache)

    urdf_path = urdf_dir / f"{ROBOT_NAME}.urdf"
    xacro_path = urdf_dir / f"{ROBOT_NAME}.urdf.xacro"
    urdf_path.write_text(_build_urdf_xml(links, joints, frame_links, frame_joints), encoding="utf-8")
    xacro_path.write_text(_build_xacro_xml(links, joints, frame_links, frame_joints), encoding="utf-8")

    total_mass = sum(link.inertial.mass for link in links)
    print(
        f"Exported {len(links)} links, {len(joints)} joints, {len(frame_links)} reference frames "
        f"(total mass {total_mass:.4f} kg) -> {out_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Isaac Lab USD robot model to ROS 2 URDF/Xacro + OBJ/MTL."
    )
    parser.add_argument("--usd", type=Path, default=DEFAULT_USD_PATH, help="Input USD stage path.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output package path.")
    args = parser.parse_args()
    export_usd_to_urdf(args.usd, args.out_dir)


if __name__ == "__main__":
    main()
