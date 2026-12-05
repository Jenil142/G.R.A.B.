from __future__ import annotations

from pathlib import Path
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

DEFAULT_USD_PATH = Path("/home/jenil/GRAB-ROBOT/simulation/isaac_lab/grab_robot.usd")
DEFAULT_PREVIEW_PATH = Path("/home/jenil/GRAB-ROBOT/simulation/isaac_lab/grab_robot_preview.png")

EXPECTED_LINKS: tuple[str, ...] = (
    "base_link",
    "left_wheel_link",
    "right_wheel_link",
    "caster_front_left_bracket_link",
    "caster_front_left_wheel_link",
    "caster_front_right_bracket_link",
    "caster_front_right_wheel_link",
    "caster_rear_left_bracket_link",
    "caster_rear_left_wheel_link",
    "caster_rear_right_bracket_link",
    "caster_rear_right_wheel_link",
    "mast_rotator_link",
    "lift_carriage_link",
    "suction_head_link",
)

EXPECTED_JOINT_VELS: dict[str, tuple[str, float]] = {
    "left_wheel_joint": ("revolute", 600.0),
    "right_wheel_joint": ("revolute", 600.0),
    "mast_rotation_joint": ("revolute", 90.0),
    "lift_joint": ("prismatic", 0.15),
    "suction_slide_joint": ("prismatic", 0.20),
    "caster_front_left_swivel_joint": ("revolute", 1500.0),
    "caster_front_left_wheel_joint": ("revolute", 5000.0),
    "caster_front_right_swivel_joint": ("revolute", 1500.0),
    "caster_front_right_wheel_joint": ("revolute", 5000.0),
    "caster_rear_left_swivel_joint": ("revolute", 1500.0),
    "caster_rear_left_wheel_joint": ("revolute", 5000.0),
    "caster_rear_right_swivel_joint": ("revolute", 1500.0),
    "caster_rear_right_wheel_joint": ("revolute", 5000.0),
}

EXPECTED_ACTUATED_JOINTS = {
    "left_wheel_joint",
    "right_wheel_joint",
    "mast_rotation_joint",
    "lift_joint",
    "suction_slide_joint",
}

EXPECTED_REFERENCE_FRAMES: tuple[str, ...] = (
    "/GRAB_Robot/base_link/laser_frame",
    "/GRAB_Robot/base_link/imu_link",
    "/GRAB_Robot/base_link/rear_rack_bay_1_frame",
    "/GRAB_Robot/base_link/rear_rack_bay_2_frame",
    "/GRAB_Robot/lift_carriage_link/camera_frame",
    "/GRAB_Robot/lift_carriage_link/camera_frame/camera_optical_frame",
    "/GRAB_Robot/suction_head_link/suction_tcp_frame",
)


def _gf_matrix_to_np(mat: Gf.Matrix4d) -> np.ndarray:
    # Gf.Matrix4d uses row-vector multiplication (v_world = v_local * M); transpose for column vectors.
    arr = np.array([[mat[r][c] for c in range(4)] for r in range(4)], dtype=np.float64)
    return arr.T


def _pose_to_mat(pos: Gf.Vec3f | Gf.Vec3d, quat: Gf.Quatf | Gf.Quatd) -> np.ndarray:
    m = Gf.Matrix4d(1.0)
    m.SetRotate(Gf.Rotation(quat))
    m.SetTranslateOnly(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    return _gf_matrix_to_np(m)


def _check_crate_and_self_contained(usd_path: Path, stage: Usd.Stage) -> None:
    with usd_path.open("rb") as f:
        header = f.read(8)
    assert header == b"PXR-USDC", f"Expected binary USD crate PXR-USDC header, got {header!r}"

    root_layer = stage.GetRootLayer()
    assert list(root_layer.externalReferences) == [], (
        f"Expected zero external references, got {list(root_layer.externalReferences)}"
    )
    assert stage.GetDefaultPrim().GetName() == "GRAB_Robot"
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0, abs_tol=1e-9)
    assert math.isclose(UsdPhysics.GetStageKilogramsPerUnit(stage), 1.0, abs_tol=1e-9)


def _check_no_nested_rigid_bodies(stage: Usd.Stage) -> list[Usd.Prim]:
    rb_prims = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    rb_paths = {str(p.GetPath()) for p in rb_prims}
    for p in rb_prims:
        anc = p.GetParent()
        while anc and str(anc.GetPath()) != "/":
            assert str(anc.GetPath()) not in rb_paths, (
                f"Nested RigidBodyAPI detected: {p.GetPath()} inside {anc.GetPath()}"
            )
            anc = anc.GetParent()
    return rb_prims


def _check_mass_and_inertia(rb_prims: list[Usd.Prim]) -> float:
    total_mass = 0.0
    print("\nLink Mass & Inertia Summary:")
    print(f"{'Link':<32} {'Mass (kg)':>10} {'COM local (m)':>30} {'Diag Inertia (kg*m^2)':>36}")
    print("-" * 114)
    for prim in rb_prims:
        mass_api = UsdPhysics.MassAPI(prim)
        mass = float(mass_api.GetMassAttr().Get())
        com = mass_api.GetCenterOfMassAttr().Get()
        diag = mass_api.GetDiagonalInertiaAttr().Get()
        quat = mass_api.GetPrincipalAxesAttr().Get()

        assert math.isfinite(mass) and mass > 0.0, f"Invalid mass on {prim.GetPath()}: {mass}"
        com_vals = [float(com[i]) for i in range(3)]
        diag_vals = [float(diag[i]) for i in range(3)]
        assert all(math.isfinite(v) for v in com_vals), f"Non-finite COM on {prim.GetPath()}"
        assert all(math.isfinite(v) and v > 0.0 for v in diag_vals), (
            f"Non-positive diagonalInertia on {prim.GetPath()}: {diag_vals}"
        )
        ix, iy, iz = diag_vals
        eps = 1e-12
        assert ix + iy + eps >= iz and ix + iz + eps >= iy and iy + iz + eps >= ix, (
            f"Triangle inequality violated on {prim.GetPath()}: {diag_vals}"
        )
        q_norm = math.sqrt(quat.GetReal() ** 2 + sum(x**2 for x in quat.GetImaginary()))
        assert abs(q_norm - 1.0) < 1e-5, f"Unnormalized principalAxes on {prim.GetPath()}: {q_norm}"

        if prim.GetName() in ("left_wheel_link", "right_wheel_link"):
            rot_p = np.array(Gf.Matrix3d(quat), dtype=np.float64).T
            inertia_link = rot_p @ np.diag(diag_vals) @ rot_p.T
            assert inertia_link[1, 1] > inertia_link[0, 0] and inertia_link[1, 1] > inertia_link[2, 2], (
                f"Wheel spin axis I_yy should be largest principal moment on {prim.GetName()}: {inertia_link}"
            )

        total_mass += mass
        com_str = f"({com_vals[0]:+.4f}, {com_vals[1]:+.4f}, {com_vals[2]:+.4f})"
        diag_str = f"({ix:.3e}, {iy:.3e}, {iz:.3e})"
        print(f"{prim.GetName():<32} {mass:10.4f} {com_str:>30} {diag_str:>36}")

    print("-" * 114)
    print(f"{'TOTAL MASS':<32} {total_mass:10.4f} kg\n")
    assert abs(total_mass - 11.8867) < 0.001, (
        f"Total mass {total_mass:.4f} kg broke conservation across B-Rep split (expected 11.8867 kg)"
    )
    return total_mass


def _check_physics_scene_and_joints(stage: Usd.Stage, xform_cache: UsdGeom.XformCache) -> dict:
    desc = UsdPhysics.UsdPhysicsLoadStageFromPrimRange(stage, [Sdf.Path("/")])

    arts = desc[UsdPhysics.ObjectType.Articulation][1]
    rbs = desc[UsdPhysics.ObjectType.RigidBody][1]
    rev_joints = desc[UsdPhysics.ObjectType.RevoluteJoint][1]
    pris_joints = desc[UsdPhysics.ObjectType.PrismaticJoint][1]
    mats = desc[UsdPhysics.ObjectType.RigidBodyMaterial][1]
    cyls = desc[UsdPhysics.ObjectType.CylinderShape][1]
    cubes = desc[UsdPhysics.ObjectType.CubeShape][1]

    assert len(arts) == 1 and str(arts[0].primPath) == "/GRAB_Robot"
    # Single-root kinematic tree with 13 joints has exactly 13 + 1 = 14 rigid bodies.
    assert len(rbs) == 14, f"Expected 14 RigidBodies (13 joints + base_link), got {len(rbs)}"
    assert {Path(str(rb.primPath)).name for rb in rbs} == set(EXPECTED_LINKS)
    assert len(rev_joints) == 11, f"Expected 11 RevoluteJoints, got {len(rev_joints)}"
    assert len(pris_joints) == 2, f"Expected 2 PrismaticJoints, got {len(pris_joints)}"
    assert len(mats) >= 3, f"Expected >= 3 RigidBodyMaterials, got {len(mats)}"

    for group in (arts, rbs, rev_joints, pris_joints, mats, cyls, cubes):
        for obj in group:
            assert obj.isValid, f"Invalid UsdPhysics object: {obj.primPath}"

    wheel_links = {
        "/GRAB_Robot/left_wheel_link",
        "/GRAB_Robot/right_wheel_link",
        "/GRAB_Robot/caster_front_left_wheel_link",
        "/GRAB_Robot/caster_front_right_wheel_link",
        "/GRAB_Robot/caster_rear_left_wheel_link",
        "/GRAB_Robot/caster_rear_right_wheel_link",
    }
    wheel_cyls = [c for c in cyls if str(c.rigidBody) in wheel_links]
    assert len(wheel_cyls) == 6, f"Expected 6 Cylinder colliders on the 6 wheels, got {len(wheel_cyls)}"

    bottom_zs: list[tuple[str, float]] = []
    for wc in wheel_cyls:
        assert str(wc.axis) == "Y", f"Wheel cylinder {wc.primPath} expected axis Y, got {wc.axis}"
        rb_prim = stage.GetPrimAtPath(wc.rigidBody)
        t_rb = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(rb_prim))
        center_w = t_rb[:3, 3] + t_rb[:3, :3] @ np.array([wc.localPos[0], wc.localPos[1], wc.localPos[2]])
        bottom_z = float(center_w[2] - wc.radius)
        bottom_zs.append((str(wc.rigidBody), bottom_z))
        assert abs(bottom_z) <= 0.0005, f"Wheel {wc.rigidBody} bottom_z={bottom_z:.6f} m != 0.0000"

    for j in list(rev_joints) + list(pris_joints):
        p0 = stage.GetPrimAtPath(j.body0)
        p1 = stage.GetPrimAtPath(j.body1)
        t0 = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(p0)) @ _pose_to_mat(
            j.localPose0Position, j.localPose0Orientation
        )
        t1 = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(p1)) @ _pose_to_mat(
            j.localPose1Position, j.localPose1Orientation
        )
        pos_err = float(np.linalg.norm(t0[:3, 3] - t1[:3, 3]))
        rot_err = float(np.linalg.norm(t0[:3, :3] - t1[:3, :3]))
        assert pos_err < 1e-5 and rot_err < 1e-5, (
            f"Joint {j.primPath} frame mismatch: pos_err={pos_err:.2e}, rot_err={rot_err:.2e}"
        )

        jname = Path(str(j.primPath)).name
        expected_kind, expected_vel = EXPECTED_JOINT_VELS[jname]
        jprim = stage.GetPrimAtPath(j.primPath)
        vel_val = float(jprim.GetAttribute("physxJoint:maxJointVelocity").Get())
        assert math.isclose(vel_val, expected_vel, rel_tol=1e-6), (
            f"{jname} maxJointVelocity={vel_val}, expected {expected_vel}"
        )
        assert jprim.HasAttribute("physxJoint:armature") and jprim.HasAttribute("physxJoint:jointFriction")
        if jname in EXPECTED_ACTUATED_JOINTS:
            assert j.drive.enabled, f"Actuated joint {jname} missing DriveAPI"
        else:
            assert not j.drive.enabled, f"Passive caster joint {jname} should not have DriveAPI"

    for corner in ("front_left", "front_right", "rear_left", "rear_right"):
        swivel = stage.GetPrimAtPath(f"/GRAB_Robot/caster_{corner}_bracket_link")
        wheel = stage.GetPrimAtPath(f"/GRAB_Robot/caster_{corner}_wheel_link")
        t_swivel = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(swivel))
        t_wheel = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(wheel))
        assert abs(float(t_swivel[0, 3]) - float(t_wheel[0, 3])) < 1e-6, (
            f"Caster {corner} swivel X != wheel X ({t_swivel[0, 3]:.6f} vs {t_wheel[0, 3]:.6f})"
        )
        assert abs(float(t_swivel[1, 3]) - float(t_wheel[1, 3])) < 1e-6, (
            f"Caster {corner} swivel Y != wheel Y ({t_swivel[1, 3]:.6f} vs {t_wheel[1, 3]:.6f})"
        )
        assert abs(float(t_swivel[2, 3]) - 0.03510) < 1e-5, (
            f"Caster {corner} swivel Z={t_swivel[2, 3]:.5f} != 0.03510 m"
        )

    ppcp_mat = stage.GetPrimAtPath("/GRAB_Robot/PhysicsMaterials/ppcp_caster")
    assert math.isclose(UsdPhysics.MaterialAPI(ppcp_mat).GetStaticFrictionAttr().Get(), 0.08, abs_tol=1e-6)
    assert math.isclose(UsdPhysics.MaterialAPI(ppcp_mat).GetDynamicFrictionAttr().Get(), 0.05, abs_tol=1e-6)

    mast_prim = stage.GetPrimAtPath("/GRAB_Robot/mast_rotator_link")
    mast_com_z = float(UsdPhysics.MassAPI(mast_prim).GetCenterOfMassAttr().Get()[2])
    assert mast_com_z < 0.16, f"Expected mast_rotator_link local COM Z < 0.16 m, got {mast_com_z:.4f}"

    mast_x = float(_gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(mast_prim))[0, 3])
    suction_prim = stage.GetPrimAtPath("/GRAB_Robot/suction_head_link")
    suction_x = float(_gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(suction_prim))[0, 3])
    assert abs(suction_x - (mast_x + 0.024)) < 1e-4, (
        f"Expected suction_head_link world X near {mast_x + 0.024:.4f}, got {suction_x:.4f}"
    )

    suction_joint = next(j for j in pris_joints if Path(str(j.primPath)).name == "suction_slide_joint")
    assert math.isclose(suction_joint.limit.upper, 0.165, abs_tol=1e-6), (
        f"Expected suction_slide_joint upper limit 0.165 m, got {suction_joint.limit.upper:.6f}"
    )
    tcp_prim = stage.GetPrimAtPath("/GRAB_Robot/suction_head_link/suction_tcp_frame")
    tcp_x = float(_gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(tcp_prim))[0, 3])
    assert abs(tcp_x - (mast_x + 0.048)) < 0.001, (
        f"Expected suction_tcp_frame world X near {mast_x + 0.048:.4f}, got {tcp_x:.4f}"
    )

    tray_ext = next(c for c in cubes if str(c.primPath) == "/GRAB_Robot/lift_carriage_link/collisions/carriage_tray_ext")
    tray_x_rel_max = float(tray_ext.localPos[0]) + float(tray_ext.halfExtents[0])
    tray_width_y = 2.0 * float(tray_ext.halfExtents[1])
    assert abs(tray_x_rel_max - 0.155) < 0.001, f"Expected tray_ext X_rel_max=0.155, got {tray_x_rel_max:.5f}"
    assert tray_width_y >= 0.145, f"Expected widened tray_ext width >= 0.145 m, got {tray_width_y:.5f}"
    sweep_r = math.hypot(tray_x_rel_max, float(tray_ext.halfExtents[1]))
    assert sweep_r < 0.183, f"Tray sweep radius {sweep_r:.4f} >= 0.183 m clearance"
    pillars = [c for c in cyls if "/base_link/collisions/stack_pillar_" in str(c.primPath)]
    assert len(pillars) == 4
    base_prim = stage.GetPrimAtPath("/GRAB_Robot/base_link")
    t_base = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(base_prim))
    min_pillar_clear_r = min(
        math.hypot(float(t_base[0, 3]) + float(p.localPos[0]) - mast_x, float(t_base[1, 3]) + float(p.localPos[1]))
        - float(p.radius)
        for p in pillars
    )
    assert sweep_r < min_pillar_clear_r, (
        f"Tray sweep radius {sweep_r:.4f} >= pillar clearance {min_pillar_clear_r:.4f}"
    )

    for idx in (2, 3):
        plate_col = next(c for c in cubes if str(c.primPath) == f"/GRAB_Robot/base_link/collisions/stack_plate_{idx}")
        depth_x = 2.0 * float(plate_col.halfExtents[0])
        assert abs(depth_x - 0.160) < 0.001, f"stack_plate_{idx} depth {depth_x:.5f} != 0.160 m"

    print("Ground Coplanarity (6 wheel colliders):")
    for wpath, bz in bottom_zs:
        print(f"  {wpath:<44} bottom_z = {bz:+.6f} m")
    return desc


def _check_whole_robot_com_and_stability(
    stage: Usd.Stage,
    rb_prims: list[Usd.Prim],
    xform_cache: UsdGeom.XformCache,
    desc: dict,
) -> None:
    total_mass = 0.0
    weighted_com = np.zeros(3, dtype=np.float64)
    for prim in rb_prims:
        mass_api = UsdPhysics.MassAPI(prim)
        m = float(mass_api.GetMassAttr().Get())
        c = mass_api.GetCenterOfMassAttr().Get()
        c_local = np.array([float(c[0]), float(c[1]), float(c[2])], dtype=np.float64)
        t_w = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(prim))
        c_world = t_w[:3, 3] + t_w[:3, :3] @ c_local
        weighted_com += m * c_world
        total_mass += m

    com_w = weighted_com / total_mass
    wheel_links = {
        "/GRAB_Robot/left_wheel_link",
        "/GRAB_Robot/right_wheel_link",
        "/GRAB_Robot/caster_front_left_wheel_link",
        "/GRAB_Robot/caster_front_right_wheel_link",
        "/GRAB_Robot/caster_rear_left_wheel_link",
        "/GRAB_Robot/caster_rear_right_wheel_link",
    }
    wheel_contacts = []
    for cyl in desc[UsdPhysics.ObjectType.CylinderShape][1]:
        if str(cyl.rigidBody) in wheel_links:
            t_rb = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cyl.rigidBody)))
            cw = t_rb[:3, 3] + t_rb[:3, :3] @ np.array([cyl.localPos[0], cyl.localPos[1], cyl.localPos[2]])
            wheel_contacts.append(cw)
    pts = np.asarray(wheel_contacts, dtype=np.float64)
    margin_fwd = float(pts[:, 0].max() - com_w[0])
    margin_rear = float(com_w[0] - pts[:, 0].min())
    margin_left = float(pts[:, 1].max() - com_w[1])
    margin_right = float(com_w[1] - pts[:, 1].min())

    tip_fwd_deg = math.degrees(math.atan2(margin_fwd, float(com_w[2])))
    tip_rear_deg = math.degrees(math.atan2(margin_rear, float(com_w[2])))
    tip_left_deg = math.degrees(math.atan2(margin_left, float(com_w[2])))
    tip_right_deg = math.degrees(math.atan2(margin_right, float(com_w[2])))

    print(
        f"\nWhole-Robot World COM: ({com_w[0] * 1e3:+.2f}, {com_w[1] * 1e3:+.2f}, {com_w[2] * 1e3:+.2f}) mm "
        f"[total={total_mass:.4f} kg]"
    )
    print(
        f"Static Tip Angles: fwd={tip_fwd_deg:.2f} deg, rear={tip_rear_deg:.2f} deg, "
        f"left={tip_left_deg:.2f} deg, right={tip_right_deg:.2f} deg\n"
    )
    assert abs(float(com_w[0])) < 0.005, f"Unbalanced whole-robot COM X={com_w[0]:.5f} m"
    assert abs(float(com_w[1])) < 0.005, f"Unbalanced whole-robot COM Y={com_w[1]:.5f} m"
    assert float(com_w[2]) < 0.175, f"Whole-robot COM Z={com_w[2]:.5f} m >= 0.175 m"


def _check_physx_schemas_and_frames(stage: Usd.Stage, xform_cache: UsdGeom.XformCache) -> None:
    root = stage.GetPrimAtPath("/GRAB_Robot")
    root_schemas = set(root.GetMetadata("apiSchemas").GetAddedOrExplicitItems())
    assert {"PhysicsArticulationRootAPI", "PhysxArticulationAPI"}.issubset(root_schemas)
    assert root.GetAttribute("physxArticulation:solverPositionIterationCount").Get() == 16
    assert root.GetAttribute("physxArticulation:solverVelocityIterationCount").Get() == 4
    assert root.GetAttribute("physxArticulation:enabledSelfCollisions").Get() is True

    filtered_undirected: set[tuple[str, str]] = set()
    for link_name in EXPECTED_LINKS:
        lp = stage.GetPrimAtPath(f"/GRAB_Robot/{link_name}")
        schemas = set(lp.GetMetadata("apiSchemas").GetAddedOrExplicitItems())
        assert "PhysxRigidBodyAPI" in schemas, f"Missing PhysxRigidBodyAPI on {link_name}"
        if lp.HasAPI(UsdPhysics.FilteredPairsAPI):
            targets = UsdPhysics.FilteredPairsAPI(lp).GetFilteredPairsRel().GetTargets()
            for t in targets:
                a, b = sorted((link_name, Path(str(t)).name))
                filtered_undirected.add((a, b))

    for corner in ("front_left", "front_right", "rear_left", "rear_right"):
        for suffix in ("bracket_link", "wheel_link"):
            assert tuple(sorted(("base_link", f"caster_{corner}_{suffix}"))) in filtered_undirected
    assert ("lift_carriage_link", "suction_head_link") in filtered_undirected
    assert ("mast_rotator_link", "suction_head_link") in filtered_undirected
    assert ("lift_carriage_link", "mast_rotator_link") in filtered_undirected

    for col_prim in stage.Traverse():
        if col_prim.HasAPI(UsdPhysics.CollisionAPI):
            schemas = set(col_prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems())
            assert "PhysxCollisionAPI" in schemas, f"Missing PhysxCollisionAPI on {col_prim.GetPath()}"
            assert math.isclose(col_prim.GetAttribute("physxCollision:contactOffset").Get(), 0.004, abs_tol=1e-6)
            assert math.isclose(col_prim.GetAttribute("physxCollision:restOffset").Get(), 0.0, abs_tol=1e-6)

    for fpath in EXPECTED_REFERENCE_FRAMES:
        fp = stage.GetPrimAtPath(fpath)
        assert fp.IsValid(), f"Missing reference frame {fpath}"

    opt_prim = stage.GetPrimAtPath("/GRAB_Robot/lift_carriage_link/camera_frame/camera_optical_frame")
    t_opt = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(opt_prim))
    fwd = t_opt[:3, :3] @ np.array([0.0, 0.0, 1.0])
    assert np.allclose(fwd, np.array([1.0, 0.0, 0.0]), atol=1e-6), f"Optical +Z mapped to {fwd}"


def _check_visual_meshes(stage: Usd.Stage, xform_cache: UsdGeom.XformCache) -> list[dict]:
    meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    assert len(meshes) == 61, f"Expected 61 visual meshes (50 STEP + 11 procedural), got {len(meshes)}"
    rendered: list[dict] = []
    base_mount_plates: list[str] = []

    for mesh in meshes:
        pts_vt = mesh.GetPointsAttr().Get()
        counts_vt = mesh.GetFaceVertexCountsAttr().Get()
        idx_vt = mesh.GetFaceVertexIndicesAttr().Get()
        norms_vt = mesh.GetNormalsAttr().Get()
        ext_vt = mesh.GetExtentAttr().Get()

        assert pts_vt and counts_vt and idx_vt and norms_vt and ext_vt
        pts = np.asarray([[p[0], p[1], p[2]] for p in pts_vt], dtype=np.float64)
        counts = np.asarray(counts_vt, dtype=np.int32)
        indices = np.asarray(idx_vt, dtype=np.int32)
        norms = np.asarray([[n[0], n[1], n[2]] for n in norms_vt], dtype=np.float64)

        assert np.all(counts == 3)
        assert np.all(np.isfinite(pts)) and np.all(np.isfinite(norms))
        assert len(norms) == len(pts)
        assert int(indices.min()) >= 0 and int(indices.max()) < len(pts)
        assert np.all(pts.max(axis=0) > pts.min(axis=0)), f"Degenerate bbox on {mesh.GetPath()}"

        tris = indices.reshape(-1, 3)
        v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        sv = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        assert sv > 0.0, f"Inward mesh normals/winding on {mesh.GetPath()}: signed_vol={sv}"

        bound_mat, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
        assert bound_mat.GetPrim().IsValid(), f"Unbound material on {mesh.GetPath()}"
        surf_src = bound_mat.GetSurfaceOutput().GetConnectedSources()[0][0].source
        shader = UsdShade.Shader(surf_src.GetPrim())
        rgb_gf = shader.GetInput("diffuseColor").Get()
        rgb = (float(rgb_gf[0]), float(rgb_gf[1]), float(rgb_gf[2]))

        t_w = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(mesh.GetPrim()))
        pts_w = (t_w[:3, :3] @ pts.T).T + t_w[:3, 3]
        mesh_path = str(mesh.GetPath())
        z_min, z_max = float(pts_w[:, 2].min()), float(pts_w[:, 2].max())
        if "/GRAB_Robot/mast_rotator_link/visuals/STEPPER_MOTORS" in mesh_path:
            assert 0.174 <= z_min and z_max <= 0.248, (
                f"Expected repositioned NEMA23 world Z in [0.174, 0.248], got [{z_min:.4f}, {z_max:.4f}]"
            )
        if "/GRAB_Robot/base_link/visuals/caster_" in mesh_path and "mount_plate" in mesh_path:
            assert 0.0350 <= z_min and z_max <= 0.0364, (
                f"Caster mount plate {mesh_path} Z range [{z_min:.5f}, {z_max:.5f}] outside [0.0350, 0.0364]"
            )
            base_mount_plates.append(mesh_path)
        if "_bracket_link/visuals/" in mesh_path:
            assert z_max <= 0.03515, (
                f"Rotating caster bracket mesh {mesh_path} exceeds split plane Z <= 0.03515: z_max={z_max:.5f}"
            )
        rendered.append({"pts_w": pts_w, "tris": tris, "rgb": rgb, "path": mesh_path})

    assert len(base_mount_plates) == 4, (
        f"Expected 4 stationary caster mount plates on base_link, got {len(base_mount_plates)}"
    )
    return rendered


def _box_edges_world(t_w: np.ndarray, half_ext: tuple[float, float, float]) -> list[np.ndarray]:
    hx, hy, hz = half_ext
    corners = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    cw = (t_w[:3, :3] @ corners.T).T + t_w[:3, 3]
    edge_idx = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    return [cw[[i, j]] for i, j in edge_idx]


def _cyl_edges_world(t_w: np.ndarray, axis: str, r: float, hh: float, segs: int = 24) -> list[np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    rings = []
    for sign in (-1.0, 1.0):
        pts = []
        for a in ang:
            ca, sa = math.cos(a) * r, math.sin(a) * r
            if axis == "Y":
                pts.append([ca, sign * hh, sa])
            elif axis == "Z":
                pts.append([ca, sa, sign * hh])
            else:
                pts.append([sign * hh, ca, sa])
        rings.append((t_w[:3, :3] @ np.asarray(pts).T).T + t_w[:3, 3])
    edges: list[np.ndarray] = []
    for ring in rings:
        for i in range(segs):
            edges.append(np.vstack([ring[i], ring[(i + 1) % segs]]))
    for i in range(0, segs, max(1, segs // 6)):
        edges.append(np.vstack([rings[0][i], rings[1][i]]))
    return edges


def _render_ortho_2d(
    ax: plt.Axes,
    tri_pts: np.ndarray,
    tri_colors: np.ndarray,
    col_edges: list[np.ndarray],
    joint_axes: list[tuple[np.ndarray, np.ndarray, str]],
    u_idx: int,
    v_idx: int,
    d_idx: int,
    d_sign: float,
    u_flip: float,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title: str,
    show_ground: bool,
) -> None:
    centroids_d = tri_pts[:, :, d_idx].mean(axis=1) * d_sign
    order = np.argsort(centroids_d)
    sorted_pts = tri_pts[order]
    sorted_colors = tri_colors[order]

    verts_2d = np.stack(
        [sorted_pts[:, :, u_idx] * u_flip, sorted_pts[:, :, v_idx]],
        axis=-1,
    )
    poly = PolyCollection(verts_2d, facecolors=sorted_colors, edgecolors="none", antialiased=False)
    ax.add_collection(poly)

    for seg in col_edges:
        ax.plot(
            seg[:, u_idx] * u_flip,
            seg[:, v_idx],
            color="#009e73",
            linewidth=0.75,
            alpha=0.75,
        )

    for origin, direction, color in joint_axes:
        ax.arrow(
            origin[u_idx] * u_flip,
            origin[v_idx],
            direction[u_idx] * u_flip * 0.055,
            direction[v_idx] * 0.055,
            head_width=0.010,
            head_length=0.012,
            fc=color,
            ec=color,
            linewidth=1.4,
            zorder=10,
        )

    if show_ground:
        ax.axhline(0.0, color="#444444", linewidth=1.2, linestyle="--", zorder=1)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#e0e0e0", linewidth=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, fontweight="bold")


def _render_preview(
    stage: Usd.Stage,
    xform_cache: UsdGeom.XformCache,
    meshes: list[dict],
    desc: dict,
    preview_path: Path,
) -> None:
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    light = np.array([0.45, 0.35, 0.82], dtype=np.float64)
    light /= np.linalg.norm(light)
    tri_chunks: list[np.ndarray] = []
    color_chunks: list[np.ndarray] = []

    for item in meshes:
        pts_w = item["pts_w"]
        tris = item["tris"]
        base_rgb = np.array(item["rgb"], dtype=np.float64)
        tri_pts = pts_w[tris]
        e1 = tri_pts[:, 1] - tri_pts[:, 0]
        e2 = tri_pts[:, 2] - tri_pts[:, 0]
        fn = np.cross(e1, e2)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.divide(fn, np.maximum(fn_len, 1e-12))
        shade = 0.42 + 0.58 * np.maximum(0.0, np.abs(fn @ light) * 0.25 + np.maximum(0.0, fn @ light) * 0.75)
        colors = np.clip(base_rgb[None, :] * shade[:, None], 0.0, 1.0)
        rgba = np.concatenate([colors, np.ones((len(colors), 1))], axis=1)
        tri_chunks.append(tri_pts)
        color_chunks.append(rgba)

    all_tris = np.concatenate(tri_chunks, axis=0)
    all_colors = np.concatenate(color_chunks, axis=0)

    col_edges: list[np.ndarray] = []
    for cube in desc[UsdPhysics.ObjectType.CubeShape][1]:
        t_w = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cube.primPath)))
        # localToWorld already includes cube scale, so unit half-extent 0.5 yields exact scaled box.
        col_edges.extend(_box_edges_world(t_w, (0.5, 0.5, 0.5)))
    for cyl in desc[UsdPhysics.ObjectType.CylinderShape][1]:
        t_w = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cyl.primPath)))
        col_edges.extend(_cyl_edges_world(t_w, str(cyl.axis), float(cyl.radius), float(cyl.halfHeight)))

    joint_axes: list[tuple[np.ndarray, np.ndarray, str]] = []
    axis_vec_map = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}
    for j in list(desc[UsdPhysics.ObjectType.RevoluteJoint][1]) + list(desc[UsdPhysics.ObjectType.PrismaticJoint][1]):
        p0 = stage.GetPrimAtPath(j.body0)
        t_j = _gf_matrix_to_np(xform_cache.GetLocalToWorldTransform(p0)) @ _pose_to_mat(
            j.localPose0Position, j.localPose0Orientation
        )
        d = t_j[:3, :3] @ axis_vec_map[str(j.axis)]
        color = "#d62728" if any(k in str(j.primPath) for k in ("mast", "lift", "suction")) else "#1f77b4"
        joint_axes.append((t_j[:3, 3], d, color))

    fig = plt.figure(figsize=(14, 12), dpi=160)

    ax_iso = fig.add_subplot(2, 2, 1, projection="3d")
    gx = np.linspace(-0.24, 0.30, 7)
    gy = np.linspace(-0.22, 0.22, 7)
    gxx, gyy = np.meshgrid(gx, gy)
    ax_iso.plot_wireframe(gxx, gyy, np.zeros_like(gxx), color="#cccccc", linewidth=0.5, alpha=0.8)
    vis_col = Poly3DCollection(all_tris, facecolors=all_colors, edgecolors="none", antialiased=False)
    ax_iso.add_collection3d(vis_col)
    ax_iso.add_collection3d(Line3DCollection(col_edges, colors="#009e73", linewidths=0.7, alpha=0.65))
    for origin, direction, color in joint_axes:
        ax_iso.quiver(
            origin[0],
            origin[1],
            origin[2],
            direction[0],
            direction[1],
            direction[2],
            length=0.06,
            color=color,
            linewidth=1.5,
            arrow_length_ratio=0.25,
        )
    ax_iso.set_xlim(-0.24, 0.30)
    ax_iso.set_ylim(-0.22, 0.22)
    ax_iso.set_zlim(0.00, 0.72)
    ax_iso.set_xticks([-0.2, 0.0, 0.2])
    ax_iso.set_yticks([-0.2, 0.0, 0.2])
    ax_iso.set_zticks([0.0, 0.2, 0.4, 0.6])
    ax_iso.set_box_aspect((0.54, 0.44, 0.72))
    ax_iso.set_proj_type("ortho")
    ax_iso.view_init(elev=22, azim=-46)
    ax_iso.set_xlabel("X (m)", labelpad=8)
    ax_iso.set_ylabel("Y (m)", labelpad=8)
    ax_iso.set_zlabel("Z (m)", labelpad=8)
    ax_iso.set_title("Isometric (3/4)", fontsize=11, fontweight="bold")

    _render_ortho_2d(
        fig.add_subplot(2, 2, 2),
        all_tris,
        all_colors,
        col_edges,
        joint_axes,
        u_idx=1,
        v_idx=2,
        d_idx=0,
        d_sign=1.0,
        u_flip=-1.0,
        xlabel="-Y (m) [Robot Left <- -> Right]",
        ylabel="Z (m)",
        xlim=(-0.22, 0.22),
        ylim=(-0.03, 0.73),
        title="Front (+X View)",
        show_ground=True,
    )
    _render_ortho_2d(
        fig.add_subplot(2, 2, 3),
        all_tris,
        all_colors,
        col_edges,
        joint_axes,
        u_idx=0,
        v_idx=2,
        d_idx=1,
        d_sign=-1.0,
        u_flip=1.0,
        xlabel="X (m) [Rear <- -> Front]",
        ylabel="Z (m)",
        xlim=(-0.24, 0.32),
        ylim=(-0.03, 0.73),
        title="Side (+Y View)",
        show_ground=True,
    )
    _render_ortho_2d(
        fig.add_subplot(2, 2, 4),
        all_tris,
        all_colors,
        col_edges,
        joint_axes,
        u_idx=0,
        v_idx=1,
        d_idx=2,
        d_sign=1.0,
        u_flip=1.0,
        xlabel="X (m) [Rear <- -> Front]",
        ylabel="Y (m) [Right <- -> Left]",
        xlim=(-0.24, 0.32),
        ylim=(-0.22, 0.22),
        title="Top (+Z View)",
        show_ground=False,
    )

    fig.suptitle(
        "GRAB Robot Self-Contained USD Verification (Visual Meshes + Emerald Colliders + Joint Axes + Z=0 Plane)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.6, w_pad=2.2)
    fig.savefig(str(preview_path), dpi=160)
    plt.close(fig)


def verify_usd(
    usd_path: Path = DEFAULT_USD_PATH,
    preview_path: Path = DEFAULT_PREVIEW_PATH,
) -> None:
    stage = Usd.Stage.Open(str(usd_path))
    assert stage is not None, f"Failed to open USD stage {usd_path}"

    _check_crate_and_self_contained(usd_path, stage)
    rb_prims = _check_no_nested_rigid_bodies(stage)
    _check_mass_and_inertia(rb_prims)

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    desc = _check_physics_scene_and_joints(stage, xform_cache)
    _check_whole_robot_com_and_stability(stage, rb_prims, xform_cache, desc)
    _check_physx_schemas_and_frames(stage, xform_cache)
    meshes = _check_visual_meshes(stage, xform_cache)
    _render_preview(stage, xform_cache, meshes, desc, preview_path)

    print(f"All USD physics, geometry, schema, and material checks PASSED ({len(meshes)} meshes).")
    print(f"Saved multi-view preview to: {preview_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify self-contained GRAB Robot Isaac Lab USD asset.")
    parser.add_argument("--usd", type=Path, default=DEFAULT_USD_PATH, help="Path to grab_robot.usd")
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=DEFAULT_PREVIEW_PATH,
        help="Path to write 4-panel verification preview PNG",
    )
    args = parser.parse_args()
    verify_usd(usd_path=args.usd, preview_path=args.preview_out)


if __name__ == "__main__":
    main()
