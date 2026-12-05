from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import math

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.collections import Sequence_TDF_Label
from OCP.gp import gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

DEFAULT_STEP_PATH = Path("/home/jenil/Documents/G.R.A.B./ASM,_1.step")
DEFAULT_USD_PATH = Path("/home/jenil/GRAB-ROBOT/simulation/isaac_lab/grab_robot.usd")

EXPECTED_X_CENTER_MM = 767.52
EXPECTED_Y_GROUND_MM = 801.45
EXPECTED_Z_AXLE_MM = 1376.66
DATUM_TOL_MM = 0.50

# Cyclic permutation (z_step, x_step, y_step) -> (x_usd, y_usd, z_usd) has det = +1.
R_STEP_TO_USD = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

CASTER_CORNERS: tuple[tuple[str, bool, bool], ...] = (
    ("front_left", True, True),
    ("front_right", True, False),
    ("rear_left", False, True),
    ("rear_right", False, False),
)

CASTER_TRAIL_OFFSET_M = 0.0
CASTER_SWIVEL_SPLIT_Z_M = 0.03510
MIN_CASTER_BRACKET_INERTIA_KGM2 = 1.0e-6
MIN_CASTER_WHEEL_INERTIA_KGM2 = 5.0e-7
NEMA23_DISC_TOP_Z_M = 0.1753


@dataclass(frozen=True)
class MaterialSpec:
    name: str
    rgb: tuple[float, float, float]
    metallic: float
    roughness: float
    density_g_cm3: float


@dataclass(frozen=True)
class PhysicsMaterialSpec:
    name: str
    static_friction: float
    dynamic_friction: float
    restitution: float
    friction_combine_mode: str


@dataclass(frozen=True)
class BomBallastSpec:
    name: str
    link: str
    mass_kg: float
    center_xyz_m: tuple[float, float, float]
    size_xyz_m: tuple[float, float, float]


@dataclass(frozen=True)
class SolidWorldTransform:
    source_pivot_m: np.ndarray
    target_pivot_m: np.ndarray
    rotation: np.ndarray


@dataclass(frozen=True)
class SolidRecord:
    part_path: str
    solid_index: int
    link: str
    material_key: str
    mass_override_kg: float | None
    shape: TopoDS_Shape
    volume_m3: float
    com_m: tuple[float, float, float]
    inertia_at_com_kgm2: np.ndarray
    bbox_min_m: tuple[float, float, float]
    bbox_max_m: tuple[float, float, float]
    world_transform: SolidWorldTransform | None = None


@dataclass(frozen=True)
class JointSpec:
    name: str
    kind: str
    parent: str
    child: str
    axis: str
    origin_world_m: tuple[float, float, float]
    lower: float | None
    upper: float | None
    max_vel_usd: float
    effort: float | None
    stiffness_usd: float | None
    damping_usd: float | None
    armature: float
    friction: float
    drive_mode: str


@dataclass(frozen=True)
class ColliderSpec:
    name: str
    shape_kind: str
    local_pos_m: tuple[float, float, float]
    local_quat_wxyz: tuple[float, float, float, float]
    params: dict[str, float | str]
    phys_material: str


@dataclass(frozen=True)
class ReferenceFrameSpec:
    name: str
    parent_link: str
    local_pos_m: tuple[float, float, float]
    local_quat_wxyz: tuple[float, float, float, float]


@dataclass(frozen=True)
class MeshData:
    name: str
    material_name: str
    points: np.ndarray
    face_vertex_counts: np.ndarray
    face_vertex_indices: np.ndarray
    normals: np.ndarray


VISUAL_MATERIALS: dict[str, MaterialSpec] = {
    "ss_304": MaterialSpec("Stainless_Steel_Satin", (0.796, 0.796, 0.796), 0.85, 0.30, 7.93),
    "printed_mount": MaterialSpec("Stainless_Steel_Satin", (0.796, 0.796, 0.796), 0.85, 0.30, 1.05),
    "pvc_pipe": MaterialSpec("ABS_White", (0.965, 0.965, 0.953), 0.0, 0.45, 1.40),
    "abs_white": MaterialSpec("ABS_White", (0.965, 0.965, 0.953), 0.0, 0.45, 1.05),
    "mast_pvc_abs": MaterialSpec("ABS_White", (0.965, 0.965, 0.953), 0.0, 0.45, 1.25),
    "anodized_blue": MaterialSpec("Anodized_Blue", (0.349, 0.584, 0.855), 0.70, 0.25, 7.85),
    "steel_satin": MaterialSpec("Steel_Satin", (0.627, 0.627, 0.627), 0.80, 0.35, 7.85),
    "rubber_soft": MaterialSpec("Rubber_Soft", (0.153, 0.153, 0.153), 0.0, 0.85, 1.15),
    "enamel_yellow": MaterialSpec("Enamel_Yellow", (0.910, 0.678, 0.137), 0.0, 0.30, 1.14),
    "ppcp_caster": MaterialSpec("PPCP_Wheel", (0.280, 0.290, 0.310), 0.0, 0.55, 0.91),
    "suction_crossbar": MaterialSpec("Dark_Grey_Anodized", (0.220, 0.230, 0.250), 0.45, 0.40, 2.70),
    "suction_cup_red": MaterialSpec("Silicone_Red", (0.820, 0.140, 0.140), 0.0, 0.60, 1.15),
}

PHYSICS_MATERIALS: dict[str, PhysicsMaterialSpec] = {
    "rubber_tire": PhysicsMaterialSpec("rubber_tire", 1.0, 0.9, 0.05, "average"),
    "ppcp_caster": PhysicsMaterialSpec("ppcp_caster", 0.08, 0.05, 0.02, "min"),
    "chassis_structure": PhysicsMaterialSpec("chassis_structure", 0.45, 0.35, 0.05, "average"),
    "silicone_suction": PhysicsMaterialSpec("silicone_suction", 0.80, 0.70, 0.05, "average"),
}

BOM_BALLAST: tuple[BomBallastSpec, ...] = (
    BomBallastSpec("battery_lifepo4", "base_link", 1.300, (-0.105, 0.0, 0.0233), (0.070, 0.145, 0.070)),
    BomBallastSpec("vacuum_pump_555", "base_link", 0.300, (0.105, 0.045, 0.0183), (0.060, 0.118, 0.060)),
    BomBallastSpec("driver_bts7960_left", "base_link", 0.066, (0.086, -0.110, 0.0098), (0.050, 0.050, 0.043)),
    BomBallastSpec("driver_bts7960_right", "base_link", 0.066, (0.086, -0.055, 0.0098), (0.050, 0.050, 0.043)),
    BomBallastSpec("dcdc_bucks_fuse", "base_link", 0.140, (-0.105, -0.110, 0.0023), (0.070, 0.060, 0.028)),
    BomBallastSpec("pneumatics_filter_valve_tubes", "base_link", 0.090, (-0.105, 0.110, 0.0058), (0.070, 0.055, 0.035)),
    BomBallastSpec("irf520_terminal_block", "base_link", 0.040, (0.132, -0.095, -0.0007), (0.040, 0.040, 0.022)),
    BomBallastSpec("rpi4_and_aluminum_fan_case", "base_link", 0.156, (-0.112, 0.0, 0.0790), (0.056, 0.088, 0.028)),
    BomBallastSpec("driver_tb6600_lift", "base_link", 0.175, (-0.025, -0.092, 0.0835), (0.096, 0.071, 0.037)),
    BomBallastSpec("driver_tb6600_rot", "base_link", 0.175, (-0.025, 0.092, 0.0835), (0.096, 0.071, 0.037)),
    BomBallastSpec("esp32_devkit_v1", "base_link", 0.015, (-0.020, 0.0, 0.0725), (0.052, 0.028, 0.015)),
    BomBallastSpec("wiring_upper_deck_leds", "base_link", 0.100, (0.0, -0.015, 0.0620), (0.180, 0.260, 0.004)),
    BomBallastSpec("rplidar_a1m8", "base_link", 0.170, (0.210, 0.0, 0.1750), (0.097, 0.071, 0.041)),
    BomBallastSpec("plate_2_extension", "base_link", 0.07056, (-0.18107, 0.00004, 0.28176), (0.040, 0.280, 0.006)),
    BomBallastSpec("plate_3_extension", "base_link", 0.07056, (-0.18107, 0.00004, 0.43140), (0.040, 0.280, 0.006)),
    BomBallastSpec("t8_leadscrew_coupler_pillow", "mast_rotator_link", 0.200, (0.0, 0.0, 0.265), (0.025, 0.025, 0.390)),
    BomBallastSpec("servo_td8120mg_left", "lift_carriage_link", 0.060, (0.020, 0.048, -0.010), (0.0405, 0.0205, 0.0400)),
    BomBallastSpec("servo_td8120mg_right", "lift_carriage_link", 0.060, (0.020, -0.048, -0.010), (0.0405, 0.0205, 0.0400)),
    BomBallastSpec("pi_camera_noir_v2", "lift_carriage_link", 0.005, (0.045, 0.0, 0.030), (0.009, 0.025, 0.024)),
    BomBallastSpec("tray_ext_front", "lift_carriage_link", 0.02016, (0.138, 0.0, -0.0250), (0.0325, 0.150, 0.004)),
    BomBallastSpec("tray_wing_left", "lift_carriage_link", 0.00693, (0.08125, 0.070, -0.0250), (0.0825, 0.020, 0.004)),
    BomBallastSpec("tray_wing_right", "lift_carriage_link", 0.00693, (0.08125, -0.070, -0.0250), (0.0825, 0.020, 0.004)),
)

SIMPLE_PART_RULES: tuple[tuple[str, str, str, float | None], ...] = (
    ("UPPER_", "base_link", "ss_304", None),
    ("LOWER_", "base_link", "ss_304", None),
    ("SIDE_:", "base_link", "ss_304", None),
    ("SIDE_SIDE__:", "base_link", "ss_304", None),
    ("PIPE__:", "base_link", "printed_mount", None),
    ("STEPER_MAIN__HOLE", "base_link", "printed_mount", None),
    ("WHEEL_GUARD", "base_link", "printed_mount", None),
    ("4_PILOR", "base_link", "pvc_pipe", None),
    ("PLATE:", "base_link", "abs_white", None),
    ("RMCS_3013_MOTORS", "base_link", "anodized_blue", 0.180),
    ("BASE_P-P_HOLE", "mast_rotator_link", "mast_pvc_abs", None),
    ("9-6_V2", "lift_carriage_link", "abs_white", None),
)


def _label_name(label: TDF_Label) -> str:
    if label.IsAttribute(TDataStd_Name.GetID_s()):
        attr = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
            return attr.Get().ToExtString()
    return ""


def _read_step_raw_solids(step_path: Path) -> list[tuple[str, int, TopoDS_Shape]]:
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(str(step_path))
    if str(status) != "IFSelect_ReturnStatus.IFSelect_RetDone":
        raise RuntimeError(f"Failed to read STEP file {step_path}: {status}")
    if not reader.Transfer(doc):
        raise RuntimeError(f"Failed to transfer STEP document {step_path}")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    collected: list[tuple[str, int, TopoDS_Shape]] = []

    def walk(label: TDF_Label, loc: TopLoc_Location, prefix: str) -> None:
        name = _label_name(label)
        path = f"{prefix}/{name}" if prefix else name
        if shape_tool.IsAssembly_s(label):
            comps = Sequence_TDF_Label()
            shape_tool.GetComponents_s(label, comps)
            for idx in range(1, comps.Length() + 1):
                comp = comps.Value(idx)
                comp_name = _label_name(comp)
                comp_loc = loc.Multiplied(shape_tool.GetLocation_s(comp))
                target = comp
                if shape_tool.IsReference_s(comp):
                    ref_lbl = TDF_Label()
                    if shape_tool.GetReferredShape_s(comp, ref_lbl):
                        target = ref_lbl
                target_name = _label_name(target)
                next_prefix = path if (target_name and comp_name == target_name) else (f"{path}/{comp_name}" if comp_name else path)
                walk(target, comp_loc, next_prefix)
            return

        shape = shape_tool.GetShape_s(label)
        if not loc.IsIdentity():
            shape = shape.Located(loc)
        exp = TopExp_Explorer(shape, TopAbs_SOLID)
        solid_idx = 0
        while exp.More():
            collected.append((path, solid_idx, TopoDS.Solid(exp.Current())))
            solid_idx += 1
            exp.Next()

    roots = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(roots)
    for idx in range(1, roots.Length() + 1):
        root = roots.Value(idx)
        walk(root, shape_tool.GetLocation_s(root), "")

    collected.sort(key=lambda item: (item[0], item[1]))
    return collected


def _measure_step_solid(shape: TopoDS_Shape) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bbox = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, bbox, False, False)
    pmin = bbox.CornerMin()
    pmax = bbox.CornerMax()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    vol_mm3 = float(props.Mass())
    com = props.CentreOfMass()
    mat = props.MatrixOfInertia()
    inertia_mm5 = np.array(
        [[mat.Value(r, c) for c in range(1, 4)] for r in range(1, 4)],
        dtype=np.float64,
    )
    return (
        vol_mm3,
        np.array([com.X(), com.Y(), com.Z()], dtype=np.float64),
        inertia_mm5,
        np.array([pmin.X(), pmin.Y(), pmin.Z()], dtype=np.float64),
        np.array([pmax.X(), pmax.Y(), pmax.Z()], dtype=np.float64),
    )


def _compute_cad_datum(measured: list[tuple[str, int, TopoDS_Shape, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    hd_solids = [item for item in measured if "HD_WHEELS" in item[0]]
    if len(hd_solids) != 4:
        raise RuntimeError(f"Expected 4 HD_WHEELS solids, found {len(hd_solids)}")
    x_center = 0.5 * (min(float(item[6][0]) for item in hd_solids) + max(float(item[7][0]) for item in hd_solids))
    y_ground = min(float(item[6][1]) for item in hd_solids)
    z_axle = 0.5 * (min(float(item[6][2]) for item in hd_solids) + max(float(item[7][2]) for item in hd_solids))

    if abs(x_center - EXPECTED_X_CENTER_MM) > DATUM_TOL_MM:
        raise AssertionError(f"x_center_step={x_center:.3f} deviates from {EXPECTED_X_CENTER_MM}")
    if abs(y_ground - EXPECTED_Y_GROUND_MM) > DATUM_TOL_MM:
        raise AssertionError(f"y_ground_step={y_ground:.3f} deviates from {EXPECTED_Y_GROUND_MM}")
    if abs(z_axle - EXPECTED_Z_AXLE_MM) > DATUM_TOL_MM:
        raise AssertionError(f"z_axle_step={z_axle:.3f} deviates from {EXPECTED_Z_AXLE_MM}")
    return np.array([x_center, y_ground, z_axle], dtype=np.float64)


def _step_to_usd_point(pt_mm: np.ndarray, datum_mm: np.ndarray) -> np.ndarray:
    return (R_STEP_TO_USD @ (pt_mm - datum_mm)) * 1.0e-3


def _step_to_usd_bbox(pmin_mm: np.ndarray, pmax_mm: np.ndarray, datum_mm: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    a = _step_to_usd_point(pmin_mm, datum_mm)
    b = _step_to_usd_point(pmax_mm, datum_mm)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    return (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))


def _classify_solid(
    part_path: str,
    vol_cm3: float,
    com_m: tuple[float, float, float],
    bmin_m: tuple[float, float, float],
) -> tuple[str, str, float | None]:
    for token, link, mat_key, mass_override in SIMPLE_PART_RULES:
        if token in part_path:
            return link, mat_key, mass_override

    if "STEPPER_MOTORS" in part_path:
        if com_m[2] < 0.30:
            return "base_link", "steel_satin", 0.240
        if com_m[2] > 0.50:
            return "mast_rotator_link", "steel_satin", 0.590
        raise ValueError(f"Unexpected STEPPER_MOTORS z={com_m[2]:.4f}")

    if "HD_WHEELS" in part_path:
        link = "left_wheel_link" if com_m[1] > 0.0 else "right_wheel_link"
        mat_key = "rubber_soft" if vol_cm3 > 70.0 else "enamel_yellow"
        return link, mat_key, None

    if "CASTER_WHEELS" in part_path:
        corner = next(
            name
            for name, front, left in CASTER_CORNERS
            if (com_m[0] > 0.0) == front and (com_m[1] > 0.0) == left
        )
        if bmin_m[2] < 0.002 and vol_cm3 > 4.0:
            return f"caster_{corner}_wheel_link", "ppcp_caster", None
        return f"caster_{corner}_bracket_link", "steel_satin", None

    raise ValueError(f"Unclassified STEP solid: {part_path}")


def _nema23_reposition_transform(x_mast_m: float, n23_z_max_m: float) -> SolidWorldTransform:
    # Flip upside-down CAD NEMA23 (+180 deg around X) and clock 45 deg around Z to clear the 4 mast pipes.
    c45 = math.sqrt(0.5)
    rx_pi = np.diag([1.0, -1.0, -1.0])
    rz_45 = np.array([[c45, -c45, 0.0], [c45, c45, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return SolidWorldTransform(
        source_pivot_m=np.array([x_mast_m, 0.0, n23_z_max_m], dtype=np.float64),
        target_pivot_m=np.array([x_mast_m, 0.0, NEMA23_DISC_TOP_Z_M], dtype=np.float64),
        rotation=rz_45 @ rx_pi,
    )


def _apply_world_transform_to_box(
    bmin_m: tuple[float, float, float],
    bmax_m: tuple[float, float, float],
    wt: SolidWorldTransform,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    corners = np.array(
        [
            [x, y, z]
            for x in (bmin_m[0], bmax_m[0])
            for y in (bmin_m[1], bmax_m[1])
            for z in (bmin_m[2], bmax_m[2])
        ],
        dtype=np.float64,
    )
    transformed = wt.target_pivot_m + (wt.rotation @ (corners - wt.source_pivot_m).T).T
    lo = transformed.min(axis=0)
    hi = transformed.max(axis=0)
    return (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))


def _extract_solids(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    out: list[TopoDS_Shape] = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        out.append(TopoDS.Solid(exp.Current()))
        exp.Next()
    return out


def _split_caster_bracket_solid(
    shape: TopoDS_Shape,
    pmin_mm: np.ndarray,
    pmax_mm: np.ndarray,
    vol_mm3: float,
    datum_mm: np.ndarray,
    part_path: str,
    corner: str,
) -> list[tuple[str, int, str, TopoDS_Shape, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    y_split_mm = float(datum_mm[1]) + CASTER_SWIVEL_SPLIT_Z_M * 1000.0
    box = BRepPrimAPI_MakeBox(
        gp_Pnt(float(pmin_mm[0]) - 5.0, y_split_mm, float(pmin_mm[2]) - 5.0),
        gp_Pnt(float(pmax_mm[0]) + 5.0, float(pmax_mm[1]) + 5.0, float(pmax_mm[2]) + 5.0),
    ).Shape()
    upper_solids = _extract_solids(BRepAlgoAPI_Common(shape, box).Shape())
    lower_solids = _extract_solids(BRepAlgoAPI_Cut(shape, box).Shape())
    if not upper_solids or not lower_solids:
        raise RuntimeError(
            f"B-Rep split failed on {part_path} ({corner}): upper={len(upper_solids)}, lower={len(lower_solids)}"
        )

    split_entries: list[tuple[str, int, str, TopoDS_Shape, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    vol_sum = 0.0
    for idx, s in enumerate(upper_solids):
        m = _measure_step_solid(s)
        vol_sum += m[0]
        split_entries.append((f"{part_path}/caster_{corner}_mount_plate", idx, "base_link", s, *m))
    for idx, s in enumerate(lower_solids):
        m = _measure_step_solid(s)
        vol_sum += m[0]
        split_entries.append((f"{part_path}/caster_{corner}_fork", idx, f"caster_{corner}_bracket_link", s, *m))

    rel_vol_err = abs(vol_sum - vol_mm3) / vol_mm3
    if rel_vol_err >= 1.0e-3:
        raise AssertionError(f"Caster split volume conservation failed for {corner}: err={rel_vol_err:.4e}")
    return split_entries


def _build_solid_record(
    part_path: str,
    solid_idx: int,
    link: str,
    mat_key: str,
    mass_override: float | None,
    shape: TopoDS_Shape,
    vol_mm3: float,
    com_mm: np.ndarray,
    inertia_mm5: np.ndarray,
    pmin_mm: np.ndarray,
    pmax_mm: np.ndarray,
    datum_mm: np.ndarray,
    x_mast_m: float,
) -> SolidRecord:
    vol_m3 = vol_mm3 * 1.0e-9
    com_arr = _step_to_usd_point(com_mm, datum_mm)
    com_m = (float(com_arr[0]), float(com_arr[1]), float(com_arr[2]))
    bmin_m, bmax_m = _step_to_usd_bbox(pmin_mm, pmax_mm, datum_mm)

    rho_kg_m3 = (
        mass_override / vol_m3
        if mass_override is not None
        else VISUAL_MATERIALS[mat_key].density_g_cm3 * 1000.0
    )
    # props.MatrixOfInertia() is about CentreOfMass in mm^5; 1e-15 converts mm^5 to m^5.
    inertia_kgm2 = (R_STEP_TO_USD @ inertia_mm5 @ R_STEP_TO_USD.T) * 1.0e-15 * rho_kg_m3
    inertia_kgm2 = 0.5 * (inertia_kgm2 + inertia_kgm2.T)

    wt: SolidWorldTransform | None = None
    if "STEPPER_MOTORS" in part_path and com_m[2] > 0.50:
        wt = _nema23_reposition_transform(x_mast_m, bmax_m[2])
        com_new = wt.target_pivot_m + wt.rotation @ (np.array(com_m, dtype=np.float64) - wt.source_pivot_m)
        com_m = (float(com_new[0]), float(com_new[1]), float(com_new[2]))
        inertia_kgm2 = wt.rotation @ inertia_kgm2 @ wt.rotation.T
        inertia_kgm2 = 0.5 * (inertia_kgm2 + inertia_kgm2.T)
        bmin_m, bmax_m = _apply_world_transform_to_box(bmin_m, bmax_m, wt)

    return SolidRecord(
        part_path=part_path,
        solid_index=solid_idx,
        link=link,
        material_key=mat_key,
        mass_override_kg=mass_override,
        shape=shape,
        volume_m3=vol_m3,
        com_m=com_m,
        inertia_at_com_kgm2=inertia_kgm2,
        bbox_min_m=bmin_m,
        bbox_max_m=bmax_m,
        world_transform=wt,
    )


def _load_and_classify_solids(step_path: Path) -> tuple[np.ndarray, list[SolidRecord]]:
    raw = _read_step_raw_solids(step_path)
    measured = [(p, idx, shp, *_measure_step_solid(shp)) for p, idx, shp in raw]
    datum_mm = _compute_cad_datum(measured)

    mast_item = next(item for item in measured if "BASE_P-P_HOLE" in item[0])
    x_mast_m = float(_step_to_usd_point(mast_item[4], datum_mm)[0])

    records: list[SolidRecord] = []
    for part_path, solid_idx, shape, vol_mm3, com_mm, inertia_mm5, pmin_mm, pmax_mm in measured:
        vol_cm3 = vol_mm3 * 1.0e-3
        com_arr = _step_to_usd_point(com_mm, datum_mm)
        com_m = (float(com_arr[0]), float(com_arr[1]), float(com_arr[2]))
        bmin_m, _ = _step_to_usd_bbox(pmin_mm, pmax_mm, datum_mm)
        link, mat_key, mass_override = _classify_solid(part_path, vol_cm3, com_m, bmin_m)

        if link.startswith("caster_") and link.endswith("_bracket_link") and vol_cm3 > 1.0:
            corner = link[len("caster_") : -len("_bracket_link")]
            for sub_path, sub_idx, sub_link, sub_shp, s_vol, s_com, s_iner, s_min, s_max in _split_caster_bracket_solid(
                shape, pmin_mm, pmax_mm, vol_mm3, datum_mm, part_path, corner
            ):
                records.append(
                    _build_solid_record(
                        sub_path,
                        sub_idx,
                        sub_link,
                        "steel_satin",
                        None,
                        sub_shp,
                        s_vol,
                        s_com,
                        s_iner,
                        s_min,
                        s_max,
                        datum_mm,
                        x_mast_m,
                    )
                )
            continue

        records.append(
            _build_solid_record(
                part_path,
                solid_idx,
                link,
                mat_key,
                mass_override,
                shape,
                vol_mm3,
                com_mm,
                inertia_mm5,
                pmin_mm,
                pmax_mm,
                datum_mm,
                x_mast_m,
            )
        )

    _verify_brep_inertia_invariant(records)
    return datum_mm, records


def _verify_brep_inertia_invariant(records: list[SolidRecord]) -> None:
    plate = next(r for r in records if "PLATE:1" in r.part_path)
    mass_kg = _solid_mass_kg(plate)
    dx = plate.bbox_max_m[0] - plate.bbox_min_m[0]
    dy = plate.bbox_max_m[1] - plate.bbox_min_m[1]
    dz = plate.bbox_max_m[2] - plate.bbox_min_m[2]
    analytical_diag = np.array(
        [
            mass_kg / 12.0 * (dy**2 + dz**2),
            mass_kg / 12.0 * (dx**2 + dz**2),
            mass_kg / 12.0 * (dx**2 + dy**2),
        ]
    )
    brep_diag = np.diag(plate.inertia_at_com_kgm2)
    rel_diff = np.max(np.abs(brep_diag - analytical_diag) / analytical_diag)
    if rel_diff > 0.10:
        raise AssertionError(
            f"B-Rep inertia mismatch on PLATE:1: brep={brep_diag}, analytical={analytical_diag}"
        )


def _solid_mass_kg(record: SolidRecord) -> float:
    if record.mass_override_kg is not None:
        return record.mass_override_kg
    return record.volume_m3 * VISUAL_MATERIALS[record.material_key].density_g_cm3 * 1000.0


def _box_inertia_tensor(mass_kg: float, size_xyz_m: tuple[float, float, float]) -> np.ndarray:
    sx, sy, sz = size_xyz_m
    return np.diag(
        [
            mass_kg / 12.0 * (sy**2 + sz**2),
            mass_kg / 12.0 * (sx**2 + sz**2),
            mass_kg / 12.0 * (sx**2 + sy**2),
        ]
    )


def _combine_inertias(
    items: Iterable[tuple[float, np.ndarray, np.ndarray]],
) -> tuple[float, np.ndarray, np.ndarray]:
    entries = list(items)
    total_mass = sum(m for m, _, _ in entries)
    if total_mass <= 0.0:
        raise ValueError("Combined mass must be positive")
    com = sum(m * c for m, c, _ in entries) / total_mass
    inertia = np.zeros((3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for m, c, ic in entries:
        d = c - com
        inertia += ic + m * (float(np.dot(d, d)) * eye3 - np.outer(d, d))
    inertia = 0.5 * (inertia + inertia.T)
    return total_mass, com, inertia


def _diagonalize_inertia(
    inertia: np.ndarray,
    min_principal_inertia: float = 0.0,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    evals, evecs = np.linalg.eigh(0.5 * (inertia + inertia.T))
    if np.linalg.det(evecs) < 0.0:
        evecs[:, 0] *= -1.0
    evals = np.maximum(evals, min_principal_inertia)
    # Gf.Matrix3d uses row-vector multiplication, so pass R^T for column-basis principal axes.
    gf_mat = Gf.Matrix3d(*evecs.T.flatten().tolist())
    quat = gf_mat.ExtractRotation().GetQuat()
    imag = quat.GetImaginary()
    quat_wxyz = (float(quat.GetReal()), float(imag[0]), float(imag[1]), float(imag[2]))
    return evals, quat_wxyz


def _tessellate_solid(
    record: SolidRecord,
    link_origin_world_m: np.ndarray,
    datum_mm: np.ndarray,
    mesh_name: str,
) -> MeshData:
    BRepMesh_IncrementalMesh(record.shape, 0.15, False, 0.20, True)

    pts_out: list[list[float]] = []
    norms_out: list[list[float]] = []
    counts_out: list[int] = []
    indices_out: list[int] = []
    v_offset = 0

    f_exp = TopExp_Explorer(record.shape, TopAbs_FACE)
    while f_exp.More():
        face = TopoDS.Face(f_exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            prop_face = BRepGProp_Face(face)
            has_uv = tri.HasUVNodes()
            is_rev = face.Orientation() == TopAbs_REVERSED

            face_pts = np.empty((tri.NbNodes(), 3), dtype=np.float64)
            face_norms = np.zeros((tri.NbNodes(), 3), dtype=np.float64)
            wt = record.world_transform
            for ni in range(1, tri.NbNodes() + 1):
                p = tri.Node(ni).Transformed(trsf)
                p_world = _step_to_usd_point(np.array([p.X(), p.Y(), p.Z()], dtype=np.float64), datum_mm)
                if wt is not None:
                    p_world = wt.target_pivot_m + wt.rotation @ (p_world - wt.source_pivot_m)
                face_pts[ni - 1] = p_world - link_origin_world_m
                if has_uv:
                    uv = tri.UVNode(ni)
                    gp_p = gp_Pnt()
                    gp_n = gp_Vec()
                    prop_face.Normal(uv.X(), uv.Y(), gp_p, gp_n)
                    if gp_n.Magnitude() > 1.0e-12:
                        gp_n.Normalize()
                        n_step = np.array([gp_n.X(), gp_n.Y(), gp_n.Z()], dtype=np.float64)
                        n_usd = R_STEP_TO_USD @ n_step
                        if wt is not None:
                            n_usd = wt.rotation @ n_usd
                        face_norms[ni - 1] = n_usd

            for ti in range(1, tri.NbTriangles() + 1):
                i1, i2, i3 = tri.Triangle(ti).Get()
                if is_rev:
                    i2, i3 = i3, i2
                a, b, c = i1 - 1, i2 - 1, i3 - 1
                counts_out.append(3)
                indices_out.extend([v_offset + a, v_offset + b, v_offset + c])
                tri_n = np.cross(face_pts[b] - face_pts[a], face_pts[c] - face_pts[a])
                norm_len = float(np.linalg.norm(tri_n))
                if norm_len > 1.0e-15:
                    tri_n /= norm_len
                    for vi in (a, b, c):
                        if float(np.linalg.norm(face_norms[vi])) < 0.5:
                            face_norms[vi] += tri_n

            for vi in range(tri.NbNodes()):
                n_len = float(np.linalg.norm(face_norms[vi]))
                if n_len > 1.0e-12:
                    face_norms[vi] /= n_len
                else:
                    face_norms[vi] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            pts_out.extend(face_pts.tolist())
            norms_out.extend(face_norms.tolist())
            v_offset += tri.NbNodes()
        f_exp.Next()

    pts_arr = np.asarray(pts_out, dtype=np.float64)
    idx_arr = np.asarray(indices_out, dtype=np.int32).reshape(-1, 3)
    v0 = pts_arr[idx_arr[:, 0]]
    v1 = pts_arr[idx_arr[:, 1]]
    v2 = pts_arr[idx_arr[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol <= 0.0:
        raise AssertionError(f"Non-positive signed volume {signed_vol} for {record.part_path}")

    return MeshData(
        name=mesh_name,
        material_name=VISUAL_MATERIALS[record.material_key].name,
        points=pts_arr,
        face_vertex_counts=np.asarray(counts_out, dtype=np.int32),
        face_vertex_indices=np.asarray(indices_out, dtype=np.int32),
        normals=np.asarray(norms_out, dtype=np.float64),
    )


def _make_box_mesh(
    name: str,
    material_name: str,
    center_m: tuple[float, float, float],
    size_xyz_m: tuple[float, float, float],
) -> MeshData:
    hx, hy, hz = (0.5 * s for s in size_xyz_m)
    cx, cy, cz = center_m
    faces = (
        ((1, 0, 0), ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz))),
        ((-1, 0, 0), ((-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz))),
        ((0, 1, 0), ((hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz))),
        ((0, -1, 0), ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz))),
        ((0, 0, 1), ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))),
        ((0, 0, -1), ((-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz))),
    )
    pts: list[list[float]] = []
    norms: list[list[float]] = []
    indices: list[int] = []
    counts: list[int] = []
    offset = 0
    for n, quad in faces:
        for px, py, pz in quad:
            pts.append([cx + px, cy + py, cz + pz])
            norms.append(list(n))
        indices.extend([offset, offset + 1, offset + 2, offset, offset + 2, offset + 3])
        counts.extend([3, 3])
        offset += 4
    return MeshData(
        name=name,
        material_name=material_name,
        points=np.asarray(pts, dtype=np.float64),
        face_vertex_counts=np.asarray(counts, dtype=np.int32),
        face_vertex_indices=np.asarray(indices, dtype=np.int32),
        normals=np.asarray(norms, dtype=np.float64),
    )


def _make_cylinder_mesh_x(
    name: str,
    material_name: str,
    center_m: tuple[float, float, float],
    radius_m: float,
    length_m: float,
    segments: int = 32,
) -> MeshData:
    cx, cy, cz = center_m
    x0, x1 = cx - 0.5 * length_m, cx + 0.5 * length_m
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    pts: list[list[float]] = []
    norms: list[list[float]] = []
    indices: list[int] = []
    counts: list[int] = []

    side_start = 0
    for theta in angles:
        ny, nz = math.cos(theta), math.sin(theta)
        py, pz = cy + radius_m * ny, cz + radius_m * nz
        pts.append([x0, py, pz])
        norms.append([0.0, ny, nz])
        pts.append([x1, py, pz])
        norms.append([0.0, ny, nz])
    for i in range(segments):
        nxt = (i + 1) % segments
        a0, a1 = side_start + 2 * i, side_start + 2 * i + 1
        b0, b1 = side_start + 2 * nxt, side_start + 2 * nxt + 1
        indices.extend([a0, b0, b1, a0, b1, a1])
        counts.extend([3, 3])

    for x_cap, nx_sign in ((x0, -1.0), (x1, 1.0)):
        c_idx = len(pts)
        pts.append([x_cap, cy, cz])
        norms.append([nx_sign, 0.0, 0.0])
        ring_start = len(pts)
        for theta in angles:
            pts.append([x_cap, cy + radius_m * math.cos(theta), cz + radius_m * math.sin(theta)])
            norms.append([nx_sign, 0.0, 0.0])
        for i in range(segments):
            nxt = (i + 1) % segments
            if nx_sign > 0:
                indices.extend([c_idx, ring_start + i, ring_start + nxt])
            else:
                indices.extend([c_idx, ring_start + nxt, ring_start + i])
            counts.append(3)

    return MeshData(
        name=name,
        material_name=material_name,
        points=np.asarray(pts, dtype=np.float64),
        face_vertex_counts=np.asarray(counts, dtype=np.int32),
        face_vertex_indices=np.asarray(indices, dtype=np.int32),
        normals=np.asarray(norms, dtype=np.float64),
    )


def _make_extruded_polygon_mesh_z(
    name: str,
    material_name: str,
    polygon_xy: list[tuple[float, float]],
    z_bot: float,
    z_top: float,
) -> MeshData:
    n_verts = len(polygon_xy)
    pts: list[list[float]] = []
    norms: list[list[float]] = []
    indices: list[int] = []
    counts: list[int] = []

    bot_start = 0
    for x, y in polygon_xy:
        pts.append([x, y, z_bot])
        norms.append([0.0, 0.0, -1.0])
    for i in range(1, n_verts - 1):
        indices.extend([bot_start, bot_start + i + 1, bot_start + i])
        counts.append(3)

    top_start = len(pts)
    for x, y in polygon_xy:
        pts.append([x, y, z_top])
        norms.append([0.0, 0.0, 1.0])
    for i in range(1, n_verts - 1):
        indices.extend([top_start, top_start + i, top_start + i + 1])
        counts.append(3)

    for i in range(n_verts):
        x0, y0 = polygon_xy[i]
        x1, y1 = polygon_xy[(i + 1) % n_verts]
        dx, dy = x1 - x0, y1 - y0
        elen = math.hypot(dx, dy)
        nx, ny = dy / elen, -dx / elen
        s = len(pts)
        for px, py, pz in ((x0, y0, z_bot), (x1, y1, z_bot), (x1, y1, z_top), (x0, y0, z_top)):
            pts.append([px, py, pz])
            norms.append([nx, ny, 0.0])
        indices.extend([s, s + 1, s + 2, s, s + 2, s + 3])
        counts.extend([3, 3])

    pts_arr = np.asarray(pts, dtype=np.float64)
    idx_arr = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    v0 = pts_arr[idx_arr[:, 0]]
    v1 = pts_arr[idx_arr[:, 1]]
    v2 = pts_arr[idx_arr[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol <= 0.0:
        raise AssertionError(f"Non-positive signed volume {signed_vol} for extruded polygon {name}")

    return MeshData(
        name=name,
        material_name=material_name,
        points=pts_arr,
        face_vertex_counts=np.asarray(counts, dtype=np.int32),
        face_vertex_indices=np.asarray(indices, dtype=np.int32),
        normals=np.asarray(norms, dtype=np.float64),
    )


def _compute_robot_geometry(
    records: list[SolidRecord],
) -> tuple[
    dict[str, np.ndarray],
    list[JointSpec],
    dict[str, list[ColliderSpec]],
    list[ReferenceFrameSpec],
    dict[str, list[MeshData]],
]:
    by_part = lambda tok: [r for r in records if tok in r.part_path]
    hd_tires = [r for r in by_part("HD_WHEELS") if r.volume_m3 * 1e6 > 70.0]
    left_tire = next(r for r in hd_tires if r.com_m[1] > 0.0)
    right_tire = next(r for r in hd_tires if r.com_m[1] < 0.0)

    upper = by_part("UPPER_")[0]
    lower = by_part("LOWER_")[0]
    ss_box_solids = [
        r
        for r in records
        if any(k in r.part_path for k in ("UPPER_", "LOWER_", "SIDE_:", "SIDE_SIDE__:"))
    ]
    z_deck = upper.bbox_max_m[2]
    z_mount = lower.bbox_min_m[2]

    mast_solid = by_part("BASE_P-P_HOLE")[0]
    x_mast = mast_solid.com_m[0]

    carriage_solid = by_part("9-6_V2")[0]
    z_carriage_min = carriage_solid.bbox_min_m[2]
    z_carriage_max = carriage_solid.bbox_max_m[2]
    z_carriage_mid = 0.5 * (z_carriage_min + z_carriage_max)
    x_carriage_front = carriage_solid.bbox_max_m[0]

    nema23 = next(r for r in by_part("STEPPER_MOTORS") if r.link == "mast_rotator_link")

    link_origins: dict[str, np.ndarray] = {
        "base_link": np.array([0.0, 0.0, 0.0500], dtype=np.float64),
        "left_wheel_link": np.array([0.0, left_tire.com_m[1], 0.0500], dtype=np.float64),
        "right_wheel_link": np.array([0.0, right_tire.com_m[1], 0.0500], dtype=np.float64),
        "mast_rotator_link": np.array([x_mast, 0.0, z_deck], dtype=np.float64),
        "lift_carriage_link": np.array([x_mast, 0.0, z_carriage_mid], dtype=np.float64),
        "suction_head_link": np.array([x_mast + 0.0240, 0.0, 0.4840], dtype=np.float64),
    }

    caster_wheels: dict[str, SolidRecord] = {}
    for corner, _, _ in CASTER_CORNERS:
        w = next(r for r in records if r.link == f"caster_{corner}_wheel_link")
        caster_wheels[corner] = w
        xc, yc, zc = w.com_m
        link_origins[f"caster_{corner}_bracket_link"] = np.array(
            [xc + CASTER_TRAIL_OFFSET_M, yc, CASTER_SWIVEL_SPLIT_Z_M], dtype=np.float64
        )
        link_origins[f"caster_{corner}_wheel_link"] = np.array([xc, yc, zc], dtype=np.float64)

    lift_lower = 0.2650 - z_carriage_min
    lift_upper = (mast_solid.bbox_max_m[2] - 0.005) - z_carriage_max

    joints: list[JointSpec] = [
        JointSpec(
            name="left_wheel_joint",
            kind="revolute",
            parent="base_link",
            child="left_wheel_link",
            axis="Y",
            origin_world_m=tuple(link_origins["left_wheel_link"].tolist()),
            lower=None,
            upper=None,
            max_vel_usd=600.0,
            effort=2.665,
            stiffness_usd=0.0,
            damping_usd=0.18,
            armature=0.01,
            friction=0.02,
            drive_mode="velocity",
        ),
        JointSpec(
            name="right_wheel_joint",
            kind="revolute",
            parent="base_link",
            child="right_wheel_link",
            axis="Y",
            origin_world_m=tuple(link_origins["right_wheel_link"].tolist()),
            lower=None,
            upper=None,
            max_vel_usd=600.0,
            effort=2.665,
            stiffness_usd=0.0,
            damping_usd=0.18,
            armature=0.01,
            friction=0.02,
            drive_mode="velocity",
        ),
        JointSpec(
            name="mast_rotation_joint",
            kind="revolute",
            parent="base_link",
            child="mast_rotator_link",
            axis="Z",
            origin_world_m=tuple(link_origins["mast_rotator_link"].tolist()),
            lower=-180.0,
            upper=180.0,
            max_vel_usd=90.0,
            effort=0.412,
            stiffness_usd=0.70,
            damping_usd=0.07,
            armature=0.005,
            friction=0.05,
            drive_mode="position",
        ),
        JointSpec(
            name="lift_joint",
            kind="prismatic",
            parent="mast_rotator_link",
            child="lift_carriage_link",
            axis="Z",
            origin_world_m=tuple(link_origins["lift_carriage_link"].tolist()),
            lower=lift_lower,
            upper=lift_upper,
            max_vel_usd=0.15,
            effort=150.0,
            stiffness_usd=2000.0,
            damping_usd=120.0,
            armature=0.02,
            friction=0.1,
            drive_mode="position",
        ),
        JointSpec(
            name="suction_slide_joint",
            kind="prismatic",
            parent="lift_carriage_link",
            child="suction_head_link",
            axis="X",
            origin_world_m=tuple(link_origins["suction_head_link"].tolist()),
            lower=0.0,
            upper=0.165,
            max_vel_usd=0.20,
            effort=30.0,
            stiffness_usd=500.0,
            damping_usd=30.0,
            armature=0.005,
            friction=0.05,
            drive_mode="position",
        ),
    ]
    for corner, _, _ in CASTER_CORNERS:
        joints.append(
            JointSpec(
                name=f"caster_{corner}_swivel_joint",
                kind="revolute",
                parent="base_link",
                child=f"caster_{corner}_bracket_link",
                axis="Z",
                origin_world_m=tuple(link_origins[f"caster_{corner}_bracket_link"].tolist()),
                lower=None,
                upper=None,
                max_vel_usd=1500.0,
                effort=None,
                stiffness_usd=None,
                damping_usd=None,
                armature=0.001,
                friction=0.001,
                drive_mode="none",
            )
        )
        joints.append(
            JointSpec(
                name=f"caster_{corner}_wheel_joint",
                kind="revolute",
                parent=f"caster_{corner}_bracket_link",
                child=f"caster_{corner}_wheel_link",
                axis="Y",
                origin_world_m=tuple(link_origins[f"caster_{corner}_wheel_link"].tolist()),
                lower=None,
                upper=None,
                max_vel_usd=5000.0,
                effort=None,
                stiffness_usd=None,
                damping_usd=None,
                armature=0.0005,
                friction=0.0005,
                drive_mode="none",
            )
        )

    colliders: dict[str, list[ColliderSpec]] = {name: [] for name in link_origins}

    base_o = link_origins["base_link"]
    ss_min = np.min([r.bbox_min_m for r in ss_box_solids], axis=0) - base_o
    ss_max = np.max([r.bbox_max_m for r in ss_box_solids], axis=0) - base_o
    ss_ctr = 0.5 * (ss_min + ss_max)
    ss_sz = ss_max - ss_min
    colliders["base_link"].append(
        ColliderSpec(
            name="chassis_box",
            shape_kind="cube",
            local_pos_m=tuple(ss_ctr.tolist()),
            local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            params={"sx": float(ss_sz[0]), "sy": float(ss_sz[1]), "sz": float(ss_sz[2])},
            phys_material="chassis_structure",
        )
    )
    for idx, pilor in enumerate(by_part("4_PILOR")):
        p_ctr = np.array(pilor.com_m) - base_o
        dx = pilor.bbox_max_m[0] - pilor.bbox_min_m[0]
        dy = pilor.bbox_max_m[1] - pilor.bbox_min_m[1]
        dz = pilor.bbox_max_m[2] - pilor.bbox_min_m[2]
        colliders["base_link"].append(
            ColliderSpec(
                name=f"stack_pillar_{idx}",
                shape_kind="cylinder",
                local_pos_m=tuple(p_ctr.tolist()),
                local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                params={"axis": "Z", "radius": float(0.25 * (dx + dy)), "height": float(dz)},
                phys_material="chassis_structure",
            )
        )
    plate_ext_meshes: list[MeshData] = []
    for plate_idx in (1, 2, 3):
        plate = by_part(f"PLATE:{plate_idx}")[0]
        pl_min = np.array(plate.bbox_min_m) - base_o
        pl_max = np.array(plate.bbox_max_m) - base_o
        if plate_idx in (2, 3):
            ext_cx = float(pl_min[0] - 0.020)
            ext_cy = float(0.5 * (pl_min[1] + pl_max[1]))
            ext_cz = float(0.5 * (pl_min[2] + pl_max[2]))
            ext_sy = float(pl_max[1] - pl_min[1])
            ext_sz = float(pl_max[2] - pl_min[2])
            plate_ext_meshes.append(
                _make_box_mesh(f"plate_{plate_idx}_ext", "ABS_White", (ext_cx, ext_cy, ext_cz), (0.040, ext_sy, ext_sz))
            )
            pl_min[0] -= 0.040
        pl_ctr = 0.5 * (pl_min + pl_max)
        pl_sz = pl_max - pl_min
        colliders["base_link"].append(
            ColliderSpec(
                name=f"stack_plate_{plate_idx}",
                shape_kind="cube",
                local_pos_m=tuple(pl_ctr.tolist()),
                local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                params={"sx": float(pl_sz[0]), "sy": float(pl_sz[1]), "sz": float(pl_sz[2])},
                phys_material="chassis_structure",
            )
        )

    for wlink in ("left_wheel_link", "right_wheel_link"):
        colliders[wlink].append(
            ColliderSpec(
                name="tire_cylinder",
                shape_kind="cylinder",
                local_pos_m=(0.0, 0.0, 0.0),
                local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                params={"axis": "Y", "radius": 0.0500, "height": 0.0260},
                phys_material="rubber_tire",
            )
        )

    for corner, _, _ in CASTER_CORNERS:
        colliders[f"caster_{corner}_wheel_link"].append(
            ColliderSpec(
                name="caster_wheel_cylinder",
                shape_kind="cylinder",
                local_pos_m=(0.0, 0.0, 0.0),
                local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                params={"axis": "Y", "radius": 0.0110, "height": 0.0140},
                phys_material="ppcp_caster",
            )
        )

    mast_o = link_origins["mast_rotator_link"]
    mast_top_z = mast_solid.bbox_max_m[2] - mast_o[2]
    colliders["mast_rotator_link"].append(
        ColliderSpec(
            name="mast_column",
            shape_kind="cube",
            local_pos_m=(0.0, 0.0, 0.5 * mast_top_z),
            local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            params={"sx": 0.0753, "sy": 0.0753, "sz": float(mast_top_z)},
            phys_material="chassis_structure",
        )
    )
    colliders["mast_rotator_link"].append(
        ColliderSpec(
            name="nema23_motor",
            shape_kind="cube",
            local_pos_m=(0.0, 0.0, NEMA23_DISC_TOP_Z_M - z_deck + 0.02475),
            local_quat_wxyz=(math.cos(math.pi / 8.0), 0.0, 0.0, math.sin(math.pi / 8.0)),
            params={"sx": 0.0573, "sy": 0.0573, "sz": 0.0495},
            phys_material="chassis_structure",
        )
    )

    car_o = link_origins["lift_carriage_link"]
    car_min = np.array(carriage_solid.bbox_min_m) - car_o
    car_max = np.array(carriage_solid.bbox_max_m) - car_o
    car_ctr = 0.5 * (car_min + car_max)
    car_sz = car_max - car_min
    z_local_bot = float(z_carriage_min - z_carriage_mid)
    colliders["lift_carriage_link"].append(
        ColliderSpec(
            name="carriage_body",
            shape_kind="cube",
            local_pos_m=tuple(car_ctr.tolist()),
            local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            params={"sx": float(car_sz[0]), "sy": float(car_sz[1]), "sz": float(car_sz[2])},
            phys_material="chassis_structure",
        )
    )
    colliders["lift_carriage_link"].append(
        ColliderSpec(
            name="carriage_tray_ext",
            shape_kind="cube",
            local_pos_m=(0.0975, 0.0, z_local_bot + 0.002),
            local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            params={"sx": 0.1150, "sy": 0.1480, "sz": 0.004},
            phys_material="chassis_structure",
        )
    )

    colliders["suction_head_link"].append(
        ColliderSpec(
            name="suction_cup_left_col",
            shape_kind="cube",
            local_pos_m=(0.012, 0.050, 0.0),
            local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            params={"sx": 0.024, "sy": 0.026, "sz": 0.026},
            phys_material="silicone_suction",
        )
    )
    colliders["suction_head_link"].append(
        ColliderSpec(
            name="suction_cup_right_col",
            shape_kind="cube",
            local_pos_m=(0.012, -0.050, 0.0),
            local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            params={"sx": 0.024, "sy": 0.026, "sz": 0.026},
            phys_material="silicone_suction",
        )
    )

    plate2 = by_part("PLATE:2")[0]
    plate3 = by_part("PLATE:3")[0]
    ref_frames = [
        ReferenceFrameSpec("laser_frame", "base_link", (0.210, 0.0, 0.1841), (1.0, 0.0, 0.0, 0.0)),
        ReferenceFrameSpec("imu_link", "base_link", (0.0, 0.0, 0.070), (1.0, 0.0, 0.0, 0.0)),
        ReferenceFrameSpec(
            "rear_rack_bay_1_frame",
            "base_link",
            (plate2.com_m[0] - 0.020 - base_o[0], plate2.com_m[1] - base_o[1], plate2.bbox_max_m[2] - base_o[2]),
            (1.0, 0.0, 0.0, 0.0),
        ),
        ReferenceFrameSpec(
            "rear_rack_bay_2_frame",
            "base_link",
            (plate3.com_m[0] - 0.020 - base_o[0], plate3.com_m[1] - base_o[1], plate3.bbox_max_m[2] - base_o[2]),
            (1.0, 0.0, 0.0, 0.0),
        ),
        ReferenceFrameSpec("camera_frame", "lift_carriage_link", (0.041, 0.0, 0.4647 - z_carriage_mid), (1.0, 0.0, 0.0, 0.0)),
        # REP-103 optical frame: rpy=(-pi/2, 0, -pi/2) maps +Z forward, +X right, +Y down.
        ReferenceFrameSpec("camera_frame/camera_optical_frame", "lift_carriage_link", (0.0, 0.0, 0.0), (0.5, -0.5, 0.5, -0.5)),
        ReferenceFrameSpec("suction_tcp_frame", "suction_head_link", (0.024, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ]

    tray_poly = [
        (0.1225, -0.080),
        (0.1350, -0.080),
        (0.1550, -0.060),
        (0.1550, 0.060),
        (0.1350, 0.080),
        (0.1225, 0.080),
    ]
    procedural_meshes: dict[str, list[MeshData]] = {
        "base_link": plate_ext_meshes,
        "lift_carriage_link": [
            _make_extruded_polygon_mesh_z(
                "tray_ext_front",
                "ABS_White",
                tray_poly,
                z_local_bot,
                z_local_bot + 0.004,
            ),
            _make_box_mesh("tray_wing_left", "ABS_White", (0.08125, 0.070, z_local_bot + 0.002), (0.0825, 0.020, 0.004)),
            _make_box_mesh("tray_wing_right", "ABS_White", (0.08125, -0.070, z_local_bot + 0.002), (0.0825, 0.020, 0.004)),
        ],
        "suction_head_link": [
            _make_box_mesh("rack_rail_left", "Dark_Grey_Anodized", (-0.057, 0.050, 0.0), (0.130, 0.008, 0.008)),
            _make_box_mesh("rack_rail_right", "Dark_Grey_Anodized", (-0.057, -0.050, 0.0), (0.130, 0.008, 0.008)),
            _make_box_mesh("cup_mount_left", "Steel_Satin", (0.008, 0.050, 0.0), (0.010, 0.022, 0.022)),
            _make_box_mesh("cup_mount_right", "Steel_Satin", (0.008, -0.050, 0.0), (0.010, 0.022, 0.022)),
            _make_cylinder_mesh_x("suction_cup_left", "Silicone_Red", (0.017, 0.050, 0.0), 0.0125, 0.014),
            _make_cylinder_mesh_x("suction_cup_right", "Silicone_Red", (0.017, -0.050, 0.0), 0.0125, 0.014),
        ],
    }

    return link_origins, joints, colliders, ref_frames, procedural_meshes


def _sanitize_usd_name(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("_")
    if cleaned and cleaned[0].isdigit():
        cleaned = f"p_{cleaned}"
    return cleaned or "part"


def _create_visual_materials(stage: Usd.Stage, root_path: str) -> dict[str, UsdShade.Material]:
    UsdGeom.Scope.Define(stage, f"{root_path}/Looks")
    created: dict[str, UsdShade.Material] = {}
    for spec in VISUAL_MATERIALS.values():
        if spec.name in created:
            continue
        mat_path = f"{root_path}/Looks/{spec.name}"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*spec.rgb))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(spec.metallic))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(spec.roughness))
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        created[spec.name] = mat
    return created


def _create_physics_materials(stage: Usd.Stage, root_path: str) -> dict[str, UsdShade.Material]:
    UsdGeom.Scope.Define(stage, f"{root_path}/PhysicsMaterials")
    created: dict[str, UsdShade.Material] = {}
    for spec in PHYSICS_MATERIALS.values():
        mat_path = f"{root_path}/PhysicsMaterials/{spec.name}"
        mat = UsdShade.Material.Define(stage, mat_path)
        prim = mat.GetPrim()
        phys_mat = UsdPhysics.MaterialAPI.Apply(prim)
        phys_mat.CreateStaticFrictionAttr(float(spec.static_friction))
        phys_mat.CreateDynamicFrictionAttr(float(spec.dynamic_friction))
        phys_mat.CreateRestitutionAttr(float(spec.restitution))
        prim.AddAppliedSchema("PhysxMaterialAPI")
        prim.CreateAttribute(
            "physxMaterial:frictionCombineMode",
            Sdf.ValueTypeNames.Token,
            custom=False,
            variability=Sdf.VariabilityUniform,
        ).Set(spec.friction_combine_mode)
        created[spec.name] = mat
    return created


def _write_mesh(
    stage: Usd.Stage,
    parent_path: str,
    mesh_data: MeshData,
    visual_materials: dict[str, UsdShade.Material],
    rgb_by_material: dict[str, tuple[float, float, float]],
) -> None:
    mesh = UsdGeom.Mesh.Define(stage, f"{parent_path}/{mesh_data.name}")
    mesh.CreatePurposeAttr(UsdGeom.Tokens.default_)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in mesh_data.points]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(mesh_data.face_vertex_counts.tolist()))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(mesh_data.face_vertex_indices.tolist()))
    mesh.CreateNormalsAttr(
        Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in mesh_data.normals])
    )
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    pmin = mesh_data.points.min(axis=0)
    pmax = mesh_data.points.max(axis=0)
    mesh.CreateExtentAttr(
        Vt.Vec3fArray(
            [
                Gf.Vec3f(float(pmin[0]), float(pmin[1]), float(pmin[2])),
                Gf.Vec3f(float(pmax[0]), float(pmax[1]), float(pmax[2])),
            ]
        )
    )
    rgb = rgb_by_material[mesh_data.material_name]
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*rgb)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(visual_materials[mesh_data.material_name])


def _write_collider(
    stage: Usd.Stage,
    parent_path: str,
    spec: ColliderSpec,
    physics_materials: dict[str, UsdShade.Material],
) -> None:
    prim_path = f"{parent_path}/{spec.name}"
    if spec.shape_kind == "cube":
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.CreateSizeAttr(1.0)
        cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
        cube.AddTranslateOp().Set(Gf.Vec3d(*spec.local_pos_m))
        if spec.local_quat_wxyz != (1.0, 0.0, 0.0, 0.0):
            w, x, y, z = spec.local_quat_wxyz
            cube.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
        cube.AddScaleOp().Set(Gf.Vec3f(float(spec.params["sx"]), float(spec.params["sy"]), float(spec.params["sz"])))
        geom = cube
    elif spec.shape_kind == "cylinder":
        cyl = UsdGeom.Cylinder.Define(stage, prim_path)
        axis = str(spec.params["axis"])
        radius = float(spec.params["radius"])
        height = float(spec.params["height"])
        cyl.CreateAxisAttr(axis)
        cyl.CreateRadiusAttr(radius)
        cyl.CreateHeightAttr(height)
        hh = 0.5 * height
        if axis == "Y":
            ext = [Gf.Vec3f(-radius, -hh, -radius), Gf.Vec3f(radius, hh, radius)]
        elif axis == "Z":
            ext = [Gf.Vec3f(-radius, -radius, -hh), Gf.Vec3f(radius, radius, hh)]
        else:
            ext = [Gf.Vec3f(-hh, -radius, -radius), Gf.Vec3f(hh, radius, radius)]
        cyl.CreateExtentAttr(ext)
        if spec.local_pos_m != (0.0, 0.0, 0.0):
            cyl.AddTranslateOp().Set(Gf.Vec3d(*spec.local_pos_m))
        if spec.local_quat_wxyz != (1.0, 0.0, 0.0, 0.0):
            w, x, y, z = spec.local_quat_wxyz
            cyl.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
        geom = cyl
    else:
        raise ValueError(f"Unsupported collider shape_kind: {spec.shape_kind}")

    prim = geom.GetPrim()
    geom.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, False).Set(0.004)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, False).Set(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        physics_materials[spec.phys_material],
        UsdShade.Tokens.weakerThanDescendants,
        "physics",
    )


def _compute_link_mass_properties(
    link_name: str,
    link_origin_world_m: np.ndarray,
    link_solids: list[SolidRecord],
    link_ballasts: list[BomBallastSpec],
) -> tuple[float, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    if link_name == "suction_head_link":
        mass = 0.120
        com = np.array([-0.015, 0.0, 0.0], dtype=np.float64)
        inertia = _box_inertia_tensor(mass, (0.140, 0.125, 0.026))
        diag, quat = _diagonalize_inertia(inertia)
        return mass, com, diag, quat

    items: list[tuple[float, np.ndarray, np.ndarray]] = []
    for s in link_solids:
        m = _solid_mass_kg(s)
        c_local = np.array(s.com_m, dtype=np.float64) - link_origin_world_m
        items.append((m, c_local, s.inertia_at_com_kgm2))
    for b in link_ballasts:
        items.append(
            (
                b.mass_kg,
                np.array(b.center_xyz_m, dtype=np.float64),
                _box_inertia_tensor(b.mass_kg, b.size_xyz_m),
            )
        )

    total_mass, com_local, inertia_total = _combine_inertias(items)
    floor = 0.0
    if link_name.endswith("_bracket_link"):
        floor = MIN_CASTER_BRACKET_INERTIA_KGM2
    elif link_name.startswith("caster_") and link_name.endswith("_wheel_link"):
        floor = MIN_CASTER_WHEEL_INERTIA_KGM2
    diag, quat = _diagonalize_inertia(inertia_total, min_principal_inertia=floor)
    return total_mass, com_local, diag, quat


def _write_joint(
    stage: Usd.Stage,
    root_path: str,
    spec: JointSpec,
    link_origins: dict[str, np.ndarray],
) -> None:
    joint_path = f"{root_path}/joints/{spec.name}"
    if spec.kind == "revolute":
        joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
    elif spec.kind == "prismatic":
        joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
    else:
        raise ValueError(f"Unsupported joint kind: {spec.kind}")

    joint.CreateAxisAttr(spec.axis)
    joint.CreateBody0Rel().SetTargets([f"{root_path}/{spec.parent}"])
    joint.CreateBody1Rel().SetTargets([f"{root_path}/{spec.child}"])

    origin_w = np.array(spec.origin_world_m, dtype=np.float64)
    p0 = origin_w - link_origins[spec.parent]
    p1 = origin_w - link_origins[spec.child]
    joint.CreateLocalPos0Attr(Gf.Vec3f(float(p0[0]), float(p0[1]), float(p0[2])))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(float(p1[0]), float(p1[1]), float(p1[2])))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    if spec.lower is not None:
        joint.CreateLowerLimitAttr(float(spec.lower))
    if spec.upper is not None:
        joint.CreateUpperLimitAttr(float(spec.upper))

    prim = joint.GetPrim()
    if spec.drive_mode != "none":
        drive_type = UsdPhysics.Tokens.angular if spec.kind == "revolute" else UsdPhysics.Tokens.linear
        drive = UsdPhysics.DriveAPI.Apply(prim, drive_type)
        drive.CreateTypeAttr(UsdPhysics.Tokens.force)
        if spec.stiffness_usd is not None:
            drive.CreateStiffnessAttr(float(spec.stiffness_usd))
        if spec.damping_usd is not None:
            drive.CreateDampingAttr(float(spec.damping_usd))
        if spec.effort is not None:
            drive.CreateMaxForceAttr(float(spec.effort))
        if spec.drive_mode == "position":
            drive.CreateTargetPositionAttr(0.0)
        elif spec.drive_mode == "velocity":
            drive.CreateTargetVelocityAttr(0.0)

    # PhysX joint units: maxJointVelocity is deg/s for revolute and m/s for prismatic.
    prim.AddAppliedSchema("PhysxJointAPI")
    prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, False).Set(float(spec.max_vel_usd))
    prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float, False).Set(float(spec.armature))
    prim.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float, False).Set(float(spec.friction))


def _build_filtered_pairs(joints: list[JointSpec]) -> dict[str, list[str]]:
    pairs: set[tuple[str, str]] = set()
    for j in joints:
        a, b = sorted((j.parent, j.child))
        pairs.add((a, b))

    caster_links = [
        f"caster_{corner}_{suffix}"
        for corner, _, _ in CASTER_CORNERS
        for suffix in ("bracket_link", "wheel_link")
    ]
    for cl in caster_links:
        a, b = sorted(("base_link", cl))
        pairs.add((a, b))
    for i, c1 in enumerate(caster_links):
        for c2 in caster_links[i + 1 :]:
            a, b = sorted((c1, c2))
            pairs.add((a, b))

    pairs.add(tuple(sorted(("mast_rotator_link", "lift_carriage_link"))))
    pairs.add(tuple(sorted(("lift_carriage_link", "suction_head_link"))))
    pairs.add(tuple(sorted(("mast_rotator_link", "suction_head_link"))))

    grouped: dict[str, list[str]] = {}
    for a, b in sorted(pairs):
        grouped.setdefault(a, []).append(b)
    return grouped


def build_usd(step_path: Path = DEFAULT_STEP_PATH, out_path: Path = DEFAULT_USD_PATH) -> Path:
    datum_mm, records = _load_and_classify_solids(step_path)
    link_origins, joints, colliders, ref_frames, procedural_meshes = _compute_robot_geometry(records)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    root_path = "/GRAB_Robot"
    root_xf = UsdGeom.Xform.Define(stage, root_path)
    stage.SetDefaultPrim(root_xf.GetPrim())

    root_prim = root_xf.GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root_prim)
    root_prim.AddAppliedSchema("PhysxArticulationAPI")
    root_prim.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int, False).Set(16)
    root_prim.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int, False).Set(4)
    root_prim.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, False).Set(True)
    root_prim.CreateAttribute("physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float, False).Set(0.005)
    root_prim.CreateAttribute("physxArticulation:stabilizationThreshold", Sdf.ValueTypeNames.Float, False).Set(0.001)

    visual_materials = _create_visual_materials(stage, root_path)
    physics_materials = _create_physics_materials(stage, root_path)
    rgb_by_material = {spec.name: spec.rgb for spec in VISUAL_MATERIALS.values()}

    solids_by_link: dict[str, list[SolidRecord]] = {name: [] for name in link_origins}
    for rec in records:
        solids_by_link[rec.link].append(rec)

    ballasts_by_link: dict[str, list[BomBallastSpec]] = {name: [] for name in link_origins}
    for bal in BOM_BALLAST:
        ballasts_by_link[bal.link].append(bal)

    filtered_pairs = _build_filtered_pairs(joints)

    for link_name in link_origins:
        origin_world = link_origins[link_name]
        link_path = f"{root_path}/{link_name}"
        link_xf = UsdGeom.Xform.Define(stage, link_path)
        link_xf.AddTranslateOp().Set(Gf.Vec3d(float(origin_world[0]), float(origin_world[1]), float(origin_world[2])))
        link_prim = link_xf.GetPrim()

        UsdPhysics.RigidBodyAPI.Apply(link_prim)
        mass_kg, com_local, diag_inertia, quat_wxyz = _compute_link_mass_properties(
            link_name,
            origin_world,
            solids_by_link[link_name],
            ballasts_by_link[link_name],
        )
        mass_api = UsdPhysics.MassAPI.Apply(link_prim)
        mass_api.CreateMassAttr(float(mass_kg))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(float(com_local[0]), float(com_local[1]), float(com_local[2])))
        mass_api.CreateDiagonalInertiaAttr(
            Gf.Vec3f(float(diag_inertia[0]), float(diag_inertia[1]), float(diag_inertia[2]))
        )
        mass_api.CreatePrincipalAxesAttr(Gf.Quatf(*quat_wxyz))

        link_prim.AddAppliedSchema("PhysxRigidBodyAPI")
        link_prim.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float, False).Set(0.05)
        link_prim.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float, False).Set(0.05)
        link_prim.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float, False).Set(5.0)
        link_prim.CreateAttribute("physxRigidBody:enableGyroscopicForces", Sdf.ValueTypeNames.Bool, False).Set(True)

        if link_name in filtered_pairs:
            fp = UsdPhysics.FilteredPairsAPI.Apply(link_prim)
            rel = fp.CreateFilteredPairsRel()
            for target_link in filtered_pairs[link_name]:
                rel.AddTarget(f"{root_path}/{target_link}")

        visuals_path = f"{link_path}/visuals"
        UsdGeom.Scope.Define(stage, visuals_path)
        used_mesh_names: set[str] = set()
        for rec in solids_by_link[link_name]:
            leaf = rec.part_path.split("/")[-1]
            base_mesh_name = _sanitize_usd_name(f"{leaf}_{rec.solid_index}")
            mesh_name = base_mesh_name
            suffix = 1
            while mesh_name in used_mesh_names:
                mesh_name = f"{base_mesh_name}_{suffix}"
                suffix += 1
            used_mesh_names.add(mesh_name)
            mesh_data = _tessellate_solid(rec, origin_world, datum_mm, mesh_name)
            _write_mesh(stage, visuals_path, mesh_data, visual_materials, rgb_by_material)

        for pmesh in procedural_meshes.get(link_name, []):
            _write_mesh(stage, visuals_path, pmesh, visual_materials, rgb_by_material)

        collisions_path = f"{link_path}/collisions"
        col_scope = UsdGeom.Scope.Define(stage, collisions_path)
        col_scope.CreatePurposeAttr(UsdGeom.Tokens.guide)
        for col_spec in colliders[link_name]:
            _write_collider(stage, collisions_path, col_spec, physics_materials)

    UsdGeom.Scope.Define(stage, f"{root_path}/joints")
    for joint_spec in joints:
        _write_joint(stage, root_path, joint_spec, link_origins)

    for frame in ref_frames:
        frame_path = f"{root_path}/{frame.parent_link}/{frame.name}"
        xf = UsdGeom.Xform.Define(stage, frame_path)
        if frame.local_pos_m != (0.0, 0.0, 0.0):
            xf.AddTranslateOp().Set(Gf.Vec3d(*frame.local_pos_m))
        if frame.local_quat_wxyz != (1.0, 0.0, 0.0, 0.0):
            w, x, y, z = frame.local_quat_wxyz
            xf.AddOrientOp().Set(Gf.Quatf(w, x, y, z))

    stage.GetRootLayer().Save()
    return out_path


def main() -> None:
    out_path = build_usd()
    print(f"Built self-contained USD crate: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
