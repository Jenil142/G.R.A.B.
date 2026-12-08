"""Isaac Lab ArticulationCfg for the 92 cm GRAB-ROBOT (Windows & Linux)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAB_URDF_PATH = (
    REPO_ROOT / "ros2_ws" / "src" / "grab_usd_description" / "urdf" / "grab_usd_robot.urdf"
)
GRAB_USD_PATH = Path(__file__).resolve().parent / "assets" / "grab_robot_92cm.usd"

GRAB_BAY_HEIGHTS_FLOOR_M = {
    "bay_1": 0.3348,
    "bay_2": 0.5244,
    "bay_3": 0.7140,
    "bay_4": 0.9036,
    "top_plate": 1.0963,
}

GRAB_JOINT_LIMITS = {
    "lift_joint": (-0.17187434, 0.59742577),
    "suction_slide_joint": (0.0, 0.16500001),
}


def build_grab_robot_cfg(use_usd: bool = False):
    """Build an Isaac Lab ArticulationCfg for GRAB-ROBOT (92 cm rack and lift).

    Args:
        use_usd: Load pre-converted USD at ``GRAB_USD_PATH`` instead of importing
            ``GRAB_URDF_PATH`` directly at startup.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        max_depenetration_velocity=5.0,
        enable_gyroscopic_forces=True,
    )
    articulation_props = sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=1,
    )

    if use_usd:
        if not GRAB_USD_PATH.is_file():
            raise FileNotFoundError(
                f"USD not found at {GRAB_USD_PATH}. Run rl/isaac_lab/convert_to_usd.ps1 first."
            )
        spawn = sim_utils.UsdFileCfg(
            usd_path=str(GRAB_USD_PATH),
            activate_contact_sensors=True,
            rigid_props=rigid_props,
            articulation_props=articulation_props,
        )
    else:
        if not GRAB_URDF_PATH.is_file():
            raise FileNotFoundError(f"URDF not found at {GRAB_URDF_PATH}")
        spawn = sim_utils.UrdfFileCfg(
            asset_path=str(GRAB_URDF_PATH),
            fix_base=False,
            merge_fixed_joints=False,
            make_instanceable=True,
            activate_contact_sensors=True,
            rigid_props=rigid_props,
            articulation_props=articulation_props,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0,
                    damping=0.0,
                )
            ),
        )

    return ArticulationCfg(
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.05),
            joint_pos={
                "mast_rotation_joint": 0.0,
                "lift_joint": 0.0,
                "suction_slide_joint": 0.0,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
                effort_limit_sim=25.0,
                velocity_limit_sim=10.47197551,
                stiffness=0.0,
                damping=10.0,
            ),
            "mast": ImplicitActuatorCfg(
                joint_names_expr=["mast_rotation_joint"],
                effort_limit_sim=0.412,
                velocity_limit_sim=1.57079633,
                stiffness=40.0,
                damping=4.0,
            ),
            "lift": ImplicitActuatorCfg(
                joint_names_expr=["lift_joint"],
                effort_limit_sim=150.0,
                velocity_limit_sim=0.15000001,
                stiffness=400.0,
                damping=40.0,
            ),
            "suction_slide": ImplicitActuatorCfg(
                joint_names_expr=["suction_slide_joint"],
                effort_limit_sim=30.0,
                velocity_limit_sim=0.2,
                stiffness=200.0,
                damping=20.0,
            ),
            "casters": ImplicitActuatorCfg(
                joint_names_expr=["caster_.*_joint"],
                stiffness=0.0,
                damping=0.001,
            ),
        },
    )
