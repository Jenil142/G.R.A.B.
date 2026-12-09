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

"""Unit tests for grab_manipulation kinematics, RL policy interface, and config."""

import math
from pathlib import Path
import threading

from grab_manipulation.gazebo_vacuum_bridge import (
    compose_transforms,
    GzPoseStreamParser,
)
from grab_manipulation.kinematics import (
    ManipulatorGeometry,
    shortest_angular_diff,
)
from grab_manipulation.manipulation_skill_server import ManipulationSkillServer
from grab_manipulation.policy_interface import (
    create_policy,
    KinematicBaselinePolicy,
    ManipulationObservation,
    OBS_DIM,
    OnnxRLPolicy,
)
import numpy as np
import pytest
import yaml


class _DummyInput:
    def __init__(self, name: str = 'obs') -> None:
        self.name = name


class _MockOnnxSession:
    def __init__(self, output_action: list[float]) -> None:
        self._out = np.array([output_action], dtype=np.float32)

    def get_inputs(self):
        return [_DummyInput('obs')]

    def run(self, _outputs, inputs):
        assert inputs['obs'].shape == (1, OBS_DIM)
        return [self._out]


def test_geometry_l1_l2_and_rear_slab_33_31cm() -> None:
    """Verify CAD kinematics cover L1, L2, and 33.31 cm rear slab within URDF limits."""
    geom = ManipulatorGeometry()

    # L1 box center at 0.41 m, L2 box center at 0.56 m
    lift_l1 = geom.lift_from_tcp_z(0.41)
    lift_l2 = geom.lift_from_tcp_z(0.56)
    assert geom.lift_min_m <= lift_l1 <= geom.lift_max_m
    assert geom.lift_min_m <= lift_l2 <= geom.lift_max_m
    assert geom.tcp_z_from_lift(lift_l1) == pytest.approx(0.41, abs=1e-4)
    assert geom.tcp_z_from_lift(lift_l2) == pytest.approx(0.56, abs=1e-4)

    # Rear slab at 33.31 cm with 12 cm box -> center Z = 0.3931 m
    slab_z = geom.slab_box_center_z(slab_height_m=0.3331, box_height_m=0.12)
    assert slab_z == pytest.approx(0.3931, abs=1e-6)
    slab_lift = geom.lift_from_tcp_z(slab_z)
    assert geom.lift_min_m <= slab_lift <= geom.lift_max_m
    assert geom.tcp_z_from_lift(slab_lift) == pytest.approx(0.3931, abs=1e-4)

    # Mast rotates ~180 deg to face rear slab, slide reaches within [0, 0.165] m
    slab_mast = geom.rear_slab_mast_angle()
    assert abs(abs(slab_mast) - math.pi) < 0.01
    slab_slide = geom.rear_slab_slide_extension(box_depth_m=0.12)
    assert 0.05 <= slab_slide <= geom.slide_max_m


def test_geometry_92cm_bay_3_and_bay_4_reachable() -> None:
    """Verify Bay 3 (0.714 m) and Bay 4 (0.9036 m) rear-rack heights are reachable."""
    geom = ManipulatorGeometry()
    assert geom.lift_max_m == pytest.approx(0.597426, abs=1e-6)

    for bay_floor_z in (0.3348, 0.5244, 0.7140, 0.9036):
        box_center_z = geom.slab_box_center_z(slab_height_m=bay_floor_z, box_height_m=0.12)
        lift_cmd = geom.lift_from_tcp_z(box_center_z)
        assert geom.lift_min_m <= lift_cmd <= geom.lift_max_m
        assert geom.tcp_z_from_lift(lift_cmd) == pytest.approx(box_center_z, abs=1e-4)


def test_camera_optical_to_base_footprint() -> None:
    """Verify analytical camera_optical_frame -> base_footprint projection."""
    geom = ManipulatorGeometry()
    # Target 0.30 m straight ahead in camera optical (+Z), centered (x=0, y=0)
    bx, by, bz = geom.camera_optical_to_base_footprint(
        x_opt=0.0, y_opt=0.0, z_opt=0.30, mast_rad=0.0, lift_m=0.0
    )
    assert bx == pytest.approx(geom.mast_x_m + geom.camera_x_offset_m + 0.30, abs=1e-5)
    assert by == pytest.approx(0.0, abs=1e-5)
    assert bz == pytest.approx(geom.lift_zero_carriage_z_m + geom.camera_z_offset_m, abs=1e-5)


def test_kinematic_baseline_unidirectional_360_cycle() -> None:
    """Verify mast rotates 0 -> +pi (rear slab) -> +2*pi (front) without ever reversing."""
    geom = ManipulatorGeometry(mast_continuous=True, mast_unidirectional=True)
    policy = KinematicBaselinePolicy(geom, max_mast_step_rad=0.4, max_lift_step_m=0.04)
    assert policy.name == 'kinematic_baseline'

    mast = 0.0
    lift = 0.076  # e.g. picked from L2
    slab_mast = geom.forward_mast_target(mast, geom.rear_slab_mast_angle())
    target_lift = geom.lift_from_tcp_z(geom.slab_box_center_z(0.3331, 0.12))
    assert slab_mast == pytest.approx(math.pi, abs=0.01)

    for _ in range(15):
        obs = ManipulationObservation(
            mast_pos_rad=mast,
            mast_vel_rad_s=0.0,
            lift_pos_m=lift,
            lift_vel_m_s=0.0,
            slide_pos_m=0.0,
            target_mast_rad=slab_mast,
            target_lift_m=target_lift,
            vacuum_engaged=True,
            box_attached=True,
            phase_norm=0.65,
        )
        vec = obs.to_vector()
        assert vec.shape == (OBS_DIM,)
        assert vec.dtype == np.float32
        act = policy.select_action(obs)
        assert act.mast_target_rad >= mast - 1e-9  # Never reverses!
        mast = act.mast_target_rad
        lift = act.lift_target_m

    assert abs(slab_mast - mast) < 1e-3
    assert abs(target_lift - lift) < 1e-4

    # Continuing to front must advance to +2*pi (360 deg), NOT reverse back to 0!
    front_mast = geom.forward_mast_target(mast, 0.0)
    assert front_mast == pytest.approx(2.0 * math.pi, abs=0.01)
    for _ in range(15):
        obs = ManipulationObservation(
            mast_pos_rad=mast,
            mast_vel_rad_s=0.0,
            lift_pos_m=lift,
            lift_vel_m_s=0.0,
            slide_pos_m=0.0,
            target_mast_rad=front_mast,
            target_lift_m=0.0,
            vacuum_engaged=False,
            box_attached=False,
            phase_norm=1.0,
        )
        act = policy.select_action(obs)
        assert act.mast_target_rad >= mast - 1e-9  # Never reverses!
        mast = act.mast_target_rad
        lift = act.lift_target_m

    assert abs(front_mast - mast) < 1e-3


def test_onnx_rl_policy_delta_and_clamping() -> None:
    """Verify OnnxRLPolicy runs 12-D -> 2-D inference and clamps to URDF safety limits."""
    geom = ManipulatorGeometry()
    session = _MockOnnxSession([1.0, -1.0])
    policy = OnnxRLPolicy(
        geometry=geom,
        model_path='unused.onnx',
        action_mode='delta',
        mast_scale=0.25,
        lift_scale=0.05,
        session=session,
    )
    assert policy.name == 'onnx_rl'

    obs = ManipulationObservation(
        mast_pos_rad=0.0,
        mast_vel_rad_s=0.0,
        lift_pos_m=-0.16,
        lift_vel_m_s=0.0,
        slide_pos_m=0.0,
        target_mast_rad=math.pi,
        target_lift_m=-0.09,
        vacuum_engaged=True,
        box_attached=True,
    )
    act = policy.select_action(obs)
    assert act.mast_target_rad == pytest.approx(0.25, abs=1e-5)
    # -0.16 - 0.05 = -0.21 -> clamped to lift_min_m (-0.171874)
    assert act.lift_target_m == pytest.approx(geom.lift_min_m, abs=1e-6)


def test_create_policy_factory_and_params_yaml() -> None:
    """Verify policy factory validation and manipulation_params.yaml defaults."""
    geom = ManipulatorGeometry()
    p = create_policy('kinematic_baseline', geom)
    assert p.name == 'kinematic_baseline'
    with pytest.raises(ValueError):
        create_policy('unknown_policy', geom)

    params_path = Path(__file__).resolve().parents[1] / 'config' / 'manipulation_params.yaml'
    with params_path.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    srv = data['manipulation_skill_server']['ros__parameters']
    assert srv['policy_type'] == 'kinematic_baseline'
    assert srv['rear_slab_height_m'] == pytest.approx(0.335, abs=1e-6)
    assert srv['shelf_lift_clearance_m'] == pytest.approx(0.008, abs=1e-6)
    assert srv['slab_approach_clearance_m'] == pytest.approx(0.012, abs=1e-6)
    assert srv['slab_release_clearance_m'] == pytest.approx(0.004, abs=1e-6)
    assert srv['dropoff_slide_m'] == pytest.approx(0.155, abs=1e-6)
    assert srv['require_vacuum_attachment'] is True

    bridge = data['gazebo_vacuum_bridge']['ros__parameters']
    assert bridge['attach_radius_m'] == pytest.approx(0.14, abs=1e-6)
    assert bridge['box_depth_offset_m'] == pytest.approx(0.062, abs=1e-6)
    assert bridge['robot_model_name'] == 'grab_robot'


def test_compose_transforms() -> None:
    """Verify compose_transforms combines 3D position and quaternion rotation."""
    # Identity composition
    pos, quat = compose_transforms(
        (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0),
        (0.5, -0.25, 0.1), (0.0, 0.0, 0.0, 1.0),
    )
    assert pos == pytest.approx((1.5, 1.75, 3.1), abs=1e-6)
    assert quat == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)

    # +90 deg yaw for T1, local +X offset in T2 -> +Y in world
    half_pi_z = math.sin(math.pi / 4.0)
    half_pi_w = math.cos(math.pi / 4.0)
    pos2, quat2 = compose_transforms(
        (2.0, -1.0, 0.0), (0.0, 0.0, half_pi_z, half_pi_w),
        (0.4, 0.0, 0.5), (0.0, 0.0, half_pi_z, half_pi_w),
    )
    assert pos2 == pytest.approx((2.0, -0.6, 0.5), abs=1e-6)
    # 90 deg + 90 deg = 180 deg around Z -> (0, 0, 1, 0)
    assert quat2[0] == pytest.approx(0.0, abs=1e-6)
    assert quat2[1] == pytest.approx(0.0, abs=1e-6)
    assert abs(quat2[2]) == pytest.approx(1.0, abs=1e-6)
    assert quat2[3] == pytest.approx(0.0, abs=1e-6)


def test_gz_pose_stream_parser() -> None:
    """Verify GzPoseStreamParser handles Pose_V blocks, omitted zero fields, and :: links."""
    sample = """
header {
  stamp {
    sec: 42
    nsec: 500000000
  }
}
pose {
  name: "qr_box_018"
  id: 553
  position {
    x: -2.005
    y: -1.07
    z: 0.41
  }
  orientation {
    x: 0
    y: 0
    z: 0.7
    w: 0.714
  }
}
pose {
  name: "grab_robot"
  id: 10
  position {
    x: 1.25
    y: -0.5
  }
}
pose {
  name: "grab_robot::base_link"
  id: 11
  position {
    x: 9.9
    y: 9.9
    z: 9.9
  }
  orientation {
    x: 0.1
    y: 0.2
    z: 0.3
    w: 0.9
  }
}
"""
    # Feed in small arbitrary chunks to verify cross-chunk brace/token tracking
    parser = GzPoseStreamParser()
    results = []
    chunk_size = 17
    for idx in range(0, len(sample), chunk_size):
        results.extend(parser.feed(sample[idx : idx + chunk_size]))

    assert len(results) == 2

    name0, pos0, ori0 = results[0]
    assert name0 == 'qr_box_018'
    assert pos0 == pytest.approx((-2.005, -1.07, 0.41), abs=1e-6)
    assert ori0 == pytest.approx((0.0, 0.0, 0.7, 0.714), abs=1e-6)

    name1, pos1, ori1 = results[1]
    assert name1 == 'grab_robot'
    assert pos1 == pytest.approx((1.25, -0.5, 0.0), abs=1e-6)
    assert ori1 == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)

    # Also verify line-by-line feeding and partial orientation omission
    parser.reset()
    partial_sample = (
        'pose {\n'
        '  name: "qr_box_028"\n'
        '  position {\n'
        '    z: 0.56\n'
        '  }\n'
        '  orientation {\n'
        '    z: 0.7071\n'
        '  }\n'
        '}\n'
    )
    line_results = []
    for line in partial_sample.splitlines(keepends=True):
        line_results.extend(parser.feed(line))
    assert len(line_results) == 1
    assert line_results[0][0] == 'qr_box_028'
    assert line_results[0][1] == pytest.approx((0.0, 0.0, 0.56), abs=1e-6)
    assert line_results[0][2] == pytest.approx((0.0, 0.0, 0.7071, 1.0), abs=1e-6)


def test_wait_for_vacuum_release_polling_and_timeout() -> None:
    """Verify PlaceBox vacuum release polling succeeds on detach and fails on timeout."""
    srv = object.__new__(ManipulationSkillServer)
    srv._state_lock = threading.Lock()
    srv.require_vacuum_attachment = True
    srv._using_virtual_vacuum = False
    srv.vacuum_release_timeout_sec = 2.0
    srv._box_attached = True

    # 1. Remains attached -> times out and returns False
    clock = [0.0]

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    assert srv._wait_for_vacuum_release(
        timeout_sec=0.5, poll_period_sec=0.05, sleep_fn=fake_sleep, now_fn=lambda: clock[0]
    ) is False
    assert clock[0] >= 0.5 - 1e-6

    # 2. Detaches after 0.15 s -> returns True before timeout
    clock[0] = 0.0
    srv._box_attached = True

    def detaching_sleep(dt: float) -> None:
        clock[0] += dt
        if clock[0] >= 0.14:
            srv._box_attached = False

    assert srv._wait_for_vacuum_release(
        timeout_sec=2.0, poll_period_sec=0.05, sleep_fn=detaching_sleep, now_fn=lambda: clock[0]
    ) is True
    assert clock[0] < 0.5

    # 3. Skipped when virtual vacuum fallback is active or require_vacuum_attachment is False
    srv._box_attached = True
    srv._using_virtual_vacuum = True
    assert srv._wait_for_vacuum_release(timeout_sec=0.1, sleep_fn=fake_sleep, now_fn=lambda: 0.0) is True

    srv._using_virtual_vacuum = False
    srv.require_vacuum_attachment = False
    assert srv._wait_for_vacuum_release(timeout_sec=0.1, sleep_fn=fake_sleep, now_fn=lambda: 0.0) is True


def test_safe_travel_lift_clamps_to_travel_max_z() -> None:
    """Verify _safe_travel_lift_m bounds stow height to travel_lift_max_z_m."""
    srv = object.__new__(ManipulationSkillServer)
    srv._geom = ManipulatorGeometry()
    srv.stow_lift_m = 0.0
    srv.travel_lift_max_z_m = 0.38

    expected = srv._geom.lift_from_tcp_z(0.38)
    assert srv._safe_travel_lift_m() == pytest.approx(expected, abs=1e-6)
    assert srv._geom.tcp_z_from_lift(srv._safe_travel_lift_m()) <= 0.38 + 1e-6

    # If stow_lift_m is already lower than travel_lift_max_z_m, keep stow_lift_m
    srv.stow_lift_m = -0.14
    assert srv._safe_travel_lift_m() == pytest.approx(-0.14, abs=1e-6)
