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

from grab_manipulation.kinematics import (
    ManipulatorGeometry,
    shortest_angular_diff,
)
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
    assert srv['rear_slab_height_m'] == pytest.approx(0.3331, abs=1e-6)
