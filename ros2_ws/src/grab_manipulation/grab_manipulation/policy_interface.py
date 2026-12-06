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

"""Isaac Lab RL-ready observation/action contract and pluggable policies.

Controls the two RL-targeted DOFs:
  1. ``mast_rotation_joint`` (revolute Z, rad)
  2. ``lift_joint`` (prismatic Z, m)

Deterministic plumbing (suction_slide_joint, vacuum interlocks, joint limit safety)
stays outside the learned policy so an Isaac Lab policy exported to ONNX can be
dropped in with zero changes to navigation, QR perception, or mission orchestration.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from grab_manipulation.kinematics import ManipulatorGeometry, shortest_angular_diff
import numpy as np

OBS_DIM: int = 12
ACT_DIM: int = 2
SUPPORTED_POLICY_TYPES: tuple[str, ...] = ('kinematic_baseline', 'onnx_rl')


@dataclass(frozen=True)
class ManipulationObservation:
    """Fixed-schema observation vector shared between ROS 2 and Isaac Lab RL."""

    mast_pos_rad: float
    mast_vel_rad_s: float
    lift_pos_m: float
    lift_vel_m_s: float
    slide_pos_m: float
    target_mast_rad: float
    target_lift_m: float
    vacuum_engaged: bool
    box_attached: bool
    phase_norm: float = 0.0

    def to_vector(self) -> np.ndarray:
        """Convert observation to a 12-D float32 numpy vector for RL inference."""
        mast_err = float(self.target_mast_rad) - float(self.mast_pos_rad)
        lift_err = float(self.target_lift_m) - float(self.lift_pos_m)
        return np.array(
            [
                float(self.mast_pos_rad),
                float(self.mast_vel_rad_s),
                float(self.lift_pos_m),
                float(self.lift_vel_m_s),
                float(self.slide_pos_m),
                float(self.target_mast_rad),
                float(self.target_lift_m),
                float(mast_err),
                float(lift_err),
                1.0 if self.vacuum_engaged else 0.0,
                1.0 if self.box_attached else 0.0,
                float(self.phase_norm),
            ],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class ManipulationAction:
    """Safe joint-space command for the two RL-controlled DOFs."""

    mast_target_rad: float
    lift_target_m: float


class ManipulatorPolicy(ABC):
    """Abstract policy interface for mast_rotation_joint + lift_joint control."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return policy identifier string."""

    def reset(self) -> None:
        """Reset any internal recurrent/stateful policy buffers."""

    @abstractmethod
    def select_action(self, obs: ManipulationObservation) -> ManipulationAction:
        """Compute next safe [mast_target_rad, lift_target_m] from observation."""


class KinematicBaselinePolicy(ManipulatorPolicy):
    """Minimal non-hardcoded proportional/rate-limited tracker for mast & lift.

    Tracks any dynamic goal (QR-perceived box height/yaw, 33.31 cm rear slab,
    or dropoff height) within URDF limits until an Isaac Lab RL policy is plugged in.
    """

    def __init__(
        self,
        geometry: ManipulatorGeometry,
        max_mast_step_rad: float = 0.35,
        max_lift_step_m: float = 0.035,
    ) -> None:
        """Initialize baseline tracker with geometry limits and per-step slew caps."""
        self._geom = geometry
        self._max_mast_step = max(0.01, float(max_mast_step_rad))
        self._max_lift_step = max(0.002, float(max_lift_step_m))

    @property
    def name(self) -> str:
        """Return policy identifier."""
        return 'kinematic_baseline'

    def select_action(self, obs: ManipulationObservation) -> ManipulationAction:
        """Step mast_rotation_joint and lift_joint smoothly toward dynamic target."""
        if self._geom.mast_continuous:
            mast_err = float(obs.target_mast_rad) - float(obs.mast_pos_rad)
        else:
            mast_err = shortest_angular_diff(obs.target_mast_rad, obs.mast_pos_rad)
        lift_err = float(obs.target_lift_m) - float(obs.lift_pos_m)

        if self._geom.mast_unidirectional:
            mast_step = max(0.0, min(self._max_mast_step, mast_err))
        else:
            mast_step = max(-self._max_mast_step, min(self._max_mast_step, mast_err))
        lift_step = max(-self._max_lift_step, min(self._max_lift_step, lift_err))

        next_mast = self._geom.clamp_mast(obs.mast_pos_rad + mast_step)
        next_lift = self._geom.clamp_lift(obs.lift_pos_m + lift_step)
        return ManipulationAction(mast_target_rad=next_mast, lift_target_m=next_lift)


class OnnxRLPolicy(ManipulatorPolicy):
    """Drop-in Isaac Lab ONNX policy controlling mast_rotation_joint and lift_joint."""

    def __init__(
        self,
        geometry: ManipulatorGeometry,
        model_path: str | Path,
        action_mode: str = 'delta',
        mast_scale: float = 0.25,
        lift_scale: float = 0.03,
        session: Any | None = None,
    ) -> None:
        """Load ONNX Runtime session for an exported Isaac Lab policy."""
        self._geom = geometry
        self._model_path = Path(model_path)
        self._action_mode = action_mode.strip().lower()
        if self._action_mode not in ('delta', 'absolute'):
            raise ValueError(
                f"action_mode must be 'delta' or 'absolute', got {action_mode!r}"
            )
        self._mast_scale = float(mast_scale)
        self._lift_scale = float(lift_scale)

        if session is not None:
            self._session = session
        else:
            if not self._model_path.is_file():
                raise FileNotFoundError(
                    f'Isaac Lab ONNX policy not found: {self._model_path}'
                )
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ImportError(
                    'onnxruntime is required for policy_type="onnx_rl". '
                    'Install with: pip install onnxruntime'
                ) from exc
            self._session = ort.InferenceSession(
                str(self._model_path), providers=['CPUExecutionProvider']
            )

        inputs = self._session.get_inputs()
        if not inputs:
            raise ValueError('ONNX policy model has no inputs')
        self._input_name = inputs[0].name

    @property
    def name(self) -> str:
        """Return policy identifier."""
        return 'onnx_rl'

    def select_action(self, obs: ManipulationObservation) -> ManipulationAction:
        """Run ONNX inference on 12-D observation and clamp to safe joint limits."""
        obs_vec = obs.to_vector().reshape(1, OBS_DIM)
        raw_out = self._session.run(None, {self._input_name: obs_vec})[0]
        action = np.asarray(raw_out, dtype=np.float64).reshape(-1)
        if action.size < ACT_DIM:
            raise ValueError(
                f'ONNX policy output size {action.size} < expected {ACT_DIM}'
            )

        a_mast = float(np.clip(action[0], -1.0, 1.0))
        a_lift = float(np.clip(action[1], -1.0, 1.0))

        if self._action_mode == 'delta':
            if self._geom.mast_unidirectional:
                # Map [-1, 1] -> [0, mast_scale] so RL policy never reverses mast motor
                mast_delta = 0.5 * (a_mast + 1.0) * self._mast_scale
                next_mast = obs.mast_pos_rad + mast_delta
            else:
                next_mast = obs.mast_pos_rad + a_mast * self._mast_scale
            next_lift = obs.lift_pos_m + a_lift * self._lift_scale
        else:
            next_mast = a_mast * self._geom.mast_max_rad
            mid = 0.5 * (self._geom.lift_min_m + self._geom.lift_max_m)
            half = 0.5 * (self._geom.lift_max_m - self._geom.lift_min_m)
            next_lift = mid + a_lift * half

        return ManipulationAction(
            mast_target_rad=self._geom.clamp_mast(next_mast),
            lift_target_m=self._geom.clamp_lift(next_lift),
        )


def create_policy(
    policy_type: str,
    geometry: ManipulatorGeometry,
    policy_path: str = '',
    action_mode: str = 'delta',
    mast_scale: float = 0.25,
    lift_scale: float = 0.03,
) -> ManipulatorPolicy:
    """Instantiate configured ManipulatorPolicy ('kinematic_baseline' or 'onnx_rl')."""
    kind = (policy_type or 'kinematic_baseline').strip().lower()
    if kind == 'kinematic_baseline':
        return KinematicBaselinePolicy(geometry=geometry)
    if kind == 'onnx_rl':
        return OnnxRLPolicy(
            geometry=geometry,
            model_path=policy_path,
            action_mode=action_mode,
            mast_scale=mast_scale,
            lift_scale=lift_scale,
        )
    raise ValueError(
        f'Unsupported policy_type={policy_type!r}; expected one of {SUPPORTED_POLICY_TYPES}'
    )
