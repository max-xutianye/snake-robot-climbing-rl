# connect mujoco simulator and gym, run the action and get the observation, then return to gym

import numpy as np

from .gait_controller import ACTION_DIRECTIONS, GaitConfig, RollingHelix
from .observation_builder import Observation, ObservationConfig


class SnakeControllerInterface:
    def __init__(self, gait_config=None, observation_config=None, smoothing_factor=0.2, warmup_duration_s=1.0) -> None:
        self.gait = RollingHelix(gait_config or GaitConfig())
        self.observations = Observation(observation_config or ObservationConfig())
        self.smoothing_factor = smoothing_factor
        self.warmup_duration_s = warmup_duration_s
        self._last_targets = None
        self._reset_targets = None
        self._time_origin = None

    @property
    def parameters(self):
        return self.gait.parameters

    @property
    def action_count(self) -> int:
        return len(ACTION_DIRECTIONS)

    @property
    def observation_size(self) -> int:
        return self.observations.config.observation_size

    def reset(self, data):
        self.gait.reset()
        self.observations.reset()
        self._last_targets = np.asarray(data.ctrl, dtype=np.float64).copy()
        self._reset_targets = self._last_targets.copy()
        self._time_origin = float(data.time)

    def apply_action(self, action: int):
        return self.gait.apply_action(action)

    def write_control(self, data) -> np.ndarray:
        elapsed_time = float(data.time) - self._time_origin
        gait_time = max(0.0, elapsed_time - self.warmup_duration_s)
        baseline_target = self.gait.compute_joint_targets(gait_time)

        if self.warmup_duration_s > 0.0 and elapsed_time < self.warmup_duration_s:
            # smoothstep avoids an abrupt command immediately after reset.
            blend = elapsed_time / self.warmup_duration_s
            blend = blend * blend * (3.0 - 2.0 * blend)
            desired = ((1.0 - blend) * self._reset_targets + blend * baseline_target)
        else:
            desired = baseline_target

        alpha = self.smoothing_factor
        smoothed = (1.0 - alpha) * self._last_targets + alpha * desired
        smoothed = np.clip(smoothed,-self.gait.config.joint_limit,self.gait.config.joint_limit)
        data.ctrl[:] = smoothed
        self._last_targets = smoothed.copy()
        return smoothed.copy()

    def observe(self, model, data) -> np.ndarray:
        return self.observations.from_mujoco(model=model,data=data,A=self.gait.amplitude,phi=self.gait.phase_difference,)