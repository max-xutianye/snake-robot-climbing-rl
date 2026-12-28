"""Drive the snake with 25 absolute joint angles and get teacher labels.

The info dict is only used for scoring. The student only gets the sensor
frames from sensors.LinkSensors and its own last command.
"""
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "radial_v3_fixed_gait" / "snake_rl_project"
sys.path[:0] = [str(SOURCE), str(SOURCE.parent)]
from residual_climbing.local_environment import LocalResidualClimbEnv
from residual_climbing.environment import RollingHelix


class AngleEnv:
    """Send 25 joint angles (rad) every 50 ms."""

    def __init__(self, config, *, expert_observations=False):
        self.sim = LocalResidualClimbEnv(config, enable_link_imus=True)
        self.expert_observations = expert_observations
        self._expert_obs = None
        self._native_write = self.sim.controller.write_control
        self._low, self._high = self.sim.model.actuator_ctrlrange.T
        alpha = self.sim.controller.smoothing_factor
        self._retention = (1.0 - alpha) ** np.arange(1, self.sim.physics_substeps + 1)[:, None]

    def reset(self, *, seed=None, options=None):
        obs, info = self.sim.reset(seed=seed, options=options)
        self._expert_obs = obs if self.expert_observations else None
        return info

    def _residual(self, residual):
        return np.clip(np.asarray(residual, dtype=np.float32), -1., 1.)

    def _expert_reference(self):
        """Teacher's base command at the middle of the next 50 ms."""
        controller = self.sim.controller
        dt = self.sim.model.opt.timestep
        elapsed = (self.sim.data.time - controller._time_origin
                   + .5 * (self.sim.physics_substeps - 1) * dt)
        warmup = controller.warmup_duration_s
        base = RollingHelix.compute_joint_targets(controller.gait, max(0., elapsed - warmup))
        blend = min(1., elapsed / warmup) if warmup > 0 else 1.
        blend = blend * blend * (3. - 2. * blend)
        zero_residual = (1. - blend) * controller._reset_targets + blend * base
        return zero_residual, blend * controller.gait.scale

    def expert_command(self, policy):
        """Ask the teacher what to do now (it uses its own privileged observation).

        The label is the teacher's absolute joint angles at the middle of the next
        50 ms, after the warmup blend.
        """
        residual = self._residual(policy.predict(self._expert_obs, deterministic=True))
        base, scale = self._expert_reference()
        target = np.clip(base + scale * residual.astype(np.float64), self._low, self._high)
        return residual, target

    def _advance(self, residual):
        obs, _, terminated, truncated, info = self.sim.step(residual)
        self._expert_obs = obs if self.expert_observations else None
        return terminated, truncated, info

    def step_expert(self, residual):
        """Step with the teacher's residual, the same way the teacher was trained."""
        return self._advance(self._residual(residual))

    def step_angles(self, angles):
        """Hold the given joint angles for 50 ms, through the servo filter.

        When collecting DAgger data we also turn the angles back into a teacher
        residual, so the teacher's action history stays right. That residual
        does not drive the motors.
        """
        target = np.clip(np.asarray(angles, dtype=np.float64), self._low, self._high)
        residual = np.zeros(25, dtype=np.float32)
        if self.expert_observations:
            base, scale = self._expert_reference()
            if scale > 0.:
                residual = self._residual((target - base) / scale)

        # apply the 1 kHz servo low-pass filter to the held target, one value per mj_step
        start = self.sim.data.ctrl.copy()
        commands = iter(target + self._retention * (start - target))

        def write_absolute(data):
            data.ctrl[:] = next(commands)

        self.sim.controller.write_control = write_absolute
        try:
            return self._advance(residual)
        finally:
            self.sim.controller._last_targets = self.sim.data.ctrl.copy()
            self.sim.controller.write_control = self._native_write

    def close(self):
        self.sim.close()
