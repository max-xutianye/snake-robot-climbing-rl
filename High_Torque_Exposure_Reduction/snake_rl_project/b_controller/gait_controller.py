# this code will convert gym's actions into the parameters amplitude, phase difference (A, phi) to form the rollinghelix gait and then create the joints angles from A, phi
# gait function: theta_i = A*cos(i*phi-w*t+theta_0) for even joints and theta_i = -A*sin(i*phi-w*t+theta_0) for odd joints

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# our actions, [-1, -1] for example means A, phi decrease
ACTION_DIRECTIONS = np.array([[-1, -1],[-1, 0],[-1, 1],[0, -1],[0, 0],[0, 1],[1, -1],[1, 0],[1, 1],],dtype=np.int8)

@dataclass(frozen=True)
class GaitConfig:

    # joint num = 25
    num_joints: int = 25

    # initial A, phi = 0.7 0.05
    initial_A: float = 0.70
    initial_phi: float = 0.050

    # initial change delta A, phi = 0.01 0.005
    A_step: float = 0.01
    phi_step: float = 0.005

    # bounds for A, phi joints
    A_bounds: Tuple[float, float] = (0.68, 0.72)
    phi_bounds: Tuple[float, float] = (0.045, 0.065)
    joint_limit: float = np.deg2rad(60.0)

    # angular frequency w and phase offset theta_0 for gait function
    angular_frequency: float = -1.0
    phase_offset: float = 0.0

    # since initial_A and initial_phi are set by ourselves, check in case of later modification
    def __post_init__(self) -> None:
        if not self.A_bounds[0] <= self.initial_A <= self.A_bounds[1]:
            raise ValueError("initial_A wrong")

        if not self.phi_bounds[0] <= self.initial_phi <= self.phi_bounds[1]:
            raise ValueError("initial_phi wrong")

class RollingHelix:

    # initialize the gait with the config
    def __init__(self, config: GaitConfig = GaitConfig()) -> None:
        self.config = config
        self._joint_indices = np.arange(config.num_joints, dtype=np.float64)
        self.reset()

    @property
    def amplitude(self) -> float:
        return self._A

    @property
    def phase_difference(self) -> float:
        return self._phi

    @property
    def parameters(self) -> Dict[str, float]:
        return {"amplitude": self._A,"phase_difference": self._phi,}

    def reset(self) -> None:
        self._A = float(self.config.initial_A)
        self._phi = float(self.config.initial_phi)

    def decode_action(self, action: int) -> Tuple[float, float]:

        # RL actions -> A phi changes
        action = int(action)
        if action < 0 or action >= len(ACTION_DIRECTIONS):
            raise ValueError("action wrong")
        A_direction, phi_direction = ACTION_DIRECTIONS[action]
        delta_A = float(A_direction * self.config.A_step)
        delta_phi = float(phi_direction * self.config.phi_step)
        return delta_A, delta_phi

    def apply_action(self, action: int) -> Dict[str, float]:

        # change through action
        delta_A, delta_phi = self.decode_action(action)
        self._A = float(np.clip(self._A + delta_A,*self.config.A_bounds))
        self._phi = float(np.clip(self._phi + delta_phi,*self.config.phi_bounds))
        return self.parameters

    def compute_joint_targets(self, time_s: float) -> np.ndarray:

        # compute joint angles through the function
        phase = (self._joint_indices * self._phi - self.config.angular_frequency * float(time_s) + self.config.phase_offset)
        targets = self._A * np.cos(phase)
        targets[1::2] = -self._A * np.sin(phase[1::2])

        return np.clip(targets,-self.config.joint_limit,self.config.joint_limit)