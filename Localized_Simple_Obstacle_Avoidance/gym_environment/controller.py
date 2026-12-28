"""Original analytical gait and command smoothing, no policy or scheduler."""
from dataclasses import dataclass
from typing import Dict,Tuple
import numpy as np
ACTION_DIRECTIONS=np.array([[-1,-1],[-1,0],[-1,1],[0,-1],[0,0],[0,1],[1,-1],[1,0],[1,1]],dtype=np.int8)
LOW=np.array([.66,.085]);HIGH=np.array([.70,.105]);RATE=np.array([.02,.01])
# Historical fixed targets. Both start from F0 and use existing smooth control.
NOMINALS={'F0':(.68,.095),'F1':(.70,.105)}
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
    omega_step: float = 0.2
    omega_bounds: Tuple[float, float] = (-1.4, -0.8)
    phase_offset: float = 0.0

    # since initial_A and initial_phi are set by ourselves, check in case of later modification
    def __post_init__(self) -> None:
        if not self.A_bounds[0] <= self.initial_A <= self.A_bounds[1]:
            raise ValueError("initial_A wrong")

        if not self.phi_bounds[0] <= self.initial_phi <= self.phi_bounds[1]:
            raise ValueError("initial_phi wrong")
        if not self.omega_bounds[0] <= self.angular_frequency <= self.omega_bounds[1]:
            raise ValueError("angular_frequency wrong")
        if self.omega_step <= 0 or self.omega_bounds[1] >= 0:
            raise ValueError("omega configuration must use positive steps and negative climbing bounds")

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
    def angular_frequency(self) -> float:
        return self._omega

    @property
    def parameters(self) -> Dict[str, float]:
        return {"amplitude": self._A,"phase_difference": self._phi,}

    def reset(self) -> None:
        self._A = float(self.config.initial_A)
        self._phi = float(self.config.initial_phi)
        self._omega = float(self.config.angular_frequency)

    def set_parameters(self, A: float, phi: float, omega: float) -> Dict[str, float]:
        """Set an explicitly validated gait without bypassing configured bounds."""
        if not self.config.A_bounds[0] <= A <= self.config.A_bounds[1]:
            raise ValueError("A outside configured gait bounds")
        if not self.config.phi_bounds[0] <= phi <= self.config.phi_bounds[1]:
            raise ValueError("phi outside configured gait bounds")
        if not self.config.omega_bounds[0] <= omega <= self.config.omega_bounds[1]:
            raise ValueError("omega outside configured gait bounds")
        self._A, self._phi, self._omega = float(A), float(phi), float(omega)
        return {**self.parameters, "angular_frequency": self._omega}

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

    def apply_factorized_action(self, actions) -> Dict[str, float]:
        """Apply decrease/hold/increase decisions for A, phi, and |omega|."""
        values = np.asarray(actions, dtype=np.int64)
        if values.shape != (3,) or np.any(values < 0) or np.any(values > 2):
            raise ValueError("factorized action must contain three values in {0,1,2}")
        directions = values - 1
        self._A = float(np.clip(self._A + directions[0] * self.config.A_step, *self.config.A_bounds))
        self._phi = float(np.clip(self._phi + directions[1] * self.config.phi_step, *self.config.phi_bounds))
        # action 0 decreases magnitude (moves negative omega toward zero), action 2 increases it.
        self._omega = float(np.clip(self._omega - directions[2] * self.config.omega_step, *self.config.omega_bounds))
        return {**self.parameters, "angular_frequency": self._omega}

    def compute_joint_targets(self, time_s: float) -> np.ndarray:

        # compute joint angles through the function
        phase = (self._joint_indices * self._phi - self._omega * float(time_s) + self.config.phase_offset)
        targets = self._A * np.cos(phase)
        targets[1::2] = -self._A * np.sin(phase[1::2])

        return np.clip(targets,-self.config.joint_limit,self.config.joint_limit)

class SnakeControllerInterface:
    def __init__(self, gait_config=None, observation_config=None, smoothing_factor=0.2, warmup_duration_s=1.0) -> None:
            self.gait = RollingHelix(gait_config or GaitConfig())
            
            self.smoothing_factor = smoothing_factor
            self.warmup_duration_s = warmup_duration_s
            self._last_targets = None
            self._reset_targets = None
            self._time_origin = None

    def reset(self, data):
            self.gait.reset()
            
            self._last_targets = np.asarray(data.ctrl, dtype=np.float64).copy()
            self._reset_targets = self._last_targets.copy()
            self._time_origin = float(data.time)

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

class SmoothGlobalController(SnakeControllerInterface):
    def reset(self,data):
        super().reset(data);self.goal=np.array([self.gait.amplitude,self.gait.phase_difference]);self.last_update=float(data.time)
    def set_goal(self,value):
        value=np.asarray(value,dtype=float)
        if value.shape!=(2,) or not np.all(np.isfinite(value)):raise ValueError('expected two finite gait parameters')
        self.goal=np.clip(value,LOW,HIGH)
    def write_control(self,data):
        dt=max(0,float(data.time)-self.last_update);current=np.array([self.gait.amplitude,self.gait.phase_difference]);current+=np.clip(self.goal-current,-RATE*dt,RATE*dt)
        self.gait.set_parameters(*current,-1.4);self.last_update=float(data.time)
        return super().write_control(data)
