"""Frozen 20x99 nominal-relative causal observations; no privileged contacts."""
from collections import deque
import numpy as np
import mujoco
IMU_BODY_NAMES=('head','module_13','end')
def _body_imu(model, data, body_name):
    """Return local angular velocity and linear acceleration for one body."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"MuJoCo body not found: {body_name}")
    velocity = np.empty(6, dtype=np.float64)
    acceleration = np.empty(6, dtype=np.float64)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 1
    )
    mujoco.mj_objectAcceleration(
        model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, acceleration, 1
    )
    # MuJoCo spatial vectors are [angular xyz, linear xyz].
    return np.concatenate((velocity[:3], acceleration[3:]))

class HistoryBuffer:
    """Causal fixed-size history with repeat-first episode padding."""

    def __init__(self, length=20, feature_count=95):
        if length <= 0 or feature_count <= 0:
            raise ValueError("length and feature_count must be positive")
        self.length = int(length)
        self.feature_count = int(feature_count)
        self._frames = deque(maxlen=self.length)

    def reset(self):
        self._frames.clear()

    def append(self, frame):
        array = np.asarray(frame, dtype=np.float32)
        if array.shape != (self.feature_count,):
            raise ValueError(f"expected frame [{self.feature_count}], got {array.shape}")
        if not self._frames:
            for _ in range(self.length):
                self._frames.append(array.copy())
        else:
            self._frames.append(array.copy())
        return self.array()

    def array(self):
        if not self._frames:
            raise RuntimeError("history is empty; append an episode's first frame")
        return np.stack(tuple(self._frames)).astype(np.float32, copy=False)

def gait_time(controller, simulation_time):
    elapsed = float(simulation_time) - float(controller._time_origin)
    return max(0.0, elapsed - float(controller.warmup_duration_s))

def global_phase(controller, simulation_time):
    """Global phase θ=-ωt_gait+θ0; negative climbing ω advances θ."""
    return (-controller.gait.angular_frequency * gait_time(controller, simulation_time)
            + controller.gait.config.phase_offset)

def phase_encoding(controller, simulation_time):
    phase = global_phase(controller, simulation_time)
    return np.asarray([np.sin(phase), np.cos(phase)], dtype=np.float32)

def build_error_frame(self):
    nominal=np.asarray(self.controller._last_targets,dtype=np.float64).copy()
    q=np.asarray(self.data.qpos[7:32],dtype=np.float64)
    qdot=np.asarray(self.data.qvel[6:31],dtype=np.float64)
    if self._previous_nominal is None:qdot_nominal=np.zeros(25,dtype=np.float64)
    else:qdot_nominal=(nominal-self._previous_nominal)/.05
    self._previous_nominal=nominal
    limits=np.asarray(self.force_limits,dtype=np.float64)
    utilization=np.divide(np.asarray(self.data.actuator_force[:25],dtype=np.float64),limits,
                          out=np.zeros(25),where=limits>0)
    imu=np.concatenate([_body_imu(self.model,self.data,body) for body in IMU_BODY_NAMES])
    frame=np.concatenate((q-nominal,qdot-qdot_nominal,np.clip(utilization,-1,1),imu,
                          phase_encoding(self.controller,self.data.time))).astype(np.float32)
    if frame.shape!=(95,) or not np.isfinite(frame).all():raise ValueError(f"invalid error-centric frame {frame.shape}")
    self.last_error_frame=frame.copy();return frame
