# get mujoco state data and transfer to gym
# state = [qpos, qvel, actuator_force, com_height, com_vertical_velocity, A, phi] (length=79)

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np

@dataclass(frozen=True)
class ObservationConfig:

    num_joints: int = 25
    # we need state from 3 consecutive frames
    history: int = 3

    @property
    def frame_size(self) -> int:

        # q, q_dot, torque, COM height, COM vertical velocity, A, phi
        return 3 * self.num_joints + 4

    @property
    def observation_size(self) -> int:
        return self.frame_size * self.history


class Observation:

    # initialize the observation with the config
    def __init__(self, config: ObservationConfig = ObservationConfig()) -> None:
        self.config = config
        self._frames: Deque[np.ndarray] = deque(maxlen=config.history)
        self._previous_time: Optional[float] = None
        self._previous_height: Optional[float] = None

    # clear history
    def reset(self) -> None:
        self._frames.clear()
        self._previous_time = None
        self._previous_height = None

    # pack the parameters q, q_dot, torque, COM height, COM vertical velocity, A, phi to create the 79 long state vector
    def build_frame(self,joint_positions: np.ndarray,joint_velocities: np.ndarray,actuator_torques: np.ndarray,com_height: float,com_vertical_velocity: float,A: float,phi: float) -> np.ndarray:
        q = np.asarray(joint_positions, dtype=np.float64)
        q_dot = np.asarray(joint_velocities, dtype=np.float64)
        torque = np.asarray(actuator_torques, dtype=np.float64)
        scalars = np.asarray([com_height, com_vertical_velocity, A, phi],dtype=np.float64)

        return np.concatenate((q, q_dot, torque, scalars)).astype(np.float32, copy=False)

    # combine the 3 consecutive frames together
    def add_frame(self, frame: np.ndarray) -> np.ndarray:
        array = np.asarray(frame, dtype=np.float32)
        if not self._frames:
            for _ in range(self.config.history):
                self._frames.append(array.copy())
        else:
            self._frames.append(array.copy())

        return np.concatenate(tuple(self._frames)).astype(np.float32, copy=False)

    # mujoco data reader
    def from_mujoco(self, model, data, A: float, phi: float):
        n = self.config.num_joints
        qpos = np.asarray(data.qpos, dtype=np.float64)
        qvel = np.asarray(data.qvel, dtype=np.float64)
        torques = np.asarray(data.actuator_force, dtype=np.float64)
        time_s = float(data.time)
        height = float(np.asarray(data.subtree_com)[1, 2])
        vertical_velocity = self._height_velocity(time_s, height)
        frame = self.build_frame(joint_positions=qpos[7 : 7 + n],joint_velocities=qvel[6 : 6 + n],actuator_torques=torques[:n],com_height=height,com_vertical_velocity=vertical_velocity,A=A,phi=phi)
        return self.add_frame(frame)

    def _height_velocity(self, time_s: float, height: float) -> float:
        velocity = 0.0
        if self._previous_time is not None:
            delta_time = time_s - self._previous_time
            velocity = (height - self._previous_height) / delta_time

        self._previous_time = time_s
        self._previous_height = height
        return float(velocity)