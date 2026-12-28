# scale raw observations and convert to float32; values are not clipped
import torch
from torch import nn

from ..b_controller.gait_controller import GaitConfig
from ..b_controller.observation_builder import ObservationConfig


class ObservationPreprocessor(nn.Module):
    def __init__(self, gait_config=None,observation_config=None,torque_scale=9.0,joint_velocity_scale=1.0,height_scale=1.0,vertical_velocity_scale=0.1):
        super().__init__()
        gait = gait_config or GaitConfig()
        observation = observation_config or ObservationConfig()
        n = observation.num_joints

        # frame order: q, q_dot, torque, COM height, vertical velocity, A, phi
        offset = torch.zeros(observation.frame_size, dtype=torch.float32)
        scale = torch.ones_like(offset)
        scale[:n] = gait.joint_limit
        scale[n:2*n] = joint_velocity_scale
        scale[2*n:3*n] = torque_scale
        scale[3*n] = height_scale
        scale[3*n+1] = vertical_velocity_scale

        # map each parameter's lower/upper bound to -1/+1
        for index, bounds in ((3*n+2, gait.A_bounds),(3*n+3, gait.phi_bounds)):
            lower, upper = bounds
            offset[index] = (lower + upper) / 2
            scale[index] = (upper - lower) / 2

        if (scale <= 0).any():
            raise ValueError("scale must be positive")

        # for all three history frames, repeat the offset and scale
        self.register_buffer("offset", offset.repeat(observation.history))
        self.register_buffer("scale", scale.repeat(observation.history))

    # handle real observations
    def forward(self, observations):
        observations = torch.as_tensor(observations, dtype=torch.float32, device=self.scale.device)
        if observations.ndim == 1:
            observations = observations.unsqueeze(0)
        if observations.ndim != 2 or observations.shape[-1] != self.scale.numel():
            raise ValueError(f"Expected observations with {self.scale.numel()} values")
        if not torch.isfinite(observations).all():
            raise ValueError("Observation contains NaN or infinity")
        return (observations - self.offset) / self.scale
