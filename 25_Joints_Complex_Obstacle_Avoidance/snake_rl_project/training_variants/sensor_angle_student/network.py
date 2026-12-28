"""Student network: predicts 25 absolute joint angles (rad)."""

import torch
from torch import Tensor, nn


class StudentPolicy(nn.Module):
    """Student policy. Input is the last few sensor frames (oldest first, head to tail).

    Global branch: per-link encoder -> temporal Conv1d -> MLP, like our first BC student.
    Local branch: each joint also looks at its two neighbouring links (latest frame
    and the change since the previous one).
    With phase_readout, a linear readout of the clock gives the base angles and the
    sensor branches only add a small correction.
    """

    link_count = 26
    joint_count = 25
    joint_limit_rad = 1.04719755  # same as the actuator ctrlrange

    def __init__(self, sensor_channels: int, history_length: int = 8, *, phase_readout: bool = False):
        super().__init__()
        self.sensor_channels = sensor_channels
        self.history_length = history_length
        self.phase_readout = phase_readout
        self.register_buffer("sensor_mean", torch.zeros(sensor_channels))
        self.register_buffer("sensor_std", torch.ones(sensor_channels))
        if phase_readout:
            self.phase_head = nn.Linear(4, self.joint_count, bias=False)

        link_width = 16
        self.link_encoder = nn.Sequential(nn.Linear(sensor_channels, link_width), nn.ReLU())
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(self.link_count * link_width, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.joint_count),
        )
        self.joint_head = nn.Sequential(
            nn.Linear(4 * link_width, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _clock_basis(clock: Tensor) -> Tensor:
        """Turn the clock into [1-blend, blend, blend*sin, blend*cos]."""
        sine, cosine, warmup = clock.unbind(-1)
        blend = warmup.square() * (3. - 2. * warmup)
        return torch.stack((1. - blend, blend, blend * sine, blend * cosine), dim=-1)

    @torch.no_grad()
    def fit_phase_readout(self, frames: Tensor, targets: Tensor) -> None:
        """Fit the clock readout to the demo angles with least squares."""
        basis = self._clock_basis(frames[:, 0, -3:].double())
        coefficients = torch.linalg.lstsq(basis, targets.double()).solution
        self.phase_head.weight.copy_(coefficients.T)
        # zero the sensor heads so we start from the least-squares fit;
        # BC training then tunes everything together
        for head in (self.temporal_encoder[-1], self.joint_head[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @torch.no_grad()
    def set_normalization(self, mean: Tensor, std: Tensor) -> None:
        """Set the input mean/std (one value per channel)."""
        mean = torch.as_tensor(mean, device=self.sensor_mean.device, dtype=self.sensor_mean.dtype)
        std = torch.as_tensor(std, device=self.sensor_std.device, dtype=self.sensor_std.dtype)
        self.sensor_mean.copy_(mean)
        self.sensor_std.copy_(std.clamp_min(1e-3))

    @torch.no_grad()
    def fit_normalization(self, frames: Tensor) -> None:
        """Compute the input mean/std from training frames [N, 26, C]."""
        frames = torch.as_tensor(frames)
        std, mean = torch.std_mean(frames.float(), dim=(0, 1), correction=0)
        self.set_normalization(mean, std)

    def forward(self, histories: Tensor) -> Tensor:
        normalized = ((histories - self.sensor_mean) / self.sensor_std).clamp(-8.0, 8.0)
        if self.phase_readout and self.training:
            # randomly hide the last servo target and tracking error in 25% of windows
            # (0 = channel mean after normalization)
            keep = (torch.rand((len(histories), 1, 1, 1), device=histories.device) >= .25)
            normalized = torch.cat((normalized[..., :22], normalized[..., 22:24] * keep,
                                    normalized[..., 24:]), dim=-1)
        links = self.link_encoder(normalized)
        global_angles = self.temporal_encoder(links.flatten(2).transpose(1, 2))
        latest = links[:, -1]
        change = latest - links[:, -2]
        joint_inputs = torch.cat((latest[:, :-1], latest[:, 1:], change[:, :-1], change[:, 1:]), dim=-1)
        local_angles = self.joint_head(joint_inputs).squeeze(-1)
        learned = torch.tanh(global_angles + local_angles)
        if self.phase_readout:
            # limit how much the sensors can change the clock-based angles
            angles = self.phase_head(self._clock_basis(histories[:, -1, 0, -3:])) + .12 * learned
            return angles.clamp(-self.joint_limit_rad, self.joint_limit_rad)
        return self.joint_limit_rad * learned
