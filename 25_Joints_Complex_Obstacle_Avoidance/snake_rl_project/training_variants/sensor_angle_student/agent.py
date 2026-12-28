"""Run the trained student. It only needs the sensor frames, no simulator or teacher."""
from collections import deque

import numpy as np
import torch

if __package__:
    from .network import StudentPolicy
else:
    from network import StudentPolicy


def onboard_clock(tick):
    # 20 Hz control clock, restarts at 0 every episode
    seconds = tick * 0.05
    phase = max(seconds - 1., 0.)
    return np.array([np.sin(phase), np.cos(phase), min(seconds, 1.)], dtype=np.float32)


class AngleAgent:
    """Call reset() at the start of each episode, then predict() every 50 ms."""

    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = StudentPolicy(state["sensor_channels"], state["history_length"],
                                   phase_readout=state.get("phase_readout", False))
        self.model.load_state_dict(state["state_dict"])
        self.model.eval()
        self.history = deque(maxlen=self.model.history_length)
        self.reset()

    def reset(self):
        self.tick = 0
        self.history.clear()

    @torch.inference_mode()
    def predict(self, sensor_frame):
        sensor_frame = np.asarray(sensor_frame, dtype=np.float32)
        frame = np.column_stack([sensor_frame, np.broadcast_to(onboard_clock(self.tick), (26, 3))])
        if not self.history:
            self.history.extend([frame] * self.history.maxlen)
        else:
            self.history.append(frame)
        self.tick += 1
        return self.model(torch.from_numpy(np.stack(self.history))[None])[0].numpy()
