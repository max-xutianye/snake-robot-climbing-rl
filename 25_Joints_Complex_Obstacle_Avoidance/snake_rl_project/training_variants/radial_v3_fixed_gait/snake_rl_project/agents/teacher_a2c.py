"""Save and load the SB3 A2C teacher with its observation normalization.

The normalization mean/var are also saved as a plain .npz, so the teacher
can be used without rebuilding the VecNormalize wrapper.
"""
import json
from pathlib import Path
import numpy as np


def save_checkpoint(directory, model, normalizer, metadata, validation=None):
    from experiments.config import save_json
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save(directory / "model.zip")
    normalizer.save(str(directory / "vecnormalize.pkl"))
    dimension = model.observation_space.shape[0]
    np.savez(directory / "normalization.npz",
             mean=normalizer.obs_rms.mean if normalizer.norm_obs else np.zeros(dimension),
             var=normalizer.obs_rms.var if normalizer.norm_obs else np.ones(dimension),
             epsilon=normalizer.epsilon, clip_obs=normalizer.clip_obs,
             enabled=normalizer.norm_obs)
    save_json(directory / "metadata.json", {**metadata, "num_timesteps": model.num_timesteps})
    if validation is not None:
        save_json(directory / "validation.json", validation)


class TeacherPolicy:
    def __init__(self, model_path, device="cpu"):
        from stable_baselines3 import A2C
        directory = Path(model_path)
        if directory.is_file():
            directory = directory.parent
        self.directory = directory
        self.metadata = json.loads((directory / "metadata.json").read_text())
        self.model = A2C.load(directory / "model.zip", device=device)
        with np.load(directory / "normalization.npz", allow_pickle=False) as stats:
            self.mean, self.var = stats["mean"].copy(), stats["var"].copy()
            self.epsilon, self.clip = float(stats["epsilon"]), float(stats["clip_obs"])
            self.enabled = bool(stats["enabled"])

    def normalize(self, observation):
        value = np.asarray(observation, dtype=np.float32)
        if self.enabled:
            value = np.clip((value - self.mean) / np.sqrt(self.var + self.epsilon), -self.clip, self.clip)
        return value.astype(np.float32)

    def predict(self, observation, deterministic=True):
        action, _ = self.model.predict(self.normalize(observation), deterministic=deterministic)
        return int(action) if action.shape == () else action

    def reset(self):
        pass
