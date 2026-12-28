# in each round, the radius variation and friction of the pillars are randomly set, and remain unchanged within that round.
import numpy as np

from ..imitation.generalization import TestColumn

class RandomizedTransitionEnv(TestColumn):
    def __init__(self, task, render_mode=None):
        self._scene_rng = np.random.default_rng(0)
        self.profile_type = 'initial'
        super().__init__(task, .01, [.8]*3, render_mode=render_mode)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._scene_rng = np.random.default_rng(seed)
        c = self.task
        self.delta = float(self._scene_rng.uniform(c.transition_delta_min, c.transition_delta_max))
        # 50% uniform friction, 50% three different regions
        uniform = bool(self._scene_rng.integers(2))
        mu = self._scene_rng.uniform(c.transition_mu_min, c.transition_mu_max, 1 if uniform else 3)
        self.test_friction = np.repeat(mu, 3).tolist() if uniform else mu.tolist()
        self.profile_type = 'uniform' if uniform else 'segmented'
        return super().reset(seed=seed, options=options)

    def _contact_info(self, info):
        info = super()._contact_info(info)
        info.update(actual_transition_delta=self.delta, actual_zone_friction=list(self.test_friction),
                    randomized_profile_type=self.profile_type)
        return info