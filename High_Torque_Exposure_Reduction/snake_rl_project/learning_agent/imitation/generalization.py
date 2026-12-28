import numpy as np

from ..common.probe_transition import TransitionProbeEnv

class TestColumn(TransitionProbeEnv):
    def __init__(self, task, delta, friction, render_mode=None):
        self.delta = delta
        self.test_friction = friction
        super().__init__(task, render_mode=render_mode)

    def _write_scene(self):
        # copy column before changing radius
        from copy import deepcopy
        original = self.column
        self.column = deepcopy(original)
        try:
            if self.delta != .010:
                for mesh in self.column.findall('./asset/mesh'):
                    xyz = np.fromstring(mesh.get('vertex'), sep=' ').reshape(-1, 3)
                    for z in np.unique(xyz[:, 2]):
                        mask = xyz[:, 2] == z
                        r = np.abs(xyz[mask, :2]).max()
                        r_new = .145 + (r - .145) * self.delta / .010
                        xyz[mask, :2] *= r_new / r
                    mesh.set('vertex', ' '.join(f'{v:.12g}' for v in xyz.ravel()))
            super()._write_scene()
        finally:
            self.column = original

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        for gid, band in self._band_for_geom.items():
            self.model.geom_friction[gid, 0] = self.test_friction[band - 1]
        info['test_friction'] = self.test_friction
        return obs, info