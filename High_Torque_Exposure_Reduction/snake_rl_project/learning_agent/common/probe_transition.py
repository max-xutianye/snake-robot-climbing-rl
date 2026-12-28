# transition-column environment shared by training and validation.
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

from .training_env import FrictionClimbEnv

class TransitionProbeEnv(FrictionClimbEnv):
    def __init__(self, task, render_mode=None):
        self.column = ET.parse(Path(__file__).with_name('transition_column.xml')).getroot()
        self.clear_steps = 0
        super().__init__(task, render_mode=render_mode)

    def _write_scene(self):
        # replace column only, keep robot and reset pose
        tree = ET.parse(self.source)
        root = tree.getroot()
        compiler = root.find('compiler')
        compiler.set('meshdir', str((self.source.parent / compiler.get('meshdir', '.')).resolve()))
        asset = root.find('asset')
        for mesh in self.column.findall('./asset/mesh'):
            if mesh.get('name', '').startswith('nonstationary_mesh_'):
                asset.append(deepcopy(mesh))
        world = root.find('worldbody')
        for geom in list(world.findall('geom')):
            if geom.get('name', '').startswith('cylinder_band_'):
                world.remove(geom)
        for geom in self.column.findall('./worldbody/geom'):
            if geom.get('name', '').startswith('cylinder_band_'):
                world.append(deepcopy(geom))
        tree.write(self.scene_path, encoding='utf-8', xml_declaration=True)

    def reset(self, **kwargs):
        self.clear_steps = 0
        obs, info = super().reset(**kwargs)
        self._band_for_geom = {}
        for i in range(1, 19):
            gid = self.model.geom(f'cylinder_band_{i}').id
            self.model.geom_friction[gid] = [.8, .005, .0001]
            self._band_for_geom[gid] = 1 if i == 1 else (2 if i <= 16 else 3)
        self.seen_bands.clear()
        self._after_physics_step()
        return obs, self._contact_info(info)

    def _is_success(self, height):
        # all body origins above transition + upper contact
        clear = (float(self.data.xpos[1:, 2].min()) > 1.10 and 3 in self.contact_bands and height >= self._success_height)
        self.clear_steps = self.clear_steps + 1 if clear else 0
        return self.clear_steps >= 10