"""Original rounded protrusion construction; no cached or historical XML paths."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def scene_xml(scenario):
    root=ET.parse(Path(__file__).with_name('assets')/'scene.xml').getroot()
    root.find('compiler').set('meshdir',str(Path(__file__).with_name('assets')/'meshes'))
    h=float(scenario['height'])/1000
    if scenario['shape'] not in ('control','rounded') or not 0<=h<=.12:
        raise ValueError('Only original control/rounded geometry through 120 mm supported')
    half=[(h+.0005)/2,float(scenario['width'])/2000,float(scenario['axial'])/2000]
    theta=np.radians(scenario['angle']);r=.15+(h-.0005)/2
    center=[-.00224426923141,-.00371243706277]
    attrs=dict(name='feasibility_obstacle',type='ellipsoid',size=' '.join(map(str,half)),
               pos=f"{center[0]+r*np.cos(theta)} {center[1]+r*np.sin(theta)} {scenario['z']}",
               quat=f'{np.cos(theta/2)} 0 0 {np.sin(theta/2)}',
               friction=f"{float(scenario['friction'])} .005 .0001",condim='3',priority='1',rgba='.9 .15 .08 1')
    if scenario['shape']=='control':
        attrs.update(type='sphere',size='.0001',pos='0 0 -10',contype='0',conaffinity='0')
    ET.SubElement(root.find('worldbody'),'geom',**attrs)
    return ET.tostring(root,encoding='unicode')
