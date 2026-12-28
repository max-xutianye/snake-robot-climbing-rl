"""Matched F1/C1 demonstration, not an independent scientific evaluation."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import numpy as np
import torch
from gym_environment.comparison import DemonstrationEnv
from gym_environment.c1 import C1,DETECTOR,DETECTOR_SHA256

SCENARIOS=json.loads(Path(__file__).with_name('scenarios.json').read_text())

def run_case(key,controller,render=False,checkpoint=None):
    torch.set_num_threads(1)
    item=SCENARIOS[key];scenario=item['scenario']
    policy=C1(checkpoint) if controller=='c1' else None
    env=DemonstrationEnv(scenario,nominal='F1' if controller=='f1' else 'F0')
    viewer=None
    try:
        _,reset=env.reset()
        if policy is not None:policy.reset()
        if render:
            import mujoco.viewer
            viewer=mujoco.viewer.launch_passive(env.model,env.data)
        while True:
            # The passive viewer reads MuJoCo data on another thread.
            with viewer.lock() if viewer is not None else nullcontext():
                action=np.zeros(9) if policy is None else policy.act(env.observation99(),float(env.data.time))
                _,_,term,trunc,info=env.step(action)
            if viewer is not None:
                if not viewer.is_running():raise RuntimeError('Viewer closed before completion')
                viewer.sync()
            if term or trunc:break
        metrics=env.metrics(info)
        return dict(controller=controller.upper(),controller_name='F1 | Fixed Rolling-Helix' if policy is None else 'C1 | 9D SAC + Nonlearned Causal Gain Scheduling',
                    checkpoint=policy.actor.checkpoint_info if policy is not None else None,
                    frozen_detector=dict(path=str(DETECTOR),sha256=DETECTOR_SHA256,recalibrated=False) if policy is not None else None,
                    scenario_id=scenario['id'],obstacle_height_mm=scenario['height'],purpose=item['purpose'],
                    task_contract='Frozen video passage/recovery certificate, not historical training validation',
                    maximum_penetration_mm=metrics['max_penetration_m']*1000,
                    actual_obstacle_contact=metrics['loaded_obstacle_contact_s']>0,
                    **metrics)
    finally:
        if viewer is not None:viewer.close()
        env.close()

def compare(key='development20',controller='both',render=False,checkpoint=None):
    if checkpoint is not None and controller=='f1':raise ValueError('--checkpoint applies to C1; select c1 or both')
    names=['f1','c1'] if controller=='both' else [controller]
    results=[run_case(key,name,render,checkpoint) for name in names]
    if len(results)==2:
        for k in ['scenario_id','initial_state_sha256','geometry_sha256']:
            if results[0][k]!=results[1][k]:raise RuntimeError('Unmatched comparison: '+k)
    return dict(purpose=SCENARIOS[key]['purpose'],matched_initial_conditions=len(results)==2,results=results)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller',choices=['f1','c1','both'],default='both')
    p.add_argument('--scenario',choices=list(SCENARIOS),default='development20')
    p.add_argument('--render',action='store_true',help='Optional passive viewer; requires display/OpenGL')
    p.add_argument('--checkpoint',type=Path,help='Compatible SAC actor/learner for C1; reuses the supplied frozen detector')
    a=p.parse_args()
    try:result=compare(a.scenario,a.controller,a.render,a.checkpoint)
    except (OSError,RuntimeError,ValueError,FloatingPointError) as exc:
        print(json.dumps(dict(completed=False,error=str(exc)),indent=2));return 2
    print(json.dumps(result,indent=2))
    return 0 if all(r['valid'] and r['success'] for r in result['results']) else 1

if __name__=='__main__':raise SystemExit(main())
