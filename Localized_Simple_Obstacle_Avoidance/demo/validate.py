"""One complete deterministic, headless 20mm development/example episode."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import numpy as np
import torch
from gym_environment import SnakeClimbEnv
from neural_network import load_actor


def run_episode(fixed=False,render=False,checkpoint=None):
    torch.set_num_threads(1)
    actor,norm=load_actor(checkpoint)
    env=SnakeClimbEnv()
    viewer=None
    try:
        obs,_=env.reset(seed=5418)
        if render:
            import mujoco.viewer
            viewer=mujoco.viewer.launch_passive(env.model,env.data)
        while True:
            with torch.no_grad():
                u=np.zeros(9,np.float32) if fixed else actor.sample(torch.as_tensor(norm.transform(obs)[None]),True)['residual'][0].numpy()
            with viewer.lock() if viewer is not None else nullcontext():
                obs,_,term,trunc,info=env.step(u)
            if viewer is not None:
                if not viewer.is_running():raise RuntimeError('Viewer closed before episode completion')
                viewer.sync()
            if term or trunc:break
        return dict(controller='F0 fixed gait' if fixed else 'Pretrained 9D SAC, gain 1, nominal F0',
                    checkpoint=actor.checkpoint_info if not fixed else None,completed=True,
                    scenario_id=env.scenario['id'],purpose='Development/example validation, not independent benchmark',
                    **env.metrics())
    finally:
        if viewer is not None:viewer.close()
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,help='Optional result JSON outside the submission')
    p.add_argument('--checkpoint',type=Path,help='Compatible SAC actor or full learner; default is the supplied final actor')
    a=p.parse_args()
    try:result=run_episode(checkpoint=a.checkpoint)
    except (OSError,FloatingPointError,ValueError,RuntimeError) as exc:
        result=dict(completed=False,success=False,valid=False,error=str(exc))
    print(json.dumps(result,indent=2))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+'\n')
    return 2 if not result['completed'] else 0 if result['success'] and result['valid'] else 1

if __name__=='__main__':raise SystemExit(main())
