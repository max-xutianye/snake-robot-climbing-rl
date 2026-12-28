"""SAC training from provided BC initialization, actor continuation or learner resume."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from gym_environment import SnakeClimbEnv
from gym_environment.environment import SETTINGS
from .sac import SAC


def smoke():
    with tempfile.TemporaryDirectory(prefix='me5418_sac_smoke_') as td:
        learner=SAC(seed=9721,replay_size=16)
        rng=np.random.default_rng(43)
        for i in range(16):
            x=rng.normal(0,.01,(20,99)).astype(np.float32)
            x[:,93]=0.;x[:,94]=1.;x[:,95:99]=[.68,.095,.68,.095]
            learner.replay.add(x,rng.uniform(-.03,.03,9).astype(np.float32),.1,x,float(i%4==0))
        before={k:v.clone() for k,v in learner.actor.state_dict().items()}
        losses=learner.update(batch_size=8)
        changed=any(not torch.equal(v,learner.actor.state_dict()[k]) for k,v in before.items())
        assert changed and all(np.isfinite(list(losses.values())))
        path=Path(td)/'synthetic_learner.pt';learner.save(path)
        expected=learner.update(batch_size=8)
        weights=copy.deepcopy(learner.actor.state_dict())
        other=SAC(seed=7,replay_size=16);other.load(path)
        actual=other.update(batch_size=8)
        assert expected==actual and all(torch.equal(v,other.actor.state_dict()[k]) for k,v in weights.items())
        result=dict(passed=True,synthetic_optimizer_updates=3,physics_steps=0,losses=losses,
                    actor_weights_updated=True,checkpoint_save_load=True,next_update_exact_after_restore=True,
                    temporary_files_removed_on_exit=True,scientific_training=False)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke-test',action='store_true')
    p.add_argument('--steps',type=int,default=10000,help='Total learner decisions, including resumed decisions')
    p.add_argument('--seed',type=int,default=9721)
    p.add_argument('--output',type=Path,default=Path('training_output'),help='Must be a new directory')
    start=p.add_mutually_exclusive_group()
    start.add_argument('--init-bc',type=Path,help='Joint BC export; defaults to checkpoints/joint_bc_inference.pt')
    start.add_argument('--init-checkpoint',type=Path,help='SAC actor/normalizer with NEW critics, optimizers and replay')
    start.add_argument('--resume',type=Path,help='Full learner/replay/RNG restore; physical episode resets')
    a=p.parse_args()
    if a.smoke_test:print(json.dumps(smoke(),indent=2));return
    if a.steps<1:p.error('--steps must be positive')
    if a.output.exists():p.error('Refuse existing output directory')
    try:
        learner=SAC(a.seed,init_bc=a.init_bc,init_checkpoint=a.resume or a.init_checkpoint)
        if a.resume:learner.load(a.resume)
    except (OSError,ValueError,RuntimeError,KeyError) as exc:p.error(str(exc))
    if a.steps<=learner.decisions:p.error('--steps must exceed the checkpoint decision count')
    a.output.mkdir(parents=True)
    before={k:v.clone() for k,v in learner.actor.state_dict().items()}
    start_decisions=learner.decisions;start_updates=learner.updates
    run=dict(initialization=learner.initialization,resume=str(a.resume.resolve()) if a.resume else None,
             seed=a.seed,seed_note='Resume restores checkpoint RNG; --seed only controls new runs',
             target_decisions=a.steps,start_decisions=start_decisions,start_updates=start_updates)
    (a.output/'run.json').write_text(json.dumps(run,indent=2)+'\n')
    print(json.dumps(run,indent=2),flush=True)
    env=None;last={};physics_steps=0
    try:
        while learner.decisions<a.steps:
            if env is None:
                scenes=SETTINGS['training'];s=scenes[int(learner.rng.integers(len(scenes)))]
                env=SnakeClimbEnv(s);obs,_=env.reset(seed=5418)
            with torch.no_grad():u=learner.actor.sample(torch.as_tensor(learner.norm.transform(obs)[None]))['residual'][0].numpy()
            no,reward,term,trunc,info=env.step(u)
            physics_steps+=50
            learner.replay.add(obs,u,reward,no,float(term));obs=no;learner.decisions+=1
            if learner.decisions>=learner.s['learning_starts']:last=learner.update()
            if term or trunc:
                learner.episodes+=1
                with (a.output/'episodes.jsonl').open('a') as f:
                    f.write(json.dumps(dict(decisions=learner.decisions,**env.metrics()))+'\n')
                env.close();env=None
            if learner.decisions%1000==0:print(learner.decisions,learner.updates,learner.episodes,last,flush=True)
        learner.check_finite()
        change=sum(float((v-before[k]).square().sum()) for k,v in learner.actor.state_dict().items())
        checkpoint=a.output/f'learner_{learner.decisions:07d}.pt'
        learner.save(checkpoint)
        (a.output/'completion.json').write_text(json.dumps(dict(decisions=learner.decisions,updates=learner.updates,
            episodes=learner.episodes,last=last,decisions_this_run=learner.decisions-start_decisions,
            updates_this_run=learner.updates-start_updates,physics_steps_this_run=physics_steps,
            actor_squared_change_this_run=change,parameters_finite=True,checkpoint=str(checkpoint.resolve())),indent=2)+'\n')
        print((a.output/'completion.json').read_text(),flush=True)
    finally:
        if env:env.close()

if __name__=='__main__':main()
