"""Actual historical scalar twin-Q SAC update, replay and learner checkpoints.

New runs use the provided BC initialization or an explicitly selected SAC actor,
with fresh critics, optimizers and replay. Full learner checkpoints can resume.
The original normalized-tanh log_prob / physical target-entropy convention stays.
"""
import copy
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from neural_network.networks import Q,Normalizer,JOINTS,load_actor,load_bc_actor,read_checkpoint
from gym_environment.environment import SETTINGS

def soft_update(target,source,tau):
    with torch.no_grad():
        for tp,sp in zip(target.parameters(),source.parameters()):tp.mul_(1-float(tau)).add_(sp,alpha=float(tau))

class Replay:
 def __init__(self,n,k):self.n=n;self.k=k;self.i=0;self.size=0;self.o=np.empty((n,20,99),np.float32);self.no=np.empty_like(self.o);self.a=np.empty((n,k),np.float32);self.r=np.empty(n,np.float32);self.d=np.empty(n,np.float32)
 def add(self,o,a,r,no,d):i=self.i;self.o[i]=o;self.no[i]=no;self.a[i]=a;self.r[i]=r;self.d[i]=d;self.i=(i+1)%self.n;self.size=min(self.size+1,self.n)
 def sample(self,n,rng):j=rng.integers(self.size,size=n);return self.o[j],self.a[j],self.r[j],self.no[j],self.d[j]
 def state(self):return self.__dict__


class SAC:
    def __init__(self,seed=9721,replay_size=None,init_bc=None,init_checkpoint=None):
        if init_bc is not None and init_checkpoint is not None:
            raise ValueError('Select BC initialization or SAC actor initialization, not both')
        torch.set_num_threads(1)
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        self.rng=np.random.default_rng(seed)
        self.config=dict(sac=dict(SETTINGS['sac']),reward=dict(SETTINGS['reward']))
        self.s=self.config['sac'];s=self.s
        self.actor,self.norm=load_actor(init_checkpoint) if init_checkpoint is not None else load_bc_actor(init_bc)
        self.initialization=dict(self.actor.checkpoint_info,mode='sac_actor' if init_checkpoint is not None else 'pretrained_bc')
        self.actor.train()
        self.q1,self.q2=Q(9),Q(9)
        self.t1,self.t2=copy.deepcopy(self.q1),copy.deepcopy(self.q2)
        for q in (self.t1,self.t2):q.requires_grad_(False)
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=s['actor_lr'])
        self.o1=torch.optim.Adam(self.q1.parameters(),lr=s['critic_lr'])
        self.o2=torch.optim.Adam(self.q2.parameters(),lr=s['critic_lr'])
        self.la=torch.tensor(math.log(s['initial_alpha']),requires_grad=True)
        self.alo=torch.optim.Adam([self.la],lr=s['alpha_lr'])
        self.replay=Replay(replay_size or s['replay_size'],9)
        self.updates=0;self.decisions=0;self.episodes=0

    def update(self,batch_size=None):
        # Same target, twin MSE, actor/temperature objectives, gradient clips and
        # Polyak update order as the source; raw physical actions enter Q(u/.03).
        s=self.s
        bo,ba,br,bno,bd=self.replay.sample(batch_size or s['batch_size'],self.rng)
        x=torch.as_tensor(self.norm.transform(bo),dtype=torch.float32)
        nx=torch.as_tensor(self.norm.transform(bno),dtype=torch.float32)
        aa=torch.as_tensor(ba);rr=torch.as_tensor(br);mask=1-torch.as_tensor(bd)
        alpha=self.la.exp().detach()
        with torch.no_grad():
            ns=self.actor.sample(nx)
            target=rr+s['gamma']*mask*(torch.minimum(self.t1(nx,ns['residual']),self.t2(nx,ns['residual']))-alpha*ns['log_prob'])
        qm=[]
        for q,opt in ((self.q1,self.o1),(self.q2,self.o2)):
            val=q(x,aa);loss=nn.functional.mse_loss(val,target)
            opt.zero_grad();loss.backward()
            g=nn.utils.clip_grad_norm_(q.parameters(),s['max_grad_norm']);opt.step()
            qm.append((float(loss.detach()),float(g)))
        for q in (self.q1,self.q2):q.requires_grad_(False)
        ps=self.actor.sample(x)
        al=(alpha*ps['log_prob']-torch.minimum(self.q1(x,ps['residual']),self.q2(x,ps['residual']))).mean()
        self.ao.zero_grad();al.backward()
        ag=nn.utils.clip_grad_norm_(self.actor.parameters(),s['max_grad_norm']);self.ao.step()
        for q in (self.q1,self.q2):q.requires_grad_(True)
        alph=-(self.la*(ps['log_prob'].detach()+s['target_entropy'])).mean()
        self.alo.zero_grad();alph.backward();self.alo.step()
        soft_update(self.t1,self.q1,s['tau']);soft_update(self.t2,self.q2,s['tau'])
        self.updates+=1
        result=dict(q1_loss=qm[0][0],q2_loss=qm[1][0],actor_loss=float(al.detach()),
                    alpha_loss=float(alph.detach()),actor_grad=float(ag),alpha=float(self.la.exp().detach()))
        if not all(np.isfinite(list(result.values()))):raise FloatingPointError(result)
        self.check_finite()
        return result

    def check_finite(self):
        if not torch.isfinite(self.la).all() or not all(
                torch.isfinite(p).all() for net in (self.actor,self.q1,self.q2,self.t1,self.t2) for p in net.parameters()):
            raise FloatingPointError('Nonfinite SAC parameters')

    def save(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError('Never overwrite a checkpoint: '+str(path))
        payload=dict(actor=self.actor.state_dict(),normalizer=self.norm.state,schema=[20,99],
                     active_joints_zero_based=JOINTS,config=self.config,initialization=self.initialization,
                     q1=self.q1.state_dict(),q2=self.q2.state_dict(),target_q1=self.t1.state_dict(),target_q2=self.t2.state_dict(),
                     actor_optimizer=self.ao.state_dict(),q1_optimizer=self.o1.state_dict(),q2_optimizer=self.o2.state_dict(),
                     log_alpha=self.la.detach(),alpha_optimizer=self.alo.state_dict(),replay=self.replay.state(),
                     updates=self.updates,decisions=self.decisions,episodes=self.episodes,
                     numpy_generator=self.rng.bit_generator.state,numpy_rng=np.random.get_state(),
                     python_rng=random.getstate(),torch_rng=torch.get_rng_state(),
                     resume_scope='Full learner state; physical episodes restart at reset. No mid-episode physics resume.')
        temp=path.with_suffix('.tmp')
        torch.save(payload,temp);temp.replace(path)

    def load(self,path):
        p,source=read_checkpoint(path)
        required=('schema','active_joints_zero_based','normalizer','config','actor','q1','q2','target_q1','target_q2',
                  'actor_optimizer','q1_optimizer','q2_optimizer','alpha_optimizer','log_alpha','replay',
                  'updates','decisions','episodes','numpy_generator','numpy_rng','python_rng','torch_rng')
        missing=[key for key in required if key not in p]
        if missing:raise ValueError(f"Resume requires a full learner checkpoint, missing {missing}: {source['path']}; use --init-checkpoint for actor-only continuation")
        if p['schema']!=[20,99] or p['active_joints_zero_based']!=JOINTS:
            raise ValueError(f"Incompatible resume schema/joint mapping: {source['path']}")
        if p['config']!=self.config:raise ValueError(f"Resume SAC/reward settings differ from this trainer: {source['path']}")
        norm=Normalizer(p['normalizer'])
        for net,key in [(self.actor,'actor'),(self.q1,'q1'),(self.q2,'q2'),(self.t1,'target_q1'),(self.t2,'target_q2')]:
            net.load_state_dict(p[key],strict=True)
        for opt,key in [(self.ao,'actor_optimizer'),(self.o1,'q1_optimizer'),(self.o2,'q2_optimizer'),(self.alo,'alpha_optimizer')]:
            opt.load_state_dict(p[key])
        with torch.no_grad():self.la.copy_(p['log_alpha'])
        self.norm=norm;self.config=p['config'];self.s=self.config['sac']
        self.initialization=p.get('initialization',dict(source,mode='previous_learner'))
        self.replay.__dict__.update(p['replay'])
        self.updates=p['updates'];self.decisions=p['decisions'];self.episodes=p['episodes']
        self.rng.bit_generator.state=p['numpy_generator'];np.random.set_state(p['numpy_rng'])
        random.setstate(p['python_rng']);torch.set_rng_state(p['torch_rng'])
        self.check_finite()
