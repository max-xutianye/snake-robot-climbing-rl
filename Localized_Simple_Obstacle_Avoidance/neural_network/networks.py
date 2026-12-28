"""Actual historical 99-channel 9D SAC actor and scalar twin-Q architecture."""
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
FEATURE_COUNT=99
HISTORY_LENGTH=20
JOINTS=[6,7,8,9,17,18,19,20,21]
CHECKPOINT=Path(__file__).resolve().parents[1]/'checkpoints/actor_0005000.pt'
CHECKPOINT_SHA256='252618b65e88a5eab21dee264a518695f3a6640d4e026fa9d3b55368956e3e3a'
BC_CHECKPOINT=CHECKPOINT.with_name('joint_bc_inference.pt')
BC_SHA256='db2703ac61f355baec65102f52160936e0e6172bc437550c241b30d7d7f99d8d'
class TemporalEncoder(nn.Module):
    """The existing Student temporal-CNN architecture through its 64-D latent."""

    def __init__(self, feature_count=FEATURE_COUNT, history_length=HISTORY_LENGTH):
        super().__init__()
        self.feature_count = int(feature_count)
        self.history_length = int(history_length)
        self.convolution = nn.Sequential(
            nn.Conv1d(self.feature_count, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())

    def forward(self, history):
        if history.ndim != 3 or tuple(history.shape[1:]) != (self.history_length, self.feature_count):
            raise ValueError(f"expected [B,{self.history_length},{self.feature_count}], got {tuple(history.shape)}")
        return self.mlp(self.convolution(history.transpose(1, 2)))

class Actor(nn.Module):
 def __init__(self,joints):
  super().__init__();self.joints=list(joints);self.k=len(joints);self.encoder=TemporalEncoder(99,20);self.mean_head=nn.Linear(64,self.k);self.log_std=nn.Parameter(torch.full((self.k,),math.log(.03)));self.bound=.03
 def forward(self,x):return self.mean_head(self.encoder(x)),self.log_std.clamp(-7,-2.3).expand(len(x),-1)
 def sample(self,x,deterministic=False):
  mean,ls=self(x);n=Normal(mean,ls.exp());z=mean if deterministic else n.rsample();a=torch.tanh(z);corr=2*(math.log(2)-z-nn.functional.softplus(-2*z));lp=(n.log_prob(z)-corr).sum(-1);return dict(residual=a*self.bound,normalized_action=a,log_prob=lp,mean=mean,log_std=ls)

class Q(nn.Module):
 def __init__(self,k):super().__init__();self.encoder=TemporalEncoder(99,20);self.head=nn.Sequential(nn.Linear(64+k,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1))
 def forward(self,x,u):return self.head(torch.cat([self.encoder(x),u/.03],-1)).squeeze(-1)

class Normalizer:
    def __init__(self,state):
        try:
            if (state['kind']!='error_centric_hybrid_v1' or state['count']<=0
                    or state['q_error_scale_rad']!=.03 or state['qdot_error_scale_rad_s']!=.6
                    or state['torque_utilization_scale']!=1. or state['phase_features_unnormalized'] is not True
                    or not np.isfinite(state['clip']) or state['clip']<=0):
                raise ValueError('unsupported observation normalization')
            for key in ('mean','m2'):
                v=np.asarray(state[key])
                if v.shape!=(18,) or not np.isfinite(v).all():raise ValueError('invalid IMU '+key)
            if not np.isfinite(state['count']) or (np.asarray(state['m2'])<0).any():
                raise ValueError('invalid normalizer statistics')
        except (KeyError,TypeError) as exc:
            raise ValueError('incomplete 99-channel frozen normalizer') from exc
        self.state=state
    def transform(self,x):
        s=self.state;y=np.asarray(x,np.float32).copy();clip=s['clip']
        y[...,:25]=np.clip(y[...,:25]/s['q_error_scale_rad'],-clip,clip)
        y[...,25:50]=np.clip(y[...,25:50]/s['qdot_error_scale_rad_s'],-clip,clip)
        y[...,50:75]=np.clip(y[...,50:75],-1,1)
        scale=np.sqrt(np.asarray(s['m2'])/s['count']);scale[scale<1e-8]=1
        y[...,75:93]=np.clip((y[...,75:93]-np.asarray(s['mean']))/scale,-clip,clip)
        center=np.array([.68,.095]);size=np.array([.02,.01])
        y[...,95:97]=(y[...,95:97]-center)/size;y[...,97:99]=(y[...,97:99]-center)/size
        return y

def read_checkpoint(path):
    """Read a trusted local checkpoint; never substitute another model."""
    path=Path(path).expanduser().resolve()
    if not path.is_file():raise FileNotFoundError(f'Checkpoint not found: {path}')
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    expected={CHECKPOINT.resolve():CHECKPOINT_SHA256,BC_CHECKPOINT.resolve():BC_SHA256}.get(path)
    if expected and digest!=expected:raise ValueError(f'Packaged checkpoint identity mismatch: {path}')
    try:
        payload=torch.load(path,map_location='cpu',weights_only=False)
    except Exception as exc:
        raise ValueError(f'Cannot load checkpoint {path}: {exc}') from exc
    if not isinstance(payload,dict):raise ValueError(f'Checkpoint must contain a dictionary: {path}')
    return payload,dict(path=str(path),sha256=digest)

def load_actor(checkpoint=None):
    """Load the supplied actor or an explicitly selected compatible SAC checkpoint."""
    payload,source=read_checkpoint(CHECKPOINT if checkpoint is None else checkpoint)
    try:
        if payload['schema']!=[20,99] or payload['active_joints_zero_based']!=JOINTS:
            raise ValueError('expected schema [20,99] and joints '+str(JOINTS))
        actor=Actor(JOINTS)
        actor.load_state_dict(payload['actor'],strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):raise ValueError('nonfinite actor parameters')
        norm=Normalizer(payload['normalizer'])
    except (KeyError,TypeError,ValueError,RuntimeError) as exc:
        raise ValueError(f"Incompatible SAC checkpoint {source['path']}: {exc}") from exc
    actor.checkpoint_info=source
    actor.eval()
    return actor,norm

def load_bc_actor(checkpoint=None):
    """Transfer the provided Joint BC encoder/head rows, with fresh SAC exploration.

    Adapted from joint_localized_rl_study/SCRIPTS/networks.py:create.
    BC log_std is deliberately not transferred: Actor starts at log(.03).
    """
    payload,source=read_checkpoint(BC_CHECKPOINT if checkpoint is None else checkpoint)
    try:
        meta=payload['metadata']
        if (meta['observation_shape']!=[20,99] or meta['action_shape']!=[25]
                or meta['residual_bound_rad']!=.03):raise ValueError('expected 20x99 history, 25 BC outputs and .03 rad bound')
        bc=Actor(range(25))
        bc.load_state_dict(payload['actor'],strict=True)
        if not all(torch.isfinite(p).all() for p in bc.parameters()):raise ValueError('nonfinite BC parameters')
        norm=Normalizer(payload['normalizer'])
        actor=Actor(JOINTS)
        actor.encoder.load_state_dict(bc.encoder.state_dict(),strict=True)
        with torch.no_grad():
            actor.mean_head.weight.copy_(bc.mean_head.weight[JOINTS])
            actor.mean_head.bias.copy_(bc.mean_head.bias[JOINTS])
    except (KeyError,TypeError,ValueError,RuntimeError) as exc:
        raise ValueError(f"Incompatible Joint BC initialization {source['path']}: {exc}") from exc
    actor.checkpoint_info=dict(source,mode='pretrained_bc',log_std_initialization='log(0.03), not transferred from BC')
    return actor,norm

