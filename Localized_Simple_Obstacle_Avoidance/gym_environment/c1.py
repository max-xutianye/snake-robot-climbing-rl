"""Historical C1: frozen actor + nonlearned causal gain scheduling.

Scheduler: joint_causal_residual_scheduling_study/SCRIPTS/scheduler.py.
Application order: joint_track_a_curriculum_multicritic_study/SCRIPTS/policy.py.
AI-assisted isolated packaging; no simplified detector or learned scheduler.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from neural_network.networks import load_actor

DETECTOR=Path(__file__).with_name('c1_detector.json')
DETECTOR_SHA256='efff2d9fbd3f83fcca150a24874e3349d746fc15f0256ce88348d68e0aa1a9dc'

class Scheduler:
    def __init__(self,model):
        self.model=model
        self.reset()

    def reset(self):
        self.gain=.75
        self.last={}

    def step(self,history,clock_s):
        h=np.asarray(history)
        if h.shape!=(20,99) or not np.isfinite(h).all():raise ValueError('20x99 finite raw causal history required')
        end=len(h)-2
        window=h[end-5:end]
        score=float(np.sqrt(np.mean(window[:,6:10]**2,axis=1)).mean())
        phase=float(np.mod(np.arctan2(h[end-1,93],h[end-1,94]),2*np.pi))
        centers=np.array(self.model['centers']);v=np.array(self.model['thresholds'])
        threshold=float(np.interp(phase,np.r_[centers[-1]-2*np.pi,centers,centers[0]+2*np.pi],np.r_[v[-1],v,v[0]]))
        trigger=clock_s>=2 and score>threshold
        target=.5 if trigger else .75
        self.gain+=float(np.clip(target-self.gain,-.05,.05))
        self.last=dict(score_rad=score,threshold_rad=threshold,trigger=bool(trigger),executed_gain=self.gain)
        return np.full(9,self.gain)

class C1:
    def __init__(self,checkpoint=None):
        if hashlib.sha256(DETECTOR.read_bytes()).hexdigest()!=DETECTOR_SHA256:raise ValueError('Frozen detector mismatch')
        self.actor,self.norm=load_actor(checkpoint)
        self.scheduler=Scheduler(json.loads(DETECTOR.read_text()))

    def reset(self):self.scheduler.reset()

    def act(self,raw99,t):
        self.scheduler.step(raw99,t)
        with torch.no_grad():
            raw=self.actor.sample(torch.as_tensor(self.norm.transform(raw99)[None]),True)['residual'][0].numpy()
        # Preserve float32 wrapper then float64 environment .75 multiplication.
        # Returning raw*gain directly changes historical rounding/order.
        return raw*(self.scheduler.gain/.75)
