"""Single Gym task: original fixed-nominal 9D refinement environment.

The historical motor/measurement/reward bodies are consolidated without global
controller loading, temporary monkey-patches, extra observation wrappers or logs.
This is the earlier +1.3m task, not the later passage/recovery evaluation contract.
"""
from collections import deque
import hashlib
import json
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from .controller import GaitConfig,SmoothGlobalController
from .safety import execute_scaled_residual_command
from .scene import scene_xml
from .sensors import HistoryBuffer,build_error_frame

SETTINGS=json.loads(Path(__file__).with_name('settings.json').read_text())
ACTIVE=np.array([6,7,8,9,17,18,19,20,21],int)


class SnakeClimbEnv(gym.Env):
    """Physical action: nine radians in ±.03; raw observation: 20×99 float32."""
    metadata={'render_modes':[]}

    def __init__(self,scenario=None):
        super().__init__()
        self.scenario=dict(scenario or SETTINGS['example'])
        self.model=mujoco.MjModel.from_xml_string(scene_xml(self.scenario))
        self.data=mujoco.MjData(self.model)
        cfg=GaitConfig(initial_A=.68,initial_phi=.095,A_step=.02,phi_step=.01,
                       A_bounds=(.66,.70),phi_bounds=(.085,.105),angular_frequency=-1.4,
                       omega_step=.2,omega_bounds=(-1.4,-.8),phase_offset=float(self.scenario['phase']))
        self.controller=SmoothGlobalController(cfg)
        self.force_limits=np.max(np.abs(self.model.actuator_forcerange[:25]),axis=1)
        self.low=np.full(25,-SETTINGS['joint_limit_rad']);self.high=np.full(25,SETTINGS['joint_limit_rad'])
        self.history=HistoryBuffer(20,95)
        self.action_space=spaces.Box(-.03,.03,shape=(9,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(20,99),dtype=np.float32)
        self._done=True
        if self.model.nu!=25 or self.model.opt.timestep!=.001 or not np.array_equal(self.force_limits,np.full(25,9.)):
            raise ValueError('Robot physical limits do not match historical environment')

    def _height(self):
        return float(np.asarray(self.data.subtree_com)[1,2])

    def _finite(self):
        values=(self.data.qpos,self.data.qvel,self.data.ctrl,self.data.actuator_force,self.data.subtree_com)
        return bool(np.isfinite(self.data.time) and all(np.isfinite(np.asarray(v)).all() for v in values))

    def _observation(self):
        hist=self.history.append(build_error_frame(self))
        self.pars.append(np.array([self.controller.gait.amplitude,self.controller.gait.phase_difference]))
        self.goals.append(self.controller.goal.copy())
        return np.concatenate([hist,np.asarray(self.pars),np.asarray(self.goals)],axis=1).astype(np.float32)

    def reset(self,*,seed=None,options=None):
        if options:raise ValueError('Select scenario at construction, not by mutating a compiled model')
        super().reset(seed=seed)
        # Same constant friction and fitted keyframe reset as SnakeClimbEnv.
        values=self.np_random.uniform(self.scenario['friction'],self.scenario['friction'],size=3)
        for i,value in enumerate(values,1):self.model.geom_friction[self.model.geom(f'cylinder_band_{i}').id,0]=value
        key=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_KEY,'helix_initial')
        if key>=0:mujoco.mj_resetDataKeyframe(self.model,self.data,key)
        else:mujoco.mj_resetData(self.model,self.data)
        mujoco.mj_forward(self.model,self.data);self.controller.reset(self.data)
        shift=float(np.random.default_rng(self.scenario['seed']).uniform(-self.scenario['jitter'],self.scenario['jitter']))
        if shift:
            self.data.qpos[2]+=shift;mujoco.mj_forward(self.model,self.data)
        self.initial=self._height();self.height_peak=self.initial;self.drawdown=0.
        self.previous_command=self.data.ctrl[:25].copy()
        self.initial_hash=hashlib.sha256(np.r_[self.data.qpos,self.data.qvel,self.data.ctrl].tobytes()).hexdigest()
        self._previous_nominal=None;self.last_error_frame=None;self.history.reset()
        self.pars=deque([np.array([.68,.095]) for _ in range(20)],maxlen=20)
        self.goals=deque([np.array([.68,.095]) for _ in range(20)],maxlen=20)
        self.work=np.zeros(25);self.high_count=np.zeros(25,dtype=np.int64);self.peak=np.zeros(25)
        self.samples=0;self.outer_steps=0;self.max_pen=0.;self.max_joint=0.;self.max_rate=0.
        self.previous_action=np.zeros(9);self.valid=True;self.success=False;self._done=False
        self._obs=self._observation()
        return self._obs.copy(),dict(physical_validity=True,initial_state_sha256=self.initial_hash)

    def _physics(self):
        mujoco.mj_step(self.model,self.data)
        d=self.data;t=d.actuator_force[:25].copy();v=d.qvel[6:31].copy()
        self.work+=np.abs(t*v)*.001;self.high_count+=(np.abs(t)>8.1)
        self.peak=np.maximum(self.peak,np.abs(t));self.samples+=1
        self.max_joint=max(self.max_joint,float(np.maximum(abs(d.qpos[7:32])-1.04719755,0).max()))
        if d.ncon:self.max_pen=max(self.max_pen,max(0.,-float(np.min(d.contact.dist))))
        h=self._height();self.height_peak=max(self.height_peak,h);self.drawdown=max(self.drawdown,self.height_peak-h)

    def step(self,action):
        if self._done:raise gym.error.ResetNeeded('Call reset() before stepping')
        u=np.asarray(action,np.float32)
        if u.shape!=(9,) or not np.isfinite(u).all() or abs(u).max()>.0300001:
            raise ValueError('Nine finite physical residuals bounded by .03 rad required')
        full=np.zeros(25,np.float32);full[ACTIVE]=u
        residual=np.clip(np.asarray(full,float),-.03,.03)
        h0=self._height();w0=float(self.work.sum())
        for _ in range(50):
            nominal=self.controller.write_control(self.data)
            command=execute_scaled_residual_command(residual,nominal,self.previous_command,self.low,self.high,
                                                     SETTINGS['command_rate_limit_rad'])
            self.data.ctrl[:25]=command['executed_rate_limited_target']
            self.max_rate=max(self.max_rate,float(np.abs(self.data.ctrl[:25]-self.previous_command).max()))
            self._physics();self.previous_command=self.data.ctrl[:25].copy()
        self.outer_steps+=1;height=self._height();finite=self._finite()
        success=bool(finite and height>=self.initial+1.3)
        failure=bool(not finite or height<=self.initial-.1)
        terminated=success or failure;truncated=self.outer_steps>=1200
        self._obs=self._observation()
        if not finite or any(w.number for w in self.data.warning):
            raise FloatingPointError('Invalid historical physics: nonfinite state or MuJoCo warning')
        self.valid=bool(self.max_pen<.003 and self.max_joint<=.01 and self.peak.max()<=9.000001
                        and self.max_rate<=.1000001 and not any(w.number for w in self.data.warning))
        if not self.valid:terminated=True;truncated=False;success=False;failure=True
        self.success=bool(success and self.valid);self._done=bool(terminated or truncated)
        # Original refinement scalar reward, not the later four-head objective.
        c=SETTINGS['reward']
        components=dict(progress=c['progress_per_m']*(height-h0),
                        effort=-c['effort_per_j']*(float(self.work.sum())-w0),time=-c['time_per_s']*.05,
                        action=-c['action_coefficient']*float(np.mean((u/.03)**2)),
                        smooth=-c['smooth_coefficient']*float(np.mean(((u-self.previous_action)/.03)**2)),
                        terminal=c['success_bonus'] if terminated and success else -c['failure_penalty'] if terminated else 0.)
        self.previous_action=u.copy()
        info=dict(self.metrics(),failure=failure,reward_components=components)
        return self._obs.copy(),float(sum(components.values())),bool(terminated),bool(truncated),info

    def metrics(self):
        return dict(success=bool(self.success and self.valid),valid=bool(self.valid),completion_time_s=float(self.data.time),
                    mechanical_work_j=float(self.work.sum()),high_torque_joint_s=float(self.high_count.sum()*.001),
                    high_torque_fraction=float(self.high_count.sum()/max(1,25*self.samples)),
                    peak_torque_nm=float(self.peak.max()),max_penetration_m=self.max_pen,joint_limit_excess_rad=self.max_joint,
                    max_command_increment_rad=self.max_rate,max_com_drawdown_m=self.drawdown,
                    height_gain_m=self._height()-self.initial,physics_steps=self.samples,control_decisions=self.outer_steps,
                    initial_state_sha256=self.initial_hash)

    def close(self):
        """No renderer, file handles or asynchronous worker are created."""
        self._done=True
