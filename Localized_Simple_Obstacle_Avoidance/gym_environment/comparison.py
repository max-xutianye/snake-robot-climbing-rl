"""Frozen video task certificate, separate from the historical trainer task.

Adapted from joint_track_a_curriculum_multicritic_study/ENVIRONMENT/environment.py.
AI-assisted extraction: reuse packaged model/gait/sensors/safety; remove research
wrappers, geometry-file cache and ledger hooks. No physical rule retuning.
"""
from collections import deque
import hashlib
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from gymnasium import spaces
from .environment import SnakeClimbEnv,SETTINGS,ACTIVE
from .scene import scene_xml
from .sensors import build_error_frame
from .safety import execute_scaled_residual_command
from .controller import NOMINALS
BODY_NAMES=['head']+[f'module_{i}' for i in range(1,25)]+['end']
DT=.001
HORIZON=60.
GOAL=1.3
DEFAULT_REWARD=dict(progress_per_m=800.,success_bonus=100.,failure_penalty=100.,
                    time_per_s=.12,work_per_j=.001,torque_per_joint_s=.04)

def scene_spec(scenario):
    """Canonical supported ellipsoid family; height denotes radial protrusion."""
    s = dict(scenario)
    h = float(s.get('height_mm', s.get('height', 40.0)))
    if s.get('shape') == 'control':
        h = 0.0
    if not 0 <= h <= 80:
        raise ValueError('Phase 1 supports rounded heights 0..80 mm only')
    shape = s.get('shape', 'rounded' if h else 'control')
    if shape not in ('rounded', 'control'):
        raise ValueError('Only the historical rounded family and controls allowed')
    return dict(height_mm=h, phase=float(s.get('phase', 0.0)), angle_deg=float(s.get('angle_deg', s.get('angle', 0.0))), z_center_m=float(s.get('z_center_m', s.get('z', 0.75))), width_mm=float(s.get('width_mm', s.get('width', 55.0))), axial_mm=float(s.get('axial_mm', s.get('axial', 75.0))), friction=float(s.get('friction', 0.8)), seed=int(s.get('seed', 5418)), jitter=float(s.get('jitter', 0.0)))

def reward_components(raw, success, failure, config=None):
    c = dict(DEFAULT_REWARD, **config or {})
    task = c['progress_per_m'] * raw['progress_m']
    task += c['success_bonus'] if success else -c['failure_penalty'] if failure else 0.0
    return np.array([task, -c['time_per_s'] * raw['elapsed_s'], -c['work_per_j'] * raw['work_j'], -c['torque_per_joint_s'] * raw['high_torque_joint_s']], np.float32)

class DemonstrationEnv(SnakeClimbEnv):
    def __init__(self,scenario,nominal='F0'):
        if nominal not in NOMINALS:raise ValueError(nominal)
        super().__init__(scenario)
        self.joint_high=self.high.copy()
        self.spec=scene_spec(scenario)
        self.nominal=nominal
        self.reward_config=dict(DEFAULT_REWARD)
        self.budget_callback=None
        self.residual_scale=.75
        self.keep_trace=False
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(20,100),dtype=np.float32)
        self.robot_geoms=np.array([self.model.geom(f'{n}_collision').id for n in BODY_NAMES])
        self.bodymap={self.model.body(n).id:i for i,n in enumerate(BODY_NAMES)}
        self.support_ids={i for i in range(self.model.ngeom) if (self.model.geom(i).name or '').startswith('cylinder_band_')}
        self.obstacle_id=self.model.geom('feasibility_obstacle').id
        self.probe=mujoco.MjData(self.model)
        # Relocation changes file paths, not physical geometry.
        xml=ET.fromstring(scene_xml(scenario))
        xml.find('compiler').set('meshdir','meshes')
        self.geometry_sha256=hashlib.sha256(ET.tostring(xml,encoding='utf-8')).hexdigest()


    def reset(self, *, seed=None, options=None):
        hist,_=super().reset(seed=self.spec['seed'] if seed is None else seed,options=options)
        self._obs99=hist
        self.initial_height = self._height()
        self.initial_state_sha256 = hashlib.sha256(np.r_[self.data.qpos, self.data.qvel, self.data.ctrl].tobytes()).hexdigest()
        self.work = 0.0
        self.high_torque_count = 0
        self.peak = 0.0
        self.physics_steps = 0
        self.control_steps = 0
        self.max_penetration = 0.0
        self.max_joint_excess = 0.0
        self.max_increment = 0.0
        self.max_command = 0.0
        self.height_peak = self.initial_height
        self.drawdown = 0.0
        self.zero_support_run = 0
        self.longest_zero_support = 0
        self.min_support = 26
        self.contact_samples = 0
        self.contact_impulse = 0.0
        self.last_loaded_contact_s = None
        self.first_loaded_support_s = None
        self.startup_max_loaded_support = 0
        self.passage_s = None
        self.passage_run = 0
        self.passage_candidate_s = None
        self.recovery_s = None
        self.recovery_run = 0
        self.recovery_candidate_s = None
        self.vertical_window = deque(maxlen=200)
        self.recovery_heights = deque(maxlen=500)
        self.valid = True
        self.invalid_reason = ''
        self._done = False
        self.trace = []
        self.last_raw_action = np.zeros(9)
        self.last_residual = np.zeros(25)
        self.last_support_count = 0
        self.last_vertical_force = 0.0
        self.last_min_lower = 0.0
        reset_geometry = self.geometry_audit()
        if not reset_geometry['valid']:
            self.valid = False
            self.invalid_reason = 'invalid_reset'
            self._done = True
            raise ValueError(f'invalid reset: {reset_geometry}')
        self.last_info = dict(success=False, failure=False, valid=True, reset_geometry=reset_geometry, initial_state_sha256=self.initial_state_sha256, physics_steps=0)
        return (self.observation(), dict(self.last_info))

    def observation99(self):
        x = self._obs99.copy()
        x[-1, 97:99] = self.controller.goal
        return x

    def observation(self):
        clock = np.full((20, 1), max(0.0, (HORIZON - float(self.data.time)) / HORIZON), np.float32)
        return np.concatenate([self.observation99(), clock], axis=1)

    def geometry_audit(self):
        m, d = (self.model, self.data)
        mujoco.mj_kinematics(m, d)
        clear = min((float(mujoco.mj_geomDistance(m, d, g, self.obstacle_id, 10.0, np.zeros(6))) for g in self.robot_geoms))
        pen = max([0.0] + [-float(c.dist) for c in d.contact[:d.ncon]])
        contact_support = sum((int(c.geom1) in self.support_ids or int(c.geom2) in self.support_ids for c in d.contact[:d.ncon]))
        support_gaps = [min((float(mujoco.mj_geomDistance(m, d, int(g), int(p), 1.0, np.zeros(6))) for p in self.support_ids)) for g in self.robot_geoms]
        s = self.spec
        h = s['height_mm'] / 1000
        half = np.array([(h + 0.0005) / 2, s['width_mm'] / 2000, s['axial_mm'] / 2000])
        if h:
            theta = np.linspace(0, 2 * np.pi, 8193)
            xy = np.c_[0.15 + (h - 0.0005) / 2 + half[0] * np.cos(theta), half[1] * np.sin(theta)]
            radial = np.linalg.norm(xy, axis=1)
            angle = np.arctan2(xy[:, 1], xy[:, 0])
            max_radial = float((radial.max() - 0.15) * 1000)
            span = float(np.degrees(np.ptp(angle)))
            error = float(abs(m.geom_size[self.obstacle_id] - half).max())
        else:
            max_radial = 0.0
            span = 0.0
            error = 0.0
        return dict(valid=bool(clear >= 0 and pen < 0.003 and (max(support_gaps) < 0.01) and (error < 1e-09)), initial_clearance_m=clear, initial_penetration_m=pen, initial_support_contact_count=contact_support, initial_pole_gap_min_m=min(support_gaps), initial_pole_gap_max_m=max(support_gaps), startup_support_note='Historical fitted reset has 3.08--6.72mm pole gaps and zero contacts; support is acquired during unchanged 1s startup. Dynamic retention is checked after2s.', radial_protrusion_mm=s['height_mm'], max_cylindrical_protrusion_mm=max_radial, angular_silhouette_deg=span, axial_extent_mm=s['axial_mm'], tangential_extent_mm=s['width_mm'], dimension_error_m=error, xml='packaged in-memory scene', xml_sha256=self.geometry_sha256, dt_s=DT, solver=int(m.opt.solver), integrator=int(m.opt.integrator), iterations=int(m.opt.iterations), tolerance=float(m.opt.tolerance), robot_mass_kg=float(m.body_mass.sum()), friction=m.geom_friction[self.obstacle_id].tolist())

    def _physics(self):
        m, d = (self.model, self.data)
        mujoco.mj_step(self.model,self.data)
        self.physics_steps += 1
        tau = np.asarray(d.actuator_force[:25])
        velocity = np.asarray(d.qvel[6:31])
        self.work += float(np.abs(tau * velocity).sum()) * DT
        self.high_torque_count += int((abs(tau) > 8.1).sum())
        self.peak = max(self.peak, float(abs(tau).max()))
        self.max_joint_excess = max(self.max_joint_excess, float(np.maximum(abs(d.qpos[7:32]) - np.pi / 3, 0).max()))
        normal = np.zeros(26)
        vertical = 0.0
        obstacle_force = 0.0
        pen = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address < 0:
                continue
            a, b = (int(c.geom1), int(c.geom2))
            pen = max(pen, -float(c.dist))
            supporting = a in self.support_ids or b in self.support_ids
            obstacle = a == self.obstacle_id or b == self.obstacle_id
            if not supporting and (not obstacle):
                continue
            other = b if a in self.support_ids or a == self.obstacle_id else a
            j = self.bodymap.get(int(m.geom_bodyid[other]))
            if j is None:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, k, f)
            if supporting:
                normal[j] += max(0.0, float(f[0]))
                vertical += float((c.frame.reshape(3, 3).T @ f[:3])[2]) * (1 if a in self.support_ids else -1)
            if obstacle:
                obstacle_force += max(0.0, float(f[0]))
        self.max_penetration = max(self.max_penetration, pen)
        t = float(d.time)
        height = self._height()
        self.height_peak = max(self.height_peak, height)
        self.drawdown = max(self.drawdown, self.height_peak - height)
        count = int((normal > 0.1).sum())
        self.last_support_count = count
        self.last_vertical_force = vertical
        if count and self.first_loaded_support_s is None:
            self.first_loaded_support_s = t
        if t <= 2:
            self.startup_max_loaded_support = max(self.startup_max_loaded_support, count)
        if t > 2:
            self.min_support = min(self.min_support, count)
            self.zero_support_run = self.zero_support_run + 1 if count < 1 else 0
            self.longest_zero_support = max(self.longest_zero_support, self.zero_support_run)
        self.contact_samples += int(obstacle_force > 0.1)
        self.contact_impulse += obstacle_force * DT
        if obstacle_force > 0.1:
            self.last_loaded_contact_s = t
        self.vertical_window.append(vertical)
        self.probe.qpos[:] = d.qpos
        mujoco.mj_kinematics(m, self.probe)
        gg = self.robot_geoms
        extent = m.geom_size[gg, 0] + m.geom_size[gg, 1] * abs(self.probe.geom_xmat[gg].reshape(-1, 3, 3)[:, 2, 2])
        lower = self.probe.geom_xpos[gg, 2] - extent
        self.last_min_lower = float(lower.min())
        passed = bool((lower > self.spec['z_center_m'] + self.spec['axial_mm'] / 2000 + 0.002).all())
        if self.spec['height_mm'] == 0:
            passed = bool((lower > self.spec['z_center_m'] + self.spec['axial_mm'] / 2000 + 0.002).all())
        if passed:
            if not self.passage_run:
                self.passage_candidate_s = t
            self.passage_run += 1
            if self.passage_run >= 250 and self.passage_s is None:
                self.passage_s = self.passage_candidate_s
        else:
            self.passage_run = 0
            self.passage_candidate_s = None
        recovery_ok = (passed or self.passage_s is not None) and count >= 5 and (len(self.vertical_window) == 200) and (sum(self.vertical_window) / 200 >= 0.65 * float(m.body_mass.sum()) * 9.81)
        if recovery_ok:
            if not self.recovery_run:
                self.recovery_candidate_s = t
            self.recovery_run += 1
            self.recovery_heights.append(height)
            if self.recovery_run == 500 and self.recovery_s is None and (height > self.recovery_heights[0]) and (self.passage_s is not None):
                self.recovery_s = t - 0.499
        else:
            self.recovery_run = 0
            self.recovery_candidate_s = None
            self.recovery_heights.clear()
        finite = self._finite() and np.isfinite(tau).all()
        if not finite or any((w.number for w in d.warning)) or self.max_penetration > 0.003 or (self.max_joint_excess > 0.01) or (self.peak > 9.000001) or (self.max_increment > 0.1000001):
            self.valid = False
            self.invalid_reason = 'nonfinite' if not finite else 'mujoco_warning' if any((w.number for w in d.warning)) else 'penetration' if self.max_penetration > 0.003 else 'physical_limit'

    def step(self, action):
        if self._done:
            raise RuntimeError('reset required before step')
        raw_action = np.asarray(action, np.float64)
        if raw_action.shape != (9,) or not np.isfinite(raw_action).all() or abs(raw_action).max() > 0.0300001:
            raise ValueError('nine finite raw physical residuals bounded by .03 rad required')
        raw_action = np.clip(raw_action, -0.03, 0.03)
        if self.budget_callback is not None:
            self.budget_callback(50)
        self.last_raw_action = raw_action.copy()
        residual = np.zeros(25)
        residual[ACTIVE] = self.residual_scale * raw_action
        self.last_residual = residual
        h0 = self._height()
        w0 = self.work
        high0 = self.high_torque_count
        n0 = self.physics_steps
        for _ in range(50):
            ctrl = self.controller
            ctrl.set_goal(NOMINALS[self.nominal])
            nominal = ctrl.write_control(self.data)
            previous = self.previous_command
            command = execute_scaled_residual_command(residual, nominal, previous, self.low, self.joint_high, float(SETTINGS['command_rate_limit_rad']))
            self.data.ctrl[:25] = command['executed_rate_limited_target']
            self.max_increment = max(self.max_increment, float(abs(self.data.ctrl[:25] - previous).max()))
            self.max_command = max(self.max_command, float(abs(self.data.ctrl[:25]).max()))
            self._physics()
            self.previous_command = self.data.ctrl[:25].copy()
            if not self.valid:
                break
        self.control_steps += 1
        if self.budget_callback is not None:
            self.budget_callback(0, actual=self.physics_steps - n0)
        t = float(self.data.time)
        height = self._height()
        if self.valid:
            hist = self.history.append(build_error_frame(self))
            c = self.controller
            self.pars.append(np.array([c.gait.amplitude, c.gait.phase_difference]))
            self.goals.append(c.goal.copy())
            self._obs99 = np.concatenate([hist, np.asarray(self.pars), np.asarray(self.goals)], axis=1).astype(np.float32)
        climb = bool(self.valid and height >= self.initial_height + GOAL)
        physical_failure = bool(not self.valid or height <= self.initial_height - 0.1)
        timeout = t >= HORIZON - 1e-08
        term = bool(climb or physical_failure or timeout)
        support_ok = self.longest_zero_support * DT <= 0.05 and self.drawdown <= 0.1
        success = bool(climb and self.passage_s is not None and (self.recovery_s is not None) and support_ok)
        failure = bool(term and (not success))
        raw = dict(progress_m=height - h0, elapsed_s=(self.physics_steps - n0) * DT, work_j=self.work - w0, high_torque_joint_s=(self.high_torque_count - high0) * DT)
        components = reward_components(raw, success, failure, self.reward_config)
        info = dict(success=success, climb_success=climb, failure=failure, valid=self.valid, invalid_reason=self.invalid_reason, timeout=timeout, physical_failure=physical_failure, raw_components=raw, reward_components=dict(zip(['r_task', 'r_time', 'r_work', 'r_torque'], map(float, components))), reward_total=float(components.sum()), physics_steps=self.physics_steps, physics_steps_increment=self.physics_steps - n0, support_ok=support_ok, support_count=self.last_support_count, upward_support_force_n=self.last_vertical_force, passage_s=self.passage_s, recovery_s=self.recovery_s, terminated=term, truncated=False, bootstrap_mask=0.0 if term else 1.0, final_observation=self.observation().copy() if term else None)
        self._done = term
        self.last_info = info
        if self.keep_trace:
            self.trace.append([t, height - self.initial_height, self.work, self.high_torque_count * DT, self.last_support_count, self.last_vertical_force, self.last_min_lower, *components, *raw_action])
        return (self.observation(), components, term, False, info)

    def metrics(self, info=None):
        info = info or self.last_info
        return dict(success=bool(info.get('success', False)), climb_success=bool(info.get('climb_success', False)), valid=self.valid, invalid_reason=self.invalid_reason, completion_s=float(self.data.time), completion_time_s=float(self.data.time) if info.get('success') else None, progress_m=self._height() - self.initial_height, deficit_m=max(0.0, GOAL - (self._height() - self.initial_height)), effort_j=self.work, mechanical_work_j=self.work, torque90_fraction=self.high_torque_count / max(1, 25 * self.physics_steps), high_torque_joint_s=self.high_torque_count * DT, peak_torque_nm=self.peak, whole_passage_hold_s=self.passage_s, recovery_s=self.recovery_s, support_ok=self.longest_zero_support * DT <= 0.05 and self.drawdown <= 0.1, longest_zero_support_s=self.longest_zero_support * DT, min_support_count_after2s=self.min_support, first_loaded_support_s=self.first_loaded_support_s, startup_max_loaded_support=self.startup_max_loaded_support, max_com_drawdown_m=self.drawdown, loaded_obstacle_contact_s=self.contact_samples * DT, obstacle_normal_impulse_ns=self.contact_impulse, last_loaded_contact_s=self.last_loaded_contact_s, max_penetration_m=self.max_penetration, joint_limit_excess_rad=self.max_joint_excess, max_command_increment_rad=self.max_increment, max_command_rad=self.max_command, physics_steps=self.physics_steps, control_decisions=self.control_steps, initial_state_sha256=self.initial_state_sha256, geometry_sha256=self.geometry_sha256, terminated=bool(info.get('terminated', False)), truncated=bool(info.get('truncated', False)), warnings=[int(w.number) for w in self.data.warning])

    def close(self):
        super().close()
