"""Build the per-link sensor frame the student sees.

The taxel layout is the same as in our helix_hump_rl/helix_hump/sensors.py.
Every contact on the skin counts, including the snake touching itself.
Rows go head to tail; row j holds joint j. The tail has no joint, so its
joint columns are 0.
"""
import mujoco
import numpy as np


N_LINKS = 26
FEATURE_NAMES = (
    *(f"taxel_{i}" for i in range(8)),
    "contact_force_x", "contact_force_y", "contact_force_z",
    "normal_load", "tangential_load",
    "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z",
    "joint_angle", "joint_velocity", "joint_torque", "last_servo_target",
    "tracking_error", "has_outgoing_joint",
)
N_CHANNELS = len(FEATURE_NAMES)
FEATURE_UNITS = ("N",) * 13 + ("m/s^2",) * 3 + ("rad/s",) * 3 + (
    "rad", "rad/s", "N*m", "rad", "rad", "1",
)


class LinkSensors:
    """Reads one (26, 25) float32 frame each control step.

    Units are listed in FEATURE_UNITS. The accelerometer reading includes gravity.
    """

    def __init__(self, env):
        self.env = env
        model = env.model
        self.body_ids = np.asarray(env.body_ids, dtype=int)
        body_to_row = np.full(model.nbody, -1, dtype=int)
        body_to_row[self.body_ids] = np.arange(N_LINKS)
        self.geom_to_row = body_to_row[model.geom_bodyid]

    def _skin(self, frame):
        """Add up contact forces per link and per skin sector."""
        model, data = self.env.model, self.env.data
        if data.ncon == 0:
            return
        contacts = data.contact
        # both geoms of a contact can be on the robot; we don't use what it touched.
        # MuJoCo gives the force acting on geom 2
        rows = self.geom_to_row[contacts.geom]
        active = np.flatnonzero((contacts.efc_address >= 0) & (rows >= 0).any(axis=1))
        if not active.size:
            return
        forces = np.empty((len(active), 6))
        for i, contact_id in enumerate(active):
            mujoco.mj_contactForce(model, data, contact_id, forces[i])
        contact_frame = contacts.frame[active].reshape(-1, 3, 3)
        world_force = np.einsum("cij,ci->cj", contact_frame, forces[:, :3])
        ii, side = np.nonzero(rows[active] >= 0)
        link = rows[active[ii], side]
        body = self.body_ids[link]
        rotation = data.xmat[body].reshape(-1, 3, 3)
        r_local = np.einsum("lij,li->lj", rotation, contacts.pos[active[ii]] - data.xpos[body])
        theta = np.arctan2(r_local[:, 2], r_local[:, 1])
        sector = np.floor((theta + np.pi) * (4.0 / np.pi)).astype(int) % 8
        normal = np.maximum(0.0, forces[ii, 0])
        tangent = np.linalg.norm(forces[ii, 1:3], axis=1)
        sign = (2 * side - 1)[:, None]
        local_force = np.einsum("lij,li->lj", rotation, world_force[ii] * sign)
        np.add.at(frame, (link, sector), normal)
        np.add.at(frame[:, 8:11], link, local_force)
        np.add.at(frame[:, 11], link, normal)
        np.add.at(frame[:, 12], link, tangent)

    def read(self):
        """Read the sensors and the actual servo targets before the next command."""
        env = self.env
        data = env.data
        frame = np.zeros((N_LINKS, N_CHANNELS), dtype=np.float32)
        self._skin(frame)
        accel, gyro = env.read_link_imus()
        frame[:, 13:16] = accel
        frame[:, 16:19] = gyro
        angles = data.qpos[env.qpos_ids]
        frame[:-1, 19] = angles
        frame[:-1, 20] = data.qvel[env.qvel_ids]
        frame[:-1, 21] = data.actuator_force
        frame[:-1, 22] = data.ctrl
        frame[:-1, 23] = data.ctrl - angles
        frame[:-1, 24] = 1.0
        return frame
