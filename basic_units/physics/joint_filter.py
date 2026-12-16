"""A joint particle filter over every box of world v2, with MuJoCo as the transition.

The successor of P2's SimFilter (Genesis, one filter per box), which C2 found could not handle boxes hitting each
other. Here each particle is a whole table: the state of all boxes, plus its own guess of every box's mass and
friction. Each particle has its own MjModel, and `mujoco.rollout` steps them all at once on every CPU core.

Per world step:
1. predict: roll every particle forward one world step (SUBSTEPS physics steps). The weighted mean of the
   particles is the prediction of the next reading (yaw averaged on the circle, modulo a quarter turn).
2. catch surprises: for each box read at this step, if even the best particle explains the reading badly (a push
   the filter could not foresee), every particle takes that box's reading, plus jitter, and keeps its parameters.
3. weigh by the reading (diagonal Gaussian, sensor noise plus a model-error floor), only on boxes that were read,
   then nudge every particle part of the way to the reading with a Kalman-like gain (ensemble spread plus process
   noise, over that plus sensor noise), so that the state averages the sensor noise as the Kalman baseline does.
4. resample when the effective sample size falls below half; roughen the parameters (multiplicative jitter,
   clipped to the prior) and the box velocities.

No actor model: pushes are caught, not predicted, as in the Kalman baseline. Mass enters only through collisions,
since the impulse is caught at the reset.
"""

from __future__ import annotations

import os

import numpy as np

from basic_units.physics import table_world_v2 as v2

MU_RANGE, MASS_RANGE = (0.05, 0.3), (0.12, 0.3)
FLOOR = np.array(
    [0.002, 0.002, 0.03, 0.03, 0.03, 0.3]
)  # model-error floor added to sensor noise (x, y, yaw, vx, vy, wz)
SURPRISE = -12.0  # per-box log-likelihood (nats) below which the best particle has lost the box
ROUGH_PARAM, ROUGH_VEL = 0.02, 0.003
Q_NUDGE = (
    np.array([1e-4, 1e-4, 5e-3, 0.01, 0.01, 0.1]) ** 2
)  # process noise per step, for the nudge (as the Kalman baseline's Q)


class JointFilter:
    def __init__(
        self,
        n_particles: int = 128,
        seed: int = 0,
        n_boxes: int = v2.N_BOXES,
        true_params=None,
        nthread=None,
    ):
        import mujoco
        from mujoco import rollout

        self.mj, self.K, self.B = mujoco, n_particles, n_boxes
        self.rng = np.random.default_rng(seed)
        if true_params is None:
            self.mass = self.rng.uniform(*MASS_RANGE, (self.K, n_boxes))
            self.friction = self.rng.uniform(*MU_RANGE, (self.K, n_boxes))
        else:
            self.mass = np.tile(np.asarray(true_params[0], float), (self.K, 1))
            self.friction = np.tile(np.asarray(true_params[1], float), (self.K, 1))
        starts = np.stack([np.linspace(-0.3, 0.3, n_boxes), np.zeros(n_boxes)], 1)
        base = mujoco.MjModel.from_xml_string(
            v2.xml(starts, np.full(n_boxes, 0.2), np.full(n_boxes, 0.15))
        )
        self.geom = [
            mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_GEOM, f"box{b}") for b in range(n_boxes)
        ]
        self.body = [
            mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_BODY, f"box{b}") for b in range(n_boxes)
        ]
        self.models = [
            mujoco.MjModel.from_xml_string(
                v2.xml(starts, np.full(n_boxes, 0.2), np.full(n_boxes, 0.15))
            )
            for _ in range(self.K)
        ]
        self._apply_params()
        nthread = nthread or os.cpu_count()
        self.datas = [mujoco.MjData(base) for _ in range(nthread)]
        self.roller = rollout.Rollout(nthread=nthread)
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        d = mujoco.MjData(base)
        mujoco.mj_forward(base, d)
        s0 = np.zeros(mujoco.mj_stateSize(base, self.spec))
        mujoco.mj_getState(base, d, s0, self.spec)
        self.S = np.tile(s0, (self.K, 1))
        self.nq = base.nq
        self.qp = np.array(
            [1 + base.jnt_qposadr[b] for b in range(n_boxes)]
        )  # offsets in the state vector
        self.qv = np.array([1 + base.nq + base.jnt_dofadr[b] for b in range(n_boxes)])
        self.weights = np.full(self.K, 1.0 / self.K)

    # ---- parameters -------------------------------------------------------------------------------------------
    def _apply_params(self):
        for k, m in enumerate(self.models):
            for b in range(self.B):
                m.geom_friction[self.geom[b], 0] = self.friction[k, b]
                m.body_mass[self.body[b]] = self.mass[k, b]
                m.body_inertia[self.body[b]] = self.mass[k, b] * (2 * v2.BOX) ** 2 / 6

    def roughen(self):
        self.friction = np.clip(
            self.friction * np.exp(self.rng.normal(0, ROUGH_PARAM, self.friction.shape)), *MU_RANGE
        )
        self.mass = np.clip(
            self.mass * np.exp(self.rng.normal(0, ROUGH_PARAM, self.mass.shape)), *MASS_RANGE
        )
        self._apply_params()

    # ---- state ------------------------------------------------------------------------------------------------
    def boxes(self):
        """(K, B, 3) x, y, yaw and (K, B, 3) vx, vy, wz of every particle."""
        xy = np.stack([self.S[:, self.qp + 0], self.S[:, self.qp + 1]], 2)
        q = np.stack([self.S[:, self.qp + 3 + i] for i in range(4)], 2)  # w, x, y, z
        yaw = np.arctan2(
            2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
            1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2),
        )
        v = np.stack([self.S[:, self.qv + 0], self.S[:, self.qv + 1], self.S[:, self.qv + 5]], 2)
        return np.concatenate([xy, yaw[..., None]], 2), v

    def set_boxes(self, xyyaw, vel, particles=None, boxes=None):
        """Set boxes' (x, y, yaw) and (vx, vy, wz), shape (B, 3) or (K, B, 3), on the given particles and boxes."""
        ks = np.arange(self.K) if particles is None else np.asarray(particles)
        bs = np.arange(self.B) if boxes is None else np.asarray(boxes)
        xyyaw = np.broadcast_to(xyyaw, (self.K, self.B, 3)) if np.ndim(xyyaw) == 2 else xyyaw
        vel = np.broadcast_to(vel, (self.K, self.B, 3)) if np.ndim(vel) == 2 else vel
        for b in bs:
            p, v = self.qp[b], self.qv[b]
            self.S[ks, p] = xyyaw[ks, b, 0]
            self.S[ks, p + 1] = xyyaw[ks, b, 1]
            self.S[ks, p + 2] = v2.BOX
            half = xyyaw[ks, b, 2] / 2
            self.S[ks, p + 3], self.S[ks, p + 4], self.S[ks, p + 5], self.S[ks, p + 6] = (
                np.cos(half),
                0,
                0,
                np.sin(half),
            )
            self.S[ks, v], self.S[ks, v + 1], self.S[ks, v + 2] = vel[ks, b, 0], vel[ks, b, 1], 0
            self.S[ks, v + 3], self.S[ks, v + 4], self.S[ks, v + 5] = 0, 0, vel[ks, b, 2]

    def predict(self):
        st, _ = self.roller.rollout(self.models, self.datas, self.S, nstep=v2.SUBSTEPS)
        self.S = st[:, -1, :].copy()

    def ess(self) -> float:
        return float(1.0 / np.sum(self.weights**2))

    def mean_reading(self) -> np.ndarray:
        """Weighted mean reading per box, (B, 6): x, y, yaw, vx, vy, wz; yaw on the circle modulo pi/2."""
        p, v = self.boxes()
        w = self.weights[:, None]
        yaw = np.angle(np.sum(w * np.exp(4j * p[..., 2]), 0)) / 4
        return np.stack(
            [
                *(np.sum(w * p[..., i], 0) for i in (0, 1)),
                yaw,
                *(np.sum(w * v[..., i], 0) for i in range(3)),
            ],
            1,
        )

    # ---- update -----------------------------------------------------------------------------------------------
    def update(self, reading: np.ndarray, sd: np.ndarray):
        """reading: (B, 6), NaN rows for boxes not read. sd: sensor noise per field (6,)."""
        p, v = self.boxes()
        part = np.concatenate([p, v], 2)  # (K, B, 6)
        var = sd**2 + FLOOR**2
        ll = np.zeros(self.K)
        nudge, reset = [], []
        for b in range(self.B):
            o = reading[b]
            if np.isnan(o).any():
                continue
            d = part[:, b, :] - o
            d[:, 2] = (d[:, 2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
            lb = -0.5 * np.sum(d**2 / var + np.log(2 * np.pi * var), 1)
            if lb.max() < SURPRISE:  # the box did something no particle foresaw: take the reading
                jit = self.rng.normal(0, 1, (self.K, 6)) * np.sqrt(var)
                xyyaw = part[:, :, :3].copy()
                vel = part[:, :, 3:].copy()
                xyyaw[:, b] = o[:3] + jit[:, :3]
                vel[:, b] = o[3:] + jit[:, 3:]
                self.set_boxes(xyyaw, vel, boxes=[b])
                reset.append(b)
                continue
            ll += lb
            nudge.append((b, o))
        logw = np.log(self.weights + 1e-300) + ll
        logw -= logw.max()
        self.weights = np.exp(logw) / np.exp(logw).sum()
        if nudge:
            self._nudge(nudge, sd**2)
        if self.ess() < self.K / 2:
            self.resample()
        return reset

    def reading_variance(self, sd: np.ndarray) -> np.ndarray:
        """Predictive variance of each box's x, y, vx, vy reading: particle spread plus sensor noise, (B, 4)."""
        p, v = self.boxes()
        part = np.concatenate([p[..., :2], v[..., :2]], 2)
        w = self.weights[:, None, None]
        mean = np.sum(w * part, 0)
        return np.sum(w * (part - mean) ** 2, 0) + sd[[0, 1, 3, 4]] ** 2 + FLOOR[[0, 1, 3, 4]] ** 2

    def _nudge(self, reads, r):
        """Move every particle part of the way to the reading, as a Kalman gain would: weights pick the parameters,
        but with few particles they cannot average the sensor noise away; this does (an ensemble Kalman step)."""
        p, v = self.boxes()
        part = np.concatenate([p, v], 2)
        w = self.weights[:, None]
        for b, o in reads:
            d = o - part[:, b, :]
            d[:, 2] = (d[:, 2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
            spread = np.sum(w * (d - np.sum(w * d, 0)) ** 2, 0)
            gain = (spread + Q_NUDGE) / (spread + Q_NUDGE + r)
            part[:, b, :] += gain * d
        self.set_boxes(part[:, :, :3], part[:, :, 3:], boxes=[b for b, _ in reads])

    def resample(self):
        u = (self.rng.random() + np.arange(self.K)) / self.K
        idx = np.minimum(np.searchsorted(np.cumsum(self.weights), u), self.K - 1)
        self.S = self.S[idx]
        self.mass, self.friction = self.mass[idx], self.friction[idx]
        self.weights = np.full(self.K, 1.0 / self.K)
        p, v = self.boxes()
        v = v + self.rng.normal(0, ROUGH_VEL, v.shape) * (
            np.linalg.norm(v[..., :2], axis=2, keepdims=True) > 1e-3
        )
        self.set_boxes(p, v)
        self.roughen()

    def start(self, first: np.ndarray):
        """first: (B, 6) reading at step 0, NaN rows for boxes not read; unread boxes start anywhere, at rest."""
        start = np.where(np.isnan(first), 0.0, first)
        self.set_boxes(start[:, :3], np.zeros((self.B, 3)))
        unseen = np.isnan(first).any(1)
        if unseen.any():
            spread = self.rng.uniform(-0.4, 0.4, (self.K, self.B, 3))
            p, v = self.boxes()
            p[:, unseen, :2] = spread[:, unseen, :2]
            self.set_boxes(p, v)

    # ---- a whole stream ---------------------------------------------------------------------------------------
    def run(self, w, obs: np.ndarray | None = None, steps: int | None = None) -> dict:
        """Filter a world-v2 stream. pred[t] predicts obs[t + 1] for every box, read or not."""
        obs = w["obs"] if obs is None else obs
        T = len(obs) if steps is None else steps
        names = [str(n) for n in w["names"]]
        cols = np.array([[names.index(f"box{b}_{k}") for k in v2.FIELDS] for b in range(self.B)])
        sd = np.asarray(w["noise"], float)
        self.start(obs[0][cols])
        pred = np.full((T, obs.shape[1]), np.nan, np.float32)
        ess = np.zeros(T)
        for t in range(1, T):
            self.predict()
            pred[t - 1, cols.ravel()] = self.mean_reading().ravel()
            self.update(obs[t][cols], sd)
            ess[t] = self.ess()
        return dict(
            pred=pred,
            ess=ess,
            mass=self.mass.copy(),
            friction=self.friction.copy(),
            weights=self.weights.copy(),
        )
