"""The simulator inside the filter (P2, architecture-reviews/proposals/P2-hybrid-state-space.md).

A particle filter whose transition model is Genesis. Each box is filtered in its own block of N batched
environments (the other boxes parked off the table there), so resampling one box never puts it inside another
box's copy. Every particle is a simulator state: actor actions enter as velocity impulses on simulated bodies,
never as corrections of positions (Pat's hard constraint). The one exception is the sensor reset, which writes a
belief about hidden state (pose and velocity at the observation) when the filter is lost.

    f = SimFilter(n_boxes, particles=32, seed=0, theta=Theta.fixed(n_boxes, 0.21, 0.175), actor=PushActor(...))
    for row in obs:                       # world v1 sensor rows: x, y, vx, vy per box, pusher x, y, 3 lamps
        out = f.step(row)                 # learns from row t, returns the prediction of row t + 1
        out.mean, out.var                 # (boxes, 4): x, y, vx, vy
        out.particles, out.weights        # (boxes, N, 4), (boxes, N): the mixture itself
    fc = f.forecast((10, 30))             # {h: Prediction} from the current state; the filter is left as it was

Pieces:
  Theta      per-box, per-particle friction and mass: fixed, true, learned by resampling (Liu-West), or closed
             form (mass = impulse / |jump|, friction from the speed lost per step while sliding)
  PushActor  push hypotheses: strike the box nearest the pusher with an impulse toward a point near the middle;
             the timing is a hazard, a base rate plus a bump after herald flashes whose delay and follow rate are
             learned from a velocity-jump detector (not from the filter's own detections, which miss)
  SimFilter  the filter: propose, step, weigh, reset on surprise (NIS above `lost`, or the best particle off by
             more than `bias` on `persist` seen steps in a row), resample and roughen

The world's constants (impulse, aim, base rate) are arguments of PushActor, not globals; an experiment that hides
them must say what it passes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import torch

HALF, BOX, DT, G = 0.5, 0.03, 0.01, 9.81
LIM = (
    0.45  # a box's centre stays within this of the middle (inner wall face 0.48 minus half the box)
)
SD = np.array([0.003, 0.003, 0.02, 0.02])  # sensor noise: x, y, vx, vy
EFF = (
    0.75  # Genesis's sliding deceleration is about 0.75 * friction * g on this table (C1, measured)
)
JUMP = (
    0.3  # m/s: a seen velocity change this large between two seen steps is a push (C2's detector)
)
DEFENSIVE = 1e-3  # share of the broad density in log_density (P1's and C1's bits)
BROAD = -2 * math.log(2 * HALF) - (math.log(2 * math.pi * 0.25))  # log density of the broad part
_INIT = False


class Prediction(NamedTuple):
    mean: np.ndarray  # boxes, 4
    var: np.ndarray  # boxes, 4 (cloud spread plus sensor noise)
    particles: np.ndarray  # boxes, N, 4
    weights: np.ndarray  # boxes, N, summing to 1 per box
    push: np.ndarray  # boxes: weight of particles that pushed in the last 3 steps

    def log_density(self, row, defensive: float = DEFENSIVE) -> np.ndarray:
        """Log density (nats) of each box's reading in a sensor row under this mixture: every particle a Gaussian
        with the sensor's sd on x, y, vx, vy, mixed with a defensive share of a broad density (uniform over the
        table, N(0, 0.25) on each velocity), as P1's and C1's bits. NaN for a hidden box. Bits = -value / ln 2."""
        row = np.asarray(row, float)
        out = np.full(len(self.weights), np.nan)
        norm = -np.log(SD * math.sqrt(2 * math.pi)).sum()
        for b in range(len(self.weights)):
            y = row[4 * b : 4 * b + 4]
            if np.isnan(y).any():
                continue
            ll = -(((y - self.particles[b]) / SD) ** 2).sum(1) / 2 + norm
            with np.errstate(divide="ignore"):
                mix = np.logaddexp.reduce(np.log(self.weights[b]) + ll)
            out[b] = (
                mix
                if defensive == 0
                else np.logaddexp(math.log(1 - defensive) + mix, math.log(defensive) + BROAD)
            )
        return out


def importance_log_weights(pushed, near, hazard: float, eps: float) -> np.ndarray:
    """Log weight that corrects a proposal of pushes at rate `eps` to the prior rate `hazard`, per particle.
    Particles whose box is not the nearest to the pusher propose nothing and get 0."""
    h, e = np.where(near, hazard, 0.0), np.where(near, eps, 0.0)
    on = np.log(np.maximum(h, 1e-12) / np.maximum(e, 1e-12))
    off = np.log((1 - h) / (1 - e))
    return np.where(pushed, on, off)


# ---------------------------------------------------------------- parameters


@dataclass
class Theta:
    """Friction and mass per box and particle. `kind`: fixed | true | learned | closed."""

    kind: str
    friction: np.ndarray  # boxes, N (or boxes, 1 until the filter knows N)
    mass: np.ndarray
    jitter: float = 0.1  # learned: Liu-West jitter of log parameters
    _sums: dict = field(default_factory=dict)

    @staticmethod
    def fixed(boxes: int, mass: float, friction: float) -> Theta:
        return Theta("fixed", np.full((boxes, 1), friction), np.full((boxes, 1), mass))

    @staticmethod
    def true(mass, friction) -> Theta:
        return Theta("true", np.asarray(friction, float)[:, None], np.asarray(mass, float)[:, None])

    @staticmethod
    def learned(boxes: int, n: int, rng: np.random.Generator) -> Theta:
        """Uniform priors of world v1 (mass 0.12 to 0.3 kg, friction 0.05 to 0.3)."""
        return Theta(
            "learned", rng.uniform(0.05, 0.3, (boxes, n)), rng.uniform(0.12, 0.3, (boxes, n))
        )

    @staticmethod
    def closed(
        boxes: int, mass: float = 0.21, friction: float = 0.175, weight: float = 20.0
    ) -> Theta:
        """Starts at the prior means (C3) with `weight` pseudo-observations, then closed-form updates."""
        th = Theta("closed", np.full((boxes, 1), friction), np.full((boxes, 1), mass))
        th._sums = {
            "mu": np.full(boxes, friction * weight),
            "mu_n": np.full(boxes, weight),
            "inv_m": np.full(boxes, weight / 4 / mass),  # pushes are rarer: a quarter of the weight
            "m_n": np.full(boxes, weight / 4),
        }
        return th

    def widen(self, n: int) -> None:
        if self.friction.shape[1] == 1:
            self.friction = np.repeat(self.friction, n, 1)
            self.mass = np.repeat(self.mass, n, 1)

    def resampled(self, b: int, idx: np.ndarray, rng: np.random.Generator) -> None:
        if self.kind != "learned":
            return
        for arr, lo, hi in ((self.friction, 0.02, 0.5), (self.mass, 0.05, 0.6)):
            lp = np.log(arr[b, idx])
            a = math.sqrt(1 - self.jitter**2)
            lp = (
                a * lp
                + (1 - a) * lp.mean()
                + self.jitter * max(lp.std(), 0.05) * rng.normal(size=len(idx))
            )
            arr[b] = np.clip(np.exp(lp), lo, hi)

    def observe(
        self, b: int, before: np.ndarray, now: np.ndarray, jump: bool, impulse: float
    ) -> bool:
        """Closed form, from two consecutive seen rows of box b. Returns True if the friction changed."""
        if self.kind != "closed":
            return False
        s = self._sums
        dv = np.linalg.norm(now[2:] - before[2:])
        if jump:
            s["inv_m"][b] += dv / impulse
            s["m_n"][b] += 1
            self.mass[b] = s["m_n"][b] / s["inv_m"][b]
            return False
        v0, v1 = np.linalg.norm(before[2:]), np.linalg.norm(now[2:])
        if v0 > 0.15 and v1 > 0.05 and np.abs(now[:2]).max() < 0.38 and v0 - v1 < 0.1:
            s["mu"][b] += (v0 - v1) / (EFF * G * DT)
            s["mu_n"][b] += 1
            self.friction[b] = s["mu"][b] / s["mu_n"][b]
            return True
        return False


# ---------------------------------------------------------------- actor


class PushActor:
    """Push hypotheses for the pusher of world v1. `impulse`, `aim` and `base_rate` are the world's own
    constants when the experiment gives them (they are then not learned)."""

    def __init__(
        self, impulse: float, aim: float, base_rate: float, eps: float = 0.3, delays: int = 80
    ):
        self.impulse, self.aim, self.base_rate, self.eps = impulse, aim, base_rate, eps
        self.delay_counts = np.full(delays, 0.01)
        self.flashes, self.followed, self.last_flash = 0, 0, -(10**9)

    def hazard(self, t: int) -> float:
        d = t - self.last_flash
        bump = 0.0
        if 0 <= d < len(self.delay_counts) and self.flashes:
            follow = min(self.followed / self.flashes, 0.95)
            bump = follow * self.delay_counts[d] / self.delay_counts.sum()
        return min(self.base_rate + bump, 0.9)

    def flash(self, t: int) -> None:
        self.last_flash, self.flashes = t, self.flashes + 1

    def detected(self, t: int) -> None:
        """A push was detected acting on step t (by the jump detector)."""
        d = t - self.last_flash
        if 0 <= d < len(self.delay_counts):
            self.delay_counts[d] += 1
            self.followed += 1

    def propose(self, xy, others, pusher, mass, t, see, rng):
        """xy (N, 2) particle positions of one box, `others` the other boxes' mean positions, `pusher` (2,).
        Returns delta-v (N, 2), log importance weights (N,), pushed (N,)."""
        n = len(xy)
        h = self.hazard(t)
        d_me = ((xy - pusher) ** 2).sum(1)
        d_other = min((((o - pusher) ** 2).sum() for o in others), default=np.inf)
        near = d_me < d_other
        eps = max(self.eps, h) if see else h  # more proposals only where the next row can pick them
        pushed = near & (rng.random(n) < eps)
        r, phi = self.aim * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
        to = np.stack([r * np.cos(phi), r * np.sin(phi)], 1) - xy
        to /= np.linalg.norm(to, axis=1, keepdims=True) + 1e-9
        dv = np.where(pushed[:, None], (self.impulse / mass)[:, None] * to, 0.0)
        return dv, importance_log_weights(pushed, near, h, eps), pushed


# ---------------------------------------------------------------- filter


class SimFilter:
    def __init__(
        self,
        boxes: int,
        particles: int,
        seed: int,
        theta: Theta,
        actor: PushActor | None = None,
        jitter: float = 0.01,
        lost: float = 200.0,
        rough: float = 0.0005,
        bias: float = 25.0,
        persist: int = 3,
        substeps: int = 10,
        occluder=(0.05, 0.17),
    ):
        global _INIT
        import genesis as gs

        if not _INIT:
            gs.init(backend=gs.cpu, logging_level="warning", seed=seed)
            _INIT = True
        self.B, self.n, self.theta, self.actor = boxes, particles, theta, actor
        self.jitter, self.lost, self.occluder = jitter, lost, occluder
        self.rough, self.bias, self.persist = rough, bias, persist
        self._far = np.zeros(
            boxes, int
        )  # seen steps in a row on which even the best particle is > bias off
        self.rng = np.random.default_rng(seed)
        self.rng_forecast = np.random.default_rng(
            10**6 + seed
        )  # forecasts never touch the filter's stream
        theta.widen(particles)
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=DT, substeps=substeps),
            rigid_options=gs.options.RigidOptions(batch_links_info=True, batch_dofs_info=True),
            show_viewer=False,
        )
        plane = self.scene.add_entity(gs.morphs.Plane())
        for x, y, sx, sy in [
            (HALF, 0, 0.02, HALF),
            (-HALF, 0, 0.02, HALF),
            (0, HALF, HALF, 0.02),
            (0, -HALF, HALF, 0.02),
        ]:
            self.scene.add_entity(
                gs.morphs.Box(pos=(x, y, 0.05), size=(2 * sx, 2 * sy, 0.1), fixed=True)
            )
        self.boxes = [
            self.scene.add_entity(gs.morphs.Box(pos=(5.0 + b, 5.0, BOX), size=(2 * BOX,) * 3))
            for b in range(boxes)
        ]
        self.scene.build(n_envs=boxes * particles)
        plane.set_friction(
            0.01
        )  # a pair's friction is the larger of the two, so the box's own value counts
        self.f_base = 0.15
        for bx in self.boxes:
            bx.set_friction(self.f_base)
        self.env = [np.arange(b * particles, (b + 1) * particles) for b in range(boxes)]
        self.logw = np.zeros((boxes, particles))
        self.since_push = np.full((boxes, particles), 999)
        self.last_pushed = np.zeros((boxes, particles), bool)
        self.resets = np.zeros(boxes, int)
        self.detections: list[tuple[int, int, float]] = []  # step, box, |jump|
        self.t, self._pending, self._last_seen = 0, None, [None] * boxes
        self._ang, self._omega, self._rad, self._ang_seen = 0.0, 0.0, 0.45, None
        for b in range(boxes):
            self._set_friction(b)

    # -------- simulator state
    def _set_friction(self, b: int) -> None:
        ratio = self.theta.friction[b] / self.f_base
        self.boxes[b].set_friction_ratio(
            torch.tensor(ratio[:, None], dtype=torch.float32), envs_idx=self.env[b]
        )

    def _x(self, b: int) -> np.ndarray:
        e = self.env[b]
        pos, vel = self.boxes[b].get_pos().numpy()[e, :2], self.boxes[b].get_vel().numpy()[e, :2]
        return np.concatenate([pos, vel], 1).astype(float)

    def _place(self, b: int, idx: np.ndarray, x: np.ndarray) -> None:
        """Put particles `idx` of box b at rest height, upright, at x (k, 4); clamped inside the walls."""
        e = self.env[b][idx]
        q = self.boxes[b].get_qpos().numpy()[e]
        q[:, :2] = np.clip(x[:, :2], -LIM, LIM)
        q[:, 2], q[:, 3:7] = BOX, [1, 0, 0, 0]
        v = np.zeros((len(idx), 6))
        v[:, :2] = x[:, 2:]
        self.boxes[b].set_qpos(torch.tensor(q), envs_idx=e, zero_velocity=False)
        self.boxes[b].set_dofs_velocity(torch.tensor(v), envs_idx=e)

    def _save(self):
        s = [
            (bx.get_qpos().numpy().copy(), bx.get_dofs_velocity().numpy().copy())
            for bx in self.boxes
        ]
        return s, self.logw.copy(), self.since_push.copy()

    def _restore(self, saved) -> None:
        s, self.logw, self.since_push = saved[0], saved[1].copy(), saved[2].copy()
        for bx, (q, v) in zip(self.boxes, s, strict=True):
            bx.set_qpos(torch.tensor(q), zero_velocity=False)
            bx.set_dofs_velocity(torch.tensor(v))

    def cloud(self) -> Prediction:
        xs, ws, means, vars_ = [], [], [], []
        for b in range(self.B):
            w = np.exp(self.logw[b] - self.logw[b].max())
            w /= w.sum()
            x = self._x(b)
            m = (w[:, None] * x).sum(0)
            xs.append(x), ws.append(w), means.append(m)
            vars_.append((w[:, None] * (x - m) ** 2).sum(0) + SD**2)
        ws = np.array(ws)
        push = (ws * (self.since_push < 3)).sum(1)
        return Prediction(np.array(means), np.array(vars_), np.array(xs), ws, push)

    # -------- one step of the world
    def _advance(self, t_next: int, pusher, see, rng) -> None:
        """Propose actions for step t_next, add the jitter, and step every environment once."""
        means = self.cloud().mean[:, :2]
        self.last_pushed[:] = False
        for b in range(self.B):
            e = self.env[b]
            vel = self.boxes[b].get_dofs_velocity().numpy()[e].copy()
            if self.actor is not None:
                others = [means[j] for j in range(self.B) if j != b]
                xy = self._x(b)[:, :2]
                dv, lw, pushed = self.actor.propose(
                    xy, others, pusher, self.theta.mass[b], t_next, see[b], rng
                )
                vel[:, :2] += dv
                self.logw[b] += lw
                self.last_pushed[b] = pushed
            vel[:, :2] += self.jitter * rng.normal(size=(self.n, 2))
            self.boxes[b].set_dofs_velocity(torch.tensor(vel), envs_idx=e)
        self.since_push = np.where(self.last_pushed, 0, self.since_push + 1)
        self.scene.step()

    def _pusher_next(self, row) -> np.ndarray:
        p = row[4 * self.B : 4 * self.B + 2]
        if not np.isnan(p).any():
            a = math.atan2(p[1], p[0])
            self._rad = 0.98 * self._rad + 0.02 * math.hypot(*p)
            if self._ang_seen is not None:
                self._omega = 0.95 * self._omega + 0.05 * float(
                    np.angle(np.exp(1j * (a - self._ang_seen)))
                )
            self._ang, self._ang_seen = a, a
        else:
            self._ang += self._omega
            self._ang_seen = None
        a = self._ang + self._omega
        return self._rad * np.array([math.cos(a), math.sin(a)])

    def _weigh(self, row) -> None:
        pred = self._pending
        for b in range(self.B):
            y = row[4 * b : 4 * b + 4]
            if np.isnan(y).any():
                continue
            nis = (((y - pred.mean[b]) ** 2) / pred.var[b]).sum()
            best = ((((y - self._x(b)) / SD) ** 2).sum(1)).min()
            self._far[b] = self._far[b] + 1 if best > self.bias else 0
            # lost: a reading far outside the cloud, or one that even the best particle has missed by more than
            # `bias` (chi-square, 4 dims) on `persist` seen steps in a row (a cloud collapsed in the wrong place)
            if nis > self.lost or self._far[b] >= self.persist:
                self._far[b] = 0
                idx = np.flatnonzero(self.rng.random(self.n) < 0.5)
                self._place(b, idx, y + SD * self.rng.normal(size=(len(idx), 4)))
                self.logw[b, idx] = self.logw[b].max()
                self.resets[b] += 1
            x = self._x(b)
            self.logw[b] += -(((y - x) / SD) ** 2).sum(1) / 2
            w = np.exp(self.logw[b] - self.logw[b].max())
            w /= w.sum()
            if 1 / (w**2).sum() < self.n / 2:
                self._resample(b, w)

    def _resample(self, b: int, w: np.ndarray) -> None:
        """Multinomial resampling of box b, then roughening: each copy's position moved by N(0, rough) so that a
        cloud at rest keeps a spread and cannot collapse onto one point."""
        idx = self.rng.choice(self.n, self.n, p=w)
        e = self.env[b]
        q, v = (
            self.boxes[b].get_qpos().numpy()[e][idx],
            self.boxes[b].get_dofs_velocity().numpy()[e][idx],
        )
        q[:, :2] = np.clip(q[:, :2] + self.rough * self.rng.normal(size=(self.n, 2)), -LIM, LIM)
        self.boxes[b].set_qpos(torch.tensor(q), envs_idx=e, zero_velocity=False)
        self.boxes[b].set_dofs_velocity(torch.tensor(v), envs_idx=e)
        self.since_push[b] = self.since_push[b, idx]
        self.theta.resampled(b, idx, self.rng)
        if self.theta.kind == "learned":
            self._set_friction(b)
        self.logw[b] = 0

    def _learn(self, row) -> None:
        """The jump detector, the closed-form parameters and the actor's hazard, from row t."""
        if self.actor is not None and row[4 * self.B + 4] > 0.5:
            self.actor.flash(self.t)
        impulse = self.actor.impulse if self.actor is not None else 0.15
        for b in range(self.B):
            y, before = row[4 * b : 4 * b + 4], self._last_seen[b]
            if np.isnan(y).any():
                self._last_seen[b] = None
                continue
            if before is not None:
                jump = np.linalg.norm(y[2:] - before[2:]) > JUMP
                if jump:
                    self.detections.append((self.t, b, float(np.linalg.norm(y[2:] - before[2:]))))
                    if self.actor is not None:
                        self.actor.detected(self.t)
                if self.theta.observe(b, before, y, jump, impulse):
                    self._set_friction(b)
            self._last_seen[b] = y.copy()

    def _start(self, row) -> None:
        for b in range(self.B):
            y = row[4 * b : 4 * b + 4]
            if np.isnan(y).any():  # hidden at the start: somewhere in the occluded strip, at rest
                x = np.zeros((self.n, 4))
                x[:, 0] = self.rng.uniform(*self.occluder, self.n)
                x[:, 1] = self.rng.uniform(-LIM, LIM, self.n)
            else:
                x = y + SD * self.rng.normal(size=(self.n, 4))
            self._place(b, np.arange(self.n), x)

    def step(self, row: np.ndarray) -> Prediction:
        """Learn from row t (the target of the last prediction) and predict row t + 1."""
        row = np.asarray(row, float)
        if self._pending is None:
            self._start(row)
        else:
            self._weigh(row)
        self._learn(row)
        pusher = self._pusher_next(row)
        see = [not np.isnan(row[4 * b]) for b in range(self.B)]
        self._advance(self.t + 1, pusher, see, self.rng)
        self._pending = self.cloud()
        self.t += 1
        return self._pending

    def forecast(self, hs=(10, 30)) -> dict[int, Prediction]:
        """Predictions of rows t + h (t = the last row seen), from the filter's state, with actions proposed at
        the hazard itself. The filter's state and random stream are left as they were."""
        saved, out, pushed = self._save(), {}, self.last_pushed.copy()
        ang, t0 = self._ang, self.t
        if 1 in hs:
            out[1] = self.cloud()
        for k in range(1, max(hs)):
            a = ang + (k + 1) * self._omega
            pusher = self._rad * np.array([math.cos(a), math.sin(a)])
            self._advance(t0 + k, pusher, [False] * self.B, self.rng_forecast)
            if (
                k + 1 in hs
            ):  # after k more steps the clouds predict row t0 + k, i.e. h = k + 1 from row t0 - 1
                out[k + 1] = self.cloud()
        self._restore(saved)
        self.last_pushed = pushed
        return out
