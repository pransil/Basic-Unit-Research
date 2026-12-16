"""Minimal Genesis scene for the P3 mechanism pilot: one flat box sliding on a table, unknown friction
and mass, a pusher (an actor) that applies a one-step force at random times, and an occluder.

    gen(B, T, seed) -> dict of arrays (B, T, ...): true pos/vel, params, push force, noisy obs, visible
    Rollout(N).run(pos, vel, mu, mass, push, H) -> positions (N, H, 2) from the simulator
"""
from __future__ import annotations
import numpy as np, torch, genesis as gs

DT, FMAX, SIGMA = 0.01, 150.0, 0.01
MU = (0.1, 1.0)       # friction ratio on the box (table friction is negligible)
MASS = (0.5, 2.0)
PUSH_RATE = 1 / 60
OCCLUDED_X = 0.25     # the region x > 0.25 is behind a screen
_inited = False


def _init():
    global _inited
    if not _inited:
        gs.init(backend=gs.cpu, logging_level="error")
        _inited = True


def _scene(n):
    _init()
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=2),
                     rigid_options=gs.options.RigidOptions(batch_links_info=True, batch_dofs_info=True),
                     show_viewer=False)
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=0.01))
    box = scene.add_entity(gs.morphs.Box(size=(0.2, 0.2, 0.05), pos=(0, 0, 0.025)),
                           material=gs.materials.Rigid(friction=0.5))
    scene.build(n_envs=n)
    return scene, box


def _push(scene, box, force_xy):
    n = force_xy.shape[0]
    f = torch.zeros(n, 1, 3)
    f[:, 0, :2] = torch.as_tensor(force_xy, dtype=torch.float32)
    scene.sim.rigid_solver.apply_links_external_wrench(force=f, links_idx=[box.idx * 0 + box.base_link_idx])


def _set_params(box, mu, mass):
    box.set_friction_ratio(torch.as_tensor(mu, dtype=torch.float32)[:, None], links_idx_local=[0])
    box.set_links_mass(torch.as_tensor(mass, dtype=torch.float32)[:, None], links_idx_local=[0])


def gen(B, T, seed):
    rng = np.random.default_rng(seed)
    scene, box = _scene(B)
    mu, mass = rng.uniform(*MU, B), rng.uniform(*MASS, B)
    _set_params(box, mu, mass)
    pos = np.zeros((B, T, 2)); vel = np.zeros((B, T, 2)); push = np.zeros((B, T, 2)); yaw = np.zeros((B, T))
    start = rng.uniform(-0.3, 0.3, (B, 2))
    p0 = torch.zeros(B, 3); p0[:, :2] = torch.as_tensor(start); p0[:, 2] = 0.025
    box.set_pos(p0)
    for _ in range(10):
        scene.step()
    for t in range(T):
        p = box.get_pos().numpy(); v = box.get_dofs_velocity().numpy()
        pos[:, t], vel[:, t] = p[:, :2], v[:, :2]
        q = box.get_quat().numpy(); yaw[:, t] = 2 * np.arctan2(q[:, 3], q[:, 0])
        # the pusher acts on the next step: toward the middle of the table, +-60 degrees
        on = rng.random(B) < PUSH_RATE
        ang = np.arctan2(-p[:, 1], -p[:, 0]) + rng.uniform(-np.pi / 3, np.pi / 3, B)
        f = np.where(on[:, None], FMAX * np.c_[np.cos(ang), np.sin(ang)], 0.0)
        push[:, t] = f  # applied during step t -> t+1, seen at t (the actor's action as it acts)
        if on.any():
            _push(scene, box, f)
        scene.step()
    obs = pos + rng.normal(0, SIGMA, pos.shape)
    visible = pos[..., 0] <= OCCLUDED_X
    return dict(pos=pos, vel=vel, push=push, obs=obs * visible[..., None], visible=visible,
                mu=mu, mass=mass, yaw=yaw)


class Rollout:
    def __init__(self, n):
        self.n = n
        self.scene, self.box = _scene(n)

    def run(self, pos, vel, mu, mass, push, H):
        n = self.n
        self.scene.reset()
        _set_params(self.box, mu, mass)
        p = torch.zeros(n, 3); p[:, :2] = torch.as_tensor(pos, dtype=torch.float32); p[:, 2] = 0.025
        self.box.set_pos(p)
        q = torch.zeros(n, 4); q[:, 0] = 1
        self.box.set_quat(q)
        v = torch.zeros(n, 6); v[:, :2] = torch.as_tensor(vel, dtype=torch.float32)
        self.box.set_dofs_velocity(v)
        out = np.zeros((n, H, 2))
        for h in range(H):
            if h == 0:
                _push(self.scene, self.box, push)
            self.scene.step()
            out[:, h] = self.box.get_pos().numpy()[:, :2]
        return out
