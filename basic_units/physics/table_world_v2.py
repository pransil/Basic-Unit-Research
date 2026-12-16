"""Table world, version 2 (MuJoCo): box collisions, yaw and a sensing budget.

Decided by the user on 2026-12-16 (docs/decisions/2026-12-16-physics-here-and-world-v2.md). Changes from v1.1:

- **Collisions.** Five boxes instead of three, and half of the pushes aim the struck box at another box, so boxes
  hit each other. Collisions are logged (collide_t, collide_a, collide_b): a new box-box contact between boxes
  closing at COLLIDE_SPEED or more, at most one per pair in COLLIDE_GAP steps (resting boxes touch and part).
- **Yaw.** The pusher strikes a face off centre (offset ~ N(0, OFFSET_SD), clipped), so a push also spins the box.
  Each box's row is x, y, yaw, vx, vy, wz. A cube looks the same after a quarter turn, so the sensor reports yaw
  modulo pi/2, in [-pi/4, pi/4); wz is reported as it is.
- **Sensing budget.** The physics does not depend on what is read, so the stream holds every box's reading
  (occlusion still applies), and `apply_budget` hides the boxes the learner did not choose: at most BUDGET of
  N_BOXES per step. Pusher and lamps are always read. Score predictions of every box, read or not.

- **More pushes.** Heralds and unannounced pushes come three times as often as in v1, so that boxes move about
  16% of the time instead of 6%, and what is read matters.

Unchanged from v1.1: table, walls, mass and friction ranges, impulse, lamp rules, herald miss share and delay, pusher path, occluder,
noise on positions and velocities, dt 0.01 with a 2 ms physics step.

    uv run python -m basic_units.physics.table_world_v2 --seed 0 --steps 20000 --out /tmp/world-v2-s0.npz
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from basic_units.physics.table_world import (
    AIM,
    BOX,
    DELAY_LOGSD,
    DELAY_MEAN,
    DT,
    HALF,
    HERALD_MISS,
    IMPULSE,
    LAMP0_ON,
    LAMP0_PERIOD,
    LAMP1_FLIP,
    NOISE_POS,
    NOISE_VEL,
    OCCLUDER,
    PUSHER_PERIOD,
    PUSHER_RADIUS,
    SUBSTEPS,
)

VERSION = 2
N_BOXES = 5
BUDGET = 2  # boxes read per step
AIM_AT_BOX = 0.5  # share of pushes aimed at another box
OFFSET_SD, OFFSET_MAX = 0.008, 0.025  # m, where on the face the pusher strikes, from its centre
NOISE_YAW, NOISE_WZ = 0.02, 0.2  # rad, rad/s
# three times v1's push rates: with v1's, boxes rest 94% of the time and a budget of 2 of 5 barely costs
# persistence anything (position error 4.2 -> 4.3 mm, seed 500); with these, 4.9 -> 5.9 mm overall and
# 7.4 -> 10.9 mm while boxes move
HERALD_RATE, UNANNOUNCED_RATE = 3 / 150, 3 / 500
COLLIDE_SPEED, COLLIDE_GAP = (
    0.05,
    20,
)  # a logged collision: closing at >= 5 cm/s, the pair's first in 20 steps
FIELDS = ("x", "y", "yaw", "vx", "vy", "wz")

__all__ = ["HALF", "BOX", "IMPULSE", "generate", "apply_push", "apply_budget", "round_robin", "xml"]


def xml(starts, mass, friction) -> str:
    walls = "".join(
        f'<geom type="box" pos="{x} {y} 0.05" size="{sx} {sy} 0.05" solref="0.004 1"/>'
        for x, y, sx, sy in [
            (HALF, 0, 0.02, HALF),
            (-HALF, 0, 0.02, HALF),
            (0, HALF, HALF, 0.02),
            (0, -HALF, HALF, 0.02),
        ]
    )
    boxes = "".join(
        f'<body name="box{i}" pos="{x:.6f} {y:.6f} {BOX}"><freejoint/>'
        f'<geom name="box{i}" type="box" size="{BOX} {BOX} {BOX}" mass="{m:.9f}" friction="{f:.9f} 0.005 0.0001"/></body>'
        for i, ((x, y), m, f) in enumerate(zip(starts, mass, friction, strict=True))
    )
    return (
        f'<mujoco><option timestep="{DT / SUBSTEPS}" cone="elliptic"/>'
        '<default><geom friction="0.01 0.005 0.0001"/></default>'
        f'<worldbody><geom type="plane" size="1 1 0.1"/>{walls}{boxes}</worldbody></mujoco>'
    )


def _yaw(q) -> float:
    """Heading of an upright body from its quaternion (w, x, y, z)."""
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _tilt(q) -> float:
    """Angle between the body's z axis and the world's."""
    w, x, y, z = q
    return float(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def apply_push(m, d, box: int, direction, offset: float, mass: float):
    """Strike `box` with impulse IMPULSE along `direction` (unit, xy), `offset` m from the face's centre.

    Returns (delta-v, delta-wz). Spin: r x J with r = -BOX * dir + offset * perp, perp = (-dir_y, dir_x),
    gives (r x J)_z = -offset * IMPULSE; the cube's inertia about z is mass * (2 BOX)^2 / 6.
    """
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    a = m.jnt_dofadr[box]
    dv = IMPULSE / mass * direction
    dw = -offset * IMPULSE / (mass * (2 * BOX) ** 2 / 6)
    d.qvel[a : a + 2] += dv
    d.qvel[a + 5] += (
        dw  # free joint: angular velocity in the body frame; upright, body z is world z
    )
    return dv, dw


def _box_pairs(m, d, geom_box) -> set:
    pairs = set()
    for c in d.contact[: d.ncon]:
        a, b = geom_box.get(c.geom1, -1), geom_box.get(c.geom2, -1)
        if a >= 0 and b >= 0:
            pairs.add((min(a, b), max(a, b)))
    return pairs


def actors(steps: int, rngs):
    """Lamps, herald flashes and push times, as in v1, but each from its own generator, so a shorter stream is a
    prefix of a longer one with the same seed."""
    r_lamp, r_herald, r_delay, r_free = rngs
    t = np.arange(steps)
    lamp0 = ((t % LAMP0_PERIOD) < LAMP0_ON).astype(np.float32)
    lamp1 = np.cumsum(r_lamp.random(steps) < LAMP1_FLIP) % 2
    herald_t = np.flatnonzero(r_herald.random(steps) < HERALD_RATE)
    lamp2 = np.zeros(steps, np.float32)
    lamp2[herald_t] = 1
    pushes = []
    for h in herald_t:
        miss, z = r_delay.random(), r_delay.standard_normal()
        if miss >= HERALD_MISS:
            pushes.append((h + int(round(DELAY_MEAN * np.exp(DELAY_LOGSD * z))), True))
    pushes += [(int(u), False) for u in np.flatnonzero(r_free.random(steps) < UNANNOUNCED_RATE)]
    pushes = sorted(p for p in pushes if 0 < p[0] < steps)
    angle = 2 * np.pi * t / PUSHER_PERIOD
    pusher = PUSHER_RADIUS * np.stack([np.cos(angle), np.sin(angle)], 1)
    return np.stack([lamp0, lamp1, lamp2], 1).astype(np.float32), herald_t, pushes, pusher


def generate(seed: int, steps: int, n_boxes: int = N_BOXES) -> dict:
    import mujoco

    r_param, r_noise, *r_actors = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)
    ]
    rng = r_param
    starts = rng.uniform(-0.3, 0.3, size=(n_boxes, 2))
    mass = rng.uniform(0.12, 0.3, n_boxes)
    friction = rng.uniform(0.05, 0.3, n_boxes)
    m = mujoco.MjModel.from_xml_string(xml(starts, mass, friction))
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)
    qp = [m.jnt_qposadr[i] for i in range(n_boxes)]
    qv = [m.jnt_dofadr[i] for i in range(n_boxes)]
    geom_box = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"box{i}"): i for i in range(n_boxes)
    }

    lamps, herald_t, pushes, pusher = actors(steps, r_actors)
    push_at = {}
    for p, heralded in pushes:
        push_at.setdefault(p, heralded)
    # each push draws from its own generator, keyed by its step, so the stream does not depend on `steps`
    draws = {}
    for t in push_at:
        g = np.random.default_rng([seed, t])
        draws[t] = (g.random(), g.random(), g.random(), g.normal(0, OFFSET_SD), g.random())

    true_box = np.zeros((steps, n_boxes, 6), np.float64)
    push_t, push_box, push_dv, push_dw, push_her, push_target = [], [], [], [], [], []
    collide_t, collide_a, collide_b = [], [], []
    touching, last_hit, max_tilt = set(), {}, 0.0
    for t in range(steps):
        if t in push_at:
            xy = np.array([data.qpos[a : a + 2] for a in qp])
            i = int(np.argmin(((xy - pusher[t]) ** 2).sum(1)))
            u_aim, u_r, u_phi, off, u_tgt = draws[t]
            others = [j for j in range(n_boxes) if j != i]
            if u_aim < AIM_AT_BOX:
                j = others[int(u_tgt * len(others))]
                goal = xy[j]
            else:
                j = -1
                r, phi = AIM * np.sqrt(u_r), 2 * np.pi * u_phi
                goal = np.array([r * np.cos(phi), r * np.sin(phi)])
            dv, dw = apply_push(
                m,
                data,
                i,
                goal - xy[i] + 1e-9,
                float(np.clip(off, -OFFSET_MAX, OFFSET_MAX)),
                mass[i],
            )
            push_t.append(t), push_box.append(i), push_dv.append(dv), push_dw.append(dw)
            push_her.append(push_at[t]), push_target.append(j)
        v_before = np.array([data.qvel[a : a + 2] for a in qv])
        for _ in range(SUBSTEPS):
            mujoco.mj_step(m, data)
            now = _box_pairs(m, data, geom_box)
            for a, b in sorted(
                now - touching
            ):  # a new contact counts as a collision if the boxes were closing
                fresh = t - last_hit.get((a, b), -COLLIDE_GAP - 1) > COLLIDE_GAP
                if fresh and np.linalg.norm(v_before[a] - v_before[b]) >= COLLIDE_SPEED:
                    collide_t.append(t), collide_a.append(a), collide_b.append(b)
                    last_hit[(a, b)] = t
            touching = now
        for i in range(n_boxes):
            q = data.qpos[qp[i] + 3 : qp[i] + 7]
            true_box[t, i] = [
                *data.qpos[qp[i] : qp[i] + 2],
                _yaw(q),
                *data.qvel[qv[i] : qv[i] + 2],
                data.qvel[qv[i] + 5],
            ]
            max_tilt = max(max_tilt, _tilt(q))

    sd = np.array([NOISE_POS, NOISE_POS, NOISE_YAW, NOISE_VEL, NOISE_VEL, NOISE_WZ])
    noise = r_noise.normal(0, 1, (steps, n_boxes, 6)) * sd
    reading = true_box + noise
    reading[:, :, 2] = (reading[:, :, 2] + np.pi / 4) % (
        np.pi / 2
    ) - np.pi / 4  # a cube: yaw modulo a quarter turn
    seen_box = ~((true_box[:, :, 0] > OCCLUDER[0]) & (true_box[:, :, 0] < OCCLUDER[1]))
    seen_pusher = ~((pusher[:, 0] > OCCLUDER[0]) & (pusher[:, 0] < OCCLUDER[1]))
    box_obs = np.where(seen_box[:, :, None], reading, np.nan).reshape(steps, -1)
    pusher_obs = np.where(seen_pusher[:, None], pusher, np.nan)
    obs = np.concatenate([box_obs, pusher_obs, lamps], 1).astype(np.float32)
    names = [f"box{i}_{k}" for i in range(n_boxes) for k in FIELDS]
    names += ["pusher_x", "pusher_y", "lamp_rule", "lamp_random", "lamp_herald"]
    return dict(
        version=VERSION,
        obs=obs,
        seen=~np.isnan(obs),
        names=np.array(names),
        true_box=true_box.astype(np.float32),
        true_pusher=pusher.astype(np.float32),
        mass=mass,
        friction=friction,
        push_t=np.array(push_t, int),
        push_box=np.array(push_box, int),
        push_dv=np.array(push_dv).reshape(-1, 2),
        push_dw=np.array(push_dw),
        push_heralded=np.array(push_her, bool),
        push_target=np.array(push_target, int),
        herald_t=herald_t,
        collide_t=np.array(collide_t, int),
        collide_a=np.array(collide_a, int),
        collide_b=np.array(collide_b, int),
        max_tilt=max_tilt,
        budget=BUDGET,
        dt=DT,
        noise=sd,
        occluder=np.array(OCCLUDER),
        impulse=IMPULSE,
    )


def round_robin(steps: int, n_boxes: int, budget: int) -> np.ndarray:
    """A fixed reading policy, as a baseline: boxes in turn, `budget` per step."""
    chosen = np.zeros((steps, n_boxes), bool)
    for t in range(steps):
        chosen[t, [(t * budget + k) % n_boxes for k in range(budget)]] = True
    return chosen


def apply_budget(w, chosen: np.ndarray) -> np.ndarray:
    """What the learner sees: obs with every box it did not choose at step t hidden. chosen: (T, n_boxes) bool."""
    chosen = np.asarray(chosen, bool)
    if (chosen.sum(1) > int(w["budget"])).any():
        raise ValueError(f"more than {int(w['budget'])} boxes read in a step")
    names = [str(n) for n in w["names"]]
    out = w["obs"].copy()
    for b in range(chosen.shape[1]):
        cols = [k for k, n in enumerate(names) if n.startswith(f"box{b}_")]
        out[np.ix_(~chosen[:, b], cols)] = np.nan
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    w = generate(a.seed, a.steps)
    np.savez_compressed(a.out, **w)
    print(
        f"{a.steps} steps in {time.time() - t0:.1f} s; {len(w['push_t'])} pushes, {len(w['collide_t'])} box-box "
        f"collisions; max tilt {w['max_tilt']:.3f} rad"
    )
