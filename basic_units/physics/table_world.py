"""The table world: a small shared physics world for physics-constrained prediction (MuJoCo, CPU). Version 1.1.

Version 1.1 (2026-12-16, docs/decisions/2026-12-16-simulator-mujoco.md): the same world as v1, ported from
Genesis to MuJoCo 4.1. Same seeds give the same masses, frictions, lamps, heralds and push times as v1; the
physics step is 2 ms (5 per 10 ms world step; v1 had Genesis substeps 10). Walls have friction 0.01 like the
table and stiffer contact (solref 0.004), so a box at the fastest push speed stops within 4 mm of the wall.
The Genesis version stays in the project files (architecture-reviews/world/table_world_genesis.py).

Version 1 (after P3 found that in v0 pushes drove boxes into the walls, so parameters barely mattered, and that
velocities moved in steps because a box chattered on the table): 10 substeps per step (smooth contact), the
pusher strikes each box toward a point near the middle of the table, and the occluded strip is in the middle.

A walled table with sliding boxes whose mass and friction are unknown to the learner. A pusher walks
around the table and now and then strikes the nearest box with a fixed impulse. Lamps switch: one by a
rule, one at random, one (the herald) usually before a push. A strip of the table is occluded: boxes and
the pusher there are not seen.

    uv run python -m basic_units.physics.table_world --seed 0 --steps 20000 --out /tmp/world-s0.npz

Output (npz):
  obs        (T, D) float32, the sensor vector; NaN where not seen
  seen       (T, D) bool
  names      (D,)   what each column is
  true_box   (T, B, 4) noise-free x, y, vx, vy of every box (also when occluded)
  true_pusher(T, 2)
  mass, friction (B,)   the unknown parameters
  push_t, push_box, push_dv   every push: step it acts on (velocity jump between t-1 and t), box, delta-v
  push_heralded (bool per push), herald_t (every herald flash)
  dt, noise_pos, noise_vel, occluder (x0, x1), impulse

Rows: obs[t] is the state after step t. The pusher acts on step t when push_t == t: the jump appears in
obs[t]. Nothing in obs[t] tells which pushes are coming except the herald lamp and the pusher's position.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

HALF = 0.5  # table half-width, m
BOX = 0.03  # box half-size, m
DT = 0.01
OCCLUDER = (0.05, 0.17)  # x-range of the occluded strip
SUBSTEPS = 5  # physics steps of 2 ms per world step
AIM = 0.3  # pushes aim at a random point within this radius of the middle
NOISE_POS, NOISE_VEL = 0.003, 0.02
IMPULSE = 0.15  # N s; delta-v = IMPULSE / mass, before friction acts within the step
PUSHER_RADIUS, PUSHER_PERIOD = 0.45, 1500  # walks a circle, steps per lap
HERALD_RATE, HERALD_MISS = 1 / 150, 0.25  # herald flashes; share not followed by a push
DELAY_MEAN, DELAY_LOGSD = 25, 0.2  # steps from herald to push
UNANNOUNCED_RATE = 1 / 500  # pushes without a herald
LAMP0_PERIOD, LAMP0_ON = 50, 10  # rule lamp
LAMP1_FLIP = 0.02  # random lamp


def xml(n_boxes: int, starts, mass, friction) -> str:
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
        f'<geom type="box" size="{BOX} {BOX} {BOX}" mass="{m:.9f}" friction="{f:.9f} 0.005 0.0001"/></body>'
        for i, ((x, y), m, f) in enumerate(zip(starts, mass, friction, strict=True))
    )
    # a contact pair uses the larger friction of its two geoms, so the box's own value counts
    return (
        f'<mujoco><option timestep="{DT / SUBSTEPS}" cone="elliptic"/><default><geom friction="0.01 0.005 0.0001"/></default>'
        f'<worldbody><geom type="plane" size="1 1 0.1"/>{walls}{boxes}</worldbody></mujoco>'
    )


def build(n_boxes: int, rng: np.random.Generator):
    import mujoco

    rng.integers(2**31)  # v1 seeded Genesis here; kept so every later draw matches v1
    starts = rng.uniform(-0.3, 0.3, size=(n_boxes, 2))
    mass = rng.uniform(0.12, 0.3, n_boxes)
    friction = rng.uniform(0.05, 0.3, n_boxes)
    m = mujoco.MjModel.from_xml_string(xml(n_boxes, starts, mass, friction))
    return m, mujoco.MjData(m), mass, friction


def actors(steps: int, rng: np.random.Generator):
    """Lamps, herald flashes and push times, drawn before the physics runs (they do not depend on it)."""
    t = np.arange(steps)
    lamp0 = ((t % LAMP0_PERIOD) < LAMP0_ON).astype(np.float32)
    lamp1 = np.cumsum(rng.random(steps) < LAMP1_FLIP) % 2
    herald_t = np.flatnonzero(rng.random(steps) < HERALD_RATE)
    lamp2 = np.zeros(steps, np.float32)
    lamp2[herald_t] = 1
    pushes = []  # (t, heralded)
    for h in herald_t:
        if rng.random() >= HERALD_MISS:
            pushes.append(
                (h + int(round(DELAY_MEAN * np.exp(DELAY_LOGSD * rng.standard_normal()))), True)
            )
    pushes += [(int(u), False) for u in np.flatnonzero(rng.random(steps) < UNANNOUNCED_RATE)]
    pushes = sorted(p for p in pushes if 0 < p[0] < steps)
    angle = 2 * np.pi * t / PUSHER_PERIOD
    pusher = PUSHER_RADIUS * np.stack([np.cos(angle), np.sin(angle)], 1)
    return np.stack([lamp0, lamp1, lamp2], 1).astype(np.float32), herald_t, pushes, pusher


def generate(seed: int, steps: int, n_boxes: int = 3) -> dict:
    import mujoco

    rng = np.random.default_rng(seed)
    m, data, mass, friction = build(n_boxes, rng)
    qv = [
        m.jnt_dofadr[i] for i in range(n_boxes)
    ]  # first dof of each box's free joint (linear, world frame)
    qp = [m.jnt_qposadr[i] for i in range(n_boxes)]
    lamps, herald_t, pushes, pusher = actors(steps, rng)
    push_at = {}
    for p, heralded in pushes:
        push_at.setdefault(p, heralded)
    true_box = np.zeros((steps, n_boxes, 4), np.float32)
    push_t, push_box, push_dv, push_her = [], [], [], []
    for t in range(steps):
        if t in push_at:  # strike the box nearest the pusher, toward a point near the middle
            xy = np.array([data.qpos[a : a + 2] for a in qp])
            i = int(np.argmin(((xy - pusher[t]) ** 2).sum(1)))
            r, phi = AIM * np.sqrt(rng.random()), 2 * np.pi * rng.random()
            d = np.array([r * np.cos(phi), r * np.sin(phi)]) - xy[i]
            dv = IMPULSE / mass[i] * d / (np.linalg.norm(d) + 1e-9)
            data.qvel[qv[i] : qv[i] + 2] += dv
            push_t.append(t), push_box.append(i), push_dv.append(dv), push_her.append(push_at[t])
        mujoco.mj_step(m, data, nstep=SUBSTEPS)
        for i in range(n_boxes):
            true_box[t, i, :2] = data.qpos[qp[i] : qp[i] + 2]
            true_box[t, i, 2:] = data.qvel[qv[i] : qv[i] + 2]
    noise = np.concatenate(
        [
            rng.normal(0, NOISE_POS, (steps, n_boxes, 2)),
            rng.normal(0, NOISE_VEL, (steps, n_boxes, 2)),
        ],
        2,
    )
    seen_box = ~((true_box[:, :, 0] > OCCLUDER[0]) & (true_box[:, :, 0] < OCCLUDER[1]))
    seen_pusher = ~((pusher[:, 0] > OCCLUDER[0]) & (pusher[:, 0] < OCCLUDER[1]))
    box_obs = np.where(seen_box[:, :, None], true_box + noise, np.nan).reshape(steps, -1)
    pusher_obs = np.where(seen_pusher[:, None], pusher, np.nan)
    obs = np.concatenate([box_obs, pusher_obs, lamps], 1).astype(np.float32)
    names = [f"box{i}_{k}" for i in range(n_boxes) for k in ("x", "y", "vx", "vy")]
    names += ["pusher_x", "pusher_y", "lamp_rule", "lamp_random", "lamp_herald"]
    return dict(
        obs=obs,
        seen=~np.isnan(obs),
        names=np.array(names),
        true_box=true_box,
        true_pusher=pusher.astype(np.float32),
        mass=mass,
        friction=friction,
        push_t=np.array(push_t),
        push_box=np.array(push_box),
        push_dv=np.array(push_dv).reshape(-1, 2),
        push_heralded=np.array(push_her, bool),
        herald_t=herald_t,
        dt=DT,
        noise_pos=NOISE_POS,
        noise_vel=NOISE_VEL,
        occluder=np.array(OCCLUDER),
        impulse=IMPULSE,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--boxes", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    w = generate(a.seed, a.steps, a.boxes)
    np.savez_compressed(a.out, **w)
    print(
        f"{a.steps} steps in {time.time() - t0:.0f} s; {len(w['push_t'])} pushes "
        f"({w['push_heralded'].sum()} heralded); seen {w['seen'][:, : 4 * a.boxes].mean():.2f} of box values"
    )
