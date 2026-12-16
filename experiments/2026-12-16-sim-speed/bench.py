"""Speed of tiered worlds: MuJoCo (C, rollout on all cores) vs Genesis (cpu / gpu=Metal or CUDA).
usage: python bench.py mujoco cpu T1 1,64,256          (MuJoCo: backend ignored)
       python bench.py genesis gpu T2 1,64,256,1024    (one process per sim+backend+tier; B list inside)
Prints one JSON line per B. ms = wall ms per 0.01 s world step for all B envs; filter = get state, set state, step."""

# ruff: noqa: B023  (each closure is timed inside the loop iteration that defines it)
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenes

sim, backend, tier, Bs = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    [int(b) for b in sys.argv[4].split(",")],
)
XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{tier}.xml")
open(XML, "w").write(scenes.mjcf(tier))
MIN_S = float(os.environ.get("MIN_S", 3))


def timed(fn, warm=3):
    for _ in range(warm):
        fn()
    n, t0 = 0, time.perf_counter()
    while True:
        fn()
        n += 1
        el = time.perf_counter() - t0
        if el > MIN_S and n >= 5:
            return el / n * 1e3


def out(**kw):
    kw.update(sim=sim, backend=backend, tier=tier, cpus=os.cpu_count())
    kw["env_steps_per_s"] = round(kw["B"] / kw["ms"] * 1e3)
    print(json.dumps(kw), flush=True)


if sim == "mujoco":
    import mujoco
    from mujoco import rollout

    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    for _ in range(100):
        mujoco.mj_step(m, d)  # settle
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    s0 = np.zeros(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, s0, spec)
    nth = os.cpu_count()
    for B in Bs:
        if B == 1:
            t = [0.0]

            def f():
                d.ctrl[:] = scenes.controls(tier, t[0])
                for _ in range(5):
                    mujoco.mj_step(m, d)
                t[0] += 0.01

            out(B=1, ms=round(timed(f), 4), threads=1, contacts=int(d.ncon))
            continue
        ds = [mujoco.MjData(m) for _ in range(nth)]
        S = np.tile(s0, (B, 1))
        ctrl = np.tile(scenes.controls(tier, 0.0), (B, 5, 1))
        with rollout.Rollout(nthread=nth) as r:

            def f():
                global S
                st, _ = r.rollout(m, ds, S, ctrl, nstep=5)
                S = st[:, -1, :].copy()

            out(B=B, ms=round(timed(f), 3), threads=nth, version=mujoco.__version__)
else:
    import genesis as gs
    import torch

    be = {"cpu": gs.cpu, "gpu": gs.gpu}[backend]
    gs.init(backend=be, logging_level="warning", seed=0, performance_mode=True)
    for B in Bs:  # Genesis allows one scene per build; rebuild per B
        sc = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.01, substeps=5),
            rigid_options=gs.options.RigidOptions(friction_cone=gs.friction_cone.elliptic),
            show_viewer=False,
        )
        e = sc.add_entity(gs.morphs.MJCF(file=XML))
        t0 = time.perf_counter()
        sc.build(n_envs=B)
        build_s = time.perf_counter() - t0
        nu = scenes.TIERS[tier]["arms"] * 6
        arm = [e.get_joint(f"a{i}j{j}").dofs_idx_local[0] for i in range(nu // 6) for j in range(6)]
        e.set_dofs_kp(np.full(nu, 20.0), arm)
        tgt = torch.tensor(np.tile(scenes.controls(tier, 0.0), (B, 1)), device=gs.device)
        for _ in range(50):
            e.control_dofs_position(tgt, arm)
            sc.step()

        def step():
            e.control_dofs_position(tgt, arm)
            sc.step()

        def step_sync():
            step()
            e.get_qpos()[0, 0].item()

        def filt():
            q = e.get_qpos().clone()
            v = e.get_dofs_velocity().clone()
            e.set_qpos(q, zero_velocity=False)
            e.set_dofs_velocity(v)
            step()
            e.get_qpos()[0, 0].item()

        ms_step = timed(step_sync)
        ms_f = timed(filt)
        out(
            B=B,
            ms=round(ms_f, 3),
            step_only_ms=round(ms_step, 3),
            build_s=round(build_s, 1),
            version=gs.__version__,
        )
        sc.destroy() if hasattr(sc, "destroy") else None
