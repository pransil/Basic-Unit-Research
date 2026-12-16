# Physics simulator: MuJoCo, on CPU

**Decided by the user on 2026-12-16**, in the architecture thread, after two speed tests. SPEC.md is unchanged.

**Decision: MuJoCo 4.1 (the C library through its Python bindings), run on the CPU, with `mujoco.rollout` for batches.**
Learned parts stay in PyTorch. The two meet as NumPy arrays, so no JAX is needed.

Options not taken:
- **Genesis 1.6** (PyTorch, differentiable), on CPU or on the M4 GPU (Metal).
- **MJX** (JAX). In our test, reverse-mode gradients failed inside its solver loop.
- **MuJoCo Warp.** It needs an NVIDIA GPU, so it was not tested.

## Evidence

The runs were on Pat's M4 Max: 10 performance and 4 efficiency cores, a 32-core GPU, 36 GB of memory.
- Scripts: `experiments/2026-12-16-sim-speed/`.
- Raw results: `~/devel/basic-units/runs/sim-bench-2026-12-16/results.jsonl` on the Mac.

There are three world tiers, each one MJCF file loaded by both simulators, with a 2 ms physics step. Throughput is the best env-steps per second, where each step is 0.01 s of world time and includes reading the state, writing it and stepping:

| Tier | MuJoCo, 14 CPU threads | Genesis, Metal GPU | Genesis, CPU |
| --- | --- | --- | --- |
| T1: 10 objects and one 6-joint arm (23 contacts) | 160,527 | 60,664 | 11,517 |
| T2: 40 objects, 2 towers of 4 and 2 arms (122 contacts) | 34,557 | 4,916 | 2,000 |
| T3: 120 objects, 4 towers of 5 and 4 arms (350 contacts) | 12,587 | 485 | 666 |

- Genesis on Metal could not build the larger batches: T1 at 4,096 envs, T2 at 1,024 and T3 at 256. Each failed with "ConstraintState.jac ... is too large", at about 3 GB for one tensor.
- On a cloud CPU, the physics matched within a few percent on four checks: sliding deceleration (1.00 μg in both), chatter (none in either), momentum through a head-on collision (both 0.148 from 0.16), and spin after an off-centre hit (−4.9 vs −4.6 rad/s). Evidence: `architecture-reviews/sim-checks/bench-2026-12-16/` in project files.

## What is given up

Gradients through the physics. None of the architecture proposals ended up needing them: all three fit parameters with particle filters and closed-form system identification. Revisit if a design needs gradients through contact, or if an NVIDIA GPU becomes available (MuJoCo Warp).

## Choices made in this thread, not by the user

- The table world (project files, `architecture-reviews/world/table_world.py`) is ported as version 1.1:
    - The physics step is 2 ms, 5 per world step; v1 used Genesis with 10 substeps.
    - The walls have friction 0.01.
    - Each seed gives the same masses, frictions, lamps, heralds and push times as v1.
- The v1 streams are kept in `streams-v1-genesis/`.
