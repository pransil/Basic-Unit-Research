# Physics work moves into this repo; world v2 adds box collisions, yaw and a sensing budget

**Decided by the user on 2026-12-16**, in the architecture thread. SPEC.md is unchanged.

## 1. The physics work lives here

This reverses the "separate project" part of `2026-12-13-unit-catalog-direction.md`. The table world, its scorer,
its baselines and the physics filters move from the shared project files into `basic_units/physics/`, with tests.
The simulator is MuJoCo (`2026-12-16-simulator-mujoco.md`).

## 2. What world v2 adds

The user chose the first of four options on a decision card: box collisions, yaw and a sensing budget.

Options not taken:
- other actors whose actions are unknown and must be learned;
- falls, tipping and stacking;
- pausing the physics work.

Why this option was offered first: the pilots on world v1 found the following.
- Each box was filtered alone, so a filter that tracks boxes jointly is needed once boxes hit each other (C2).
- Hidden boxes at rest were the largest error left (P2).
- About a quarter of pushes hit a box that could not be seen.
- Yaw put a floor of about 13 mm on rollouts.
- Attention could not be tested, because every box was read on every step (P1, C1).
