# Joint particle filter on MuJoCo: a first comparison with the Kalman baseline

**Outcome:** the joint filter predicts velocity better than the plain Kalman baseline while boxes move, after collisions and in yaw. It predicts position slightly worse. Both results hold on all 5 scored seeds. This is a first version, with no tuning.

## Setup

- Filter: `basic_units/physics/joint_filter.py` (5 tests).
    - Each of 64 particles is a whole table: all five boxes, plus that particle's own guess of every box's mass and friction.
    - `mujoco.rollout` steps all the particles at once, and one thread was used here.
    - Pushes are caught, not predicted, as in the Kalman baseline: when no particle explains a box's reading, every particle takes the reading.
    - After weighting, every particle is nudged toward the reading with a Kalman-like gain. Without the nudge, its position error was 6.0 mm against the Kalman's 3.4 mm (seed 501, 6,000 steps), because 64 particles cannot average out the sensor noise.
- World: v2, seeds 500 to 504, 20,000 steps. The second half is scored.
- Budget: 2 of 5 boxes read per step, in turn.
- Script: `experiments/2026-12-16-joint-filter.py`. Commands: `... <seed> 20000 64`.

## Results

Each cell is joint filter / Kalman. Errors are RMSE in mm, mm/s or mrad.

| Seed | Position, all | Position while moving | Velocity while moving | Velocity after collision | Yaw | Friction error (mean absolute) |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 5.3 / 4.5 | 9.6 / 9.0 | **120.6** / 129.2 | **102.0** / 113.2 | **30.6** / 36.2 | **0.048** / 0.066 |
| 501 | 5.3 / 4.5 | 9.7 / 8.5 | **128.0** / 136.9 | **121.6** / 133.7 | **32.7** / 36.8 | 0.066 / **0.046** |
| 502 | 5.8 / 5.1 | 10.9 / 9.9 | **126.2** / 136.5 | **91.0** / 119.1 | **34.0** / 37.9 | **0.037** / 0.095 |
| 503 | 5.9 / 4.8 | 9.8 / 8.9 | **134.9** / 146.1 | **116.6** / 135.3 | **35.6** / 38.9 | **0.041** / 0.043 |
| 504 | 5.1 / 4.3 | **8.8** / 9.2 | **127.9** / 135.0 | **118.9** / 125.8 | **36.6** / 37.5 | **0.044** / 0.060 |

Cost: about 10 ms per step for 64 particles on one thread of a 4-core cloud CPU. Five filters ran at once.

## Reading

- **The physics shows where it should.** At collisions, the joint filter's velocity error is 6% to 24% lower than the Kalman filter's. A filter that tracks each box alone cannot see one box hit another.
- **Position is worse by about 0.8 mm overall.** Likely causes:
    - the nudge gain is fixed rather than tuned;
    - after a reset, particles take the noisy reading with jitter;
    - a resting box carries the contact jitter of the simulator.
- **Not tested yet:** bits (the filter has a predictive density, but it is not scored); more particles; and choosing what to read, which is the attention test that world v2 was built for.
