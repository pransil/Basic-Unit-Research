# Online learning schedule for the slow unit (SPEC §9.2)

**Decided by the user on 2026-12-13.** In use since M3 (`slow.window`, `slow.every`).

**Decision: window K = 8, one update per step.**

Second-half scores of M0, hidden 64, 3 seeds, sweep `20261213T075729Z-sweep-m0-schedule-s3-15b586`. Each
row uses its best learning rate of 0.0003, 0.001 and 0.003 by late blink and kick scores:

| window K | update every | skill lamps | blink | kick | ms per step |
| --- | --- | --- | --- | --- | --- |
| 4 | 1 | 0.69 | 0.35 | 0.35 | 0.34 |
| 8 | 1 | 0.69 | 0.35 | 0.35 | 0.47 |
| 16 | 1 | 0.69 | 0.35 | 0.35 | 0.75 |
| 4 | 4 | 0.69 | 0.30 | 0.29 | 0.10 |
| 8 | 4 | 0.70 | 0.31 | 0.32 | 0.13 |
| 16 | 4 | 0.70 | 0.31 | 0.32 | 0.21 |

- **The window makes no difference from 4 to 16.** The longest wait inside a motif is 3 steps. K = 8
  leaves a margin for longer motifs. K = 4 would do today and is a quarter faster.
- **Updating every 4 steps is 3 times cheaper but a little worse on motifs.** A good fallback if
  larger models get slow.

## Not settled by this: long time ranges

The user asked whether this should handle changes over ranges that differ by orders of magnitude. K = 8 does
not. It fits this world, where the longest wait is 3 steps, and nothing in the world tests a longer one.

- K limits how far back the unit can *learn* a link between cause and effect. It does not limit how long the
  state can hold something. That is up to the time constants.
- The time constants are short too. They start between 1.1 and 3 steps. In the 8 full-length M0 runs with
  the default settings (seeds 0 to 4, such as `20261213T080045Z-base-s0-ddeaf7`) the longest ends at 3.6
  steps. Much higher learning rates stretch it to 15 at most.
- A larger K is a poor fix: the cost grows with it (0.34, 0.47 and 0.75 ms per step for K = 4, 8 and 16).

Idea for a later experiment, not decided: a world with cues that matter 3, 30, 300 and 3,000 steps later;
time constants spread evenly in log time over that range; and a running trace per weight in place of the
window, so that learning reaches as far back as each unit remembers, at a fixed cost per step.
