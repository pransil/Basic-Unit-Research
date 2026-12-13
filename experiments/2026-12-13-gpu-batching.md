# How well does batching map to this kind of sequence learning?

The user's question (`docs/decisions/2026-12-13-phase-2-direction.md`, point 2). Script:
`experiments/2026-12-13-gpu-batching.py`.

**Answer: well across parallel worlds, not at all along one life.** A step cannot start before the one before it has
ended, so a batch cannot shorten a sequence. But many worlds can be lived at the same time with shared slow weights,
and that is cheap: 256 worlds cost about 3 times as much as one. The GPU is a separate matter. On this Mac it only
pays for units of about 2,000 neurons, or about 500 with 256 worlds.

## Speed

Thousands of world-steps per second, learning on every step (the `plus_p` slow unit, window 8). Run
`20261213T193147Z-batching-speed-s0-efe5ce`, one measurement of about 3 s per cell, machine otherwise idle.

| neurons | worlds | CPU, 1 thread | CPU, 8 threads | GPU (MPS) | GPU against best CPU |
| --- | --- | --- | --- | --- | --- |
| 128 | 1 | **1.57** | 1.32 | 0.52 | 0.3x |
| 128 | 32 | **38.6** | 28.1 | 10.9 | 0.3x |
| 128 | 256 | **127** | 112 | 83.9 | 0.7x |
| 512 | 1 | **0.72** | 0.55 | 0.49 | 0.7x |
| 512 | 32 | **15.6** | 12.4 | 10.3 | 0.7x |
| 512 | 256 | 32.6 | 32.5 | **68.5** | 2.1x |
| 2,048 | 1 | 0.08 | 0.10 | **0.23** | 2.3x |
| 2,048 | 256 | 5.4 | 8.0 | **21.9** | 2.7x |
| 4,096 | 1 | 0.02 | 0.03 | **0.07** | 2.5x |
| 4,096 | 256 | 1.8 | 2.5 | **7.5** | 3.0x |

- At today's size, 256 worlds give 81 times the experience per second of one world, on one CPU thread.
- A GPU update takes about 2 ms however small the work is, so 512 neurons cost it no more than 128. With one world
  and small units, that fixed cost is all there is.
- This is a laptop GPU. A data-centre GPU should favour large sizes much more; that was not measured.
- The CPU decision (SPEC §9.6) holds for the present size.

## Does it still learn?

Trained on B worlds at once, then **frozen** and scored on a new world (skill: 1 = perfect, 0 = predicting the mean).
3 seeds, so small differences mean little. Run `20261213T193301Z-batching-learning-s0-a2d555`.

| worlds x steps each | learning rate | lamps | blink | kick | pulse |
| --- | --- | --- | --- | --- | --- |
| **Same experience: 48,000 world-steps** | best of 3, by the mean of the four scores | | | | |
| 1 x 48,000 | 0.0005 | 0.62 ± 0.09 | 0.38 | **0.94** | **0.57** |
| 8 x 6,000 | 0.0015 | 0.68 ± 0.05 | 0.40 | 0.80 | 0.55 |
| 64 x 750 | 0.005 | **0.75** ± 0.01 | **0.45** | 0.53 | 0.44 |
| **Same number of updates: 48,000** | | | | | |
| 1 x 48,000 | 0.0005 | 0.62 ± 0.09 | 0.38 | 0.94 | 0.57 |
| 8 x 48,000 | 0.0005 | 0.76 ± 0.01 | 0.45 | 1.00 | 0.82 |
| 64 x 48,000 | 0.0005 | **0.97** ± 0.01 | **0.99** | **1.00** | **0.93** |

- **Same experience:** frequent things are learned as well or better from many short lives, because averaging over
  worlds steadies each update. Rare things (kick, pulse) are learned worse, because they need many updates and there
  are 64 times fewer. Larger batches also want a larger learning rate (0.005 was best for 64 and broke 1).
- **Same updates:** 64 worlds come close to perfect, for well under 3 times the time of one world (32 cost 1.3 times as
  much as one, 256 cost 3.1 times). No gate, memory or level was
  needed. The best design living one life gets about 0.88 on the lamps
  (`experiments/2026-12-13-mixture-vs-stack.md`; scored while learning, so not exactly the same test).
- So **much of what looked like a limit of the slow unit is a lack of experience.** Fast memories and simple tools earn
  their place when experience is scarce: one life, new rules, rare events.

## What this means for a much larger system

| Part | Batches? | Why |
| --- | --- | --- |
| Slow weights over parallel worlds | Yes, measured | All worlds teach the same weights |
| Larger units | Yes, measured | This is where a GPU pays |
| Steps of one life | No | Each needs the state left by the one before |
| Fast memories | Partly, not measured | Each world needs its own store. Look-ups can run together, but no world learns from another's memories |
| "Best tool, then the next" | Partly, not measured | Channels stop at different depths. A GPU would run every tool and hide some, which saves nothing |
| Skipping a whole tool | Yes in principle, not measured | Saves time only if no channel in the batch needs it |

A natural split follows: **train the slow weights on many simulated worlds at once, then let one agent live one life
with fast units and tool choice adapting on top.** This needs a simulator. Where there is only one real world, there
is nothing to batch over.

## Limits

One unit type, one window, one laptop. 3 seeds for learning. With 48,000 updates only the standard learning rate was
tried for 8 and 64 worlds. The worlds in a batch share their rules; worlds with different rules were not tried.
