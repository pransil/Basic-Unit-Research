# Additions beyond the SPEC

**Decided by the user on 2026-12-13: all five rows as proposed.** 1 to 4 are options, off in `base.yaml` and on in
`configs/plus_p.yaml`. SPEC.md has not been changed. Evidence: `experiments/2026-12-13-phase-1.md`.

| # | Addition | Effect | Decision |
| --- | --- | --- | --- |
| 1 | `slow.whiten`: divide each input by its running spread | slow unit alone, with #2: kick 0.54 to 0.88. Costs some lamp skill (0.70 to 0.67 in M2) | **adopt** |
| 2 | `precision.power: 0.5`: weigh the loss by the square root of precision | against full precision: blink 0.41 to 0.47, lamps 0.64 to 0.67, kick 0.97 to 0.96 | **adopt** |
| 3 | `fast.key_cut: 3`: no surprise in the context, no memory | lamps 0.63 to 0.67, pulse 0.59 to 0.66 | **adopt** |
| 4 | `world.motifs.<name>.start`: a motif can arrive late | the only fair test of one-shot learning | **adopt** as a second standard test |
| 5 | `fast.silence`: a read fades when nothing is near | no real effect | **removed** |

Which model should be the standard one? `sharp_m3` is the best all-round (blink 0.66, lamps 0.76). `plus_p`
with M2 learns faster from a single example (0.75 vs 0.39 for M3 on the 2nd late kick). Decision: carry both
until the cue problem is solved.
