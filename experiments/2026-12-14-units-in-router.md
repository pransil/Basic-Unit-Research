# The six new units in the PR 9 router

The user's decision (`docs/decisions/2026-12-14-units-into-router.md`). Follows `experiments/2026-12-13-combined.md`
(the router, PR 9), `experiments/2026-12-14-new-units.md` (the units, PR 11) and `experiments/2026-12-14-pickup.md`
(pick-up speed, PR 12). Script: `experiments/2026-12-14-units-in-router.py`. Configs: `configs/units.yaml` (the full
system), `configs/combined.yaml` (PR 9).

## Answer

1. **The full system has a lower mean error than the PR 9 design in all four worlds, on 10 of 10 unseen seeds in each**:
   0.0288 against 0.0305 in the shift world, 0.0304 against 0.0322 in the new events world, 0.0170 against 0.0188 in the
   world of `levels.yaml`, 0.0061 against 0.0105 in that of phase 1. In all five variations of the shift world it is lower on 5 of 5 seeds.
2. **Most of the gain is the counting model, on the lamps.** Taking it out gives back the whole gain in mean error (5 of
   5 seeds). Blink split 0.75 to 0.97, pulse split 0.31 to 0.50. The lookup table makes the ball exact (kick 0.99 to
   1.00). The pairer and the decay bank halve the error on the effects, and the change detector cuts that on the jumping
   level by two thirds. Each of those only helps its own channels.
3. **Nothing changes on the shifting, echo and regime channels.** They hold 92% of what error is left. None of the new
   units is built for them.
4. **Which weak spots of the router matter**, with the units in (shift world, share of the excess error on the shifting
   channels, second half):
   - **The re-lock when a sequence returns matters most of the three**: steps 2 to 12 after the return hold 18% of the
     shifting channels' excess, in about 2% of their steps.
   - **The overconfident first step after a change matters little**: 1% (to chance) and 2% (to the sequence).
   - **Luck against mistake does not matter for the error yet**, since nothing acts on doubt. Its score fell from 0.71 to
     0.66 (10 of 10 seeds), but that is because the ball has almost no mistakes left to find, not because doubt got
     worse.
   - **Most of the error left is not the router's**: the shifting channels in their steady phases (about three quarters
     of their excess, at the floor PR 9 found for these tools), and regime and echo, whose weight moves within 1 to 2
     steps but whose tool (the slow unit) does not learn the echo rule well.
   - **A new one: on channels that flash, the trust goes to the tool that is exactly right on quiet steps.** In the
     router without its learned gate, persistence gets 0.96 of the weight on an effect channel and the pairer 0.01,
     although the pairer alone is at the oracle there and persistence is the worst tool (seed 0, 20,000 steps). In the
     full design the learned gate moves part of that to the pairer (0.22), and the error on the effects halves, but
     about 0.004 of the effects' variance is still left that the pairer alone does not leave.
5. **Pick-up speed is about as in PR 12**, once the decay bank counts as a mean in the chance phase (where it
   predicts about the mean): the right tools hold half the weight within a median of 1.4 to 4 steps on the shifting
   channels and 1 to 2 on regime. Counted strictly, the move to chance looks 3 to 9 times slower (10 to 15 steps),
   because the bank takes a third of the weight there, but the error after a change is the same as PR 9's.
6. Cost: about 1.1 times the time per step of PR 9 (9.3 against 8.6 ms on the phase-1 world, 9.7 against 8.5 on
   `levels.yaml`; 4 cloud CPUs, 4 runs at once).

## Set-up

- **The units are tools of the first round**, next to the six of PR 9 (persistence, mean, sequence, seeker, linear,
  slow unit). The second round, the fast unit, the learned gate and the signals are as in PR 9.
- **Each tool covers some channels** (`basic_units/tools.py`). The router gives it no trust there and does not hear its
  error there; trust starts equal among the tools that cover a channel.

  | Tool | Unit | Covers | Settings (`levels.units` in `base.yaml`) |
  | --- | --- | --- | --- |
  | lookup | lookup table on the ball's cell | retina | last 4 cells |
  | counts | counting model on the lamps' symbols | lamps | depth 4, 5 levels per lamp |
  | bank | decay bank fed by the lamps and every flash channel | every channel | 8 taus from 1 to 3,000, 3 stages |
  | change | one changepoint detector per channel | steady, drift, regime, jumps | hazard 1/500, 200 run lengths |
  | pairer | cue-effect pairer, a hazard unit per ordered pair | signals, cues, effects, decoys | 10 bits |

  The hazard unit is in through the pairer. The channel kinds are assigned by hand.
- **Worlds.** The three of PR 9, and a new one, the **events world** (`configs/events.yaml`, `basic_units/world/
  events.py`): the shift world plus two cue-effect pairs with delays of 30 and 300 steps (log spread 0.3, 30% of effects
  never come), two decoys that flash at random, and a level that jumps by N(0, 1) about every 500 steps under noise of
  sd 0.5. The rules are those of the probe worlds of PR 11. Without it, the pairer, hazard unit and change detector have
  nothing to do in the main world. It leaves every other channel as it was (test).
- 50,000 steps, scored on the second half. Seeds 500 to 509, as in PR 9; variations on 510 to 514. Nothing was tuned on
  these seeds: the settings are those of PR 11, chosen on its probe worlds.
- Excess error: 0 is the oracle, 1 predicting the mean; "mean" is over the channel groups of PR 9, so the event
  channels are scored apart.

## Results

Mean over 10 seeds. "Seeds" = on how many the full system is better (lower error, higher motif score).

| | shift: PR 9 | full | seeds | events: PR 9 | full | seeds |
| --- | --- | --- | --- | --- | --- | --- |
| **mean** | 0.0305 | **0.0288** | 10 | 0.0322 | **0.0304** | 10 |
| ball | 0.0004 | 0.0002 | 10 | 0.0004 | 0.0001 | 10 |
| lamps | 0.0315 | **0.0163** | 10 | 0.0348 | **0.0175** | 10 |
| noise | 0.0013 | 0.0010 | 10 | 0.0013 | 0.0010 | 10 |
| echo | 0.0470 | 0.0470 | 8 | 0.0517 | 0.0517 | 6 |
| regime | 0.0873 | 0.0871 | 7 | 0.0939 | 0.0939 | 6 |
| shift free / now / later | 0.044 / 0.045 / 0.045 | 0.043 / 0.045 / 0.044 | 8 / 6 / 7 | 0.045 / 0.046 / 0.046 | 0.044 / 0.047 / 0.046 | 8 / 4 / 6 |
| blink, split | 0.75 | **0.97** | 10 | 0.69 | **0.97** | 10 |
| pulse, split | 0.31 | **0.49** | 10 | 0.30 | **0.50** | 10 |
| pulse, whole motif | 0.70 | 0.80 | 10 | 0.68 | 0.80 | 10 |
| kick | 0.992 | 0.9998 | 10 | 0.990 | 0.9997 | 10 |
| effects (both) | | | | 0.0085 | **0.0040** | 10 |
| effect at delay 30 / 300 | | | | 0.0139 / 0.0032 | 0.0050 / 0.0030 | 10 / 8 |
| cues | | | | -0.0008 | -0.0113 | 9 |
| jumping level | | | | 0.0063 | **0.0020** | 10 |

| | `levels.yaml`: PR 9 | full | seeds | phase 1: PR 9 | full | seeds |
| --- | --- | --- | --- | --- | --- | --- |
| **mean** | 0.0188 | **0.0170** | 10 | 0.0105 | **0.0061** | 10 |
| lamps | 0.0283 | 0.0167 | 10 | 0.0295 | 0.0171 | 10 |
| blink, split | 0.81 | 0.97 | 10 | 0.77 | 0.97 | 10 |
| pulse, split | 0.31 | 0.50 | 10 | 0.31 | 0.50 | 10 |
| ms per step | 8.5 | 9.7 | | 8.6 | 9.3 | |

- PR 9's own numbers for its design were 0.031, 0.019 and 0.010 in these worlds: the runs here agree.
- A cue gets a negative excess: the pairer predicts a cue better than the oracle of the world does, because the world's
  oracle for a cue is only its average rate (`probes.delays`: "not exact").
- Who gets the weight in the full system, mean over the second half (events world): ball, lookup 0.99; lamps, counting
  model 0.54, persistence 0.25, sequence 0.17; jumping level, change detector 0.97; effects, sequence 0.64, pairer 0.22,
  bank 0.07; shift_free, bank 0.10 (it predicts about the mean there).

### Taking one unit out

Events world, seeds 500 to 504. Excess error; split scores.

| | mean | ball | lamps | effects | jumps | blink split | pulse split | worse than full on mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PR 9 | 0.0315 | 0.0004 | 0.0332 | 0.0081 | 0.0053 | 0.64 | 0.32 | |
| full | **0.0299** | 0.0002 | 0.0176 | 0.0037 | 0.0016 | 0.97 | 0.49 | |
| without lookup | 0.0300 | 0.0004 | 0.0173 | 0.0038 | 0.0016 | 0.97 | 0.50 | 4 of 5 |
| without counts | 0.0316 | 0.0002 | **0.0345** | 0.0037 | 0.0016 | **0.65** | **0.20** | 5 of 5 |
| without bank | 0.0299 | 0.0002 | 0.0181 | **0.0055** | 0.0016 | 0.97 | 0.49 | 4 of 5 |
| without change | 0.0299 | 0.0002 | 0.0182 | 0.0038 | **0.0051** | 0.97 | 0.49 | 3 of 5 |
| without pairer | 0.0300 | 0.0002 | 0.0175 | **0.0064** | 0.0016 | 0.97 | 0.49 | 3 of 5 |

- Every unit earns its place on its own channels. Only the counting model moves the mean over PR 9's groups, because
  the others work on channels that are tiny there (the ball) or not in it (the event channels).
- Bank and pairer overlap on the effects: either alone gets most of the way.
- Without the counting model the pulse split is *worse* than PR 9 (0.20 against 0.32). Something else among the new
  tools is trusted on that step and is wrong there; not looked into.

### Variations of the shift world

Seeds 510 to 514, one setting of the shift world changed, as in PR 9. Mean excess error over PR 9's groups, the three
shifting channels, and the lamps.

| One thing changed | mean: PR 9 | full | seeds | shifting: PR 9 | full | lamps: PR 9 | full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| phases of 100 steps, not 300 | 0.0333 | **0.0314** | 5 of 5 | 0.060 | 0.059 | 0.0331 | 0.0169 |
| phases of 1,500 steps | 0.0248 | **0.0228** | 5 of 5 | 0.031 | 0.029 | 0.0307 | 0.0177 |
| 80% against 20%, not 95% against 5% | 0.0268 | **0.0249** | 5 of 5 | 0.041 | 0.040 | 0.0330 | 0.0161 |
| lag spread 40%, not 10% | 0.0281 | **0.0265** | 5 of 5 | 0.043 | 0.043 | 0.0330 | 0.0167 |
| lag 200, not 40 | 0.0285 | **0.0267** | 5 of 5 | 0.043 | 0.043 | 0.0337 | 0.0166 |

The PR 9 numbers agree with PR 9's write-up (0.033, 0.025, 0.027, 0.028, 0.028). The gain is the lamps every time; the
shifting channels move by 0.002 at most. Luck against mistake falls from 0.71 to 0.65-0.67 in each, as in the main
world.

## Weak spots of the router, with the units in

Share of the excess error on the three shifting channels (second half, mean over channels and 10 seeds), by steps since
a change. Shift world.

| | PR 9 | full |
| --- | --- | --- |
| to chance, first step | 1.2% | 1.2% |
| to chance, steps 2-12 | 3.7% | 3.7% |
| to the sequence, first step | 2.4% | 2.4% |
| **to the sequence, steps 2-12** | **17%** | **18%** |
| either way, steps 13-25 | 5.1% | 5.2% |
| the rest (steady phases) | 70% | 69% |

Error above the oracle's by steps since the change, shift_free (as in PR 9):

| | 1st | 2-3 | 4-6 | 7-12 | 13-25 |
| --- | --- | --- | --- | --- | --- |
| to chance, PR 9 | 0.53 | 0.27 | 0.12 | 0.07 | 0.06 |
| to chance, full | 0.53 | 0.27 | 0.12 | 0.07 | 0.06 |
| to the sequence, PR 9 | 0.68 | 0.69 | 0.56 | 0.30 | 0.05 |
| to the sequence, full | 0.68 | 0.69 | 0.56 | 0.31 | 0.05 |

- **The new units change nothing here.** None covers these channels except the bank, which only takes some weight in
  the chance phase.
- **Re-lock after a sequence returns is the weak spot worth fixing next among the three.** It is still the gap PR 9
  named: the sequence tool needs about 5 clean steps to find its place. A tool that keeps counting through the random
  phase (PR 9's "next" 1) is aimed at exactly this.
- **The first step after a change is not worth much**: 1 to 2% of the excess on these channels. The ideal observer
  without a signal is as bad on that step (0.55 to chance).
- **The steady phases are the largest part, and not a router problem**: 0.04 to 0.06 is the floor of these tools while
  chance leads, as PR 9 found.
- **Echo and regime** (46% of the excess left over all groups, with the shifting channels another 46%): the weight on
  regime moves within 1 to 2 steps (pick-up below), so the error there is the slow unit not learning the echo rule well,
  not the router.

### Luck against mistake

After one of the largest 5% of errors, the chance that doubt was higher before a mistake than before bad luck:

| | PR 9 | full |
| --- | --- | --- |
| all channels, shift world | 0.71 | 0.66 (lower on 10 of 10) |
| ball | 0.67 | 0.50 |
| pulse lamp | 0.88 | 1.00 |
| blink lamp | 0.96 | 0.92 |

- The fall is the ball: with the lookup table its mistakes are a quarter of what they were (0.0004 to 0.0001 of its
  variance), so its largest errors are nearly all bad luck and there is nothing left to tell apart. On the pulse lamp it
  got better.
- **It does not matter for the error yet**: doubt changes no prediction. It will matter once something acts on it.

### On channels that flash, trust goes to persistence

`test_on_a_flash_channel_the_trust_router_prefers_persistence_to_the_pairer` (slow), router without gate, fast unit,
signals or second round; seed 0, 20,000 steps, second half:

| effect at delay 30 | weight | excess error of the tool alone |
| --- | --- | --- |
| persistence | 0.96 | 1.05 |
| mean | 0.03 | 0.031 |
| bank | 0.01 | 0.016 |
| pairer | 0.01 | **-0.0004** |
| the mixture | | 0.038 |

The router asks which tool's errors are typical for it. Persistence is exactly right on every quiet step, and with
heavy tails (it learns that its errors are spiky) one miss per flash says little. The pairer is a little off on every
step, by its chance of a flash. So the router trusts the tool that is right in the density sense and wrong in the
squared-error sense. The learned gate in the full design undoes some of it (pairer 0.22, effects error halved), not all.
A fix would judge each tool by its own predictive density (the mean-and-variance contract), where the pairer's
variance p(1 - p) is honest and persistence has none.

## Pick-up speed

The PR 12 measurement again, seeds 500 to 504, shift world. Median steps until the right tools hold half the weight
(mean over seeds). "Bank as mean": the decay bank also counts as right in the chance phase. The change detector counts as
right while regime holds still. The PR 9 column reproduces PR 12's numbers.

| Channel, change | PR 9, used | full, used | full, used, bank as mean | PR 9, earned | full, earned, bank as mean |
| --- | --- | --- | --- | --- | --- |
| regime, hold to echo | 1.0 | 1.0 | 1.0 | 1.2 | 1.2 |
| regime, echo to hold | 1.9 | 2.2 | 2.2 | 1.7 | 1.3 |
| shift_free, to sequence | 4.1 | 4.0 | 4.0 | 1.1 | 2.9 |
| shift_free, to chance | 3.4 | 10.5 | 3.6 | 17 | 8.5 |
| shift_now, to sequence | 1.5 | 2.8 | 2.8 | 0.8 | 2.1 |
| shift_now, to chance | 1.2 | 11.3 | 1.4 | 16 | 6.2 |
| shift_later, to sequence | 2.0 | 2.6 | 2.6 | 0.4 | 1.5 |
| shift_later, to chance | 3.5 | 14.6 | 3.5 | 13 | 6.0 |

Share of weight on the right tools, shift_free, by steps since the change ("used"):

| | 0 | 1-2 | 3-5 | 6-11 | 12-24 | 25-59 | 60-149 | 150-299 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| to sequence, PR 9 | 0.33 | 0.38 | 0.50 | 0.76 | 0.95 | 0.94 | 0.91 | 0.86 |
| to sequence, full | 0.32 | 0.37 | 0.48 | 0.74 | 0.94 | 0.92 | 0.87 | 0.78 |
| to chance, PR 9 | 0.02 | 0.28 | 0.48 | 0.58 | 0.66 | 0.72 | 0.75 | 0.78 |
| to chance, full, bank as mean | 0.02 | 0.29 | 0.50 | 0.60 | 0.68 | 0.74 | 0.76 | 0.79 |

- With the units in, weight moves as fast as before; the earned trust alone moves to chance about twice as fast, since
  the bank is a second tool that is right there.
- Going back to the sequence, earned trust is 1 to 2 steps slower than in PR 9. The weight that is used is not.

## Limits

- The events world was built for three of the units, as the probe worlds were; it follows the same rules as their probes.
  It is the only world where the pairer, hazard unit and change detector have anything to do.
- Which channels each unit covers is set by hand by group name. A unit that has to find its channels itself was not
  tried.
- The router uses only the units' means. Their variances are kept (`UnitTool.var`) but unused.
- The lamps are clean in these worlds, so the symbolizer's weakness on noisy lamps (PR 11) does not show here.
- Run in a cloud session on 4 CPUs, torch 2.15.0 from PyPI (the CPU index was not reachable), not on the M4. Times per
  step are with 4 runs at once.

## Tests

`./test`: 377 passed (28 new: `tests/test_tools.py`, `tests/test_events.py`, coverage in `test_trust.py` and
`test_levels.py`). Each was seen to fail before its code existed. Two slow tests in `tests/test_tools.py` (seed 0): the
router hands the jumping level to the change detector and the ball to the lookup table, and the flash-channel weak spot
above. A bug found by the first run of the phase-1 world (a unit for channels the world lacks crashed) has a test that
fails on the old code: `test_a_unit_for_channels_the_world_lacks_covers_nothing_and_says_zero`.

## Reproduce

```bash
S=experiments/2026-12-14-units-in-router.py
P="pr9: config=configs/combined.yaml"; F="full: config=configs/units.yaml"
for w in events shift levels phase1; do uv run python $S $w 500 10 "$P" "$F"; done
U="persistence,mean,sequence,seeker,linear,full"
uv run python $S events 500 5 "no lookup: config=configs/units.yaml levels.use=[$U,counts,bank,change,pairer]" ...
for w in "shift:hold=100" "shift:hold=1500" "shift:shares=[0.2,0.8]" "shift:lag_spread=0.4" "shift:lag=200"; do
  uv run python $S "$w" 510 5 "$P" "$F"; done
uv run python $S shift 500 5 "$F"   # pick-up, with the bank counted as a mean in the chance phase
```

Runs, in `~/devel/basic-units/runs/` (copies of each `results.json` in the project files under
`basic-unit-research/runs/2026-12-14-units-in-router/`):

| | |
| --- | --- |
| events world | `20261214T035853Z-units-router-events-s500-a33faf` |
| shift world | `20261214T044333Z-units-router-shift-s500-175309` |
| world of `levels.yaml` | `20261214T052226Z-units-router-levels-s500-b33d99` |
| world of phase 1 | `20261214T060006Z-units-router-phase1-s500-9a0fb4` |
| one unit out | `20261214T070959Z-units-router-events-s500-9957a6` |
| variations (table order) | `20261214T073621Z-units-router-shift-s510-fac54c`, `20261214T080220Z-units-router-shift-s510-d60941`, `20261214T082943Z-units-router-shift-s510-6d3faa`, `20261214T085541Z-units-router-shift-s510-224b13`, `20261214T092149Z-units-router-shift-s510-41f227` |
| pick-up | `20261214T093945Z-units-router-shift-s500-3c7f32` (the full system on seeds 500-504 again: same numbers as in the shift-world run) |
