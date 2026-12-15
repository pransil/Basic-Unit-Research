# The new units placed on channels by utility, two generations, against the hand placement

The user's decision (`docs/decisions/2026-12-14-select-by-utility.md`). Follows `experiments/2026-12-14-units-in-router.md`
(PR 13, the hand placement). Code: `basic_units/selection.py` (trials and selection), `basic_units/registry.py` and
`registry/` (the record). Script: `experiments/2026-12-14-select-by-utility.py` (it reuses the PR 13 script, and its
`table` mode makes the tables below). Configs: `configs/select.yaml` (generation 0), the same with
`levels.select.start=registry` (generation 1), `configs/units.yaml` (hand).

## Answer

1. **Placement by utility does as well as placement by hand.** Mean excess error over seeds 500 to 509, with the number of
   seeds on which it is lower than hand:

   | | events | shift | `levels.yaml` | phase 1 |
   | --- | --- | --- | --- | --- |
   | hand (PR 13) | 0.0304 | 0.0288 | 0.0170 | 0.0061 |
   | generation 0 | 0.0302 (9 of 10) | 0.0289 (3 of 10) | 0.0169 (4 of 10) | **0.0056** (7 of 10) |
   | generation 1 | 0.0304 (7 of 10) | 0.0289 (4 of 10) | 0.0169 (3 of 10) | **0.0057** (6 of 10) |

   The gaps in the first three worlds are within 0.0002, and the seed counts do not lean one way, so those are ties. In
   the phase-1 world, selection is lower, mostly on the lamps (0.0156 against 0.0171, 8 of 10 seeds for generation 0).

2. **Selection finds the hand pairings on its own**, from statistics and gain alone. It finds the lookup table on the
   retina, the counting model on the lamps, the change detector on the jumping level and the pairer on the cues. Most
   other placements are rare one-offs on single seeds, on the shift, echo, regime and noise channels.

3. **It misses one: the pairer on the effects.** In the events world, effect error is 0.0069 (generation 0) and 0.0067
   (generation 1), against 0.0040 by hand. That is worse on 10 of 10 and 9 of 10 seeds. Effect 0 (delay 30) got the
   pairer in only 3 and 5 of 10 runs. Effect 1 (delay 300) got it in none of the 20 runs, or of the 4 tuning runs.
   - For effect 1 the likely cause is too few events. A trial scores 3,000 steps, which hold about 3 effects at delay
     300 (seed 500: 48 effects in 50,000 steps), and that is too few for a gain beating two standard errors.
   - Effect 0 has about 29 effects in a trial, so the cause there is not clear. Not looked into.
   - Mean error does not show this, because the effects are not among the groups it averages over.

4. **Generation 1 is more consistent than generation 0 but not more accurate.**
   - Its inherited placements held on every seed in every world: the lookup table on the retina 10 of 10 (generation 0:
     8 of 10) and the counting model on the lamps 10 of 10 (generation 0: 6 or 7 of 10).
   - It inherits nothing by kind of channel. Only per-sensor inheritance passes anything on (see "The record").
   - Its error matches generation 0's in every world. Scores cover only the second half, and by then generation 0 has
     found the same units. Inheritance should pay off early, in steps 2,000 to 8,000, before the first trial ends. That
     was not measured.

5. **Cost: about 1.1 to 1.3 times hand per step overall**, because of the trials. Events 15.1 against 11.6 ms, shift
   11.6 against 11.1, `levels.yaml` 10.7 against 9.7, phase 1 10.2 against 9.3. These timings were taken with 4 runs at
   once and the hand timings in another batch (PR 13), so treat them as rough. A trial step costs about twice a normal
   step (tuning seed, profiled).

## Set-up

- **Selection** (`basic_units/selection.py`):
  - Every new unit may be placed on every group of channels: the groups as the world lays them out, called sensors here.
    The lookup table and counting model come in two variants, levels and the brightest channel (`cell`).
  - After a warm-up of 2,000 steps, a trial of 6,000 steps runs every 24,000 steps (steps 2,000 and 26,000 in a
    50,000-step run). Candidates run in shadow, unheard by the router.
  - A candidate's gain is the held-out share of the group's variance that it removes from the router's prediction. That
    is beyond what rescaling the prediction removes, measured leave-one-block-out over blocks of 125 steps.
  - Selection is forward, per group. A candidate joins when its gain beats `min_gain` (0.0005) plus its price (0.001
    per 1e5 of cost), and also beats twice its standard error.
  - A placed unit is dropped when removing it costs less than half of `min_gain`.
- **Kinds of channel** come from statistics over the warm-up: flash, level, continuous, and "array" for groups of 4 or
  more channels. The decay bank and the pairer read the flash channels found this way.
- **Generation 0** inherits nothing. It was run on 4 tuning seeds (0 to 3, events world: run
  `20261214T183525Z-select-events-s0-0fc346`) and recorded with `registry evolve 0`. **Generation 1** starts from that
  record.
- **Scored on seeds 500 to 509**, second half of 50,000 steps, as in PR 13. No setting was tuned on them.
- **Hand rows come from PR 13's runs**, after a check: hand on events, seeds 500 to 503, rerun on this branch gives all
  193 scores identical to PR 13's (`20261214T200231Z-select-events-s500-e0c903` against
  `20261214T035853Z-units-router-events-s500-a33faf`).

## Results

Mean over 10 seeds. In brackets: on how many seeds the design is better than hand (lower excess error, higher split
score).

| events | generation 0 | generation 1 | hand | PR 9 |
| --- | --- | --- | --- | --- |
| **mean** | 0.0302 (9) | 0.0304 (7) | 0.0304 | 0.0322 (0) |
| ball | 0.0002 (4) | 0.0002 (1) | 0.0001 | 0.0004 (0) |
| lamps | 0.0158 (8) | 0.0174 (4) | 0.0175 | 0.0348 (0) |
| effects | 0.0069 (0) | 0.0067 (1) | **0.0040** | 0.0085 (0) |
| jumping level | 0.0020 (2) | 0.0020 (5) | 0.0020 | 0.0063 (0) |
| echo / regime | 0.0517 / 0.0938 | 0.0516 / 0.0938 | 0.0517 / 0.0939 | 0.0517 / 0.0939 |
| blink, pulse split | 0.970 (0), 0.490 (2) | 0.972 (2), 0.491 (4) | 0.974, 0.497 | 0.685, 0.302 |

| | shift: gen 0 | gen 1 | hand | `levels.yaml`: gen 0 | gen 1 | hand | phase 1: gen 0 | gen 1 | hand |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **mean** | 0.0289 (3) | 0.0289 (4) | 0.0288 | 0.0169 (4) | 0.0169 (3) | 0.0170 | 0.0056 (7) | 0.0057 (6) | 0.0061 |
| lamps | 0.0165 (3) | 0.0161 (5) | 0.0163 | 0.0157 (5) | 0.0159 (3) | 0.0167 | 0.0156 (8) | 0.0157 (6) | 0.0171 |
| blink split | 0.971 (4) | 0.971 (2) | 0.974 | 0.969 (2) | 0.972 (3) | 0.972 | 0.967 (1) | 0.971 (2) | 0.973 |
| pulse split | 0.491 (5) | 0.492 (4) | 0.495 | 0.486 (2) | 0.489 (3) | 0.497 | 0.482 (2) | 0.494 (5) | 0.496 |

- On the lamps, selection's error is as low as hand's or lower, but its motif split scores are a little lower (by 0.002
  to 0.014), on most seeds. Generation 0 sometimes reads the lamps with the lookup table instead of the counting model
  (3 or 4 of 10 seeds in each world). That lowers squared error but splits motifs less well.
- Runs (outside git, `~/devel/basic-units/runs/`): events `20261214T2016..` to `2107..` (`select-events-s500`, `s504`,
  `s508`), shift `20261214T2117..` to `2157..`, `levels.yaml` `20261214T2206..` to `2243..`, phase 1 `20261214T2251..` to
  `2326..`. Each `results.json` holds every trial's gains, removal losses and decisions.

### What was placed

Number of runs, of 10, with each placement at the end of the run. Placements found in only one run are left out.

| | events: gen 0 | gen 1 | shift: gen 0 | gen 1 | `levels.yaml`: gen 0 | gen 1 | phase 1: gen 0 | gen 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lookup (cell) on retina | 8 | 10 | 8 | 10 | 8 | 10 | 8 | 10 |
| counts (levels) on lamps | 7 | 10 | 6 | 10 | 6 | 10 | 7 | 10 |
| lookup (levels) on lamps | 3 | | 4 | | 4 | | 3 | |
| change on jumping level | 10 | 10 | | | | | | |
| pairer on cue 0 | 10 | 9 | | | | | | |
| bank on cue 0 | 7 | 6 | | | | | | |
| pairer on effect 0 | 3 | 5 | | | | | | |
| lookup (levels) on the 3 shifting channels (placements, summed) | 7 | 7 | 7 | 5 | | | | |
| change on regime | | | 2 | 2 | | | | |

## The record

- **Per kind of channel, generation 0 passed on nothing.** No unit was placed on more than half the groups of any kind.
  For example, "flash" holds the lamps, two signals, two cues, two effects and two decoys, and each needs something
  different.
- So **a sensor now inherits what was placed on it in more than half of the runs**. Kinds remain the fallback for
  sensors the record has never seen.
- Generation 0 passed on four pairings: the lookup table (cell) to the retina, the counting model to the lamps, the
  change detector to the jumping level, and the pairer to cue 0 (`registry/sensors/`).
- Queries for planning: `registry review`, `due`, `kind`, `history`, `find` and `since` (`registry/README.md`).

## What this does not show

- That inheritance helps. Its benefit should come before the first trial ends, and these scores cover only the second
  half.
- That placement can find specialized units for a new modality. The units on offer are the six from PR 11; selection
  only chose among them.

## Next

- Score the early part of a run (steps 2,000 to 8,000) for generation 0 against generation 1. That would show whether
  inheritance is worth having.
- Let trials see enough events: score the pairer on events rather than steps, or give a trial more time on flash
  groups that are quiet. Also find out why effect 0, which has enough events, often goes without the pairer. Then rerun the events world: the effects are where selection loses to hand.
