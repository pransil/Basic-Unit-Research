# Selection that waits for events, and what inheritance buys early in a run

The user asked for both next steps of `experiments/2026-12-14-select-by-utility.md` (PR 15): fix the pairer being
missed on the effects, and measure whether inheritance helps early in a run. Script:
`experiments/2026-12-14-select-by-utility.py`, which now also scores steps 2,000-8,000 ("early", before the first
trial ends) and 8,000-25,000 ("middle"). Code: `basic_units/selection.py` (`events`, `longest`).

## Answer

1. **The pairer is now placed on the delay-30 effect in 10 of 10 runs, up from 3 of 10.** Events world, seeds 500 to
   509, generation 0 with the fix:
   - Effects error: 0.0043, against 0.0069 before the fix and 0.0040 by hand.
   - Mean error: 0.0302, lower than hand on 10 of 10 seeds.

   The cause was noise, not price. On the effect, the pairer's held-out gain was real: 0.0059 on the 3,000 scored steps
   of a trial (tuning seed). But its standard error over blocks was 0.0041, so it failed the "two standard errors" bar.
   Now the trial of a group of flash channels with fewer than 60 events in its scored part stays open, with its
   candidates in shadow. It closes when the group has seen 60 events, or 18,000 steps after the trial began. Every other
   group is decided when the window ends, as before.

2. **Correction to PR 15: the delay-300 effect was never a real miss.** Even by hand, the pairer barely helps it: 0.0030
   against 0.0032 without it in PR 13 (`experiments/2026-12-14-units-in-router.md`). Only the delay-30 miss cost
   anything.

3. **Inheritance helps early in a run.** In steps 2,000 to 8,000, generation 1 (born with the record's placements) has
   lower error than generation 0 on 10 of 10 seeds in both worlds tried. Its error on the ball, the lamps and the
   jumping level is about half of generation 0's:

   | steps 2,000-8,000 | ball | lamps | jumping level | mean |
   | --- | --- | --- | --- | --- |
   | events: hand | 0.0003 | 0.0217 | 0.0037 | 0.1985 |
   | events: generation 0 | 0.0036 | 0.0608 | 0.0114 | 0.2029 |
   | events: generation 1 | 0.0015 (10 of 10) | 0.0292 (10 of 10) | 0.0041 (10 of 10) | 0.1989 (10 of 10) |
   | shift: hand | 0.0003 | 0.0224 | | 0.1912 |
   | shift: generation 0 | 0.0034 | 0.0582 | | 0.1964 |
   | shift: generation 1 | 0.0016 (10 of 10) | 0.0286 (10 of 10) | | 0.1923 (10 of 10) |

   (In brackets: on how many seeds generation 1 is lower than generation 0.)

   - **Hand is still lower than generation 1 early on.** Hand has its units from step 0, while generation 1 places
     them at the end of the warm-up (step 2,000), when the kinds of channel are known. The units also have less time to
     learn.
   - **From step 8,000 the gap mostly closes.** In steps 8,000 to 25,000, generation 1 is lower than generation 0 on
     9 and 7 of 10 seeds, and on the ball 10 of 10 in both worlds. In the second half the three are within noise, as in
     PR 15.
   - **The mean over groups is dominated by echo and regime early on** (echo about 0.75 to 0.8, regime about 0.96 in the shift world), which no new unit touches.
     So the per-group columns show the effect better than the mean does.

## Set-up

- **Fix runs:** events world, 50,000 steps, seeds 500 to 509, `configs/select.yaml` with `levels.select.events=60
  levels.select.longest=18000`. Compared with PR 15's generation 0 and hand runs on the same seeds. The two settings were
  chosen on tuning seeds 0 to 3 only.
  - 60 events: the effect's standard error needs to shrink by about 1.4 to pass, so about twice the 29 events of a
    window.
  - The cap of 18,000 steps keeps a trial from running into the next one (24,000 apart).
- **Early runs:** events and shift worlds, 26,000 steps, seeds 500 to 509:
  - hand (`configs/units.yaml`)
  - generation 0 (`configs/select.yaml`)
  - generation 1 (the same with `start=registry`, the generation-0 record of PR 15)

  All three without the fix, so that only inheritance differs. Runs: `20261215T025300Z-select-events-s508-2e7c0a`, `20261215T025713Z-select-events-s500-dbd5fc`, `20261215T030136Z-select-events-s504-1530cb`, `20261215T030704Z-select-events-s500-ba5ca8`, `20261215T031246Z-select-events-s504-a25e83`, `20261215T031835Z-select-events-s500-1704c2`, `20261215T032415Z-select-events-s504-f28cd9`, `20261215T032948Z-select-events-s508-d6e299`, `20261215T033439Z-select-shift-s508-7785b5`, `20261215T033814Z-select-shift-s500-8c0bb3`, `20261215T034144Z-select-shift-s504-d7fccf`, `20261215T034633Z-select-shift-s500-178324`, `20261215T035104Z-select-shift-s504-5f7ea2`, `20261215T035545Z-select-shift-s500-e99fa7`, `20261215T040025Z-select-shift-s504-3c6183`, `20261215T040454Z-select-shift-s508-dcf965`. A run of 26,000 steps draws a different stream from one
  of 50,000 on the same seed, so these numbers are comparable only with each other.
- Excess error, as in PR 15: 0 is the oracle, 1 predicting the mean, per group in units of its variance. A group that
  does not move inside a window counts as missing in that window's mean. In short windows this can be regime or the
  steady level.

## Results: the fix

Events world, 10 seeds, second half. In brackets: seeds better than hand.

| | generation 0 | generation 0, with the fix | hand |
| --- | --- | --- | --- |
| **mean** | 0.0302 (9) | 0.0302 (10) | 0.0304 |
| lamps | 0.0158 (8) | 0.0155 (8) | 0.0175 |
| **effects** | 0.0069 (0) | **0.0043** (5) | 0.0040 |
| jumping level | 0.0020 (2) | 0.0020 (3) | 0.0020 |
| blink, pulse split | 0.970 (0), 0.490 (2) | 0.970 (0), 0.491 (2) | 0.974, 0.497 |
| pairer on effect 0 | 3 of 10 | **10 of 10** | by hand |

- The pairer is also placed on cue 0 in 10 of 10 runs, on effect 1 in 1, and on cue 1 in 1.
- With the fix, a cue or lamp group may also be decided later than the window's end. On the tuning seeds the pairer's
  place on cue 0 was settled 1,100 to 1,350 steps after the window.
- Runs: `20261215T022725Z-select-events-s500-5e159e`, `20261215T024021Z-select-events-s504-f720b2`, `20261215T025300Z-select-events-s508-2e7c0a` (design `gen0e`); tuning `20261215T021407Z-select-events-s0-6a63fa`.

## The record

- `pairer`: its weakness "selection misses it on the effects" is fixed for the delay-30 effect. The note on how to
  retest it is now closed by this experiment.
- **Generation 1** ran on tuning seeds 0 to 3 with the fix, starting from the generation-0 record (run
  `20261215T041644Z-select-events-s0-02c4a0`), and was recorded with `registry evolve 1`. `registry since 0` shows what
  it passed on:
  - effect 0 gained the pairer (4 of 4 runs);
  - cue 0 gained the decay bank (4 of 4) and kept the pairer (3 of 4).
  No kind of channel inherits anything yet; every line is per sensor.
- `configs/select_events.yaml` is the set-up for the next generation: the fix, plus starting from the record.
- The unit entries for the lookup table, counting model, change detector and pairer now carry these results.

## Next

- Place inherited units from step 0, by sensor name, before the kinds of channel are known. That would close what is
  left of hand's early lead, since names are fixed by the world's layout and need no statistics.
