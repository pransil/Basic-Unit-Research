# Wire the new units into the combined router

**Decided by the user on 2026-12-14**, on a decision card in the project chat (relayed to this session by the project
coordinator, not seen here first-hand). SPEC.md is unchanged.

- Put the six units of PR 11 (lookup table, decay bank, change detector, counting model, hazard unit, cue-effect pairer)
  into the combined router of PR 9 (`configs/combined.yaml`).
- Test whether the whole beats the PR 9 design in every world, with many seeds, and say which of the router's known weak
  spots matter once the units are in. Rerun the pick-up speed measurement of PR 12.

## Choices made in this thread, not by the user

- **The units are tools of the first round only**, next to the six of PR 9. The second round is unchanged.
- **Each unit covers some channels** (`basic_units/tools.py`, `levels.units` in `configs/base.yaml`): the lookup table
  the ball, the counting model the lamps, the change detector the level-like channels, the pairer the channels that
  flash, the decay bank every channel. The router gives a tool no trust where it does not cover. The channel kinds are
  assigned by hand, by group name.
- **The hazard unit comes in through the pairer**, which runs one per pair of flash channels. On its own it needs to be
  told the pair.
- **A fourth world, `configs/events.yaml`**: the shift world plus two cue-effect pairs (delays 30 and 300, 30% of effects
  omitted), two decoys and a jumping level (`basic_units/world/events.py`). The three worlds of PR 9 hold nothing for the
  pairer, the hazard unit or the change detector, so without it they could only show that those units do no harm.
- The router still uses each tool's mean only. Using the units' own variances is the contract work, left for later.
