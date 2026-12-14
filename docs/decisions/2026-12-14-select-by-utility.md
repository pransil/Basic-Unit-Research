# Place units on channels by utility, evolve them, and keep a record

**Decided by the user on 2026-12-14**, in a message relayed to this session by the project coordinator (not seen here
first-hand). SPEC.md is unchanged.

- Channels are not to be given units by hand but by utility.
- Choices that are "like evolution" are fine: sensors paired with specialized structures, especially at the lower levels,
  revisited periodically but rarely, evolving over many generations toward something like a mixture of experts where
  channels of different modality get units specialized for them.
- Keep a record of channels, sensors and units that have been developed and tested: strengths and weaknesses of each,
  why decisions were made about how to evolve each, and what conditions would warrant a retest or further evolution.
  Review it periodically during planning.

## The format of the record

Asked on a decision card (YAML files in the repo, SQLite, or both; YAML recommended, since a diff of a generation then
shows what changed and why, and the record is small). **Not answered yet**; built as YAML under `registry/` on the
recommendation. Easy to change: `basic_units/registry.py` is the only reader and writer.

## Choices made in this thread, not by the user

- **Utility is held-out gain in prediction**, beyond what rescaling the current mix gives, scored in rare trials while
  candidates run in shadow (unheard by the router). Forward selection per group of channels, a price per unit of cost,
  and a candidate must beat 2 standard errors over blocks (`basic_units/selection.py`).
- **Kinds of channel come from statistics alone** (flash, level, continuous, "array" for 4 or more channels), not from
  names.
- **Evolution is a rule**: a sensor (a group of channels as the world lays it out) inherits a unit placed on it in more
  than half of a generation's runs; a kind inherits one placed on more than half of its groups, as the start for a sensor
  never seen. Per kind alone was the first design; generation 0 showed it passes on nothing, because one kind (flash:
  lamps, cues, effects, decoys, signals) holds groups with different needs.
- **Generations run on tuning seeds** (events world, seeds 0 to 3), never on the seeds results are scored on (500 to 509).
- **Planning starts with `registry review`** (CLAUDE.md).
