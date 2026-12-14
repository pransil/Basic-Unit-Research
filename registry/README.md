# The record

What has been built and tested here, what it is good and bad at, what the evolution of the system
decided and why, and when to look again. Read and written by `basic_units/registry.py`.

- `units/<unit>.yaml`: a unit's strengths and weaknesses, each with the experiment that showed it,
  and `retest_when`. A `code_changed` condition is due when that file's sha256 differs from the one
  recorded; a `note` is a condition a person or a planning session judges.
- `kinds/<kind>.yaml`: a kind of channel the selector finds from statistics alone (flash, level,
  continuous; "... array" for groups of 4 or more). `inherit` is what its groups are born with in
  the next generation; `generations` says what was placed on how many of its groups, and why.
- `sensors/<group>.yaml`: a group of channels as the world lays them out, its kind, and what each
  generation placed on it.

Evolution: a sensor inherits a unit (and variant) placed on it in more than half of a generation's runs;
a kind inherits one placed on more than half of its groups (the start for a sensor never seen). The
sensor's own line comes first.
Inherited units are still tested in every trial,
and dropped when they stop paying. Generation runs use tuning seeds only, never the seeds a result is
scored on.

```bash
uv run python -m basic_units.registry review              # everything, at the start of planning
uv run python -m basic_units.registry due                 # what is due for a look
uv run python -m basic_units.registry kind flash          # what a kind and its sensors inherit
uv run python -m basic_units.registry history lamps       # every generation of one sensor
uv run python -m basic_units.registry find noise          # units whose notes mention it
uv run python -m basic_units.registry since 0             # inheritance gained or lost since
uv run python -m basic_units.registry evolve <generation> <results.json> ...
uv run python -m basic_units.registry stamp               # after a due retest is done
```

Detail per trial (every candidate's gain) stays in the run directories, outside git; the record keeps
summaries and names the runs they came from. When cross-run questions outgrow these commands, the
plan is a SQLite index built from the record and the runs on demand (never edited by hand), with the
YAML staying the record (`docs/decisions/2026-12-14-select-by-utility.md`).
