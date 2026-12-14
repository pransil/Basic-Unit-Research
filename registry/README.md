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

Evolution: a unit (and variant) is inherited by a kind when the selector placed it on more than half
of that kind's groups over a generation's runs. Inherited units are still tested in every trial,
and dropped when they stop paying. Generation runs use tuning seeds only, never the seeds a result is
scored on.

```bash
uv run python -m basic_units.registry review                        # at the start of planning
uv run python -m basic_units.registry evolve <generation> <results.json> ...
uv run python -m basic_units.registry stamp                         # after a due retest is done
```
