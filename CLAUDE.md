# CLAUDE.md

Guidance for Claude Code sessions in this repo.

## What this is

Research on basic neural units for predicting the next state of the world: slow backprop units,
time-dependent (leaky) units, fast one-shot units that decay unless they keep helping prediction,
and gates that weight them. Tiny PyTorch models on a rule-driven 1-D toy world, learned online.
**`SPEC.md` is the design and milestone plan.** Its §1 states the mission, goals (G1 to G7) and principles
(P1 to P12); §7.4 is the win rule between designs; §7.5 how experiments are designed; §11 who decides what and how
worlds are designed. Read §1 before planning anything. The research review behind it is linked at the top of SPEC.md.
Physics-constrained prediction (MuJoCo) lives in `basic_units/physics/`. Runs on an Apple M4 (36 GB); tests run on CPU.

## The floor: every change

1. **Branch, then PR into `main`.** Work on a branch (`<topic>`), push it, open a PR, merge on
   green CI. No direct pushes to `main` once CI exists (M0).
2. **Tests first, through `./test`.** Every new module arrives with tests that were seen to fail
   first. Never run bare `pytest` as the definition of passing.
3. **SPEC §1 and §9 items and SPEC.md itself are the user's call.** Ask with options and a
   recommendation, then record the answer in `docs/decisions/<YYYY-MM-DD>-<slug>.md`. Every PR lists the
   choices made in the session, not by the user, under "Choices made in this thread, not by the user" (SPEC §11.1).
4. **A claim needs an artifact.** "Works", "learns" and "beats persistence" cite a test, a `./test`
   RESULT line, or a run's `metrics.jsonl`. Reading code shows what *can* happen; only an
   artifact shows what *did*.

Single session by default. If several sessions ever work here at once, adopt the worktree-lane
rules from `pransil/jepa-world-1` (`docs/process/LANES.md`) before starting.

## Planning starts with the record

`registry/` records every unit, kind of channel and sensor: strengths and weaknesses with their
evidence, what each generation of selection placed and why, and when to look again. At the start of
planning a milestone or experiment, run `uv run python -m basic_units.registry review` and weigh
what it lists as due; `kind`, `history`, `find` and `since` answer narrower questions (when
choosing tests or changing the architecture, query the record before reading code). After an experiment that tests a unit, add what it showed to that unit's
entry (with the write-up as evidence), and `stamp` once a due retest is done. Placement on channels
is by utility (`basic_units/selection.py`), never by hand; a new generation is `registry evolve`
on tuning-seed runs.

## Commands (from M0)

```bash
uv sync                 # create/refresh .venv
./test                  # lint + fast tier (CPU, target < 20s). This is what CI runs.
./test all              # + slow tier (real learning runs)
./test -k fast_unit     # fast tier, filtered (any pytest args)
./test fix              # ruff format + autofix
uv run python -m basic_units.run --config configs/x.yaml [--set key=value]
```

Use `uv add <pkg>` for a dependency (commit `pyproject.toml` and `uv.lock`). On Linux CI, torch
comes from the PyTorch CPU index so CI doesn't pull CUDA (copy that `pyproject.toml` block from
jepa-world-1).

## Layout

See SPEC §10. One package, `basic_units/`: `world/`, `units/`, `models.py`, `run.py`, `eval.py`,
`utils/`. Configs in `configs/` (`base.yaml` = SPEC defaults). One test file per module.

## Testing: what matters, fast

- **Fast tier (default):** CPU, tiny sizes, fixed seeds, under 1s each. Anything slower is marked
  `slow`.
- **Test invariants, not golden numbers:** shapes, determinism by seed, bounds (ball in track,
  gate in [0, 1], tau > dt), formulas (decay, credit, Euler step), no target seen before its
  prediction is logged, every loss term logged.
- Learning claims (loss falls, memory kept or dropped) are `slow` tests with a fixed seed and a
  loose threshold, and they also name the run that showed it.

## Working rules

- **Check library APIs against the installed version, never memory.** Versions are in `uv.lock`.
- **fp32.** Decide CPU vs MPS by benchmark (SPEC §9.6), and record it as a decision.
- **One file per experiment, decision and milestone summary**, named `<YYYY-MM-DD>-<slug>.md`. No
  shared index tables.
- **Runs live outside git** (default `~/devel/basic-units/runs/`), one dir per run with the
  resolved config, git SHA, seed and `metrics.jsonl`.
- **Experiments follow SPEC §7.5**: pre-register (outcome, metric, threshold, seeds, what would drop the idea), check
  the instrument with a positive control, count the events, test for leaks, compare with the simplest strong
  baseline, state the budget. A result that would change direction gets an independent critic (P12).
- **A new world or world version follows the checklist in SPEC §11.3.**
- For anything beyond a one-line fix: say the outcome in one testable sentence, list units with
  their inputs and outputs, write the tests, see them fail, then write the code. The `/builder`,
  `/experiment` and `/verify` skills in `pransil/jepa-world-1/.claude/skills/` are the model for
  this; adapt them here before relying on them.
