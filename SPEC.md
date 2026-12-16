# SPEC: Basic units for predicting the next state of the world

Version 2 (2026-12-16): §1, §7.4, §7.5 and §11 are new; the rest is the phase 1 design.

Design and milestone plan. The research review behind it is the "Back to Basics" doc
(https://claude.ai/artifact/Ptbp5rR19mTp3N3bBs9VyK); section numbers below say "review §n" where
they lean on it. **Changing what this file says the system does is the user's call** (§11).

## 1. Mission, goals and principles

Version 2 of this section (2026-12-16) comes from the "How we decide" doc
(https://claude.ai/artifact/39psiUMLsyNk8uAQCzjcMQ), as edited and approved by the user. Their answers are recorded in
`docs/decisions/2026-12-16-how-we-decide.md`.

**Mission:** predict the coming states of a partly observed world, with an honest measure of uncertainty, well
enough to reach goals in it, using a small set of basic units placed where they earn their keep.

### 1.1 Goals, in priority order

Prediction matters most, because it directly decides how well goals are reached. Prediction with uncertainty (G1,
G2) ranks above goals (G6) until the worlds have goals. There are no goal behaviours yet; they come later.

| # | Goal | How it is measured |
| --- | --- | --- |
| G1 | Predict the next state of the world (SoW) from sensors, with zero error where possible | Prequential error as a ratio to the oracle and to persistence, plus external baselines (§7) |
| G2 | When prediction is uncertain, tell apart what is unknown because of randomness from what is unknown because information is incomplete. **G2.1** When prediction is uncertain, predict several possible future SoWs, each with a probability. **G2.2** Every predicted SoW must follow the rules of physics | Bits (Gaussian NLL, or the code length under the predicted mixture) next to MSE; calibration |
| G3 | Learn what to attend to and what to ignore | Precision on noise and decoy channels falls toward zero; a lamp gains precision only while it carries information; under a sensing budget, the right thing is read at the moments that matter |
| G4 | Find whether a variety of units is needed, and the smallest set that does the job, placed on channels by utility | Gain per unit in the registry, against the baseline panel |
| G5 | Adapt fast: SoW predictions can change quickly because of unexpected input. Regime changes are picked up as soon as possible, and a pattern is learned from one or two examples | Steps to recover after a change, against the oracle; error on a pattern's 1st, 2nd and 5th occurrence |
| G6 | Serve goals: good prediction is necessary but not sufficient. Act to reach goals and to reduce uncertainty when it matters to a goal, with effort that follows importance | Not yet. No world gets a goal or a reward until SoW prediction is good with several SoW hypotheses, each with a probability (G2.1) |
| G7 | Predict the next *states*, over the horizons a goal needs, not only the next step. The probabilities of the predicted SoWs will likely fall the farther ahead they are | Error and bits at several horizons (for example 1, 10 and 30 steps) |

### 1.2 Principles

| # | Principle |
| --- | --- |
| P1 | Performance comes before biological plausibility |
| P2 | Build in what is known. If a robot in the real world would do better by building in physics (gravity, f = ma, friction), do it here. Predictions must stay inside what is physically possible (G2.2). Built-in physics models are units like any other: they enter the pool and earn their place by utility (P6), not as fixed structure outside selection |
| P3 | Simple before complex. Apply the tool that cuts the error most, then the best tool for what is left, and stop when the remaining error no longer matters to the goal |
| P4 | Average the tools while examples are few, and choose later |
| P5 | The weights of the tools must be able to change quickly. "Weights" here means the importance a signal is given right now, similar to attention, not the long-term learned weights |
| P6 | Units go on channels by utility, never by hand. Selection runs like evolution, over generations, and is revisited rarely. Keep a record of every unit, kind and sensor (`registry/`) |
| P7 | Uncertainty is acceptable when it does not affect the goal. When it does, plan actions that reduce it |
| P8 | Effort follows importance. Critical goals get more compute, more tries and more creativity when progress stalls |
| P9 | PyTorch and NumPy, unless there is a good reason otherwise. Outside libraries are fine for one-off comparisons, and anything that earns a place moves to PyTorch or NumPy. MuJoCo is the physics simulator (`docs/decisions/2026-12-16-simulator-mujoco.md`) |
| P10 | Choose hardware and tools by benchmark, not by expectation |
| P11 | Evidence over argument: tests first, and every claim cites an artifact (a test, a RESULT line or a run's metrics) |
| P12 | A result that would change direction gets an independent critic before it is acted on |

### 1.3 Phase 1

Phase 1 (§2 to §8) worked on the units themselves, so its prediction target was the **raw next observation**.
Latent (JEPA-style) targets, top-down predictive coding and action come in later phases. Physics-constrained
prediction lives in `basic_units/physics/` (`docs/decisions/2026-12-16-physics-here-and-world-v2.md`).

The phase 1 units:

| Unit | Learns | Forgets | Review |
| --- | --- | --- | --- |
| Slow unit | Slowly, by backprop through time | Only by being overwritten | §3, §4 |
| Time-dependent unit | Same, with a leak time constant tau (fixed or learned) | Leak | §3 |
| Fast unit | One-shot, written on surprise | Decays unless it keeps helping prediction | §4 |
| Gate / arbiter | Weights fast vs slow, per step (and later per feature) | n/a | §5 |
| Precision weights | Per-channel importance of prediction error | n/a | §1 |

## 2. Environment

- Python 3.12, PyTorch, NumPy, managed with `uv`. No other ML framework. MuJoCo 4.1 for physics.
- Runs locally on an Apple M4 MacBook Pro, 36 GB unified memory. Tests run on CPU.
- These models are tiny (thousands of parameters) and step one observation at a time. Expect CPU
  to beat MPS here, but benchmark before choosing (§9.6). fp32 throughout.
- Check every library API against the installed version (`uv.lock`), never from memory.

## 3. The world

A rule-driven 1-D world, generated by a NumPy class from a config and a seed. It stacks behaviours
of increasing subtlety so each unit type has something it should be best at (review §6).

### 3.1 Layers

| Layer | Rule | Starting values | Targets |
| --- | --- | --- | --- |
| 0. Big picture | A ball moves on a track of `N_CELLS` cells with constant speed and bounces off both walls | `N_CELLS = 16`, speed 1 cell/step | Slow unit |
| 1. Motifs | Fixed short sequences that start at random times (Poisson per motif). Each motif has its own rate: frequent, rare, or once only | 4 motifs; mean gaps 40, 150, 600 steps, plus 1 one-off | Fast units: keep frequent ones, let one-offs fade |
| 2. Variants | Each motif has 2 to 3 variants with small differences, chosen by a cue that is visible before or at motif onset | e.g. a kick's strength set by the ball's cell; a blink's timing set by a context lamp | Higher level, slow; contrastive learning later |
| Noise | Channels with no rule | 8 channels, N(0, 1) | Precision weights should go to ~0 |

Example motifs (starting set, all `[OPEN]` in detail, §9.1):

- **Blink**: a lamp channel shows a fixed 3-step pattern, e.g. (1, 0, 1).
- **Kick**: the ball's direction reverses mid-track; variant = how many cells it jumps.
- **Pulse**: a second lamp ramps up over 4 steps and drops; variant = ramp length.
- **One-off**: a unique pattern that appears once in the stream and never again.

### 3.2 Observation

Per step, a float32 vector:

- 16 "retina" channels: a Gaussian bump (sigma = 0.7 cells) centred on the ball.
- `N_LAMPS` lamp channels (starting value 3): motif and cue signals.
- 8 noise channels.

Total 27 at the starting values. The world also returns ground truth per step: ball cell and
direction, active motif id, motif variant, step within motif, and the cue value.

### 3.3 Streams and splits

The world is one long stream per seed (default 50,000 steps), learned online in time order. Train
and evaluation use different seeds. Because learning is online, the main score is the error made
**before** each step's target is seen (prequential), averaged over windows.

### 3.4 Oracle

The generator knows its own rules, so an oracle predictor gives the lowest achievable error given
what is observable (motif onsets are random, so even the oracle errs at onset). Every model is
reported as a ratio to the oracle's error (§7).

## 4. Units and models

### 4.1 Slow / time-dependent unit

Leaky-integrator RNN cell (CTRNN, Euler step), review §3:

    x_{t+1} = x_t + (dt / tau) * (-x_t + W sigma(x_t) + U o_t + b)

- `tau` per unit, learned through a softplus so tau > dt stays true; `tau = dt` reduces to a plain
  RNN step (tested).
- Readout: linear, hidden -> next observation.
- Trained online by SGD or Adam with truncated BPTT over a window of `K` steps (§9.2).

### 4.2 Fast unit (episodic memory with credit)

A bank of at most `M_MAX` memories, review §4. Each memory i holds a key k_i, a value v_i, a
strength s_i and a credit c_i.

- **Write**: when the slow prediction's error (precision-weighted, if on) is above `theta_write`,
  store key = the current context (§9.3), value = the observed next observation minus the slow
  prediction (the residual).
- **Read**: similarity-weighted sum of values, weights = s_i * softmax(sim(q, k_i) / temp).
- **Credit** (usefulness), per step for memories that took part in the read:

      c_i <- beta * c_i + (1 - beta) * (e_without_i - e_with_i)

- **Decay**:

      s_i <- s_i * exp(-lambda * softplus(-c_i))

  so a memory that keeps helping barely decays, and one that does not fades. Below `s_min` it is
  deleted. With `M_MAX` full, the weakest memory is replaced.
- M1 (control) uses the same bank with a fixed decay `s_i <- gamma * s_i` and no credit.

### 4.3 Gate

Prediction = slow prediction + g_t * fast read (the fast unit predicts the slow unit's residual).

- **Reliability gate** (no parameters): g_t from running mean squared errors of slow-alone vs
  slow+fast predictions, as an inverse-variance weight.
- **Learned gate**: small MLP on (slow hidden state, recent errors) -> g_t in (0, 1).
- Later: one g per output channel.

### 4.4 Precision weights (+P)

A learned log-variance per observation channel, trained by Gaussian NLL, with a penalty or prior
so the model cannot call everything noise (review §1). Precision weights both the loss and the
write threshold.

### 4.5 Models compared

| ID | Slow | Fast | Gate |
| --- | --- | --- | --- |
| M0 | §4.1 | none | none |
| M1 | §4.1 | §4.2 with fixed decay | reliability |
| M2 | §4.1 | §4.2 with credit decay | reliability |
| M3 | §4.1 | §4.2 with credit decay | learned |
| any +P | | | adds §4.4 |

## 5. Losses

- Slow unit: MSE (or Gaussian NLL with +P) of the next observation, through truncated BPTT.
- Fast unit: no gradient; it learns by writing and by credit.
- Learned gate: same prediction loss, gradient into the gate only.
- Log every term every step (or every logging interval), separately.

## 6. Running

- One entry point: `uv run python -m basic_units.run --config configs/<x>.yaml [--set k=v]`.
- `configs/base.yaml` holds every default from this spec; one YAML per experiment inherits it.
- Each run writes a run dir (outside git) with the resolved config, git SHA, seed and
  `metrics.jsonl`. Runs are reproducible from those.

## 7. Evaluation

### 7.1 Baselines, reported with every result

- **Oracle** (§3.4): the floor.
- **Persistence**: predict o_{t+1} = o_t.
- **Linear AR**: least squares on the last `K` observations.

### 7.2 Phase 1 metrics (each over at least 5 seeds; mean and spread)

- Prequential next-step MSE, overall and per channel group (retina, lamps, noise), as a ratio to
  the oracle.
- Error by layer: during motifs vs between them; per motif; per variant.
- Learning speed: error on each motif's 1st, 2nd and 5th occurrence.
- Memory hygiene: live memories over time; share of live memories that helped in the last `N`
  steps; time for a one-off's memory to fall below `s_min`.
- Gate trajectory around motif occurrences.
- Precision assigned to noise and lamp channels over time (+P).
- Cost: wall-clock per step, parameter count.

### 7.3 Phase 1 hypotheses

1. M2 predicts a motif well from its 2nd occurrence; M0 needs many more.
2. M2 keeps memories of frequent motifs and drops one-offs, matching M1's error with fewer live
   memories.
3. With +P, noise-channel precision falls toward zero, and a lamp's precision rises only while it
   carries information.

### 7.4 Win rule

A design replaces the current one when all of the following hold. The rule holds until goal behaviour is
introduced (G6), when it will change.

1. **It is better on the primary metric.** That metric is prequential bits per step on held-out seeds, with the MSE ratio to the oracle reported next to it. The mean difference, paired by seed, is more than 2 standard errors, over at least 5 seeds never used for tuning.
2. **It does no harm elsewhere.** On every other world it is no more than 2% worse than the current design. It never loses to persistence.
3. **It holds up on a held-out world**, one that no unit was designed for.
4. **Its cost is in proportion.** If it more than doubles the milliseconds per step, the user weighs the gain.
5. **On a tie, the simpler design stays.**
6. **An ablation shows which part carries the gain** when the design combines several parts.

### 7.5 How experiments are designed

An experiment answers one question that a goal or a decision needs. Its method and pass mark are written down
before it runs.

1. **Pre-register.** In the experiment file, before running, write:
    - the outcome as one testable sentence;
    - the metric and the threshold;
    - the seeds;
    - the result that would drop the idea.
2. **Tests come first,** and are seen to fail before the code is written.
3. **Tune and score on separate seeds.** In practice, tuning uses seeds 0 to 3, and scoring uses 500 to 504 or 100 to 109.
4. **Report at least 5 seeds,** with the mean and the spread. Report the oracle, persistence and linear AR with every result, plus the baseline panel where it applies.
5. **Score prequentially.** A prediction is logged before its target is seen, and every loss term is logged.
6. **Check the instrument first.** Run a positive control, a known difference that the metric must detect.
7. **Count the events.** Report the pushes, motif occurrences or regime changes per seed. Too few to separate at 2 standard errors means more seeds or longer streams, not a claim.
8. **Check for leaks.** Write a test that no input carries information about the future.
9. **Compare with the simplest strong baseline** that has the same information, for example a plain Kalman filter for physics worlds.
10. **State the compute budget up front.**
11. **Send results that change direction to an independent critic** (P12).
12. **Keep the records.**
    - Runs live outside git, each with its config, git SHA, seed and `metrics.jsonl`.
    - Write one file per experiment.
    - Update the registry entry of each unit the experiment tested, and stamp the retests it completed.

## 8. Milestones

Each milestone ends with tests that pass (`./test`) and a short summary in `docs/milestones/`.

- **M0 Scaffold.** `uv` project, `./test`, CI (fast tier), config loader (base + overrides), seeds,
  run dirs. *Tests:* config inheritance and `--set`; same seed gives same numbers.
- **M1 World.** Generator for layers 0 to 2 and noise, ground truth, oracle. *Tests:* determinism
  by seed; ball stays in bounds and bounces; motif onset rates match config within tolerance;
  variant follows cue; one-off appears exactly once; oracle error <= persistence error.
- **M2 Harness and baselines.** Online loop, prequential metrics, persistence, linear AR, oracle,
  metrics by layer and occurrence. *Tests:* metric functions on hand-made streams; no target is
  seen before its prediction is logged.
- **M3 Slow unit (M0).** §4.1 cell, readout, truncated BPTT. *Tests:* `tau = dt` equals a plain RNN
  step; tau stays > dt; loss falls on layer 0 alone (slow tier).
- **M4 Fast unit, fixed decay, reliability gate (M1).** *Tests:* write only above threshold; read
  returns a stored value on an exact key; strength follows the fixed decay; gate in [0, 1].
- **M5 Credit decay (M2).** *Tests:* a memory that always helps keeps s near 1; one that never
  helps falls below `s_min` within the expected number of steps (from the formula); deletion and
  replacement at `M_MAX`.
- **M6 Learned gate (M3) and precision (+P).** *Tests:* gate gradient reaches only the gate;
  precision on a pure-noise channel falls on a toy stream.
- **M7 Phase 1 comparison.** Runs for §7.3, written up in `experiments/`.
- **Later (not this spec):** JEPA latent targets (with EMA target and a collapse guard), a two-level
  predictive-coding stack, an action that moves a sensor window (active inference), LTC/CfC units
  via `ncps`, contrastive learning for layer 2.

## 9. Open design questions (the user's call)

1. Exact motif set, rates and variant rules (§3.1). Starting values above.
   **Decided:** `docs/decisions/2026-12-12-motif-set.md`.
2. Online learning schedule: truncated BPTT window `K` and update every step vs every `K` steps.
   **Decided:** `docs/decisions/2026-12-13-bptt-schedule.md`.
3. Memory key: a window of raw observations, or the slow unit's hidden state.
   **Decided:** `docs/decisions/2026-12-13-memory-key.md` (neither: recent errors).
4. Credit counterfactual: exact (one extra read per memory) or first-order estimate.
   **Decided:** `docs/decisions/2026-12-13-credit-counterfactual.md`.
5. Write threshold: fixed `theta_write`, or relative to the running error.
   **Decided:** `docs/decisions/2026-12-13-write-threshold.md`.
6. Device: CPU or MPS for phase 1 (benchmark first).
   **Decided:** `docs/decisions/2026-12-13-device-cpu.md`.

## 10. Repo layout

```
basic_units/
  world/      generator, motifs, oracle
  units/      slow.py (leaky RNN), fast.py (memory bank), gate.py, precision.py
  models.py   M0..M3 assembled from units
  run.py      online loop, logging      eval.py  metrics, baselines
  utils/      config, seeds, run dirs
  physics/    MuJoCo table worlds, scorer, Kalman baseline, joint particle filter
configs/      base.yaml + one per experiment
tests/        test_<module>.py
experiments/  one note per experiment     docs/decisions/  one file per §9 decision
docs/milestones/
```

## 11. How decisions are made

### 11.1 Who decides what

- **The user** decides goals, principles, this file, the §9 items, and any choice that changes direction. Record each decision in `docs/decisions/`, with the options that were not taken. Ask with options and a recommendation.
- **The working sessions** decide implementation details. Every PR, and every milestone summary, lists them under "Choices made in this thread, not by the user", and the user can overrule any of them. This list is enough; these choices need not come to the user first.
- **Selection** decides which unit goes on which channel. It works by utility, in `basic_units/selection.py` and `registry evolve`, never by a person.

### 11.2 What a decision weighs

1. The goals and principles (§1).
2. The record: run `registry review` at the start of planning.
3. Experiments: the write-ups in `experiments/` and their runs.
4. Baselines: the oracle, persistence and linear AR, plus the panel (best tool in hindsight, Fixed Share, RLS, a Kalman filter, an online GRU or LSTM). Chronos and OneNet are run at milestones.
5. Cost: milliseconds per step on the M4.

Between designs, the win rule (§7.4) decides.

### 11.3 How worlds are designed

A world exists to test a goal. It is generated from a config and a seed, and it knows its own rules well enough to
give a best-achievable score.

The rules in force:
- It is rule-driven and deterministic by seed, with ground truth saved for every hidden quantity.
- It has layers of increasing subtlety, so that each unit type has something it should be best at.
- The balance between sequence and chance shifts over time. Shifts come at random, or are announced by a signal, either at once or after a delay. Delays vary, with a mean and a spread.
- Which signal announces which change is not given, and decoy channels flash for no reason.
- Regimes can come back.
- Physics worlds add three things:
    - hard physical constraints;
    - other actors, whose actions and predictability must be learned;
    - partial observation, with occlusion and a sensing budget.

Checklist for a new world, or a new version of one:
1. **Purpose.** Which goal (G1 to G7) and which question the world tests.
2. **A bound.** An oracle, or, where none is exact (hidden parameters), an oracle given the true parameters.
3. **A self-test.** Before any model runs on it, test that the world does what it claims.
4. **Enough events per seed** to measure the effect the world is meant to show.
5. **Noise and decoys,** so that attention (G3) is always tested.
6. **At least one held-out world** that no unit was designed for.
7. **A goal hook,** a reward or goal signal that a later phase can switch on (G6).
8. **A version number** and a change log. Keep the old streams.
9. **The simulator chosen by benchmark,** with steps per second recorded.

### 11.4 Working notes for the implementer

- Test before claiming something works. Every milestone needs tests that pass.
- A claim ("learns", "beats persistence") cites a test result or a run's `metrics.jsonl`.
- Ask before changing any item in §9 or §1, then record the answer in `docs/decisions/`.
- Keep units independent: each can be tested alone on CPU with tiny inputs.
