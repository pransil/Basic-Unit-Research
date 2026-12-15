# The router against external baselines

The user's choice: build the top five baselines of the proposal and run them as a panel on our
worlds (`docs/decisions/2026-12-14-external-baselines.md`). Script: `experiments/2026-12-14-baselines.py`.
Code: `basic_units/baselines.py`, `LinearAR(forget=)` in `basic_units/eval.py`. Run:
`20261214T222124Z-baselines-panel-s500-e260c5` (results.json, also in the project files under
`runs/2026-12-14-baselines/`).

## Answer

1. **The router has the lowest error of every system that runs online, in all four worlds, on 5 of 5
   seeds each.** Mean excess error (0 = oracle, 1 = predicting the mean), second half:

   | System | shift | events | `levels.yaml` | phase 1 | ms per step |
   | --- | --- | --- | --- | --- | --- |
   | **router** (full system, `units.yaml`) | **0.029** | **0.030** | **0.017** | **0.006** | 11 to 15 |
   | Fixed Share over the same 11 tools | 0.043 | 0.044 | 0.023 | 0.014 | 4.6 to 8 |
   | LSTM, 128 units, online TBPTT | 0.061 | 0.064 | 0.040 | 0.040 | 2.6 to 3.1 |
   | GRU, 128 units, online TBPTT | 0.075 | 0.079 | 0.050 | 0.052 | 5.6 to 6.6 |
   | RLS on the last 4 steps, forgetting 0.99 | 0.266 | 0.267 | 0.278 | 0.023 | 0.07 to 0.15 |
   | RLS, no forgetting (SPEC §7.1) | 0.266 | 0.267 | 0.279 | 0.023 | 0.05 to 0.10 |
   | Kalman, local level | 0.469 | 0.469 | 0.445 | 0.434 | 0.03 |
   | persistence | 1.074 | 1.074 | 0.820 | 0.744 | 0.0005 |

2. **The router's own machinery is worth about a third of its error.** Fixed Share mixes the same
   tools with nothing else (no hidden states, signals, learned gate, second round or fast unit). It
   is worse on 5 of 5 seeds in every world, mostly on the shifting channels (0.072 to 0.082 against
   0.043 to 0.046 in the shift world) and the lamps (0.033 against 0.017).
3. **The router beats the best single tool in hindsight everywhere, and the best sequence with 10
   switches per channel in the shift and events worlds** (5 of 5 seeds). In `levels.yaml` and phase
   1 it is about level with the 10-switch sequence (better on 1 of 5 seeds).
4. **The LSTM is better than the router on echo and regime**, the channels that PR 13 found no tool
   learns well: echo 0.014 against 0.048, regime 0.079 against 0.088 (shift world; events: 0.015
   against 0.049 and 0.067 against 0.091). The GRU is about level on echo (0.043). An LSTM is a
   candidate tool for those channels.
5. **Right after a sequence returns, the LSTM and GRU recover faster than the router** (table
   below), though they are worse in steady phases. That fits PR 13's finding that the re-lock when a
   sequence returns is the router's main weak spot.
6. Forgetting does not help RLS here (0.266 either way): the linear fit fails on echo and regime
   (about 1.0) with or without it.

## Set-up

- Worlds, seeds and scores as in `experiments/2026-12-14-units-in-router.md`: 50,000 steps, scored
  on the second half, seeds 500 to 504, the full system of `configs/units.yaml`.
- **Settings were chosen on seed 0 of the shift world, 20,000 steps** (`tune` mode), never on the
  panel's seeds. Grid and pick, by mean excess error:
  - Fixed Share: eta in {0.1, 0.5, 2}, alpha in {0.001, 0.01, 0.05}; picked 0.5 and 0.001 (0.1035;
    the worst was 0.151).
  - RLS forgetting in {0.99, 0.995, 0.999, 0.9995}: all 0.287 to 0.295; picked 0.99.
  - Kalman q_level in {0.001, 0.01, 0.1, 1}, q_trend in {0, 1e-4, 1e-2}: picked 0.001 with no trend
    (0.494). A trend always made it worse.
  - GRU and LSTM: hidden 32 or 64 with lr 3e-4, 1e-3, 3e-3, plus 64 with 1e-4 and 128 with 3e-4,
    window 16; picked 128 with 3e-4 for both (GRU 0.099, LSTM 0.089). The largest size won, so a
    larger network may do better still; not tried.
- **Fixed Share** runs the router's own tools under `FixedShareControl`: per channel,
  w <- w * exp(-eta * error^2 / usual error), normalised, then a share alpha spread evenly. The tools
  learn everything (no `focus`, since nothing hands them trust).
- **Bounds** come from the router's own run: every first-round tool's prediction is recorded, and
  per channel the best tool sequence with at most k switches is found by dynamic programming over
  the second half. They are known only in hindsight.
- Cost: 4 runs at once on 4 cloud CPUs. The router took 11 to 15 ms per step here against 9.3 to 9.7
  in PR 13; this run also copies every tool's prediction on every step, and the machine was full.

## Results

### By channel group, shift world

Mean over 5 seeds. "switch 10/100": the best sequence of first-round tools with at most that many
switches per channel.

| | router | hindsight | switch 10 | switch 100 | Fixed Share | LSTM | GRU | RLS forget | Kalman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean | **0.029** | 0.049 | 0.040 | 0.018 | 0.043 | 0.061 | 0.075 | 0.266 | 0.469 |
| retina | 0.0002 | 0.0001 | -0.0009 | -0.0066 | 0.0080 | 0.053 | 0.087 | 0.0055 | 1.01 |
| lamps | 0.017 | 0.022 | 0.020 | 0.005 | 0.033 | 0.109 | 0.124 | 0.062 | 0.275 |
| noise | 0.0009 | 0.0007 | -0.0027 | -0.0225 | 0.0009 | 0.013 | 0.022 | 0.0036 | 0.016 |
| echo | 0.048 | 0.049 | 0.047 | 0.043 | 0.054 | **0.014** | 0.043 | 1.01 | 1.02 |
| regime | 0.088 | 0.122 | 0.089 | 0.079 | 0.098 | **0.079** | 0.106 | 0.86 | 0.75 |
| drift | 0.0039 | 0.0039 | 0.0038 | 0.0029 | 0.0039 | 0.036 | 0.029 | 0.0074 | 0.012 |
| shift free / now / later | 0.043 / 0.046 / 0.045 | 0.091 / 0.102 / 0.101 | 0.076 / 0.087 / 0.085 | 0.023 / 0.029 / 0.025 | 0.072 / 0.082 / 0.078 | 0.085 / 0.086 / 0.089 | 0.099 / 0.100 / 0.103 | 0.22 / 0.27 / 0.23 | 0.54 / 0.55 / 0.49 |
| blink split | 0.97 | 0.97 | 0.99 | 0.99 | 0.96 | 0.09 | 0.11 | 0.40 | 0.14 |
| pulse split | 0.49 | 0.49 | 0.59 | 0.94 | 0.49 | 0.02 | 0.07 | 0.52 | 0.09 |

- **The bounds with many switches are optimistic.** They pick tools knowing the target, so they go
  below the oracle on noise and the retina (negative excess), where no real predictor can. The
  10-switch bound is negative only by 0.001 to 0.003 on those; the 100-switch bound by up to 0.02.
  Read the gap to the 100-switch sequence as an upper estimate of what better switching could gain.
- On the shifting channels that gap is large (0.043 against 0.023), on regime small (0.088 against
  0.079), on echo nil. On the lamps it is 0.017 against 0.005, and the pulse split 0.49 against
  0.94, but the bound may be picking lucky tools there too.
- Events world: the same picture (see the run). Its event channels: effects router 0.0037, Fixed
  Share 0.013, LSTM 0.198, GRU 0.292; jumping level router 0.0016, Kalman 0.0076, Fixed Share
  0.0017.

### After a change, shifting channels, shift world

Error above the oracle's (1 = the channel's variance), by steps since the change, mean over the
three shifting channels and 5 seeds.

| Steps after | router | switch 100 | Fixed Share | LSTM | GRU |
| --- | --- | --- | --- | --- | --- |
| **to sequence**, step 0 | 0.65 | 0.54 | 0.72 | **0.49** | 0.52 |
| 1-2 | 0.70 | 0.54 | 0.76 | **0.47** | 0.53 |
| 3-5 | 0.56 | 0.36 | 0.61 | **0.39** | 0.44 |
| 6-11 | 0.32 | **0.07** | 0.44 | 0.37 | 0.43 |
| 12-24 | **0.048** | 0.055 | 0.21 | 0.31 | 0.36 |
| 60-149 (steady) | **0.037** | 0.049 | 0.095 | 0.098 | 0.108 |
| **to chance**, step 0 | 0.33 | 0.31 | 0.34 | 0.39 | 0.40 |
| 1-2 | **0.18** | 0.25 | 0.34 | 0.32 | 0.36 |
| 6-11 | **0.070** | 0.137 | 0.19 | 0.26 | 0.29 |
| 60-149 (steady) | **0.051** | 0.072 | 0.092 | 0.106 | 0.124 |

- The router is slowest in the first 6 steps after a sequence returns. The LSTM's error there is
  about 0.2 lower, the bound's 0.15 lower. By step 12 the router is better than all of them.
- After a move to chance the router is the fastest.

## Not done

- No variance or NLL scores: the router returns a mean only. Kalman and the units have variances.
- Larger GRU/LSTM sizes were not tried, though the largest of the grid won.
- The LSTM as a tool inside the router, for echo and regime, was not tried.

## Running it again

`uv run python experiments/2026-12-14-baselines.py panel` reruns the router and reads every
baseline from `<runs>/baseline-cache/`. The cache key covers the world's resolved config, the seed,
the settings and the source of `baselines.py`, `eval.py` and `levels.py`, so a change to any of
those reruns the baselines. On 4 CPUs: about 1 hour for the router's 20 runs, about 1.5 hours more
for a full rerun of the baselines.
