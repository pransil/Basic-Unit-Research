# OneNet on the shift world: first run, one seed

OneNet (Zhang et al., NeurIPS 2023; the FSNet variant, `onenet_fsnet`) from the user's fork `pransil/OneNet` at commit
`65eed9d`, read for safety before running (no network, subprocess or install code). Wrapped unchanged in
`basic_units/sota.py` (`OneNetPredictor`); script `experiments/2026-12-14-sota.py worlds 500 1 onenet shift`. Run
`20261215T024952Z-sota-worlds-s500-94c74f` (also in the project files under `runs/2026-12-15-sota/`).

**One seed only (500), so no claim of better or worse beyond that seed.** Its own protocol: 3 epochs of offline training
on the first half (lr 1e-3, halved each epoch), then online through the second half with its own update rule. Time
features are zeros. CPU, one thread: about 10 minutes of training and 94 ms per online step, 49 minutes in all.

Excess error (0 = oracle, 1 = mean), second half, seed 500; the other rows are that seed of the baseline panel
(`experiments/2026-12-14-baselines.md`):

| | mean | lamps | echo | regime | shift free / now / later | retina | blink split | pulse split |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| router | **0.027** | **0.014** | 0.046 | **0.065** | 0.046 / 0.046 / 0.045 | **0.0002** | | |
| OneNet | 0.039 | 0.087 | 0.039 | 0.074 | 0.050 / 0.052 / 0.045 | 0.022 | 0.13 | 0.19 |
| Fixed Share | 0.042 | 0.033 | 0.054 | 0.076 | 0.080 / 0.085 / 0.078 | 0.008 | | |
| LSTM | 0.063 | 0.105 | **0.016** | 0.076 | 0.093 / 0.093 / 0.091 | 0.051 | | |

- On this seed OneNet is second of the five on the mean, behind the router and ahead of Fixed Share and the LSTM.
- It is about level with the router on the shifting channels and better on echo, but far worse on the lamps and the
  ball, where the router's lookup table and counting model are exact.
- Next, if wanted: more seeds and the other worlds (about 50 minutes per run on one CPU), and Chronos-2 on the M4.
