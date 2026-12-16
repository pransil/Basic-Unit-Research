# Chronos-2 on our four worlds, five seeds

Chronos-2 (Amazon, `s3://autogluon/chronos-2`), zero-shot: it never learns from our stream. Run by the user on
the M4 (CPU) with `experiments/2026-12-14-sota.py worlds 500 5 chronos`. Run
`20261215T213453Z-sota-worlds-s500-830f15` (copied to the project files as `chronos-5seed-results.json`, with the
log as `chronos-run.log`). Settings: context 512 steps, batch 64, all 36 channels sent together as one multivariate
series (a 2-d input, which the installed `Chronos2Pipeline.predict` documents as "multivariate forecasting" with
information shared among variates), one step ahead, the mean forecast. Scored like the baseline panel
(`experiments/2026-12-14-baselines.md`): same worlds, seeds 500 to 504, second half of each 50k-step stream.
Each seed took 34 to 54 minutes.

## Result

Excess error (0 = the oracle, 1 = predicting the mean), mean of 5 seeds. The other rows are the baseline panel
run `20261214T222124Z-baselines-panel-s500-e260c5`.

| world | router | Fixed Share | LSTM | GRU | RLS | Kalman | **Chronos-2** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shift | **0.029** | 0.043 | 0.061 | 0.075 | 0.266 | 0.469 | 0.220 |
| events | **0.030** | 0.044 | 0.064 | 0.079 | 0.267 | 0.469 | 0.221 |
| levels | **0.017** | 0.023 | 0.040 | 0.050 | 0.279 | 0.445 | 0.277 |
| phase1 | **0.006** | 0.014 | 0.040 | 0.052 | 0.023 | 0.434 | 0.078 |

Seeds vary little: Chronos-2's mean per seed was 0.205 to 0.230 on shift and 0.074 to 0.081 on phase1.

By channel group, shift world (the other worlds look the same where they share a group):

| group | router | LSTM | RLS | Chronos-2 |
| --- | --- | --- | --- | --- |
| retina (moving ball) | 0.000 | 0.053 | 0.006 | 0.138 |
| lamps | 0.017 | 0.109 | 0.062 | 0.089 |
| noise | 0.001 | 0.012 | 0.003 | 0.006 |
| steady / drift | 0.000 / 0.004 | 0.044 / 0.036 | 0.000 / 0.007 | 0.002 / 0.001 |
| echo | 0.048 | 0.014 | 1.007 | 0.974 |
| regime | 0.088 | 0.078 | 0.865 | 0.726 |
| shift free / now / later | 0.043 / 0.046 / 0.045 | 0.099 / 0.100 / 0.103 | 0.219 / 0.268 / 0.226 | 0.083 / 0.089 / 0.089 |
| lamp skill (1 = oracle, 0 = persistence) | 0.931 | 0.511 | 0.754 | 0.649 |
| kick motif (1 = right, 0 = ignored) | 1.000 | 0.328 | 0.540 | -0.689 |

## What it shows

- **The router beats Chronos-2 in every world on the mean**, by about 8x on shift and events, 16x on levels and
  13x on phase1. Chronos-2 is ahead of Kalman everywhere, ahead of RLS on shift and events, level with it on levels
  and behind it on phase1, and behind the router, Fixed Share, the LSTM and the GRU everywhere.
- **The gap is mostly echo and regime, and it is a real weakness, not a scaling bug.** Echo repeats a noise channel
  one step later, flipped while the context lamp is off; regime alternates between holding still and that rule.
  Both need one channel to predict another under a hidden rule. Chronos-2 scores 0.97 and 0.73 there, about as
  badly as the linear models, even though it got all channels together. Without those two groups (phase1),
  its mean drops to 0.078.
- **Where the series looks like ordinary time series, it is good.** Noise, steady and drift are near the oracle,
  and on the shifting channels (0.083 to 0.089) it beats the LSTM and GRU, though not the router (0.043 to 0.046).
- **Where the world has exact rules, it is weak.** The ball (0.138) is worse than every learner and RLS, and on
  the kick motif it scores below zero: on those steps it does worse than ignoring the motif.
- A scaling or setup error would show as large error on simple groups such as noise or steady. Those are near 0,
  and the seeds agree, so I read the numbers as Chronos-2's real zero-shot ability here.

## Limits

- One model and one setting: context 512, mean forecast, no fine-tuning. Chronos-3 (the new default in
  `basic_units/sota.py`, `amazon/chronos-3-mini`) has not been run yet.
- Chronos-2 sees at most 512 steps; the router and the learners see the whole first half. That is the protocol for
  a zero-shot model. Echo needs only one step of history, so the context length is not why echo fails.
- OneNet has only one seed so far (`experiments/2026-12-15-onenet-first-run.md`: 0.039 on shift seed 500).
