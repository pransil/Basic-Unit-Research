# Measure the router against external baselines, and plan a SoTA run

**Decided by the user on 2026-12-14**, on decision cards and in messages in this thread, after a proposal
(the "External baselines and benchmarks: proposal" doc). SPEC.md is unchanged; whether these baselines join SPEC §7.1 is
still open.

- **Build the top five baselines first, on our own worlds** (option A of four): the best tool sequence in hindsight,
  Fixed Share over the router's tools, RLS with forgetting, a Kalman filter, and online GRU/LSTM. Run them as a panel
  with cached results, so only the router reruns. Results: `experiments/2026-12-14-baselines.md`.
- **Plan a benchmark against state-of-the-art systems, but do not run it often.** Build it now. It runs by hand at
  milestones: Chronos-2 on our worlds, and the online forecasting protocol (FSNet, OneNet, CEP) on public series such as
  ETT and Weather. Code: `basic_units/sota.py`, `experiments/2026-12-14-sota.py`.
- **Use the published OneNet code, by a fork in the user's GitHub account** (option A of three, over reimplementing it
  from the paper or comparing to published numbers only).

## Choices made in this thread, not by the user

- Settings of every baseline were picked on seed 0 of the shift world (20,000 steps), never on the panel's seeds 500
  to 504.
- Bounds with k switches are per channel, over the router's first-round tools, with k = 0, 10 and 100. The best tool on
  every step was left out: knowing the target, it beats the oracle on noise.
- Chronos is not a project dependency; the SoTA script runs it with `uv run --with chronos-forecasting`, with the model from Hugging Face. The default is `amazon/chronos-3-mini` (46M parameters): Amazon's model card reports every Chronos-3 size above Chronos-2 on fev-bench, GIFT-Eval and TIME, and calls mini suited to CPUs. `CHRONOS_MODEL` picks another (the first overnight run used `chronos-2`).
  Its weights could not be downloaded in the cloud sandbox, so it was tested with a stand-in only.
- On public series, the router is the PR 9 tool set (`configs/combined.yaml`): the new units need channel kinds
  assigned by hand, which a public series does not have.
