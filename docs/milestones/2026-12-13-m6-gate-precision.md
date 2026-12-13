# M6: Learned gate (M3) and precision (+P)

Outcome (SPEC §4.3, §4.4): a small network sets the gate from the slow unit's state and the latest errors,
and a learned log-variance per channel weighs the loss and the write threshold. Results are in
[the Phase 1 write-up](../../experiments/2026-12-13-phase-1.md).

## Built

| Where | What |
| --- | --- |
| `units/precision.py` | `Precision` (+P, `precision.learn`), `Whitener` (`slow.whiten`) |
| `units/gate.py` | `LearnedGate` (model `M3`) |
| `units/fast.py`, `models.py` | sparse surprise keys (`fast.key_cut`), a read that can stay silent (`fast.silence`, since removed), the gate only judges reads that happened |
| `world/generator.py` | motifs that arrive late (`start`). Default streams are byte-for-byte the same as before |
| `configs/plus_p.yaml`, `configs/sharp_m3.yaml` | the best setups. `base.yaml` keeps the SPEC's choices, with everything new switched off |

## Proven by

| SPEC §8 test | tests |
| --- | --- |
| gate gradient reaches only the gate | `test_models.py::test_gate_gradient_reaches_only_the_gate` |
| precision on a pure-noise channel falls on a toy stream | `test_precision.py::test_precision_of_a_noise_channel_falls_behind_a_predictable_one` (relative to a predictable channel; see hypothesis 3) |

33 faults were injected: 30 caught at first, the other 3 after one test was made stronger.

## Needs the user

- [Additions beyond the SPEC](../decisions/2026-12-13-beyond-the-spec.md).
