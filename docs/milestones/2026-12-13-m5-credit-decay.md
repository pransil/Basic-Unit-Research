# M5: Credit decay (model M2)

Outcome (SPEC §4.2): a memory keeps its strength while it keeps lowering the prediction error, and fades
otherwise. Runs as model `M2`, with fixed decay (`M1`) as the control.

**Headline: credit decay beats the best fixed decay at every bank size on kicks and pulses. The gain is
large when memory is scarce and small when it is plentiful. It does nothing for blinks.**

## Measured

Both decay rates were tuned on seeds 0 to 9 (M1 over 8 rates, M2 over 4 rates x 2 averaging rates).
The numbers below are from seeds 100 to 109, used for nothing else. Second half of the stream, sweep
`20261213T082034Z-sweep-held-m12-s10-a0f71f`:

| memories | kick M1 | kick M2 | pulse M1 | pulse M2 | blink M1 | blink M2 |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.481 | **0.737** | 0.260 | **0.317** | 0.466 | 0.460 |
| 64 | 0.590 | **0.783** | 0.307 | **0.398** | 0.472 | 0.466 |
| 128 | 0.705 | **0.799** | 0.379 | **0.495** | 0.476 | 0.474 |
| 256 | 0.766 | **0.811** | 0.491 | **0.551** | 0.481 | 0.479 |
| 512 | 0.760 | **0.808** | 0.557 | **0.589** | 0.486 | 0.484 |

For scale: linear AR gets 0.54 on kicks and 0.44 on pulses; the slow unit alone 0.38 and 0.38
(`20261213T081957Z-sweep-held-base-s10-0cb0a1`).

- Paired by seed, M2 wins on kicks on 10 of 10 seeds at every size.
- On blinks M2 is slightly **worse**, by 0.001 to 0.006, and that is consistent (M1 wins on 9 or 10 of
  10 seeds). Blinks are so frequent that fresh memories of them are always there.
- With 64 memories M2 matches M1 with 256 on kicks (+0.02) but not on pulses (-0.09) or blinks (-0.01).

## What it keeps

Mean life in steps, 64 memories, same sweep:

| | kick | motif onsets (unpredictable) | one-off |
| --- | --- | --- | --- |
| M1 | 627 | 622 | 603 |
| M2 | **1213** | 458 | 452 |

M1 treats everything alike. M2 keeps useful memories about twice as long and drops the rest sooner. The
one-off figure rests on about 2 memories per run.

## Two corrections to M4

- M4 used a decay of 0.999 for M1. The best is 0.9999, which lifts kicks from 0.59 to 0.77. A first
  comparison against the untuned M1 made credit look three times as valuable as it is with 256 memories.
- Slower decay costs some lamp skill (0.66 to 0.64). The defaults now favour the motifs.

## Proven by

| SPEC §8 test | tests in `test_fast.py` |
| --- | --- |
| a memory that always helps keeps its strength | `test_a_memory_that_always_helps_keeps_its_strength` |
| a memory that never helps is gone when the formula says | `test_a_memory_that_never_helps_is_gone_when_the_formula_says` |
| credit formula | `test_credit_is_a_running_mean_of_the_gain_for_memories_that_took_part`, `test_strength_follows_the_credit_formula` |
| exact "without it" | `test_leaving_one_out_equals_a_bank_that_never_had_it`, `test_models.py::test_m2_credits_each_memory_with_the_error_it_saved` |

15 faults were injected: 13 caught at first, the other 2 after two new tests.

## Needs the user

- [Credit counterfactual](../decisions/2026-12-13-credit-counterfactual.md) (§9.4): proposes exact.
