# How a memory's credit is computed (SPEC §9.4)

**Status: PROPOSED, awaiting the user.** Used provisionally since M5 (`fast.credit`).

**Proposal: exact.** For every memory, work out the prediction without it and compare the two errors.

The reason to approximate was cost, and the cost turns out to be small. Taking a memory out only
rescales the softmax shares of the others, so all the "without" predictions come from one matrix
operation (`FastUnit.leave_one_out`, tested against a bank that never had the memory).

M2, second-half scores, 10 seeds not used for tuning (100 to 109), sweep
`20261213T082056Z-sweep-held-credit-s10-a9f6c7`:

| memories | credit | kick | pulse | blink | ms per step, without the slow unit |
| --- | --- | --- | --- | --- | --- |
| 32 | first-order | 0.697 | 0.294 | 0.460 | 0.041 |
| 32 | **exact** | **0.737** | 0.317 | 0.460 | 0.050 |
| 64 | first-order | 0.773 | 0.321 | 0.465 | 0.048 |
| 64 | **exact** | 0.783 | **0.398** | 0.466 | 0.060 |
| 256 | first-order | 0.793 | 0.497 | 0.475 | 0.071 |
| 256 | **exact** | **0.811** | **0.551** | 0.479 | 0.103 |

Paired by seed, exact is better on kicks on 9, 8 and 10 of 10 seeds. The slow unit takes about 0.56 ms
per step, so exact credit adds 2 to 6% to the total.

One more choice that came with it: errors are divided by each channel's usual error before they are
compared. Credit then has a natural size (1 = one channel's ordinary error), which the SPEC's
`softplus(-c)` needs, and noise channels don't drown it.
