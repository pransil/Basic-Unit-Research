# Online learning schedule for the slow unit (SPEC §9.2)

**Status: PROPOSED, awaiting the user.** Used provisionally since M3 (`slow.window`, `slow.every`).

**Proposal: window K = 8, one update per step.**

Second-half scores of M0, hidden 64, 3 seeds, sweep `20261213T075729Z-sweep-m0-schedule-s3-15b586`. Each
row uses its best learning rate of 0.0003, 0.001 and 0.003 by late blink and kick scores:

| window K | update every | skill lamps | blink | kick | ms per step |
| --- | --- | --- | --- | --- | --- |
| 4 | 1 | 0.69 | 0.35 | 0.35 | 0.34 |
| 8 | 1 | 0.69 | 0.35 | 0.35 | 0.47 |
| 16 | 1 | 0.69 | 0.35 | 0.35 | 0.75 |
| 4 | 4 | 0.69 | 0.30 | 0.29 | 0.10 |
| 8 | 4 | 0.70 | 0.31 | 0.32 | 0.13 |
| 16 | 4 | 0.70 | 0.31 | 0.32 | 0.21 |

- **The window makes no difference from 4 to 16.** The longest wait inside a motif is 3 steps. K = 8
  leaves a margin for longer motifs. K = 4 would do today and is a quarter faster.
- **Updating every 4 steps is 3 times cheaper but a little worse on motifs.** A good fallback if
  larger models get slow.
