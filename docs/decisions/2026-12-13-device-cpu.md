# Device for phase 1 (SPEC §9.6)

**Status: PROPOSED, awaiting the user.** Used provisionally since M3.

**Proposal: CPU, one thread per run, with several runs in parallel.**

Milliseconds per online step of the slow unit (forward, backprop, Adam) on the M4, torch 2.15.0:

| hidden | backprop window | CPU, 1 thread | CPU, 4 threads | MPS |
| --- | --- | --- | --- | --- |
| 64 | 8 | **0.44** | 0.47 | 2.00 |
| 64 | 32 | **1.28** | 1.31 | 5.93 |
| 256 | 8 | **0.63** | 0.90 | 2.23 |
| 256 | 32 | **1.84** | 2.58 | 6.15 |
| 1024 | 8 | 2.70 | **1.84** | 2.79 |
| 1024 | 32 | 7.86 | **5.28** | 8.83 |

MPS never wins at these sizes, because each step is a handful of tiny operations. One thread per run
also leaves room for about 10 runs at once. Revisit if a model passes about 1,000 hidden units or
starts using batches.
