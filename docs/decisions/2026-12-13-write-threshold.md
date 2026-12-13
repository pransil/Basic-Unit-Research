# When the fast unit writes (SPEC §9.5)

**Status: PROPOSED, awaiting the user.** Used provisionally since M4 (`fast.threshold`,
`fast.theta_write`).

**Proposal: relative to the running error.** Surprise = the mean over channels of (squared error /
that channel's usual squared error). 1 is an ordinary step. Write above 1.25.

With a fixed threshold on the raw error, the 8 noise channels are almost the whole sum, so writes
follow the noise. Second-half scores of M1 with error keys, 5 seeds, best threshold of each kind:

| threshold | kick | blink | pulse | added noise error |
| --- | --- | --- | --- | --- |
| fixed, 0.3 | 0.50 | 0.43 | 0.27 | 11% |
| **relative, 1.25** | **0.59** | **0.47** | **0.38** | **2%** |

Sweeps `20261213T080658Z-sweep-m1-fixedthr-s5-81b6cf` and `20261213T080647Z-sweep-m1-grid-s5-9491d7`.
