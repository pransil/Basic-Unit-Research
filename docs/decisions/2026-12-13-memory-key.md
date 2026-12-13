# What a memory's key is made of (SPEC §9.3)

**Status: PROPOSED, awaiting the user.** Used provisionally since M4 (`fast.key`).

**Proposal: a third option that was not in the SPEC. The key is the slow unit's last 4 prediction
errors, each divided by that channel's usual error.**

Second-half scores of M1, 5 seeds. Each key has its own best read temperature, write threshold and
window (18 to 36 settings each, sweeps `20261213T080937Z-sweep-key-hidden-*`, `...-key-obs-*`,
`...-key-error-*`):

| key | kick | blink | pulse | skill lamps | added noise error |
| --- | --- | --- | --- | --- | --- |
| no fast unit (M0) | 0.39 | 0.40 | 0.38 | 0.72 | 1% |
| raw observations, last 2 steps | 0.40 | 0.45 | 0.38 | 0.67 | 2% |
| slow unit's hidden state | 0.56 | 0.44 | 0.34 | 0.62 | 7% |
| **slow unit's errors, last 4 steps** | **0.63** | **0.49** | 0.36 | 0.66 | 3% |

The hidden state is a fair second choice and needs no extra machinery. Its drawback is that the slow
unit keeps changing it, so old keys slowly stop matching.

Why it works: what the slow unit already predicts, such as where the ball is, cancels out of the key.
What is left is "something unexpected just happened, and this is its shape". That is the same wherever
the ball is, so one memory serves many situations. In raw observations the ball's position and the 8
noise channels swamp a single lamp. The distance scale matters: each key was tuned separately, because
a first comparison at one shared temperature range made the hidden state look useless.

Its weakness: the cue is usually something predictable, like the context lamp, so it cancels out too.
This key alone can't tell variants apart unless the surprise itself shows the cue.
