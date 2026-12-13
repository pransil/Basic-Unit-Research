# How a memory's credit is computed (SPEC §9.4)

**Decided by the user on 2026-12-13.** In use since M5 (`fast.credit`).

**Decision: exact.** For every memory, work out the prediction without it and compare the two errors.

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
per step, so exact credit adds 2 to 5% to the total.

One more choice that came with it: errors are divided by each channel's usual error before they are
compared. Credit then has a natural size (1 = one channel's ordinary error), which the SPEC's
`softplus(-c)` needs, and noise channels don't drown it.

## The user's direction: importance, then goals

Credit counts prediction error only, for now. The user plans to add importance to the feedback soon. A goal
makes some information worth attending to and some worth ignoring, for example: red light on, eat the gold
dots; blue light on, the silver dots; both on, the green dots; neither, none. Reaching the goal should count
for more than precise prediction, above all at higher levels of abstraction. The low level still predicts the
state of the world, but may get small details wrong when ignoring them helps to reach the goal.

What that means for this code:

- `FastSlow._gains` sums the error over channels with equal weight. A weight per channel, set by the goal,
  would go there, and exact credit would work unchanged.
- Learned precision can't stand in for importance. It is highest for what is easy to predict, such as a lamp
  that stays dark (`experiments/2026-12-13-phase-1.md`, hypothesis 3).
- Reward for reaching a goal needs actions, and this world has none. That is a new design question.
