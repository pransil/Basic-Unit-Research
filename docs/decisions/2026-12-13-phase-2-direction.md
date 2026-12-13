# Direction for phase 2

Given by the user on 2026-12-13, on the draft SPEC change "simple before complex". That draft is still under
review and `SPEC.md` is unchanged, so this file records direction, not a finished design.

## What the user said

1. **Combining predictors (draft question 7).** Look at both the mixture of experts and the residual stack.
   Develop experiments that test and compare them. Once there is data, ask whether it makes sense to combine the
   two in some way.
2. **Complexity (draft question 8).** Think ahead to training much larger systems, where GPU acceleration makes a
   big difference. Open question from the user: how well does batch processing map to this type of sequence
   learning?
3. **Actions (draft question 11).** There are none yet, but they will be a fundamental part of the system, for two
   purposes:
   - **Reaching a goal:** act on the world to obtain a reward or to avoid something negative.
   - **Learning more about the state of the world (SoW):** when several competing abstract representations have no
     clear winner, take the action that is predicted to reduce the uncertainty. Goals mostly drive this: it is
     worth doing when less uncertainty would make reaching the goal much more likely.
4. **Uncertainty is a core property.** The system must handle it, and tell when it is acceptable (it does not
   affect the goal) and when it is not. If it is not, the system must plan actions that reduce it.
5. **Three things to keep apart:** the current state that is known, the parts of the current state that are unknown
   or uncertain, and the predicted state. Getting the prediction right matters most, because it directly affects
   how well goals are reached. Understanding the present and the past matters only as far as it affects future goal
   performance.

6. **Delayed cues (draft layer 5).** Delays should vary, not always be exactly 3, 30, 300 or 3,000 steps. Ideally a
   learned representation holds the delay's mean and standard deviation for each object. Some of the "randomness"
   should really be a sequential pattern combined with a random process. Simple learning picks up whatever reduces
   the error quickly, and complexity is added for the error that remains. Sometimes the pattern dominates,
   sometimes the random part. Being able to use both tools, and to vary which one leads and at which time scale, is
   critical.
7. **Recursion.** At each step, apply the tool that reduces the error most. Then look at the remaining error and
   apply the tool that reduces that most. Repeat as long as the error matters for reaching the goal.
8. **Effort follows importance.** How hard the system tries (how much compute, how many iterations, how often it
   tries again) depends on how important the goal is. Importance is a sliding scale. Some goals are always critical,
   such as not being eaten by a predator. Others depend on time and on the system's own condition, such as finding
   food when hungry, and that condition is part of the SoW. On critical goals that are not reliably met, the system
   should try hard, and get more creative when improvement stalls.

## What that asks of the work now (a reading, not decided)

- A predictor should also say **how unsure it is, and why**. Two cases look alike in the error but call for
  opposite behaviour. If the levels disagree, looking again may settle it. If they all agree that a channel is noise,
  no action will help. `Levels.doubt()` measures the first and the usual error the second.
- Whether uncertainty is acceptable cannot be decided without a goal. Doubt would have to be weighed by how much it
  changes what the goal calls for.
- The mixture-against-stack comparison therefore also scores how well each design knows when it is unsure.
- Point 7 is a third design, next to the mixture and the stack: it chooses a tool as a mixture does, and works on
  what is left as a stack does. It is tested beside them.
- Point 8 gives the price of compute a meaning: price divided by importance.
- A world with actions and rewards is a separate design step, to be agreed with the user before it is built.

Experiments: `experiments/2026-12-13-mixture-vs-stack.md` (points 1, 4, 5, 7, 8),
`experiments/2026-12-13-gpu-batching.md` (point 2) and `experiments/2026-12-13-delays.md` (point 6).
