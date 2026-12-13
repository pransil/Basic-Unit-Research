# Combine the mixture, the stack and greedy, with weights that can change quickly

Decided by the user on 2026-12-13, after the comparison in `experiments/2026-12-13-mixture-vs-stack.md`.
`SPEC.md` is unchanged.

## Decided

Build and test one combined design:

1. Greedy is the frame: the best tool first, then the best for what is left.
2. Tools that are waiting keep learning the whole job, so that one can step in when another fails.
3. Average the tools while there are few examples, and choose later.
4. Replace the doubt measure by three kinds of error: the tools disagree (look again, or act to find out), the error
   is still falling (keep learning), or the tools agree and progress has stalled (treat as random for now, and keep
   testing that if the goal is important).

## Added by the user

5. **The weights of the tools must be able to change quickly.**
6. **The world needs cases where the balance between sequence and chance changes**: from mostly sequence to mostly
   random, or the other way. The change may come at a random time, or another signal may announce it, either at once or
   with a time lag.

## A reading of 5 and 6, not decided

- Three cases to tell apart: no signal, a signal at the change, a signal some time before it. The lag itself has a mean
  and a spread, as in direction point 6.
- The system is not told which signal announces which change. It has to find that out, with other flashing channels
  around that mean nothing.
- "Quickly" is measured against the best that is possible: without a signal, someone who knows all the rules still
  needs a few steps to notice a change.
