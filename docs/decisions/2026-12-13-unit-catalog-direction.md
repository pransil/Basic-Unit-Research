# Direction on the unit catalog

**Decided by the user on 2026-12-13**, on the four questions at the end of the research doc
"More basic units: catalog and a combined approach" (https://claude.ai/artifact/Ljiz3z5DvqQ8oYmnM4UcNW).
SPEC.md is unchanged; this records direction for phase 2.

| # | Question | Recommendation | Decision |
| --- | --- | --- | --- |
| 1 | Make mean-and-variance the standard tool contract, and report bits next to MSE? | Yes | **Yes, for prediction.** Goal-oriented rewards are needed as well: good prediction of the state of the world is required for reaching goals, but not sufficient. |
| 2 | Start with the contract and router fixes, or with new units? | Contract and router first | **Contract and router first.** |
| 3 | Add regimes that come back to the world, as an option? | Yes | **Yes.** |
| 4 | Allow `river` and `pysindy` for experiments? | Yes for one-off comparisons, then NumPy for anything that earns a place | **Yes**, if it gives fast progress now; move to PyTorch and NumPy when needed. |

## Further direction from the user, same message

Performance comes before biological plausibility. Units that build in known physics are welcome, on this principle:
if a device that works in the real world (a robot) would do better by building in what we know about real physics,
do the same here. Examples given: the trajectory of a mass in gravity, f = ma, friction, levers and other rules of
kinematics. The user asked whether this is practical, what work exists, and whether it should be a separate
project.

**Decided by the user on 2026-12-13: a separate project.** Physics-based units (state from perception, a small
library of laws, online fitting of parameters such as g, mass and friction, learned tools on the residual) go into a
new project with a richer simulator, kept apart from this repo. Options offered: here with a Newtonian world layer;
here after the contract and router work (recommended); a separate project (chosen). Separate for now; the two may be combined later.
