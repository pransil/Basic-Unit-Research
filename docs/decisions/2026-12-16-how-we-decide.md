# Goals, principles and decision rules: SPEC v2

**Decided by the user on 2026-12-16.** The user edited the "How we decide" doc
(https://claude.ai/artifact/39psiUMLsyNk8uAQCzjcMQ), answered its open questions, and asked for it to be put into
effect. It becomes SPEC §1, §7.4, §7.5 and §11 (SPEC v2).

## The user's edits

- **G1:** "Predict the next state of the world from sensors, with zero error where possible." This replaces "better than standard backprop units alone".
- **G2, rewritten:** when prediction is uncertain, tell apart randomness from incomplete information.
    - G2.1: predict several possible future SoWs, each with a probability.
    - G2.2: every predicted SoW must follow the rules of physics.
- **G5:** "SoW predictions can [change] quickly due to unexpected input. Regime changes are picked up ASAP; a pattern is learned from one or two examples." The word "change" is a reading of a gap in the user's sentence.
- **G7,** promoted from a proposal: predict the next states over the horizons a goal needs.
- **P5, a footnote:** "weights" means the importance a signal is given right now, similar to attention, not the long-term learned weights.
- **"What a decision weighs"** gains a first item: the design goals and principles.

## The user's answers to the open questions

| Question | Answer |
| --- | --- |
| Mission sentence; prediction with uncertainty above goals until worlds have goals? | Yes. There are no goal behaviours yet; they will be added later. |
| Horizon: multi-step, or the next step only? | Multi-step horizons, with SoW probabilities likely falling farther into the future. |
| Win rule: bits primary, 2 standard errors, 2% no-harm margin? | Yes, for now. It will change when goal behaviour is introduced. |
| Built-in physics models: units that earn their place by utility, or fixed structure? | Units that earn their place by utility. |
| Where the physics work lives | Here (also `2026-12-16-physics-here-and-world-v2.md`). |
| When a world gets a goal or a reward | Not yet. Wait until SoW prediction is good, with several SoW hypotheses, each with a probability. |
| The sessions' own choices: a list in each PR and milestone summary, or some always to the user? | The list is enough. |
| Should the doc replace SPEC §1, §7 and §11? | Yes. |

## Choices made in this thread, not by the user

- The doc's other proposals are adopted as written, since the user asked for the doc to be put into effect. They are:
    - P12, an independent critic for results that change direction;
    - the experiment additions (pre-registration, a positive control, counting events, a leak test, the simplest strong baseline, a budget);
    - the world checklist.
- SPEC §2 to §8 stay as the phase 1 design. §7 keeps phase 1's baselines, metrics and hypotheses as 7.1 to 7.3, and adds the win rule (7.4) and the experiment rules (7.5).
- G3's measure adds the sensing-budget test from world v2.
