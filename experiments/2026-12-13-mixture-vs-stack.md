# Mixture, residual stack, or one tool at a time?

The user's direction (`docs/decisions/2026-12-13-phase-2-direction.md`, points 1, 4, 5, 7 and 8). Draft SPEC change
"simple before complex", question 7. Scripts: `basic_units.sweep` and `experiments/2026-12-13-mixture-vs-stack.py`.

## Answer

1. **Having simple tools next to the slow unit matters far more than how they are put together.** Error above the
   best possible: 0.246 with the linear model alone, 0.043 with the slow unit alone, 0.022 to 0.030 for every way of
   combining them.
2. **Between the two, the mixture beats the stack**, by a little but in 35 of 40 paired runs.
3. **Greedy, which is the user's recursion idea, is a combination of the two, and with a learned gate it is the best of
   the three** on both worlds. It picks a tool as a mixture does and works on the remainder as a stack does.
4. **Each has one thing the others lack.** Mixture: survives the loss of a tool, and its doubt is low on pure noise.
   Stack: its doubt best foresees errors on the ball. Greedy: with a learned gate it recovers much faster than the
   other two when the rule changes to a harder one, and it can spend effort by importance.
5. **Every structure got better when precision weighting was switched off**, which qualifies the main result of phase 1.

## Set-up

| | Every tool learns | Prediction |
| --- | --- | --- |
| mixture | the next observation | weighted average, weights sum to 1 |
| stack | what the tools below it got wrong | sum, each with a gate from 0 to 1, in a fixed order |
| greedy | what the tools before it left over | sum, in an order found per channel: best tool first, then the best for the rest, until it is not worth it |

Four tools, simple to complex: last value, running mean, linear model of 8 steps, slow unit of 128 neurons. Control
is either the **record** (recent errors, nothing trained) or **learned** (a small network that sees the context).

The world of phase 1 gets four channels, each made for one tool: `steady` (last value), `drift` (linear), `echo`
(repeats a noise channel, upside down while the context lamp is off: slow unit only), and `regime` (holds still, then
follows echo's rule, in turns of about 5,000 steps). The 8 noise channels need only the mean.

Settings were chosen on seeds 0 to 4 with a similar effort for each design. Everything below is on **seeds 400 to 409,
not used before**. **Excess error**: error above that of someone who knows the rules, in units of the channel's
variance, second half of 50,000 steps. 0 is perfect, 1 is predicting the mean. Motif scores are skill: 1 is perfect.

## Accuracy

| | excess, mean | lamps | echo | regime | blink | kick | pulse | ms per step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear alone | 0.246 | 0.060 | 1.005 | 0.640 | 0.46 | 0.55 | 0.44 | 0.10 |
| slow unit alone, no precision weighting | 0.043 | 0.092 | 0.041 | 0.063 | 0.43 | 0.32 | 0.49 | 0.64 |
| slow unit alone, with it | 0.082 | 0.099 | 0.083 | 0.317 | 0.36 | 0.77 | 0.53 | 0.66 |
| phase 1's best (`sharp_m3` settings) | 0.080 | 0.086 | 0.084 | 0.317 | 0.54 | 0.91 | 0.57 | 1.01 |
| mixture, record | 0.024 | 0.062 | 0.041 | **0.054** | 0.47 | 0.55 | 0.22 | 0.88 |
| stack, record | 0.027 | 0.064 | 0.045 | 0.062 | 0.47 | 0.54 | 0.19 | 0.89 |
| greedy, record | 0.025 | 0.061 | 0.041 | 0.063 | 0.46 | 0.55 | 0.44 | 0.85 |
| mixture, learned | 0.027 | 0.058 | 0.041 | 0.080 | 0.49 | 0.78 | 0.29 | 0.99 |
| stack, learned | 0.030 | 0.060 | 0.043 | 0.096 | 0.46 | 0.84 | 0.29 | 1.00 |
| greedy, learned | 0.024 | 0.057 | 0.042 | 0.066 | 0.49 | 0.84 | 0.30 | 1.02 |
| mixture, learned, + fast unit | 0.024 | 0.040 | 0.041 | 0.080 | 0.67 | 0.98 | **0.64** | 1.20 |
| stack, learned, + fast unit | 0.027 | 0.044 | 0.043 | 0.096 | 0.64 | 0.99 | 0.61 | 1.27 |
| greedy, learned, + fast unit | **0.022** | **0.039** | 0.042 | 0.066 | **0.68** | **0.99** | **0.64** | 1.25 |

The same on the plain world of phase 1:

| | excess, mean | lamps (excess) | lamps (skill) | blink | kick | pulse |
| --- | --- | --- | --- | --- | --- | --- |
| linear alone | 0.023 | 0.060 | 0.77 | 0.46 | 0.55 | 0.44 |
| phase 1's best | 0.027 | 0.062 | 0.76 | 0.66 | 0.95 | 0.62 |
| mixture, learned, + fast unit | 0.013 | 0.038 | 0.86 | 0.69 | 0.99 | **0.66** |
| stack, learned, + fast unit | 0.016 | 0.046 | 0.83 | 0.62 | 0.99 | 0.63 |
| greedy, learned, + fast unit | **0.011** | **0.033** | **0.88** | **0.73** | 0.99 | **0.66** |

Paired differences in mean excess error, same seeds (mean ± standard error; "lower" = how many of 10 seeds):

| | record | learned | learned + fast | learned + fast, phase 1 world |
| --- | --- | --- | --- | --- |
| mixture - stack | -0.0024 ± 0.0004, lower 10 | -0.0030 ± 0.0013, lower 9 | -0.0032 ± 0.0015, lower 8 | -0.0024 ± 0.0006, lower 8 |
| greedy - mixture | +0.0007 ± 0.0003, lower 2 | -0.0021 ± 0.0004, lower 10 | -0.0020 ± 0.0006, lower 8 | -0.0021 ± 0.0005, lower 9 |
| greedy - stack | -0.0016 ± 0.0005, lower 8 | -0.0051 ± 0.0013, lower 9 | -0.0052 ± 0.0016, lower 8 | -0.0045 ± 0.0006, lower 9 |

- For the first time a design beats the linear model on the lamps clearly (0.88 against 0.77, 10 of 10 seeds). In phase
  1 none did.
- Against phase 1's best, greedy with a fast unit has less error on all 10 seeds in both worlds.
- Without a learned gate, mixture and stack do worse on pulses than the linear model alone (0.22 and 0.19 against
  0.44): a record of recent errors forgets a tool that is needed once in 600 steps. Greedy on the record does not
  switch that quickly, and keeps the 0.44.

## When the rule changes

Mean squared error on `regime` after it switches.

| steps after the switch | mixture, record | stack, record | greedy, record | mixture, learned | stack, learned | greedy, learned |
| --- | --- | --- | --- | --- | --- | --- |
| hold to echo, 0-100 | 0.50 | 0.78 | **0.47** | 1.40 | 1.57 | 0.53 |
| 100-500 | 0.26 | 0.30 | **0.25** | 0.38 | 0.64 | 0.28 |
| 1,500-3,000 | 0.09 | 0.10 | 0.08 | 0.09 | 0.09 | 0.08 |
| echo to hold, 0-100 | 0.54 | 0.60 | 0.54 | 0.54 | 0.53 | 0.51 |
| 100-500 | **0.03** | **0.03** | 0.11 | 0.11 | 0.10 | 0.10 |
| 1,500-3,000 | 0.000 | 0.000 | 0.015 | 0.002 | 0.001 | 0.012 |

Going back to something simple, the record is fastest, and greedy is slow: it leaves the complex tool in place. A
learned gate that was sure of "hold" is badly wrong right after the switch.

## Knowing when it is unsure

**Doubt** is how far the tools disagree, weighted by how much each is trusted. Two questions: does it foresee the
largest 5% of errors (0.5 = chance, 1 = always), and is it low on pure noise, where nothing can be done?

| | mixture, record | stack, record | greedy, record | mixture, learned | stack, learned | greedy, learned |
| --- | --- | --- | --- | --- | --- | --- |
| foresees errors on the ball | 0.54 | 0.59 | 0.67 | 0.71 | **0.86** | 0.71 |
| on the blink lamp | 0.70 | 0.71 | 0.70 | 0.66 | 0.69 | 0.70 |
| on the pulse lamp | 0.93 | **0.95** | 0.91 | 0.88 | 0.89 | 0.89 |
| on regime | 0.60 | 0.79 | 0.68 | **0.80** | 0.58 | 0.69 |
| doubt on noise, as a share of the usual error | 0.003 | 0.005 | **0.23** | 0.001 | 0.004 | **0.23** |

The usual recent error, the simplest rival, gets 0.51 to 0.54 on the ball and the blink lamp, 0.56 to 0.79 on the pulse
lamp and 0.76 to 0.83 on regime. So doubt foresees errors better where they come in single steps, and the recent error
does where they come in long stretches.

**Greedy's doubt fails the second test.** On noise every tool's record is about the same, and it reads "cannot tell them
apart" as "unsure". It would spend actions on looking closer at noise. This has to be fixed before doubt can guide
anything.

## Losing a tool

The linear model is taken away at step 40,000. Error on the ball, times 1,000 (about 0.7 to 1.2 with the tool in place).

| steps after | mixture, record | stack, record | greedy, record | mixture, learned | stack, learned | greedy, learned |
| --- | --- | --- | --- | --- | --- | --- |
| 0-500 | **3.2** | 39 | 78 | 4.9 | 34 | 78 |
| 500-2,000 | 3.5 | 12 | 11 | **2.1** | 6.6 | 9.8 |
| 2,000-8,000 | 3.7 | 6.3 | 5.8 | **2.1** | 2.3 | 3.0 |

In a mixture every tool has learned the whole job, so another can take over. In the other two the slow unit had only
learned what was left over, and starts almost from nothing.

## Effort by importance

Greedy, with a price on compute that is divided by a channel's importance. 5 seeds. Run
`20261213T194157Z-levels-effort-s400-a63825`.

| price | importance of echo | slow unit used for echo | for regime | excess, echo | excess, regime |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | always | always | 0.040 | 0.060 |
| 2 | 1 | always | half the time | 0.045 | 0.242 |
| 4 | 1 | never | never | 1.0 | 0.64 |
| 4 | **10** | **always** | never | **0.041** | 0.64 |
| 8 | **10** | **always** | never | **0.042** | 0.64 |

One number per channel decides where the costly tool is used. **No time is saved yet:** all tools still run on every
step, and the slow unit can only be skipped if no channel needs it.

## What turned out differently

- **Precision weighting hurts once there are several tools.** On the tuning seeds, switching it off took the learned
  mixture from 0.068 to 0.027 and the learned stack from 0.114 to 0.028. On the unseen seeds it halves the error of
  the slow unit alone (0.082 to 0.043), but costs it the kicks (0.77 to 0.32). It helped in phase 1 because one unit
  had to do everything and kicks were what it was judged on.
- **Why the stack suffers more from it is not known.** Two explanations were tested and are wrong: that precision
  starves the hard channel more in a stack (the weights are the same), and that the small unit below is a moving target
  (taking it out does not help).
- **A small slow unit of 16 neurons between linear and full adds nothing** and costs a third more time. Left out.
- **A chaotic channel was dropped from the world**: no tool could learn it, so it compared nothing.

## Limits

- The differences between structures are small (0.002 to 0.005), and all of them are on one family of toy worlds.
- The channels were made so that each suits one tool. A real world is not so tidy, and that may favour one design.
- Where the two versions of a pulse part, a fast unit on top makes things worse than the linear model alone (skill 0.25
  to 0.27 against 0.51 on that single step). Not looked into.
- The plain slow unit gets 0.97 on the lamps if it learns from 64 worlds at once
  (`experiments/2026-12-13-gpu-batching.md`). The gains here are about making the most of one life.

## Should they be combined?

This is the user's decision. The data suggest yes, in this form, since each part answers a weakness seen above:

1. **Greedy as the frame.** It is already a combination, and the best of the three.
2. **Let tools that are waiting keep learning the whole job**, as in a mixture, so that one can step in when another
   fails.
3. **Hedge first, choose later**: average the tools while there are few examples. With a handful of events greedy is the
   slowest learner and the mixture nearly the best (`experiments/2026-12-13-delays.md`).
4. **Take doubt from the disagreement of tools that could still help**, so that noise does not count.

## Reproduce

```bash
L="levels.use=[persistence,mean,linear,full]"; P="precision.power=0"; F="fast.key_window=6 fast.temp=0.3"
S="uv run python -m basic_units.sweep --seeds 10 --first-seed 400"
${=S} --config configs/levels.yaml --set $L $P levels.taus='[100]' levels.temp=0.03 --vary model=mix,stack,greedy
${=S} --config configs/levels.yaml --set $L $P --vary model=mix_learned,stack_learned,greedy_learned
${=S} --config configs/levels.yaml --set $L $P ${=F} levels.fast=learned --vary model=mix_learned,stack_learned,greedy_learned
${=S} --config configs/plus_p.yaml --set $L $P ${=F} --vary levels.fast=null,learned model=mix_learned,stack_learned,greedy_learned
uv run python experiments/2026-12-13-mixture-vs-stack.py detail 10
uv run python experiments/2026-12-13-mixture-vs-stack.py effort 5
```

Runs: `20261213T190304Z-sweep-fin-linear-s10-86afd4`, `20261213T190412Z-sweep-fin-slow-s10-b42a8f`,
`20261213T190505Z-sweep-fin-sharpm3-s10-d738ef`, `20261213T190719Z-sweep-fin-record-s10-29dc65`,
`20261213T190954Z-sweep-fin-learned-s10-9eafc0`, `20261213T191304Z-sweep-fin-fast-s10-e397a9`,
`20261213T191310Z-sweep-fin1-linear-s10-fd2941`, `20261213T191357Z-sweep-fin1-sharpm3-s10-f831ba`,
`20261213T191932Z-sweep-fin1-levels-s10-f06ed9`,
`20261213T195225Z-levels-detail-s400-8b830a` (rule changes, doubt, losing a tool). Best design: `configs/greedy.yaml`.
