# Choosing what to read: a learned reader on world v2

**Status: pre-registered on 2026-12-16, before any code was written; amended before scoring; scored. Verdict: dropped (see Results).**
The user said yes to this experiment on 2026-12-16 ("3. yes").

## Question

The question is goal G3 (what to attend to). In world v2, a learner can read only 2 of the 5 boxes per step. Does a reader that learns online which boxes are about to surprise it predict the world better than reading in turn?

## Outcome, as one testable sentence

With the Kalman filter as the predictor, the learned reader lowers bits per box-step against round robin on seeds 500 to 504. The mean paired difference must be more than 2 standard errors. Bits are scored over every box, read or not, on the second half of each 20,000-step stream.

## Units, inputs and outputs

| Unit | Input at step t | Output |
| --- | --- | --- |
| Reader (`basic_units/physics/attention.py`) | Inputs that are always visible at t: the pusher's position when it is not occluded, and the three lamps. It also gets the filter's prediction and variance for each box at t, and its own record of what it read and how surprising each reading was | Which 2 boxes to read at t |
| Filter, Kalman or joint particle | The chosen boxes' readings at t | Its prediction (mean and variance) for every box at t + 1 |

## Readers compared

1. **Round robin**, the baseline: boxes in turn.
2. **Random:** 2 boxes chosen uniformly.
3. **Variance:** the 2 boxes with the largest predicted position variance.
4. **Learned:** online logistic regression for P(this box's reading will surprise | cues). Its cues are:
    - whether the herald lamp flashed in each of several recent windows;
    - how close the pusher is to the box, and whether the box is the one nearest to the pusher;
    - the box's predicted speed;
    - the risk of a collision with another box;
    - whether the box is near the occluder;
    - how long it is since the box was read.

   It trains only on the boxes it reads, since an unread box gives no label. It reads the 2 boxes with the largest expected gain: predicted variance plus P(surprise) times the typical squared size of a surprise.
5. **Hindsight,** the positive control: it reads the 2 boxes whose true state is furthest from the prediction, using the truth. No real reader can do this.

## Metrics

- **Primary:** bits per box-step, Gaussian, with a 1e-3 share of a broad density. It covers every box whose reading exists at t + 1 (not occluded), whether it was read or not, over the second half of the stream.
- **Secondary:**
    - position RMSE, overall and while the box moves;
    - velocity RMSE while the box moves;
    - position RMSE within 10 steps after a push;
    - the share of pushed boxes read within 2 steps of the push.

## Seeds and budget

- Tuning: seeds 0 to 3 of world v2. That covers the learning rate, the surprise threshold and the windows.
- Scoring: seeds 500 to 504, 20,000 steps each.
- Budget: about 1 hour of 4-core cloud CPU for the Kalman runs, and about 1 hour for the joint particle filter runs, which use round robin, learned and hindsight with 64 particles.

## Checks before believing a result

- **Positive control:** hindsight must beat round robin by more than 2 standard errors in bits. If it does not, the metric cannot see reading choices, and no claim is made.
- **Events:** report the pushes and collisions per seed in the scored half.
- **Leaks:** a test checks that the reader never receives the truth, future rows, or unread readings. Only the hindsight reader gets the truth, by name.

## What would drop the idea

The learned reader is not better than round robin by 2 standard errors in bits, even though the positive control passes. It would also drop if the learned reader is better only by the variance term, that is, if it does not beat the variance reader.

## Amendments before scoring

Written on 2026-12-16 after the tuning runs on seeds 0 to 3 and before any run on seeds 500 to 504. Tuning runs,
one JSON per run: project files, `architecture-reviews/attention-runs/tuning/`.

1. **The positive control failed at first, so the instrument was fixed.** On seed 0 (6,000 steps) hindsight lost
   to round robin. Three causes, each fixed:
    - Hindsight ranked boxes by error in units of their own variance. A box whose prediction had run away got a
      huge variance, so a small score, and was never read again; and half its picks went to occluded boxes, whose
      reads return nothing. It now ranks the boxes readable at t by the code length of their true state under the
      prediction, the metric's own formula.
    - The Kalman filter's process noise made the variance of an unread box at rest grow fast, which charged every
      reader for it. A box predicted at rest now gets its own small process noise, `q_rest` = 5e-4 m/s per step
      (`kalman.Tracker`, `attention.Q_REST`).
    - The two push metrics counted reads that returned nothing. "Position RMSE within 10 steps after a push" now
      counts only boxes readable at t + 1, and "share of pushed boxes read within 2 steps" became "mean steps from
      a push to the first read that returned a reading".
2. **A second positive control, `lookahead`** (Kalman only): for each box it tries reading and skipping on a copy
   of the box's filter state and reads where reading most lowers the bits of the next reading. It uses the next
   reading. After the fixes, on seeds 0 to 3 (20,000 steps), both controls beat round robin: hindsight by 0.354
   ± 0.030 bits, lookahead by 0.438 ± 0.020 (mean paired difference ± SE). The headroom for any reader is about
   0.4 bits per box-step.
3. **The learned reader was redesigned on the tuning seeds.** The logistic reader as first written lost to round
   robin by 0.49 bits: it added a squared error to a variance, so the surprise term swamped everything. Five
   designs were tried (all on seeds 0 to 3); the one frozen for scoring is the best of them:
    - worth of reading b = P(the read returns a reading) * (information + 2 * misfit);
    - information = 0.5 * sum log2(var / R), from the filter's variance, R the running variance of a box at rest
      read on the step before;
    - misfit = bits beyond a calm reading, predicted by online least squares (RLS, forgetting 0.999) on the
      pre-registered cues, plus "steps since read" and "predicted to move";
    - P(the read returns a reading) is learned from which reads returned nothing, on soft bins of the predicted x
      (so it learns where the occluder is), floored at 0.05;
    - 20% random picks (explore = 0.2; 0.05 was worse).
   On tuning seeds it is still behind round robin, by 0.15 ± 0.08 bits.
4. **Two more readers, named now, secondary:**
    - `stalest_readable`: round robin's rule (read the stalest) weighted by the learned P(the read returns a
      reading). The only thing it learns is where reads return nothing. Tuning: behind round robin by 0.26 ± 0.16.
    - `pusher_near`: hand-made, not learned. The stalest boxes plus a bonus of 2 steps for being near the pusher
      (Gaussian, width 0.1 m). It checks whether the pusher cue carries value. Tuning: ahead of round robin by
      0.034 ± 0.010 bits. Settings tried: bonus 2 at width 0.1 (kept), bonus 5 at widths 0.1 and 0.05 (both worse).
5. **What is scored on seeds 500 to 504:** with the Kalman filter, all eight readers; with the joint particle
   filter (64 particles), round robin, learned and hindsight, as pre-registered. The primary claim, its threshold
   and the drop rule are unchanged.

## Results

Scored on 2026-12-16 at commit 143524e (the amendments above were committed first). Every run: project files,
`architecture-reviews/attention-runs/score-kalman/` and `score-joint/`, one JSON per seed and reader. Bits: lower
is better. A negative difference means the reader beats round robin.

**Verdict: the idea is dropped as pre-registered.** With the Kalman filter the learned reader is 0.073 ± 0.056
bits per box-step *behind* round robin (1.3 SE, the wrong way). It fails the first drop rule. It does beat the
variance reader (by 2.9 bits), so the second rule is not what drops it. With the joint particle filter it is
0.40 ± 0.14 bits behind (2.8 SE, the wrong way).

The instrument works. Both positive controls beat round robin by far more than 2 SE: hindsight by 0.39 ± 0.06 bits
(Kalman) and 0.68 ± 0.08 (joint), and lookahead by 0.45 ± 0.05 (Kalman). So better reading choices exist and the
metric sees them. The learned reader does not find them.

### Kalman filter, seeds 500 to 504, 20,000 steps, scored on the second half

| Reader | Bits per box-step, mean | Paired difference from round robin ± SE | SE multiple | Position RMSE while moving (mm) | Position RMSE 10 steps after a push (mm) | Steps from push to first read |
| --- | --- | --- | --- | --- | --- | --- |
| lookahead | -19.226 | -0.449 ± 0.053 | -8.4 | 7.8 | 13.8 | 46.5 |
| hindsight | -19.164 | -0.387 ± 0.056 | -6.9 | 8.6 | 13.8 | 44.1 |
| pusher_near | -18.860 | -0.083 ± 0.021 | -3.9 | 9.8 | 19.2 | 46.9 |
| round_robin | -18.776 | 0 |  | 9.1 | 17.9 | 47.5 |
| learned | -18.704 | +0.073 ± 0.056 | +1.3 | 14.6 | 21.3 | 48.6 |
| stalest_readable | -18.679 | +0.098 ± 0.043 | +2.3 | 19.5 | 33.4 | 49.1 |
| random | -18.536 | +0.240 ± 0.052 | +4.6 | 12.8 | 23.7 | 49.7 |
| variance | -15.794 | +2.982 ± 0.841 | +3.5 | 50.7 | 52.2 | 100.3 |

| Seed | lookahead | hindsight | pusher_near | round_robin | learned | stalest_readable | random | variance | Pushes | Collisions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | -19.266 | -19.221 | -18.927 | -18.862 | -18.760 | -18.864 | -18.728 | -17.027 | 214 | 220 |
| 501 | -19.087 | -18.981 | -18.716 | -18.672 | -18.483 | -18.438 | -18.249 | -15.818 | 228 | 269 |
| 502 | -19.366 | -19.314 | -18.870 | -18.705 | -18.847 | -18.582 | -18.522 | -16.031 | 195 | 95 |
| 503 | -19.195 | -19.130 | -18.864 | -18.799 | -18.712 | -18.678 | -18.516 | -17.420 | 206 | 199 |
| 504 | -19.215 | -19.173 | -18.922 | -18.844 | -18.716 | -18.831 | -18.665 | -12.675 | 212 | 261 |

### Joint particle filter (64 particles), seeds 500 to 504

| Reader | Bits per box-step, mean | Paired difference from round robin ± SE | SE multiple | Position RMSE while moving (mm) | Position RMSE 10 steps after a push (mm) | Steps from push to first read |
| --- | --- | --- | --- | --- | --- | --- |
| hindsight | -18.302 | -0.675 ± 0.079 | -8.5 | 7.2 | 13.0 | 44.1 |
| round_robin | -17.627 | 0 |  | 9.7 | 18.9 | 47.5 |
| learned | -17.225 | +0.402 ± 0.143 | +2.8 | 19.2 | 30.9 | 51.2 |

| Seed | hindsight | round_robin | learned | Pushes | Collisions |
| --- | --- | --- | --- | --- | --- |
| 500 | -18.555 | -17.669 | -17.396 | 214 | 220 |
| 501 | -18.469 | -17.833 | -16.911 | 228 | 269 |
| 502 | -18.508 | -17.977 | -17.661 | 195 | 95 |
| 503 | -18.055 | -17.225 | -16.794 | 206 | 199 |
| 504 | -17.921 | -17.430 | -17.364 | 212 | 261 |

The two steps-to-read columns are dominated by pushes on boxes behind the occluder, which no reader can read.

### What the runs show

1. **Round robin is a strong baseline here.** It reads every box at least once every 3 steps, by construction. A push or a collision
   on a readable box is therefore seen within 3 steps. Every learned design that read some boxes more than others let other
   boxes go stale. Then a push on a stale box went unseen for tens of steps. That costs up to about 10 bits per
   field per step until the box is read. Its error while boxes move (14.6 mm against 9.1 mm) shows it.
2. **Some cues do carry value.** `pusher_near` is round robin plus a 2-step bonus for the box nearest the pusher.
   It beats round robin by 0.083 ± 0.021 bits (3.9 SE) on the scored seeds. On tuning seeds the gain was 0.034 ±
   0.010. It is hand-made, so it shows that the information is there, not that a learner finds it. Its gain is
   small: 0.4% of the bits, and a fifth of what the oracles gain.
3. **Learning where reads return nothing hurts.** `stalest_readable` learns where the occluder is from blank reads
   and is 0.098 ± 0.043 behind round robin. The likely cause, seen in tuning traces but not measured: the learner
   can only use the box's *predicted* position. An unread box's prediction stays where it was last seen, often
   inside the occluder, after the true box has left. So the reader stops reading a box that is in fact visible.
4. **Variance alone is a poor guide** (2.98 bits behind). The variance a filter reports is its belief, not its
   error. Boxes the Kalman filter thinks are moving get large variances. Boxes at rest get small ones, and a push
   is what turns a resting box into a surprise.
5. **The joint particle filter scores 1.15 ± 0.16 bits per box-step worse than the Kalman filter under round
   robin,** although its velocity error while moving is 9 ± 1 mm/s lower and its position error is 0.8 mm higher.
   The likely cause, not checked here, is that its predictive variance (particle spread + sensor noise + floor) is
   less well calibrated than the Kalman filter's. This matters for the next step: bits penalize an overconfident or overcautious variance, and RMSE
   does not.

### Where this leaves G3

On this world a reader needs to know *which resting box is about to be hit*. The truth-based readers show this is
worth about 0.4 bits per box-step. The learner's labels come only from boxes it chose to read. Its cues reach the
surprise only through a filter whose variance is not the error. The approaches that look promising next, in order
of cost:

- learn a *bonus on top of round robin*, as `pusher_near` does, rather than a whole ranking. A learned bonus keeps
  round robin's coverage and can only add where a cue pays;
- train the cue model on labels from a reader that explores evenly (round robin's reads give unbiased labels),
  then use it;
- calibrate the joint filter's variance before using it for attention.

Each is a new experiment with its own pre-registration. None was run here.
