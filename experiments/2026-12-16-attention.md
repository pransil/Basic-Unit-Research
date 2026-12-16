# Choosing what to read: a learned reader on world v2

**Status: pre-registered on 2026-12-16, before any code was written.** Results are added below, under "Results".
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
