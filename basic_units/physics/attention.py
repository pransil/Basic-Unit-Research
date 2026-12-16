"""Choosing what to read: readers for world v2's sensing budget, and a runner that scores them (goal G3).

Pre-registered in experiments/2026-12-16-attention.md. At each step t the filter predicts every box; the reader
then picks BUDGET boxes to read, seeing only what is always visible at t (the pusher, when not occluded, and the
lamps) and the filter's own prediction and variance; the filter folds in the chosen boxes' readings. The reader
then hears, for each box it read, whether the reading surprised the filter and by how much.

Readers: RoundRobin (baseline), RandomReader, VarianceReader (largest predicted position variance), LearnedReader
(online logistic regression on cues for P(surprise)), Hindsight (the positive control: uses the truth).
"""

from __future__ import annotations

import math

import numpy as np

from basic_units.physics import kalman
from basic_units.physics import table_world_v2 as v2

DEFENSIVE, BROAD_HALF = 1e-3, 0.5
LIN = [0, 1, 3, 4]  # x, y, vx, vy in a v2 box row


# ---- readers ---------------------------------------------------------------------------------------------------
class Reader:
    budget = v2.BUDGET

    def choose(self, view: dict) -> list[int]:
        raise NotImplementedError

    def observe(self, t: int, box: int, surprise: bool, sq_err: float) -> None:
        """Feedback for a box that was read at t."""


class RoundRobin(Reader):
    def __init__(self):
        self.k = 0

    def choose(self, view):
        n = len(view["mean"])
        out = [(self.k + i) % n for i in range(self.budget)]
        self.k = (self.k + self.budget) % n
        return out


class RandomReader(Reader):
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, view):
        return list(self.rng.choice(len(view["mean"]), self.budget, replace=False))


class VarianceReader(Reader):
    """The boxes whose predicted position is least certain; ties go to the one read longest ago."""

    def choose(self, view):
        v = view["var"][:, 0] + view["var"][:, 1]
        key = v + 1e-12 * view["since"]
        return list(np.argsort(-key)[: self.budget])


class Hindsight(Reader):
    """Positive control: reads the readable boxes whose true state costs the most bits under the prediction, which
    is what reading them saves (the code length of the truth under N(mean, var), the metric's own formula). Uses the
    truth, and which boxes are readable at t."""

    def __init__(self, true_box: np.ndarray, readable: np.ndarray | None = None):
        self.truth = np.asarray(true_box)
        self.readable = None if readable is None else np.asarray(readable, bool)

    def choose(self, view):
        t = int(view["t"])
        m, tr, v = view["mean"][:, LIN], self.truth[t][:, LIN], view["var"]
        ll = -0.5 * (tr - m) ** 2 / v - 0.5 * np.log(2 * np.pi * v)
        broad = -math.log(2 * BROAD_HALF)
        ll = np.logaddexp(math.log(1 - DEFENSIVE) + ll, math.log(DEFENSIVE) + broad)
        cost = -ll.sum(1)
        if self.readable is not None:
            cost = np.where(self.readable[t], cost, -np.inf)
        return list(np.argsort(-cost, kind="stable")[: self.budget])


class Lookahead(Reader):
    """Stronger positive control, Kalman backend only: reads the boxes where reading now most lowers the bits of
    the next reading, found by trying read and skip on a copy of each box's filter state. Uses the next reading."""

    def bind(self, backend, obs: np.ndarray, cols: np.ndarray) -> None:
        self.f, self.obs, self.cols = backend.f, obs, cols

    def gain(self, t: int, b: int) -> float:
        now = self.obs[t][self.cols[b]]
        if np.isnan(now).any():
            return -np.inf  # unreadable now: reading gives nothing
        if t + 1 >= len(self.obs) or np.isnan(self.obs[t + 1][self.cols[b]]).any():
            return 0.0
        nxt, f = self.obs[t + 1][self.cols[b]], self.f
        snap = f.snapshot(b)
        f.update(b, now)
        f.predict_box(b)
        read = f.bits(b, nxt)
        f.restore(b, snap)
        f.skip(b)
        f.predict_box(b)
        skip = f.bits(b, nxt)
        f.restore(b, snap)
        return skip - read

    def choose(self, view):
        t = int(view["t"])
        g = np.array([self.gain(t, b) for b in range(len(view["mean"]))])
        return list(np.argsort(-(g + 1e-9 * view["since"]), kind="stable")[: self.budget])


class Logistic:
    """Online logistic regression by SGD, with a small L2 pull toward zero."""

    def __init__(self, n: int, lr: float = 0.05, l2: float = 1e-4, prior: float = 0.05):
        self.w = np.zeros(n)
        self.w[0] = math.log(prior / (1 - prior))  # feature 0 is the bias
        self.lr, self.l2 = lr, l2

    def p(self, x) -> float:
        return float(1 / (1 + np.exp(-np.clip(self.w @ x, -30, 30))))

    def learn(self, x, y: float) -> None:
        self.w += self.lr * ((y - self.p(x)) * x - self.l2 * self.w)


class Readability:
    """Learns where reads return nothing (the occluder), from which reads got no feedback: online logistic
    regression on [bias, soft bins of the box's predicted x, log(1 + reads of the box in a row that returned nothing,
    decaying a little each step)]."""

    BINS = np.linspace(-0.4, 0.4, 17)
    FLOOR = 0.05

    def __init__(self, n: int = 5, decay: float = 0.9, lr: float = 0.3):
        self.model = Logistic(2 + len(self.BINS), lr=lr, prior=0.8)
        self.blank, self.decay = np.zeros(n), decay
        self.xr: dict[int, np.ndarray] = {}
        self.heard: set[int] = set()

    def features(self, x: np.ndarray) -> np.ndarray:
        bins = np.exp(-((x[:, None] - self.BINS[None]) ** 2) / (2 * 0.025**2))
        return np.column_stack([np.ones(len(x)), bins, np.log1p(self.blank)])

    def p(self, mean: np.ndarray) -> np.ndarray:
        """Learn from the last picks, then P(a read returns a reading) for every box."""
        for b, xr in self.xr.items():
            got = b in self.heard
            self.model.learn(xr, float(got))
            self.blank[b] = 0.0 if got else self.blank[b] + 1.0
        self.xr, self.heard = {}, set()
        self.blank *= self.decay
        self.XR = self.features(mean[:, 0])
        # never quite 0: an unread box's predicted place does not move, so it could sit in the occluder forever
        return np.maximum(np.array([self.model.p(x) for x in self.XR]), self.FLOOR)

    def picked(self, out) -> None:
        self.xr = {b: self.XR[b] for b in out}

    def heard_from(self, b: int) -> None:
        self.heard.add(b)


class StalestReadable(Reader):
    """Reads the boxes read longest ago, weighted by the learned chance that a read returns a reading: round robin
    that learns to stop spending reads on occluded boxes. The only thing it learns is where reads return nothing."""

    def __init__(self):
        self.readable = Readability()

    def choose(self, view):
        pr = self.readable.p(view["mean"])
        key = pr * (view["since"] + 1)
        out = list(np.argsort(-key, kind="stable")[: self.budget])
        self.readable.picked(out)
        return out

    def observe(self, t, box, surprise, sq_err):
        self.readable.heard_from(box)


class PusherNear(Reader):
    """Hand-made cue reader: the boxes read longest ago, plus a bonus of `bonus` steps for being near the pusher
    where it was last seen (Gaussian, width `width` m). Not learned: a check on whether the pusher cue carries value."""

    def __init__(self, bonus: float = 2.0, width: float = 0.1):
        self.bonus, self.width, self.pusher = bonus, width, None

    def choose(self, view):
        if not np.isnan(view["pusher"]).any():
            self.pusher = view["pusher"].copy()
        key = view["since"].astype(float).copy()
        if self.pusher is not None:
            d2 = ((view["mean"][:, :2] - self.pusher) ** 2).sum(1)
            key += self.bonus * np.exp(-d2 / (2 * self.width**2))
        return list(np.argsort(-key, kind="stable")[: self.budget])


class RLS:
    """Online linear regression by recursive least squares, with forgetting."""

    def __init__(self, n: int, forget: float = 0.999, delta: float = 100.0):
        self.w, self.P, self.lam = np.zeros(n), np.eye(n) * delta, forget

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w

    def learn(self, x: np.ndarray, y: float) -> None:
        Px = self.P @ x
        k = Px / (self.lam + x @ Px)
        self.w += k * (y - x @ self.w)
        self.P = (self.P - np.outer(k, Px)) / self.lam


class LearnedReader(Reader):
    """Learns online what each reading would cost in bits under the filter's prediction, and reads the boxes where
    reading saves most: a learned stand-in for the Hindsight control, which uses the truth for the same quantity.

    Saving of reading box b = P(the read returns a reading) * (information + 2 * cost_weight * misfit), where
    - information: 0.5 * sum over x, y, vx, vy of log2(var / R), what a reading narrows the prediction by, with var
      the filter's predictive variance and R the running predictive variance of a box at rest read on the step
      before (about the sensor noise);
    - misfit: the bits beyond a calm reading that the reading would cost under the prediction (and so clears),
      predicted by an online regression (recursive least squares) on cues (below), trained on the position fields
      of the readings it gets, and doubled for the velocity fields;
    - P(the read returns a reading): online logistic regression on [bias, soft bins of b's predicted x, log(1 + reads
      of b in a row that returned nothing, decaying by 0.9 a step)], trained on every read (a read of an occluded box
      gives no feedback), so it learns where the occluder is.
    Cues, box b at t: the herald lamp flashed in [t-15, t), [t-30, t-15), [t-45, t-30); how close the last seen
    pusher is to b and whether b is the box nearest to it, alone and with each herald window; b's predicted speed;
    collision risk (another box close and either moving); b near the occluded strip; log(1 + steps since b was
    read) and steps since b was read; whether b is predicted to move. A small share of random picks keeps it
    exploring. cost_weight scales the predicted misfit.
    """

    WINDOWS = ((1, 15), (15, 30), (30, 45))
    BINS = np.linspace(
        -0.4, 0.4, 17
    )  # where along x a box is, for learning where reads return nothing
    CAP = 20.0  # bits per two fields: the defensive mixture caps a field's code length near 10 bits

    def __init__(
        self,
        lr: float = 0.05,
        explore: float = 0.2,
        seed: int = 0,
        cost_weight: float = 1.0,
        forget: float = 0.999,
        blank_decay: float = 0.9,
        use_readable: float = 1.0,
        info_weight: float = 1.0,
    ):
        self.model = RLS(self.n_features(), forget=forget)
        self.readable = Readability(decay=blank_decay)
        self.rng = np.random.default_rng(seed)
        self.explore, self.cost_weight = explore, cost_weight
        self.use_readable = bool(use_readable)
        self.info_weight = info_weight
        self.herald_t: list[int] = []
        self.pusher = np.array([np.nan, np.nan])
        self.floor = (
            None  # (4,) running predictive variance of a box at rest read on the step before
        )
        self.x: dict[int, np.ndarray] = {}
        self.var_at: dict[int, np.ndarray] = {}

    def n_features(self) -> int:
        return 1 + 3 + 2 + 3 + 3 + 3

    def features(self, view) -> np.ndarray:
        t = int(view["t"])
        m, since = view["mean"], view["since"]
        n = len(m)
        h = np.array(
            [any(t - b <= ht < t - a for ht in self.herald_t[-8:]) for a, b in self.WINDOWS], float
        )
        xy, vel = m[:, :2], m[:, [3, 4]]
        speed = np.linalg.norm(vel, axis=1)
        if np.isnan(self.pusher).any():
            prox, near = np.zeros(n), np.zeros(n)
        else:
            d2 = ((xy - self.pusher) ** 2).sum(1)
            prox = np.exp(-d2 / (2 * 0.15**2))
            near = (np.arange(n) == np.argmin(d2)).astype(float)
        dist = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(n) * 9
        moving = speed > 0.05
        coll = np.array(
            [
                np.max(np.exp(-(dist[b] ** 2) / (2 * 0.08**2)) * (moving[b] | moving))
                for b in range(n)
            ]
        )
        occl = ((xy[:, 0] > 0.0) & (xy[:, 0] < 0.22)).astype(float)
        X = np.column_stack(
            [
                np.ones(n),
                np.tile(h, (n, 1)),
                prox,
                near,
                near[:, None] * h,
                np.minimum(speed, 1.5),
                coll,
                occl,
            ]
        )
        moving_now = (np.abs(m[:, [3, 4]]) > 0).any(1).astype(float)
        return np.column_stack([X, np.log1p(since) / 5, np.minimum(since, 100) / 20, moving_now])

    def choose(self, view):
        t = int(view["t"])
        pr = self.readable.p(view["mean"])
        if view["lamps"][2] > 0.5:
            self.herald_t.append(t)
        if not np.isnan(view["pusher"]).any():
            self.pusher = view["pusher"].copy()
        var, since = view["var"], view["since"]
        n = len(var)
        rest = ~(np.abs(view["mean"][:, [3, 4]]) > 0).any(1)
        fresh = var[(since == 1) & rest]
        if len(fresh):
            f = fresh.mean(0)
            self.floor = f if self.floor is None else self.floor + 0.05 * (f - self.floor)
        R = var.min(0) if self.floor is None else self.floor  # about the sensor noise
        X = self.features(view)
        misfit = np.clip(self.model.predict(X), -2.0, self.CAP)
        # information a reading gives (the prediction narrows to about R), plus the misfit it clears
        gain = self.info_weight * 0.5 * np.log2(np.maximum(var, R) / R).sum(
            1
        ) + 2 * self.cost_weight * np.maximum(misfit, 0.0)
        worth = (pr if self.use_readable else 1.0) * gain
        out = list(np.argsort(-(worth + 1e-9 * since), kind="stable")[: self.budget])
        if self.rng.random() < self.explore:
            out[-1] = int(self.rng.choice([b for b in range(n) if b not in out[:-1]]))
        self.x = {b: X[b] for b in out}
        self.readable.picked(out)
        self.var_at = {b: var[b] for b in out}
        return out

    def observe(self, t, box, surprise, sq_err):
        self.readable.heard_from(box)
        if box in self.x:
            v = self.var_at[box]
            # bits beyond a calm reading, over the x and y fields, from the squared position error
            excess = 0.5 * sq_err / (0.5 * (v[0] + v[1])) / math.log(2) - 2 * 0.5 / math.log(2)
            self.model.learn(self.x[box], float(np.clip(excess, -2.0, self.CAP)))


# ---- running -----------------------------------------------------------------------------------------------------
Q_REST = 5e-4  # m/s per step: process noise of a box at rest (pre-registration amendment 1)


class _KalmanBackend:
    def __init__(self, w):
        self.f = kalman.Tracker(w, q_rest=Q_REST)

    def start(self, first):
        self.f.start(first)

    def predict(self):
        mean = self.f.predict()
        return mean, self.f.variance()

    def update(self, rows: dict[int, np.ndarray]) -> dict[int, bool]:
        out = {}
        for b in range(self.f.nb):
            if b in rows:
                out[b] = self.f.update(b, rows[b])
            else:
                self.f.skip(b)
        return out


class _JointBackend:
    def __init__(self, w, n_particles: int, seed: int, nthread=None):
        from basic_units.physics import joint_filter as jf

        self.f = jf.JointFilter(n_particles=n_particles, seed=seed, nthread=nthread)
        self.sd = np.asarray(w["noise"], float)

    def start(self, first):
        self.f.start(first)

    def predict(self):
        self.f.predict()
        return self.f.mean_reading(), self.f.reading_variance(self.sd)

    def update(self, rows):
        reading = np.full((self.f.B, 6), np.nan)
        for b, r in rows.items():
            reading[b] = r
        reset = self.f.update(reading, self.sd)
        return {b: (b in reset) for b in rows}


def run(
    w,
    reader: Reader,
    steps: int | None = None,
    backend: str = "kalman",
    n_particles: int = 64,
    seed: int = 0,
    nthread=None,
) -> dict:
    """Run a reader with a filter over a world-v2 stream.

    Returns pred (T, D) where pred[t] predicts obs[t + 1] for every box; var (T, D) the predictive variance of the
    x, y, vx, vy columns (NaN elsewhere); chosen (T, B) what was read; surprise (T, B) which reads surprised the filter.
    """
    obs = w["obs"]
    T = len(obs) if steps is None else steps
    names = [str(n) for n in w["names"]]
    cols = kalman.box_columns(w)
    B = len(cols)
    pusher = [names.index("pusher_x"), names.index("pusher_y")]
    lamps = [names.index(n) for n in ("lamp_rule", "lamp_random", "lamp_herald")]
    f = _KalmanBackend(w) if backend == "kalman" else _JointBackend(w, n_particles, seed, nthread)
    if hasattr(reader, "bind"):
        reader.bind(f, obs, cols)
    chosen = np.zeros((T, B), bool)
    first_pick = reader.choose(
        dict(
            t=0,
            pusher=obs[0, pusher].copy(),
            lamps=obs[0, lamps].copy(),
            mean=np.zeros((B, 6)),
            var=np.ones((B, 4)),
            since=np.zeros(B),
        )
    )
    chosen[0, first_pick] = True
    first = np.where(chosen[0][:, None], obs[0][cols], np.nan)
    f.start(first)
    since = np.where(chosen[0], 0, 1).astype(float)
    pred = np.full((T, obs.shape[1]), np.nan, np.float32)
    var = np.full((T, obs.shape[1]), np.nan, np.float32)
    surprise = np.zeros((T, B), bool)
    for t in range(1, T):
        mean, v = f.predict()
        pred[t - 1, cols.ravel()] = mean.ravel()
        var[t - 1, cols[:, LIN].ravel()] = v.ravel()
        view = dict(
            t=t,
            pusher=obs[t, pusher].copy(),
            lamps=obs[t, lamps].copy(),
            mean=mean.copy(),
            var=v.copy(),
            since=since.copy(),
        )
        pick = [int(b) for b in reader.choose(view)]
        if len(set(pick)) != len(pick) or len(pick) > v2.BUDGET:
            raise ValueError(f"reader broke the budget at t={t}: {pick}")
        chosen[t, pick] = True
        rows = {b: obs[t][cols[b]] for b in pick if not np.isnan(obs[t][cols[b]]).any()}
        res = f.update(rows)
        for b in pick:
            if b in rows:
                surprise[t, b] = res[b]
                sq = float(np.sum((rows[b][:2] - mean[b, :2]) ** 2))
                reader.observe(t, b, res[b], sq)
        since += 1
        since[pick] = 0
    return dict(pred=pred, var=var, chosen=chosen, surprise=surprise)


def bits(
    obs: np.ndarray, pred: np.ndarray, var: np.ndarray, defensive: float = DEFENSIVE
) -> np.ndarray:
    """Code length (bits) of each value obs[t + 1] under N(pred[t], var[t]), mixed with a broad density; (T, D)."""
    out = np.full(obs.shape, np.nan)
    tgt, p, v = obs[1:], pred[:-1], var[:-1]
    ll = -0.5 * (tgt - p) ** 2 / v - 0.5 * np.log(2 * np.pi * v)
    broad = -math.log(2 * BROAD_HALF)
    if defensive > 0:
        with np.errstate(invalid="ignore"):  # NaN where a box was unseen or occluded
            ll = np.logaddexp(math.log(1 - defensive) + ll, math.log(defensive) + broad)
    out[:-1] = -ll / math.log(2)
    return out


def bits_per_box_step(w, pred, var, start: float = 0.5) -> float:
    """Mean bits per box-step over the x, y, vx, vy of every box readable at t + 1 (read or not), from `start`."""
    cols = kalman.box_columns(w)[:, LIN]
    b = bits(w["obs"], pred, var)[:, cols]  # (T, B, 4)
    per = b.sum(2)  # NaN when any field is missing (occluded)
    t0 = int(start * len(per))
    return float(np.nanmean(per[t0:-1]))
