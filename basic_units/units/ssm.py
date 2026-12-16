"""State-space units driven by their innovations (P2 pilot, architecture-reviews/proposals/P2).

Both keep a Gaussian belief over a hidden state, predict the next observation with a mean and a
variance, and learn from the innovation: the error in units of its own predicted spread.

RuleUnit       a Kalman filter over the weights of a dictionary of features of the last observation:
               every channel, and every channel times every "gate" (a channel that showed only two
               values while the unit warmed up). The weights follow a random walk (a Wiener process,
               the level of the dual-level paper), so the unit forgets on a time scale set by `q`.
               This is the inverse problem done online: it finds a small rule (a sign set by a lamp,
               a delay of one step) and its posterior says how sure it is of each coefficient.
PeriodicUnit   per channel, a bank of periodic patterns (periods 1, 2, ...) seen through two gains,
               high and low, that take turns (a switching seasonal state-space model). The pattern is
               kept while the gain is low, so when the high gain returns it predicts at once. Which
               gain holds is a hidden Markov chain read from the innovations; which period holds is
               chosen by each one's recent predictive density.

Both follow the unit contract of units/predict.py: `step(obs)` learns from obs (the target of the
last prediction) and returns a Prediction for the next step.
"""

from __future__ import annotations

import math

import numpy as np

from basic_units.units.predict import VAR_FLOOR, Prediction

# ---------------------------------------------------------------- rule identifier


class RuleUnit:
    """n_obs    channels of the observation
    targets  channels to predict
    warm     steps to watch before choosing the gates; they are then learned from at once
    q        random-walk variance of each weight per step (forgetting)
    prior    prior variance of each weight
    focus    how much to learn from the coming target, per channel of the observation (as
             trust.OwnHistory): 1 fully, 0 not at all. The router may set it."""

    R_RATE = 0.01  # of the running estimate of the noise variance per target

    def __init__(
        self,
        n_obs: int,
        targets: list[int],
        warm: int = 200,
        q: float = 1e-7,
        prior: float = 10.0,
        gate_values: int = 2,
    ):
        self.n_obs, self.targets = n_obs, np.asarray(targets, int)
        self.warm, self.q, self.prior, self.gate_values = warm, q, prior, gate_values
        self.focus = np.ones(n_obs)
        self.gates = np.zeros(0, int)
        self.n_features = 0
        self._seen: list[np.ndarray] = []
        self._phi: np.ndarray | None = None
        self._var_pred = np.ones(len(self.targets))
        self.innovation = np.zeros(len(self.targets))
        self.weights = np.zeros((len(self.targets), 0))
        self.cost = 0

    # features
    def _features(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate([[1.0], obs, (obs[None, :] * obs[self.gates, None]).ravel()])

    def names(self) -> list[str]:
        out = ["1", *(f"x{i}" for i in range(self.n_obs))]
        return out + [f"x{i}*x{g}" for g in self.gates for i in range(self.n_obs)]

    def _start(self) -> None:
        seen = np.array(self._seen)
        distinct = [len(np.unique(np.round(seen[:, c], 6))) for c in range(self.n_obs)]
        self.gates = np.array([c for c, k in enumerate(distinct) if k <= self.gate_values], int)
        d = 1 + self.n_obs * (1 + len(self.gates))
        self.n_features, n = d, len(self.targets)
        self.weights = np.zeros((n, d))
        self._p = np.tile(np.eye(d) * self.prior, (n, 1, 1))
        self._r = np.maximum(seen[:, self.targets].var(0), VAR_FLOOR)
        self.cost = 3 * n * d * d
        for a, b in zip(self._seen[:-1], self._seen[1:], strict=True):
            self._phi = self._features(a)
            self._learn(b)
        self._seen = []

    # filter
    def _learn(self, obs: np.ndarray) -> None:
        phi, y = self._phi, obs[self.targets]
        f = np.broadcast_to(np.asarray(self.focus, float), (self.n_obs,))[self.targets]
        p_phi = np.einsum("tij,j->ti", self._p, phi)
        spread = p_phi @ phi
        v = y - self.weights @ phi
        self.innovation = v / np.sqrt(self._var_pred)
        on = f > 1e-6
        s = spread + self._r / np.where(on, f, 1.0)
        gain = np.where(on[:, None], p_phi / s[:, None], 0.0)
        self.weights += gain * v[:, None]
        self._p -= gain[:, :, None] * p_phi[:, None, :]
        self._p[:, np.arange(self.n_features), np.arange(self.n_features)] += self.q
        self._r += self.R_RATE * f * (np.maximum(v**2 - spread, VAR_FLOOR) - self._r)

    def step(self, obs: np.ndarray) -> Prediction:
        obs = np.asarray(obs, float)
        if self.n_features == 0:
            self._seen.append(obs)
            if len(self._seen) < self.warm:
                n = len(self.targets)
                return Prediction(np.zeros(n), np.ones(n))
            self._start()
        else:
            self._learn(obs)
        self._phi = self._features(obs)
        spread = np.einsum("j,tij,i->t", self._phi, self._p, self._phi)
        self._var_pred = np.maximum(spread + self._r, VAR_FLOOR)
        return Prediction(self.weights @ self._phi, self._var_pred.copy())

    def rule(self, target: int, top: int = 4) -> list[tuple[str, float, float]]:
        """The `top` largest weights for target number `target`: name, mean, posterior sd."""
        w, sd = self.weights[target], np.sqrt(np.diagonal(self._p[target]))
        order = np.argsort(-np.abs(w))[:top]
        names = self.names()
        return [(names[i], float(w[i]), float(sd[i])) for i in order]


# ---------------------------------------------------------------- periodic unit with two gains


class PeriodicUnit:
    """n         channels (each its own model)
    periods   candidate periods; 1 is a plain mean with two noise levels
    memory    steps over which the pattern, gains and noise levels are learned
    evidence  steps over which a period's predictive density is summed to choose it
    hazard    first guess of the chance per step that the gain changes
    warm      steps to estimate each channel's scale; the unit works in standard units after"""

    def __init__(
        self,
        n: int,
        periods=range(1, 13),
        memory: float = 3000.0,
        evidence: float = 500.0,
        hazard: float = 0.01,
        warm: int = 100,
    ):
        self.n, self.periods = n, list(periods)
        self.memory, self.evidence, self.warm = memory, evidence, warm
        k = len(self.periods)
        self.t = 0
        self._sum, self._sq = np.zeros(n), np.zeros(n)
        self._mu, self._sd = np.zeros(n), np.ones(n)
        self._a = [np.full((n, p), 1.0) for p in self.periods]  # precision of each pattern value
        self._b = [np.zeros((n, p)) for p in self.periods]
        self._rho_num, self._rho_den = np.full((k, n), 0.5), np.ones((k, n))
        self._hi_sq, self._hi_n = np.full((k, n), 0.1 * 5), np.full((k, n), 5.0)
        self._lo_sq, self._lo_n = np.full((k, n), 1.0 * 5), np.full((k, n), 5.0)
        self._sw, self._steps = np.full((k, n), hazard * 100), np.full((k, n), 100.0)
        self.high_post = np.full((k, n), 0.5)  # chance of the high gain, after the last step
        self._prior = np.full((k, n), 0.5)  # for the step that comes, before it is seen
        self._score = np.zeros((k, n))
        self.belief = np.full((n, k), 1 / k)
        self.high = np.full(n, 0.5)
        self.innovation = np.zeros(n)
        self._last = Prediction(np.zeros(n), np.ones(n))
        self.cost = 30 * n * sum(self.periods)

    def _params(self, j):
        m = self._b[j] / self._a[j]
        rho = np.clip(self._rho_num[j] / np.maximum(self._rho_den[j], 1e-9), 0.0, 1.0)
        s_hi = np.maximum(self._hi_sq[j] / self._hi_n[j], 1e-3)
        s_lo = np.maximum(self._lo_sq[j] / self._lo_n[j], 1e-3)
        h = np.clip(self._sw[j] / self._steps[j], 1e-5, 0.5)
        return m, rho, s_hi, s_lo, h

    def step(self, obs: np.ndarray) -> Prediction:
        obs = np.asarray(obs, float)
        t, self.t = self.t, self.t + 1
        if t < self.warm:
            self._sum += obs
            self._sq += obs**2
            mean = self._sum / (t + 1)
            var = np.maximum(self._sq / (t + 1) - mean**2, VAR_FLOOR)
            if t == self.warm - 1:
                self._mu, self._sd = mean, np.sqrt(var)
            return Prediction(mean, var + 1.0)
        z = (obs - self._mu) / self._sd
        self.innovation = (obs - self._last.mean) / np.sqrt(self._last.var)
        fade, look = 1 - 1 / self.memory, 1 - 1 / self.evidence
        means, variances = [], []
        for j, p in enumerate(self.periods):
            m_all, rho, s_hi, s_lo, h = self._params(j)
            k, nxt, rows = t % p, (t + 1) % p, np.arange(self.n)
            if t > self.warm:  # a prediction was made for this step
                m = m_all[rows, k]
                l_hi = np.exp(-((z - m) ** 2) / (2 * s_hi)) / np.sqrt(2 * np.pi * s_hi)
                l_lo = np.exp(-((z - rho * m) ** 2) / (2 * s_lo)) / np.sqrt(2 * np.pi * s_lo)
                prior = self._prior[j]
                dens = prior * l_hi + (1 - prior) * l_lo + 1e-300
                post = prior * l_hi / dens
                self._score[j] = self._score[j] * look + np.log(dens)
                was = self.high_post[j]
                switched = (was * h * l_lo + (1 - was) * h * l_hi) / dens
                self._sw[j] = self._sw[j] * fade + switched
                self._steps[j] = self._steps[j] * fade + 1
                visit = 1 - p / self.memory  # each value is seen once every p steps
                a, b = self._a[j][rows, k], self._b[j][rows, k]
                self._a[j][rows, k] = a * visit + post / s_hi + (1 - post) * rho**2 / s_lo
                self._b[j][rows, k] = b * visit + post * z / s_hi + (1 - post) * rho * z / s_lo
                self._rho_num[j] = self._rho_num[j] * fade + (1 - post) * z * m
                self._rho_den[j] = self._rho_den[j] * fade + (1 - post) * m**2
                self._hi_sq[j] = self._hi_sq[j] * fade + post * (z - m) ** 2
                self._hi_n[j] = self._hi_n[j] * fade + post
                self._lo_sq[j] = self._lo_sq[j] * fade + (1 - post) * (z - rho * m) ** 2
                self._lo_n[j] = self._lo_n[j] * fade + (1 - post)
                self.high_post[j] = post
                m_all, rho, s_hi, s_lo, h = self._params(j)
            post = self.high_post[j]
            prior = post * (1 - h) + (1 - post) * h
            self._prior[j] = prior
            m = m_all[rows, nxt]
            mean = (prior + (1 - prior) * rho) * m
            second = prior * (s_hi + m**2) + (1 - prior) * (s_lo + (rho * m) ** 2)
            means.append(mean)
            variances.append(np.maximum(second - mean**2, 1e-6))
        means, variances = np.array(means), np.array(variances)  # period, channel
        w = np.exp(self._score - self._score.max(0))
        w /= w.sum(0)
        self.belief = w.T.copy()
        mean = (w * means).sum(0)
        var = (w * (variances + means**2)).sum(0) - mean**2
        self.high = (w * self._prior).sum(0)
        self._last = Prediction(
            self._mu + self._sd * mean, np.maximum(self._sd**2 * var, VAR_FLOOR)
        )
        return self._last


def nis(innovation: np.ndarray) -> np.ndarray:
    """Normalised innovation squared; 1 on average when the predicted variance is honest."""
    return np.asarray(innovation) ** 2


LOG2 = math.log(2)
