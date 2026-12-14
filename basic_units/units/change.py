"""Bayesian online changepoint detection (Adams and MacKay 2007).

Keeps a posterior over the run length r: how many steps the current regime has lasted. Within a
regime each channel is Gaussian with an unknown mean and variance (a normal-inverse-gamma prior),
and every channel shares one run length. A new regime starts on any step with chance `hazard`.

As a predictor it gives the mixture over run lengths of each run's Student-t prediction. As a
signal, `change_prob()` is the posterior mass on a regime younger than `recent` steps: a router or
a fast unit can use it to reset its records. A new regime's prior mean is the level believed just
before it (`track`), so a jump is judged by its size, not by its distance from mu0. Run lengths
are capped at `max_run`; the oldest is
dropped, which costs O(max_run) per step.
"""

from __future__ import annotations

import math

import numpy as np

from basic_units.units.predict import VAR_FLOOR, Prediction


def _student_const(nu: np.ndarray) -> np.ndarray:
    """The part of the Student-t log density that depends only on its degrees of freedom."""
    lg = np.vectorize(math.lgamma)
    return lg((nu + 1) / 2) - lg(nu / 2) - 0.5 * np.log(np.pi * nu)


class ChangeDetector:
    def __init__(
        self,
        n_obs: int,
        hazard: float = 1 / 500,
        max_run: int = 500,
        recent: int = 5,
        mu0: float = 0.0,
        kappa0: float = 0.1,
        alpha0: float = 1.0,
        beta0: float = 1.0,
        track: bool = True,
    ):
        self.hazard, self.max_run, self.recent = hazard, max_run, recent
        self._prior = (mu0, kappa0, alpha0, beta0)
        self.track = track
        self._level = np.full(n_obs, mu0)  # prior mean of a new regime
        self.posterior = np.ones(1)  # P(run length = r), r = 0, 1, ...
        shape = (1, n_obs)
        self._mu, self._kappa = np.full(shape, mu0), np.full(shape, kappa0)
        self._alpha, self._beta = np.full(shape, alpha0), np.full(shape, beta0)
        self.cost = 30 * max_run * n_obs
        # run r has seen r observations, so its alpha is alpha0 + r / 2 whatever they were
        self._const = _student_const(2 * (alpha0 + 0.5 * np.arange(max_run + 1)))

    def _predictive(self):
        nu = 2 * self._alpha
        scale2 = self._beta * (self._kappa + 1) / (self._alpha * self._kappa)
        return self._mu, scale2, nu

    def step(self, obs: np.ndarray) -> Prediction:
        x = np.asarray(obs, float)
        mu, scale2, nu = self._predictive()
        z = (x - mu) ** 2 / (nu * scale2)
        const = self._const[: len(mu), None]
        loglik = (const - 0.5 * np.log(scale2) - (nu + 1) / 2 * np.log1p(z)).sum(1)
        like = np.exp(loglik - loglik.max())
        grow = self.posterior * like * (1 - self.hazard)
        new = (self.posterior * like * self.hazard).sum()
        post = np.append(new, grow)
        # update each run's parameters with x, and put a fresh prior at r = 0
        _, k0, a0, b0 = self._prior
        if self.track:
            self._level = self.posterior @ self._mu
        mu0 = self._level
        k1 = self._kappa + 1
        mu1 = (self._kappa * self._mu + x) / k1
        a1 = self._alpha + 0.5
        b1 = self._beta + self._kappa * (x - self._mu) ** 2 / (2 * k1)
        fresh = np.ones((1, x.size))
        self._mu = np.vstack([fresh * mu0[None, :], mu1])
        self._kappa = np.vstack([fresh * k0, k1])
        self._alpha = np.vstack([fresh * a0, a1])
        self._beta = np.vstack([fresh * b0, b1])
        if len(post) > self.max_run:
            post, self._mu, self._kappa, self._alpha, self._beta = (
                a[: self.max_run] for a in (post, self._mu, self._kappa, self._alpha, self._beta)
            )
        self.posterior = post / post.sum()
        return self.predict()

    def predict(self) -> Prediction:
        """The next observation, before seeing it: a fresh regime with chance `hazard`."""
        mu, scale2, nu = self._predictive()
        var = np.where(nu > 2, scale2 * nu / np.maximum(nu - 2, 1e-9), scale2 * 3)
        w = np.append(self.hazard, (1 - self.hazard) * self.posterior)[:, None]
        _, k0, a0, b0 = self._prior
        fresh_var = b0 * (k0 + 1) / (a0 * k0) * 3
        means = np.vstack([self._level[None, :], mu])
        vars_ = np.vstack([np.full((1, mu.shape[1]), fresh_var), var])
        mean = (w * means).sum(0)
        second = (w * (vars_ + means**2)).sum(0)
        return Prediction(mean, np.maximum(second - mean**2, VAR_FLOOR))

    def change_prob(self) -> float:
        """Posterior chance that the current regime began within the last `recent` steps."""
        return float(self.posterior[: self.recent].sum())

    def run_length(self) -> int:
        return int(np.argmax(self.posterior))
