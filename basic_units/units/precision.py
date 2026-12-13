"""What each channel's error and input are worth (SPEC §4.4).

`Precision` learns how wrong the predictions of each channel usually are, so that a channel of pure
noise does not drown the others. `Whitener` does the same for the inputs: it divides each channel by
its usual spread, so that a weak signal is as loud as a strong one.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


class Precision:
    """A learned log-variance per channel, trained by Gaussian NLL with a prior.

    The prior (`prior` / 2 x log_var^2) pulls every variance toward 1, so the model pays for calling
    a channel noise. `power` sets how hard precision weighs the loss: 1 is the Gaussian NLL's own
    weight, 1 / variance; 0 is no weighting.
    """

    def __init__(self, n_obs: int, lr: float, prior: float, power: float):
        self.log_var = torch.zeros(n_obs, requires_grad=True)
        self.prior, self.power = prior, power
        self._optimiser = torch.optim.Adam([self.log_var], lr=lr)

    def learn(self, error: Tensor) -> float:
        """One step on the latest prediction errors (the last dimension is channels)."""
        fit = 0.5 * (self.log_var + torch.exp(-self.log_var) * error.detach() ** 2)
        loss = fit.mean() + 0.5 * self.prior * (self.log_var**2).mean()
        self._optimiser.zero_grad()
        loss.backward()
        self._optimiser.step()
        return loss.item()

    def weights(self) -> Tensor:
        """Loss weight per channel, averaging 1 so the size of the loss stays comparable."""
        w = torch.exp(-self.power * self.log_var.detach())
        return w / w.mean()

    def variance(self) -> np.ndarray:
        return torch.exp(self.log_var.detach()).numpy().astype(np.float64)


class Whitener:
    """Divides each channel by its running standard deviation. `floor` limits the gain on channels
    that are almost always silent. Starts from a spread of 1, so early inputs pass unchanged."""

    def __init__(self, n_obs: int, rate: float = 0.002, floor: float = 0.05):
        self._mean, self._var = torch.zeros(n_obs), torch.ones(n_obs)
        self._rate, self._floor = rate, floor

    def __call__(self, obs: Tensor) -> Tensor:
        away = obs - self._mean
        self._var += self._rate * (away**2 - self._var)
        self._mean += self._rate * away
        return obs / (self._var.sqrt() + self._floor)
