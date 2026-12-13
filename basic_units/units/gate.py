"""Gates that weigh the fast unit against the slow one (SPEC §4.3).

Both give one weight per output channel: prediction = slow + g * fast read. With `per_channel` off,
all channels share the same one.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class RunningMean:
    """Exponential moving average that is unbiased from the first value on. Zero before that."""

    def __init__(self, n: int, rate: float):
        self._sum, self._weight, self._rate = np.zeros(n), 0.0, rate

    def update(self, value: np.ndarray) -> None:
        self._sum += self._rate * (value - self._sum)
        self._weight += self._rate * (1 - self._weight)

    def value(self) -> np.ndarray:
        return self._sum / self._weight if self._weight else self._sum


class ReliabilityGate:
    """g = the inverse-variance weight of slow+fast against slow alone, from running squared errors.

    `per_channel` judges every output channel by its own record. Otherwise one g, from the error
    averaged over all channels, is used for the whole prediction.
    """

    def __init__(self, n_obs: int, rate: float, per_channel: bool):
        self.per_channel = per_channel
        self._slow, self._fast = RunningMean(n_obs, rate), RunningMean(n_obs, rate)

    def update(
        self, slow_error: np.ndarray, fast_error: np.ndarray, scale: np.ndarray | None = None
    ) -> None:
        """Errors of the slow prediction alone, and of slow + the whole fast read. `scale` is for
        the learned gate; this one compares errors within a channel, where it cancels."""
        self._slow.update(np.square(slow_error))
        self._fast.update(np.square(fast_error))

    def value(self, features: np.ndarray | None = None) -> np.ndarray:
        """The same whatever the context, so `features` are ignored."""
        slow, fast = self._slow.value() + 1e-12, self._fast.value() + 1e-12
        if not self.per_channel:
            slow, fast = np.full_like(slow, slow.mean()), np.full_like(fast, fast.mean())
        return slow / (slow + fast)


class LearnedGate(nn.Module):
    """g = sigmoid(MLP(features)), trained online on the error of the gated prediction. Nothing but
    its own weights is ever trained by it: its inputs and both errors are plain numbers."""

    def __init__(self, n_features: int, n_obs: int, hidden: int, lr: float, per_channel: bool):
        super().__init__()
        last = nn.Linear(hidden, n_obs if per_channel else 1)
        nn.init.zeros_(last.weight)  # start undecided, at 0.5 everywhere
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.Tanh(), last, nn.Sigmoid())
        self.n_obs, self._optimiser = n_obs, torch.optim.Adam(self.parameters(), lr=lr)

    def value(self, features: np.ndarray) -> np.ndarray:
        self._g = self.net(torch.tensor(features, dtype=torch.float32)).expand(self.n_obs)
        return self._g.detach().numpy().astype(np.float64)

    def update(self, slow_error: np.ndarray, fast_error: np.ndarray, scale: np.ndarray) -> float:
        """One step for the last `value`. slow + g * read errs by (1 - g) * slow + g * fast error;
        `scale` is the usual squared error of each channel, so that noise does not dominate."""
        unit = np.sqrt(scale)
        slow, fast = (torch.tensor(e / unit, dtype=torch.float32) for e in (slow_error, fast_error))
        loss = (((1 - self._g) * slow + self._g * fast) ** 2).mean()
        self._optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self._optimiser.step()
        return loss.item()
