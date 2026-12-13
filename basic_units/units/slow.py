"""The slow unit: a leaky-integrator RNN, trained online by truncated backprop through time.

    x' = x + (dt / tau) * (-x + W tanh(x) + U o + b)        (SPEC §4.1, one Euler step)
    prediction of the next observation = readout(tanh(x'))

tau is one time constant per unit. `tau = dt` makes the cell a plain RNN; a large tau makes a unit
that holds its state for about tau steps.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import mse_loss, softplus


class LeakyCell(nn.Module):
    def __init__(self, n_in: int, hidden: int, dt: float, tau_init: list[float], learn_tau: bool):
        """`tau_init` is a [low, high] range, spread evenly in log tau over the units."""
        super().__init__()
        low, high = tau_init
        if low < dt or (learn_tau and low <= dt):
            raise ValueError(
                f"tau must start above dt={dt} (or equal it, if fixed), got {tau_init}"
            )
        self.dt = dt
        self.W = nn.Parameter(torch.randn(hidden, hidden) / math.sqrt(hidden))
        self.U = nn.Parameter(torch.randn(hidden, n_in) / math.sqrt(n_in))
        self.b = nn.Parameter(torch.zeros(hidden))
        tau = torch.logspace(math.log10(low), math.log10(high), hidden)
        if learn_tau:
            self.rho = nn.Parameter(torch.log(torch.expm1(tau - dt)))  # inverse of tau()
        else:
            self.rho = None
            self.register_buffer("fixed_tau", tau)

    def tau(self) -> Tensor:
        """Time constants; learned ones stay above dt because softplus is positive."""
        if self.rho is None:
            return self.fixed_tau
        return self.dt * (1 + 1e-6) + softplus(self.rho)

    def forward(self, x: Tensor, o: Tensor) -> Tensor:
        return x + (self.dt / self.tau()) * (-x + self.W @ torch.tanh(x) + self.U @ o + self.b)


class SlowUnit(nn.Module):
    """Cell, linear readout and online learner.

    Every `every` steps it takes one optimiser step on the newest `every` prediction errors, so each
    error is used once, with gradients reaching back through at most `window` steps.
    """

    def __init__(
        self,
        n_obs: int,
        hidden: int,
        dt: float,
        tau_init: list[float],
        learn_tau: bool,
        lr: float,
        window: int,
        every: int,
        clip: float,
    ):
        super().__init__()
        if window < every:
            raise ValueError(f"window ({window}) must be at least every ({every})")
        self.cell = LeakyCell(n_obs, hidden, dt, tau_init, learn_tau)
        self.readout = nn.Linear(hidden, n_obs)
        self.scored_per_update, self.clip = every, clip
        self.optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        self.x = torch.zeros(hidden)
        self._past: deque[tuple[Tensor, Tensor]] = deque(maxlen=window)
        self._targets: deque[Tensor] = deque(maxlen=every)
        self._since_update = 0
        self._losses: list[float] = []

    def remember(self, state: Tensor, obs: Tensor) -> None:
        """Keep the state as it was before `obs` was taken in, to replay the step when learning."""
        self._past.append((state, obs))

    def loss(self, newest_target: Tensor) -> Tensor:
        """MSE of the newest predictions, replayed from the oldest state still in the window."""
        self._targets.append(newest_target)
        x, states = self._past[0][0], []
        for _, obs in self._past:
            x = self.cell(x, obs)
            states.append(x)
        targets = torch.stack(list(self._targets))
        return mse_loss(self.readout(torch.tanh(torch.stack(states[-len(targets) :]))), targets)

    def step(self, obs: np.ndarray) -> np.ndarray:
        o = torch.tensor(obs)
        if self._past:
            self._since_update += 1
            if self._since_update == self.scored_per_update:
                self._learn(o)
            else:
                self._targets.append(o)
        with torch.no_grad():
            self.remember(self.x, o)
            self.x = self.cell(self.x, o)
            return self.readout(torch.tanh(self.x)).numpy()

    def _learn(self, newest_target: Tensor) -> None:
        loss = self.loss(newest_target)
        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.clip)
        self.optimiser.step()
        self._since_update = 0
        self._losses.append(loss.item())

    def stats(self) -> dict[str, float]:
        """Training loss since the last call, and the spread of time constants now."""
        tau = self.cell.tau().detach()
        out = {
            "tau/min": tau.min().item(),
            "tau/median": tau.median().item(),
            "tau/max": tau.max().item(),
        }
        if self._losses:
            out["loss/slow"] = float(np.mean(self._losses))
            self._losses = []
        return out
