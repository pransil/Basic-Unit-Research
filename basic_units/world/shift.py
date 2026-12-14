"""Channels that are part sequence, part chance, and whose balance between the two changes.

    x(t) = sqrt(share) * sequence(t) + sqrt(1 - share) * random(t)

`share` jumps between a low and a high value, so a channel is mostly random for a while and then
mostly a repeating sequence. Its size stays the same. The sequence runs on underneath.

shift_free    changes at random times, without warning
shift_now     the same, but the channel `signal_now` flashes on the last step before the change:
              just in time to predict the first step of the new phase
shift_later   `signal_later` flashes at a random time, and the change follows after a lag that has a
              mean and a spread

Nobody tells the model which flash belongs to which channel.
"""

from __future__ import annotations

import numpy as np

from basic_units.world.extra import LINEAR, MEAN, Channel

SHIFTING = ("shift_free", "shift_now", "shift_later")
SIGNALS = ("signal_now", "signal_later")
PERIOD = 5  # steps after which the sequence repeats


def _sequence(steps: int, rng: np.random.Generator) -> np.ndarray:
    """A random pattern of PERIOD values, over and over, with mean 0 and variance 1."""
    pattern = rng.normal(size=PERIOD)
    pattern = (pattern - pattern.mean()) / pattern.std()
    return pattern[np.arange(steps) % PERIOD]


def _times(hold: float, lag: tuple[float, float] | None, steps: int, rng) -> tuple[list, list]:
    """Steps on which a new phase begins, and those on which its signal flashes."""
    starts, flashes, t = [], [], 0
    while True:
        t += 1 + int(rng.geometric(1 / hold))
        flash = t - 1
        if lag is not None:
            flash = t
            t += max(1, round(float(np.exp(np.log(lag[0]) + lag[1] * rng.normal()))))
        if flash < steps:
            flashes.append(flash)
        if t >= steps:
            return starts, flashes
        starts.append(t)


def _channel(starts: list, shares: list[float], steps: int, rng: np.random.Generator) -> Channel:
    low, high = shares
    changes = np.zeros(steps, dtype=int)
    changes[starts] = 1
    leads = (np.cumsum(changes) + rng.integers(2)) % 2 == 1  # the sequence leads at step t
    share, sequence = np.where(leads, high, low), _sequence(steps + 1, rng)
    expected = np.sqrt(share) * sequence[:-1]
    x = expected + np.sqrt(1 - share) * rng.normal(size=steps)
    following = np.append(expected[1:], np.sqrt(share[-1]) * sequence[-1])
    needed = np.where(np.append(leads[1:], leads[-1]), LINEAR, MEAN)
    return Channel(x, following, needed)


def shift_channels(cfg: dict | None, steps: int, rng: np.random.Generator) -> dict[str, Channel]:
    """The three channels and the two signals, or nothing when `cfg` is null.

    hold         mean steps from one change to the next (for shift_later: to the next flash)
    shares       the sequence's share of the variance, when it is low and when it is high
    lag          mean steps from signal_later to its change (geometric mean)
    lag_spread   standard deviation of the log of that lag
    """
    if not cfg:
        return {}
    out, signals = {}, {}
    lags = (None, None, (cfg["lag"], cfg["lag_spread"]))
    for name, lag, stream in zip(SHIFTING, lags, rng.spawn(3), strict=True):
        starts, flashes = _times(cfg["hold"], lag, steps, stream)
        out[name] = _channel(starts, cfg["shares"], steps, stream)
        if name != "shift_free":
            x = np.zeros(steps)
            x[flashes] = 1
            rate = np.full(steps, 1 / cfg["hold"])
            signals[name.replace("shift", "signal")] = Channel(x, rate, np.full(steps, MEAN))
    return out | signals


def ideal_without_signal(
    x: np.ndarray, oracle: np.ndarray, needed: np.ndarray, cfg: dict
) -> np.ndarray:
    """The best prediction for someone who knows the sequence, both shares and how often they change,
    but gets no signal: they can only tell the phase from what the channel does (Bayes' rule). Row t
    predicts step t + 1. It shows how fast a change can be noticed at all."""
    low, high = cfg["shares"]
    sequence = oracle / np.sqrt(np.where(needed == LINEAR, high, low))  # of step t + 1
    out, leads = np.empty(len(x)), 0.5
    for t in range(len(x)):
        if t:
            odds = [
                p
                * np.exp(-((x[t] - np.sqrt(s) * sequence[t - 1]) ** 2) / (2 * (1 - s)))
                / np.sqrt(1 - s)
                for p, s in ((1 - leads, low), (leads, high))
            ]
            leads = odds[1] / sum(odds)
        leads += (1 - 2 * leads) / cfg["hold"]  # it may change before the next step
        out[t] = (np.sqrt(high) * leads + np.sqrt(low) * (1 - leads)) * sequence[t]
    return out
