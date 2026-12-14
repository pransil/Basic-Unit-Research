"""Finds flashes that announce a change of tool, and learns how long after them it comes.

Every channel that flashes now and then may be a herald for every channel whose tools take turns.
For each pair, and for each tool that is being left, it keeps the mean and the spread of the log of
the lag, and how often the flash was followed by nothing. While a flash is pending, a change can
have two causes: the flash, or chance, at the rate of the changes that no flash explains. The
question is whether that makes the changes less surprising than chance alone. The evidence is added
up over the changes, and a herald is trusted once it passes a threshold. So no pair is given, and a
flash that means nothing earns nothing.
"""

from __future__ import annotations

from collections import deque

import numpy as np

LOOK_BACK = 64  # steps within which the true moment of a change is looked for
MEMORY = 20  # changes over which lags are averaged, so that early mistakes fade
NEVER = -(10**9)


class Heralds:
    """proof   evidence, in nats, that a flash needs before it is trusted
    loud    a channel flashes when it is this many times its usual spread away from its mean"""

    def __init__(self, n_tools: int, n_obs: int, proof: float, loud: float):
        self.proof, self.loud, self.t = proof, loud, 0
        pairs = (n_obs, n_tools, n_obs)  # herald, tool that is left, channel that changes
        self._mean, self._var, self._seen = np.zeros(n_obs), np.ones(n_obs), 0
        self._was_loud = np.zeros(n_obs, dtype=bool)
        self._flash = np.full((n_obs, n_obs), NEVER)  # herald, channel: last flash not yet used up
        self._main = np.full(n_obs, -1)  # tool in charge of every channel
        self._since = np.zeros(n_obs, dtype=int)  # when it took over
        self._fits: deque[np.ndarray] = deque(maxlen=LOOK_BACK)
        self._hits, self._misses = np.zeros(pairs), np.zeros(pairs)
        self._log, self._spread = np.zeros(pairs), np.zeros(pairs)  # mean, squared deviations
        self._bare = np.zeros(pairs)  # changes that the flash does not explain
        self._left, self._time = np.zeros((n_tools, n_obs)), np.zeros((n_tools, n_obs))
        self._proof = np.zeros(pairs)
        self._all = np.arange(n_obs)

    # ------------------------------------------------------------ what has been learned

    def trusted(self, tool: int, channel: int) -> int | None:
        """The herald of changes away from `tool` on `channel`, if there is one."""
        best = int(self._proof[:, tool, channel].argmax())
        return best if self._proof[best, tool, channel] > self.proof else None

    def lag(self, herald: int, tool: int, channel: int) -> float:
        return float(np.exp(self._log[herald, tool, channel]))

    def _law(self, at) -> tuple:
        """Mean and spread of the log lag, and the chance that a flash is followed by nothing. The
        spread starts at 0.5, a first guess that fades fast."""
        hits, misses = self._hits[at], self._misses[at]
        n = np.maximum(hits, 1)
        spread = np.sqrt((self._spread[at] + 0.25 / n) / n)
        return self._log[at], np.maximum(spread, 0.02), (misses + 0.5) / (hits + misses + 1)

    @staticmethod
    def _before(lag, mean, spread):
        """Chance that the change comes less than `lag` steps after the flash. A logistic curve in the
        log of the lag: close to a normal one, with wider tails."""
        z = (np.log(np.maximum(lag, 1e-9)) - mean) / spread
        return 1 / (1 + np.exp(-np.clip(z * np.pi / np.sqrt(3), -50, 50)))

    def _none_yet(self, waited, law):
        """Chance that nothing has happened `waited` steps after the flash."""
        mean, spread, nothing = law
        return nothing + (1 - nothing) * (1 - self._before(waited + 0.5, mean, spread))

    def _rate(self, tool, channel):
        """Changes per step. One change per 200 steps to start with."""
        return (self._left[tool, channel] + 0.5) / (self._time[tool, channel] + 100)

    def _by_chance(self, at):
        """The same for the changes that the flash does not explain."""
        return (self._bare[at] + 0.5) / (self._time[at[1], at[2]] + 100)

    # ------------------------------------------------------------ use

    def leaves(self, usual: np.ndarray) -> np.ndarray:
        """Chance, per tool and channel, that it stops being the right one at the next step. `usual`
        where there is no trusted herald."""
        best = self._proof.argmax(0)  # tool, channel
        tools, channels = np.nonzero(np.take_along_axis(self._proof, best[None], 0)[0] > self.proof)
        if not len(tools):
            return usual
        at = (best[tools, channels], tools, channels)
        waited = self.t - self._flash[at[0], channels]  # steps since the flash, without a change
        law = self._law(at)
        left = self._none_yet(waited, law)
        chance = self._by_chance(at)
        due = 1 - (1 - chance) * self._none_yet(waited + 1, law) / np.maximum(left, 1e-12)
        out = usual.copy()
        pending = self._flash[at[0], channels] > NEVER
        out[tools, channels] = np.clip(np.where(pending, due, chance), 1e-5, 0.95)
        return out

    # ------------------------------------------------------------ learning

    def observe(self, obs: np.ndarray, trust: np.ndarray, fits: np.ndarray) -> None:
        """Step t has come in: what was seen, the trust after it, and how well each tool fitted."""
        self.t += 1
        self._fits.append(fits)
        if (self._main < 0).any():
            self._main = trust.argmax(0)
        for c in np.flatnonzero(trust[self._main, self._all] < 0.2):
            self._change(c, int(trust[:, c].argmax()))
        self._time[self._main, self._all] += 1
        for j in np.flatnonzero(self._flashes(obs)):
            self._count_misses(j)
            self._flash[j] = self.t

    def _flashes(self, obs: np.ndarray) -> np.ndarray:
        away = obs - self._mean
        loud = (np.abs(away) > self.loud * np.sqrt(self._var) + 1e-6) & (self._seen >= 100)
        self._seen += 1
        rate = max(1 / self._seen, 0.002)
        self._mean += rate * away
        self._var += rate * (away**2 - self._var)
        starts, self._was_loud = loud & ~self._was_loud, loud
        return starts

    def _count_misses(self, j: int) -> None:
        """Herald j flashes again before anything happened: its last flash announced nothing."""
        cs = np.flatnonzero(self._flash[j] > NEVER)
        at = (j, self._main[cs], cs)
        waited = self.t - self._flash[j, cs]
        saved = waited * (self._rate(self._main[cs], cs) - self._by_chance(at))
        self._proof[at] += np.where(
            self._hits[at] > 0, np.log(self._none_yet(waited, self._law(at))) + saved, 0
        )
        self._misses[at] += 1

    def _change(self, c: int, new: int) -> None:
        """Another tool has taken over channel c. Find out since when, and learn the lags."""
        old, n = self._main[c], min(len(self._fits), self.t - self._since[c])
        better = np.array([f[new, c] - f[old, c] for f in list(self._fits)[-n:]])
        since = self.t - n + 1 + int(np.cumsum(better[::-1])[::-1].argmax())  # first step of `new`
        lag = since - self._flash[:, c]
        known = (self._flash[:, c] > NEVER) & (lag > -3)  # a change may seem to come a bit early
        lag = np.maximum(lag, 1)
        j, at = np.flatnonzero(known), (np.flatnonzero(known), old, c)
        rate = self._rate(old, c)

        lag, law, chance = lag[j], self._law(at), self._by_chance(at)
        left = self._none_yet(lag - 1, law)
        came = left - self._none_yet(lag, law)  # because of the flash
        explained = np.log(came + left * chance) - chance * lag
        surprise = np.log(rate) - rate * lag
        self._proof[at] += np.where(self._hits[at] > 0, explained - surprise, 0)
        none = (np.flatnonzero(~known), old, c)
        self._proof[none] += np.log(self._by_chance(none)) - np.log(rate)
        self._proof[:, old, c] = np.maximum(self._proof[:, old, c], -self.proof)  # may recover

        self._bare[none] += 1
        # a change may also have come by chance, not by this flash: then the lag says little
        mine = np.where(self._hits[at] < 3, 1.0, came / (came + left * chance))
        self._bare[at] += 1 - mine
        fade = 1 - mine / MEMORY
        self._hits[at] = self._hits[at] * fade + mine
        self._misses[at] = self._misses[at] * fade + 1 - mine
        self._spread[at] *= fade
        away = np.log(lag) - self._log[at]
        self._log[at] += mine * away / self._hits[at]
        self._spread[at] += mine * away * (np.log(lag) - self._log[at])
        self._left[old, c] += 1
        used = self._flash[:, c] <= since + 2
        self._flash[used, c] = NEVER
        self._main[c], self._since[c] = new, since
