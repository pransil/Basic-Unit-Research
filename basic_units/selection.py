"""Units placed on channels by utility, not by hand: rare trials, as evolution would.

Every unit kind may serve every group of channels (a sensor: the retina, a lamp, a flash channel).
A run starts with what it inherited (by the group's own name if the record has a line for it, else
by its kind), and nothing else. Now and
then (`every` steps, the first after `warmup`) it holds a trial of `window` steps: every placement
not yet made runs beside the router without being heard, and every placement made is weighed for
what it adds. On the second half of the window:

gain   of a candidate: how much of the channel's variance it removes when added to the router's
       prediction by least squares, beyond what rescaling that prediction alone does; fitted on
       all blocks of steps but one and scored on that one, for each block in turn
loss   of a placed unit: how much worse the router's prediction is without it, the others' weights
       scaled up to fill its place

Placed units whose loss falls below half of `min_gain` (the price of a placement: running a unit
costs something) are dropped. Then, group by group, candidates join one at a time, the one that
adds most to the router's prediction and to those already chosen first, while its gain beats
`min_gain` plus its price (`price` per COST_UNIT of the unit's `cost`, so utility is what it
removes less what it costs) and twice its standard error over the blocks: chance alone rarely places a unit, and
two units that know the same thing are not both placed. One variant per unit and group: a lookup table on a group may read it as levels or as the
brightest channel (`cell`). The decisions and the numbers behind them are kept in `history`, for
the record (registry.py), which the next generation inherits from.

A group of flash channels may see too few events in one window for its gains to be sure (an effect
that comes every 100 steps gives 30 in 3,000). With `events` set, such a group's trial stays open
past the window, its candidates still in shadow, until it has seen `events` steps with a flash in
its scored part, or until `longest` steps after the trial began; every other group is decided when
the window ends. experiments/2026-12-15-events-and-inheritance.md.

Kinds of channel come from the channel's own statistics over the warm-up (`channel_kinds`), and a
group takes the kind of most of its channels. Kinds name what is inherited, and two units need one
to know what to read: the decay bank is fed by the flash channels, and the pairer watches them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

KINDS = ("flash", "level", "continuous")
BLOCK = 125  # steps per block: a fit on all other blocks is scored on each
COST_UNIT = 1e5  # `price` is per this much of a unit's `cost` (about multiply-adds per step)


def channel_kinds(history: np.ndarray) -> list[str]:
    """flash        0 or 1 on nearly every step, on in short bursts, off most of the time
    level        holds the same value on most steps
    continuous   anything else"""
    out = []
    for x in np.asarray(history, float).T:
        binary = np.isin(x, (0.0, 1.0)).mean() >= 0.99
        ones = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], x > 0.5, [0]]))))[::2]
        if binary and x.mean() <= 0.5 and len(ones) and np.median(ones) <= 3:
            out.append("flash")
        elif (np.abs(np.diff(x)) <= 1e-6 * (x.std() + 1e-12)).mean() >= 0.8:
            out.append("level")
        else:
            out.append("continuous")
    return out


def group_kind(kinds: list[str]) -> str:
    """The kind of most channels (the first such in KINDS on a tie), and "array" from 4 channels on."""
    kind = max(KINDS, key=lambda k: (kinds.count(k), -KINDS.index(k)))
    return f"{kind} array" if len(kinds) >= 4 else kind


class Joint:
    """What K candidates add to the router's prediction, per channel of a group.

    Steps are cut into blocks of BLOCK. y is fitted by least squares on (1, mix, some candidates)
    on all blocks but one, and scored on that one, for every block in turn. `gain(chosen, j)` is,
    per block, the fall in that held-out squared error when candidate j joins `chosen`, in units of
    the channel's variance, averaged over channels. So a candidate that knows nothing gains nothing
    on average, however the router's prediction is off, and the spread over blocks says how far
    chance alone goes. One that knows only what a chosen one knows gains nothing either."""

    def __init__(self, n_channels: int, k: int, blocks: int = 64):
        m = k + 2
        self.n, self.k = 0, k
        self._xx = np.zeros((blocks, n_channels, m, m))
        self._xy = np.zeros((blocks, n_channels, m))
        self._yy = np.zeros((blocks, n_channels))
        self._y = np.zeros((2, n_channels))  # sum y, y^2

    def add(self, y, mix, candidates) -> None:
        y = np.atleast_1d(np.asarray(y, float))
        cols = [np.ones_like(y), np.broadcast_to(mix, y.shape)]
        cols += [np.broadcast_to(c, y.shape) for c in candidates]
        x = np.stack(cols, -1)
        b = (self.n // BLOCK) % len(self._xx)
        self._xx[b] += x[:, :, None] * x[:, None, :]
        self._xy[b] += x * y[:, None]
        self._yy[b] += y * y
        self._y += (y, y * y)
        self.n += 1

    def _used(self) -> np.ndarray:
        return np.flatnonzero(self._xx[:, :, 0, 0].sum(1) > 0)

    def _var(self) -> np.ndarray:
        n = max(self.n, 1)
        return np.maximum(self._y[1] / n - (self._y[0] / n) ** 2, 1e-12)

    def _held_out(self, cols: list[int]) -> np.ndarray:
        """Block by channel: squared error on each block of the fit on all the others."""
        used = self._used()
        xx_all, xy_all = self._xx[used].sum(0), self._xy[used].sum(0)
        out = np.zeros((len(used), self._xx.shape[1]))
        for i, b in enumerate(used):
            xx = (xx_all - self._xx[b])[:, cols][:, :, cols]
            xy = (xy_all - self._xy[b])[:, cols]
            beta = np.linalg.solve(xx + 1e-9 * np.eye(len(cols)), xy[..., None])[..., 0]
            sxx, sxy = self._xx[b][:, cols][:, :, cols], self._xy[b][:, cols]
            out[i] = (
                self._yy[b] - 2 * (beta * sxy).sum(-1) + np.einsum("ci,cij,cj->c", beta, sxx, beta)
            )
        return out

    def gain(self, chosen: list[int], j: int) -> np.ndarray:
        """Per block, the fall in held-out error when candidate j joins, per step, in units of the
        channel's variance, averaged over channels."""
        base = [0, 1, *(2 + c for c in chosen)]
        fall = self._held_out(base) - self._held_out([*base, 2 + j])
        steps = max(self.n, 1) / max(len(self._used()), 1)
        return (fall / steps / self._var()).mean(1)

    def forward(
        self,
        min_gain: float,
        exclusive: list | None = None,
        sure: float = 2.0,
        prices: list[float] | None = None,
    ) -> list[tuple[int, float]]:
        """Candidates in the order they join, each while its mean gain less its price beats
        `min_gain`, and the gain beats `sure` standard errors of its mean over the blocks.
        Candidates with the same `exclusive` label never join together."""
        chosen: list[int] = []
        out = []
        while True:
            scored = []
            for j in range(self.k):
                if j in chosen or (
                    exclusive is not None and any(exclusive[j] == exclusive[c] for c in chosen)
                ):
                    continue
                g = self.gain(chosen, j)
                error = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.inf
                price = 0.0 if prices is None else prices[j]
                if g.mean() - price > min_gain and g.mean() > sure * error:
                    scored.append((float(g.mean() - price), j))
            if not scored:
                return out
            best, j = max(scored)
            chosen.append(j)
            out.append((j, best))


class Utility:
    """One candidate, or the loss from taking a placed unit away, per channel (arrays) or for one
    channel (scalars), in units of the channel's variance."""

    def __init__(self):
        self._joint: Joint | None = None
        self.n = 0
        self._y = [0.0, 0.0]
        self._removal = [0.0, 0.0]  # sum (y - without)^2, (y - mix)^2

    def add(self, y, mix, candidate) -> None:
        y = np.atleast_1d(np.asarray(y, float))
        if self._joint is None:
            self._joint = Joint(len(y), 1)
        self._joint.add(y, mix, [candidate])

    def gain(self):
        return float(self._joint.gain([], 0).mean())

    def add_removal(self, y, mix, mix_without) -> None:
        y = np.asarray(y, float)
        self.n += 1
        self._y[0] = self._y[0] + y
        self._y[1] = self._y[1] + y * y
        self._removal[0] = self._removal[0] + (y - mix_without) ** 2
        self._removal[1] = self._removal[1] + (y - mix) ** 2

    def loss(self):
        n = max(self.n, 1)
        var = np.maximum(self._y[1] / n - (self._y[0] / n) ** 2, 1e-12)
        return (self._removal[0] - self._removal[1]) / n / var


class GroupTool:
    """One unit kind, with a place on every group of channels it may serve. A tool of the router
    (it predicts every channel, `covers` what is placed). Sub-units are made when first needed.

    groups    name -> channels
    variants  group -> the variants that may serve it
    make      (group, variant) -> a unit for that group's channels, fed only those
    shared    instead of `make`: one unit for all groups at once, fed the whole observation, with
              its prediction rows in the order of `pick(groups)`; made when first needed by
              `shared(groups)` (so after `prepare` may have narrowed the groups)"""

    def __init__(
        self,
        name: str,
        n_obs: int,
        groups: dict[str, list[int]],
        variants: dict[str, list[str]],
        make: Callable | None = None,
        shared: Callable | None = None,
        prepare: Callable | None = None,
    ):
        self.name, self.n_obs, self.groups, self.variants = (
            name,
            n_obs,
            dict(groups),
            dict(variants),
        )
        self._make, self._shared, self._prepare = make, shared, prepare
        self.units: dict[tuple[str, str], object] = {}
        self._one = None  # the shared unit
        self.placed: dict[str, str] = {}
        self.trial: list[tuple[str, str]] = []
        self.trial_parts: dict[tuple[str, str], np.ndarray] = {}
        self.covers = np.zeros(n_obs, dtype=bool)
        self.var = np.full(n_obs, np.inf)
        self.cost = 0

    def prepare(self, kinds: dict[str, str], flash: list[int]) -> None:
        """Told the kind of every group and the flash channels, once, after the warm-up."""
        if self._prepare is not None:
            self.groups, self.variants = self._prepare(self.groups, self.variants, kinds, flash)

    def candidates(self) -> list[tuple[str, str]]:
        return [
            (g, v) for g in self.groups for v in self.variants.get(g, []) if self.placed.get(g) != v
        ]

    def place(self, group: str, variant: str) -> None:
        self.placed[group] = variant
        self._update()

    def drop(self, group: str) -> None:
        self.placed.pop(group, None)
        self._update()

    def _update(self) -> None:
        self.covers[:] = False
        for g in self.placed:
            self.covers[self.groups[g]] = True

    def start_trial(self, which: list[tuple[str, str]]) -> None:
        self.trial = list(which)

    def end_trial(self, keep: list[tuple[str, str]] = ()) -> None:
        """The trial is over, except for the candidates in `keep`, which go on in shadow."""
        keep = [w for w in keep if w in self.trial]
        self.trial = keep
        self.trial_parts = {w: p for w, p in self.trial_parts.items() if w in keep}

    def _unit(self, group: str, variant: str):
        if (group, variant) not in self.units:
            self.units[(group, variant)] = self._make(group, variant)
        return self.units[(group, variant)]

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        obs = np.asarray(obs, float)
        mean = np.zeros(len(obs))
        wanted = [*self.placed.items(), *self.trial]
        if not wanted:
            return mean
        if self._shared is not None:
            if self._one is None:
                self._one = self._shared(self.groups)
                self.cost = getattr(self._one, "cost", 0)
            p = self._one.step(obs)
            rows = {}
            at = 0
            for g, cs in self.groups.items():
                rows[g] = (slice(at, at + len(cs)), cs)
                at += len(cs)
            for g, v in wanted:
                r, cs = rows[g]
                self._put(mean, g, v, cs, p.mean[r], p.var[r])
            return mean
        for g, v in wanted:
            cs = self.groups[g]
            p = self._unit(g, v).step(obs[cs])
            self._put(mean, g, v, cs, p.mean, p.var)
        self.cost = sum(
            getattr(u, "cost", 0) for (g, v), u in self.units.items() if self.placed.get(g) == v
        )
        return mean

    def unit_cost(self, group: str, variant: str) -> float:
        """What running this placement costs per step. A shared unit's cost is split over its
        channels."""
        if self._shared is not None:
            if self._one is None:
                return 0.0
            total = sum(len(cs) for cs in self.groups.values())
            return getattr(self._one, "cost", 0) * len(self.groups[group]) / max(total, 1)
        unit = self.units.get((group, variant))
        return float(getattr(unit, "cost", 0)) if unit is not None else 0.0

    def _put(self, mean, g, v, cs, m, var) -> None:
        if self.placed.get(g) == v:
            mean[cs], self.var[cs] = m, var
        else:
            self.trial_parts[(g, v)] = np.array(m, float)


class Selector:
    """Places the GroupTools among `levels.levels` by utility (see the module notes).

    start   inherited: group name or group kind -> ["unit/variant", ...], placed at once after the
            warm-up on that group (its own line, if it has one) or on every group of that kind
            that has none, and weighed at the next trial like everything else"""

    def __init__(
        self,
        levels,
        groups: dict[str, list[int]],
        warmup: int,
        every: int,
        window: int,
        min_gain: float,
        price: float = 0.0,
        start: dict[str, list[str]] | None = None,
        events: int = 0,
        longest: int | None = None,
    ):
        if window > every:
            raise ValueError(
                "select: a trial (window) cannot be longer than the time between trials"
            )
        longest = window if longest is None else longest
        if not window <= longest < every:
            raise ValueError("select: a kept trial (longest) must end before the next begins")
        self.levels, self.groups = levels, {g: list(cs) for g, cs in groups.items() if len(cs)}
        self.warmup, self.every, self.window, self.min_gain = warmup, every, window, min_gain
        self.price, self.events, self.longest = price, events, longest
        self.start = start or {}
        self.tools = {k: v for k, v in enumerate(levels.levels) if isinstance(v, GroupTool)}
        self.t, self.kinds, self.history = 0, {}, []
        self._seen: list[np.ndarray] = []
        self._joint: dict[str, Joint] = {}
        self._cands: dict[str, list[tuple[int, str]]] = {}
        self._losses: dict[tuple, Utility] = {}
        self._seen_events: dict[str, int] = {}
        self._kept: set[str] = set()  # flash groups whose trial goes on past the window

    # ------------------------------------------------------------ schedule

    def _in_trial(self) -> int | None:
        """Steps since the current trial began, or None."""
        if self.t < self.warmup:
            return None
        since = (self.t - self.warmup) % self.every
        return since if since < self.window else None

    def observe(self, obs: np.ndarray) -> None:
        """Step t has come in: the target of the levels' last prediction. Called before the levels
        predict again, so a change of places counts from this step on."""
        obs = np.asarray(obs, float)
        since = self._in_trial()
        if (since is not None and since >= self.window // 2 and since > 0) or self._kept:
            self._score(obs)
        if self.t < self.warmup:
            self._seen.append(obs)
        self.t += 1
        if self.t == self.warmup:
            self._wake()
        if self.t >= self.warmup:
            phase = (self.t - self.warmup) % self.every
            if self.t > self.warmup and phase == self.window % self.every:
                self._end()
            if self._kept:
                self._settle(phase)
            if phase == 0:
                self._begin()

    def _wake(self) -> None:
        kinds = channel_kinds(np.array(self._seen))
        self._seen = []
        self.kinds = {g: group_kind([kinds[c] for c in cs]) for g, cs in self.groups.items()}
        flash = [c for c, k in enumerate(kinds) if k == "flash"]
        for tool in self.tools.values():
            tool.prepare(self.kinds, flash)
        for k, tool in self.tools.items():
            for g in tool.groups:
                line = self.start[g] if g in self.start else self.start.get(self.kinds.get(g), [])
                for spec in line:
                    name, _, variant = spec.partition("/")
                    if name == tool.name and variant in tool.variants.get(g, []):
                        self._place(k, g, variant)

    def _begin(self) -> None:
        self._joint, self._cands, self._losses = {}, {}, {}
        self._seen_events, self._kept = {}, set()
        for k, tool in self.tools.items():
            tool.start_trial(tool.candidates())
            for g, v in tool.candidates():
                self._cands.setdefault(g, []).append((k, v))
            for g, v in tool.placed.items():
                self._losses[(k, g, v)] = Utility()
        for g, cands in self._cands.items():
            self._joint[g] = Joint(len(self.groups[g]), len(cands))

    # ------------------------------------------------------------ scoring

    def _score(self, y: np.ndarray) -> None:
        lv = self.levels
        mix = getattr(lv, "last", None)
        if mix is None:
            return
        for g in self._cands:
            if self.kinds.get(g, "").startswith("flash"):
                on = bool((y[self.groups[g]] > 0.5).any())
                self._seen_events[g] = self._seen_events.get(g, 0) + on
        for g, cands in self._cands.items():
            parts = [self.tools[k].trial_parts.get((g, v)) for k, v in cands]
            if all(p is not None for p in parts):
                cs = self.groups[g]
                self._joint[g].add(y[cs], mix[cs], parts)
        for (k, g, _), u in self._losses.items():
            cs = self.groups[g]
            w, p = lv.weights[:, cs], lv.parts[:, cs]
            others = np.delete(w, k, 0)
            total = others.sum(0)
            usable = np.delete(lv.cover[:, cs], k, 0).astype(float)
            others = np.where(total > 1e-6, others, usable)
            without = (others * np.delete(p, k, 0)).sum(0) / np.maximum(others.sum(0), 1e-12)
            u.add_removal(y[cs], mix[cs], without)

    # ------------------------------------------------------------ deciding

    def _end(self) -> None:
        """The window is over: decide every group, except flash groups that have seen fewer than
        `events` events, whose candidates go on in shadow (`_settle`)."""
        kept = {
            g
            for g in self._cands
            if self.events
            and self.kinds.get(g, "").startswith("flash")
            and self._seen_events.get(g, 0) < self.events
        }
        self._decide((set(self._cands) | {g for _, g, _ in self._losses}) - kept)
        self._kept = kept
        if not kept:
            self._joint, self._cands, self._losses = {}, {}, {}

    def _settle(self, phase: int) -> None:
        """Decide each kept group once it has seen enough events, or at `longest`."""
        done = {
            g
            for g in self._kept
            if self._seen_events.get(g, 0) >= self.events or phase >= self.longest
        }
        if done:
            self._decide(done)
            self._kept -= done
        if not self._kept:
            self._joint, self._cands, self._losses = {}, {}, {}

    def _decide(self, groups: set[str]) -> None:
        name = lambda k: self.tools[k].name  # noqa: E731
        mine = {key: u for key, u in self._losses.items() if key[1] in groups}
        losses = {(name(k), g, v): float(np.mean(u.loss())) for (k, g, v), u in mine.items()}
        gains, decisions = {}, []
        for (k, g, v), loss in losses.items():  # what no longer pays its way goes first
            if loss < self.min_gain / 2:
                self._drop(self._index(k), g)
                decisions.append(
                    {"what": "drop", "tool": k, "group": g, "variant": v, "loss": loss}
                )
        for g, cands in [(g, c) for g, c in self._cands.items() if g in groups]:
            joint = self._joint[g]
            if len(joint._used()) < 4:
                continue
            for j, (k, v) in enumerate(cands):  # alone, for the record
                gains[(name(k), g, v)] = float(joint.gain([], j).mean())
            prices = [self.price * self.tools[k].unit_cost(g, v) / COST_UNIT for k, v in cands]
            chosen = joint.forward(self.min_gain, exclusive=[k for k, _ in cands], prices=prices)
            for j, gain in chosen:
                k, v = cands[j]
                now = self.tools[k].placed.get(g)
                kept = losses.get((name(k), g, now), 0.0) if now else 0.0
                if now and gain <= kept:
                    continue
                self._place(k, g, v)
                decisions.append(
                    {"what": "place", "tool": name(k), "group": g, "variant": v, "gain": gain}
                    | ({"replaces": now, "kept": kept} if now else {})
                )
        for tool in self.tools.values():
            tool.end_trial(keep=[(g, v) for g, v in tool.trial if g not in groups])
        for g in groups:
            self._cands.pop(g, None)
            self._joint.pop(g, None)
        self._losses = {key: u for key, u in self._losses.items() if key[1] not in groups}
        self.history.append(
            {"step": self.t, "gains": gains, "losses": losses, "decisions": decisions}
        )

    def _index(self, name: str) -> int:
        return next(k for k, t in self.tools.items() if t.name == name)

    def _place(self, k: int, g: str, variant: str) -> None:
        tool = self.tools[k]
        before = tool.covers.copy()
        tool.place(g, variant)
        self.levels.set_cover(k, tool.covers, before)

    def _drop(self, k: int, g: str) -> None:
        tool = self.tools[k]
        before = tool.covers.copy()
        tool.drop(g)
        self.levels.set_cover(k, tool.covers, before)

    def placements(self) -> dict[str, dict[str, str]]:
        """Tool -> group -> variant, as it stands."""
        return {t.name: dict(t.placed) for t in self.tools.values()}
