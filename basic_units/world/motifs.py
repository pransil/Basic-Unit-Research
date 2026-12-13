"""The rules of the world, in one place.

`Rules.next_states(state)` lists every state that can follow `state`, with its probability. The
generator samples from that list and the oracle averages over it, so the two cannot disagree about
the rules. `Rules.render(state)` gives the noise-free channels: the retina, then the lamps.

Motif set and variant rules: docs/decisions/2026-12-12-motif-set.md.
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import numpy as np

IDLE, BLINK, KICK, PULSE, ONE_OFF = -1, 0, 1, 2, 3
MOTIF_NAMES = ("blink", "kick", "pulse", "one_off")  # indexed by the ids above
BLINK_LAMP, PULSE_LAMP, CONTEXT_LAMP = 0, 1, 2  # positions among the lamp channels


class State(NamedTuple):
    """Everything that decides what is seen now and what can come next."""

    cell: int
    direction: int  # of the ball's last move: -1 left, +1 right
    context: int = 0  # the context lamp: 0 off, 1 on
    motif: int = IDLE
    variant: int = -1
    step: int = -1  # position within the motif, from 0


class Rules:
    """The rules for one `world` config. A motif or the context lamp is off when its rate is null."""

    def __init__(self, cfg: dict):
        self.n_cells, self.speed = cfg["n_cells"], cfg["speed"]
        self.n_lamps, self.n_noise = cfg["n_lamps"], cfg["n_noise"]
        self.n_signal = self.n_cells + self.n_lamps
        motifs = cfg["motifs"]
        self.patterns = {BLINK: motifs["blink"]["patterns"], PULSE: motifs["pulse"]["patterns"]}
        self.one_off = motifs["one_off"]["pattern"]
        self.kick_cells, self.jumps = motifs["kick"]["cells"], motifs["kick"]["jumps"]
        self._check()

        cells = np.arange(self.n_cells)
        self._bumps = np.exp(-((cells[:, None] - cells) ** 2) / (2 * cfg["retina_sigma"] ** 2))
        # The undisturbed ball's cycle, from the left wall and back. Streams start on it.
        self.orbit = [State(*self._roll(0, -1))]
        while self.orbit[-1][:2] != (0, -1):
            self.orbit.append(State(*self._roll(*self.orbit[-1][:2])))
        self.p_start, self.p_flip = self._rates(motifs, cfg["context_hold"])
        # The step at which a motif's variants first differ: only the cue predicts it.
        self.split = {KICK: 1} | {
            m: next(i for i, pair in enumerate(zip(*ps, strict=False)) if pair[0] != pair[1])
            for m, ps in self.patterns.items()
        }

        self.next_states = cache(self._next_states)
        self.render = cache(self._render)

    def _check(self) -> None:
        if self.n_lamps < 3:
            raise ValueError(
                f"n_lamps must be at least 3 (blink, pulse, context), got {self.n_lamps}"
            )
        for motif, patterns in self.patterns.items():
            name = MOTIF_NAMES[motif]
            if len(patterns) != 2:
                raise ValueError(f"{name}: needs exactly two patterns, one per cue value")
            if patterns[0][0] != patterns[1][0]:
                raise ValueError(f"{name}: both variants must start the same, so the cue matters")
            if all(a == b for a, b in zip(*patterns, strict=False)):
                raise ValueError(
                    f"{name}: the two variants must differ before the shorter one ends"
                )
        if len(self.kick_cells) != 2 or len(self.jumps) != 2 or self.jumps[0] == self.jumps[1]:
            raise ValueError("kick: needs two cells and two jumps, and the jumps must differ")
        for cell, jump in zip(self.kick_cells, self.jumps, strict=True):
            reach = self.speed + jump
            if not reach <= cell < self.n_cells - reach:
                raise ValueError(f"kick: from cell {cell}, a jump of {jump} leaves the track")
        if min(self.one_off[0]) <= 0:
            raise ValueError("one_off: must open with both lamps lit, which no other motif does")

    def _rates(self, motifs: dict, hold: float | None) -> tuple[dict, float]:
        """Chance per allowed idle step that each motif starts, and that the context lamp flips.

        A motif can only start on an idle step, and a kick only where the ball is in a kick cell, so
        1/mean_gap is divided by the share of steps that qualify. Kicks disturb the ball's cycle a
        little, so the kick's own gap comes out about 2% off at the default settings."""
        length = {m: np.mean([len(p) for p in ps]) for m, ps in self.patterns.items()} | {KICK: 2}
        gaps = {m: motifs[MOTIF_NAMES[m]]["mean_gap"] for m in (BLINK, KICK, PULSE)}
        idle = 1 - sum(length[m] / gap for m, gap in gaps.items() if gap is not None)
        if idle <= 0:
            raise ValueError(f"mean_gap: motifs would fill the whole stream, got {gaps}")
        allowed = dict.fromkeys(gaps, 1.0)
        allowed[KICK] = np.mean([s.cell in self.kick_cells for s in self.orbit])
        p_start = {
            m: 0.0 if gap is None else float(1 / (gap * idle * allowed[m]))
            for m, gap in gaps.items()
            if gap is None or allowed[m] > 0
        }
        p_flip = 0.0 if hold is None else float(1 / (hold * idle))
        if len(p_start) < len(gaps):
            raise ValueError("kick: the ball never visits the kick cells at this speed")
        if sum(p_start.values()) + p_flip > 1:
            raise ValueError(f"mean_gap: too short for the steps available, got {gaps}")
        return p_start, p_flip

    def _roll(self, cell: int, direction: int) -> tuple[int, int]:
        """One step of layer 0: constant speed, bouncing off both walls."""
        cell += direction * self.speed
        last = self.n_cells - 1
        if cell < 0:
            return -cell, 1
        if cell > last:
            return 2 * last - cell, -1
        return cell, direction

    def _length(self, state: State) -> int:
        if state.motif == KICK:
            return 2
        if state.motif == ONE_OFF:
            return len(self.one_off)
        return len(self.patterns[state.motif][state.variant])

    def _next_states(self, state: State) -> tuple[tuple[float, State], ...]:
        """Every possible next state with its probability."""
        if state.motif == KICK and state.step == 0:  # the jump, in the direction of the reversal
            cell = state.cell + state.direction * self.jumps[state.variant]
            return ((1.0, state._replace(cell=cell, step=1)),)
        rolled = self.roll_on(state)
        if state.motif != IDLE:
            if state.step + 1 < self._length(state):
                rolled = rolled._replace(
                    motif=state.motif, variant=state.variant, step=state.step + 1
                )
            return ((1.0, rolled),)

        out = [
            (self.p_start[BLINK], rolled._replace(motif=BLINK, variant=state.context, step=0)),
            (self.p_start[PULSE], rolled._replace(motif=PULSE, variant=int(state.direction > 0), step=0)),
            (self.p_flip, rolled._replace(context=1 - state.context)),
        ]  # fmt: skip
        if state.cell in self.kick_cells:
            back = state.cell - state.direction * self.speed
            variant = self.kick_cells.index(state.cell)
            kicked = State(back, -state.direction, state.context, KICK, variant, 0)
            out.append((self.p_start[KICK], kicked))
        out.append((1 - sum(p for p, _ in out), rolled))
        return tuple((p, s) for p, s in out if p > 0)

    def roll_on(self, state: State) -> State:
        """What would follow if there were no motifs: the ball rolls, the context lamp holds."""
        return State(*self._roll(state.cell, state.direction), state.context)

    def start_one_off(self, state: State) -> State:
        """The one-off's first step. Its time is drawn by the generator, so it is not in
        `next_states`: nothing in the past gives it away, and the oracle is surprised by it too."""
        return self.roll_on(state)._replace(motif=ONE_OFF, variant=0, step=0)

    def _render(self, state: State) -> np.ndarray:
        out = np.zeros(self.n_signal)
        out[: self.n_cells] = self._bumps[state.cell]
        lamps = out[self.n_cells :]
        lamps[CONTEXT_LAMP] = state.context
        if state.motif == BLINK:
            lamps[BLINK_LAMP] = self.patterns[BLINK][state.variant][state.step]
        elif state.motif == PULSE:
            lamps[PULSE_LAMP] = self.patterns[PULSE][state.variant][state.step]
        elif state.motif == ONE_OFF:
            lamps[[BLINK_LAMP, PULSE_LAMP]] = self.one_off[state.step]
        return out
