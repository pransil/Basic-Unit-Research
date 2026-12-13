"""The oracle: the best possible next-step prediction for someone who knows the rules (SPEC §3.4)."""

from __future__ import annotations

import numpy as np

from basic_units.world.motifs import Rules, State


def expected_next(rules: Rules, state: State) -> np.ndarray:
    """The mean of the next observation given the current state, for all channels (noise is 0).

    The mean is what minimises squared error. The state is fair to use: the direction shows in the
    last two observations, and a motif's variant follows from a cue that was visible at its start.
    """
    out = np.zeros(rules.n_signal + rules.n_noise)
    for p, following in rules.next_states(state):
        out[: rules.n_signal] += p * rules.render(following)
    return out
