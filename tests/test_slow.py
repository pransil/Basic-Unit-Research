"""The slow unit: a leaky-integrator RNN trained online by truncated backprop through time."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn.functional import mse_loss

from basic_units.units.slow import LeakyCell, SlowUnit
from basic_units.utils.repro import seed_everything

DEFAULTS = {
    "hidden": 8,
    "dt": 1.0,
    "tau_init": [1.5, 4.0],
    "learn_tau": True,
    "lr": 0.01,
    "window": 3,
    "every": 1,
    "clip": 1.0,
    "whiten": False,
}


def unit(n_obs=2, **changes):
    seed_everything(0)
    return SlowUnit(n_obs, **{**DEFAULTS, **changes})


# ---------------------------------------------------------------- the cell


def test_cell_follows_the_euler_step():
    cell = LeakyCell(2, 3, dt=0.5, tau_init=[2.0, 5.0], learn_tau=True)
    x, o = torch.randn(3), torch.randn(2)
    drive = -x + cell.W @ torch.tanh(x) + cell.U @ o + cell.b
    assert torch.allclose(cell(x, o), x + (0.5 / cell.tau()) * drive)


def test_tau_equal_to_dt_is_a_plain_rnn_step():
    cell = LeakyCell(2, 3, dt=1.0, tau_init=[1.0, 1.0], learn_tau=False)
    x, o = torch.randn(3), torch.randn(2)
    assert torch.allclose(cell(x, o), cell.W @ torch.tanh(x) + cell.U @ o + cell.b)


def test_large_tau_holds_its_state():
    cell = LeakyCell(2, 3, dt=1.0, tau_init=[1e6, 1e6], learn_tau=False)
    x = torch.randn(3)
    assert torch.allclose(cell(x, torch.randn(2)), x, atol=1e-4)


def test_tau_starts_inside_the_configured_range():
    tau = LeakyCell(2, 200, dt=1.0, tau_init=[1.5, 20.0], learn_tau=True).tau()
    assert 1.5 <= tau.min() < 2.5 and 12 < tau.max() <= 20.001


@pytest.mark.parametrize("push", [-50.0, 50.0])
def test_learned_tau_stays_above_dt_however_hard_it_is_pushed(push):
    cell = LeakyCell(2, 3, dt=1.0, tau_init=[1.5, 4.0], learn_tau=True)
    with torch.no_grad():
        cell.rho += push
    assert (cell.tau() > 1.0).all() and torch.isfinite(cell.tau()).all()


def test_learned_tau_must_start_above_dt():
    with pytest.raises(ValueError, match="tau"):
        LeakyCell(2, 3, dt=1.0, tau_init=[1.0, 4.0], learn_tau=True)


# ---------------------------------------------------------------- online learning


def test_first_update_is_the_gradient_of_the_first_error():
    """After two observations the unit has made one prediction and can learn from it, no more."""
    u = unit()
    before = {k: v.detach().clone() for k, v in u.named_parameters()}
    first, second = np.float32([1, 0]), np.float32([0, 1])
    u.step(first)
    assert all(torch.equal(before[k], v) for k, v in u.named_parameters())  # nothing to learn yet
    loss = mse_loss(
        u.readout(torch.tanh(u.cell(torch.zeros(8), torch.tensor(first)))), torch.tensor(second)
    )
    u.step(second)
    assert u.stats()["loss/slow"] == pytest.approx(loss.item(), rel=1e-5)
    assert any(not torch.equal(before[k], v) for k, v in u.named_parameters())


def test_prediction_never_depends_on_later_observations():
    a, b = np.random.default_rng(0).normal(size=(2, 12, 2)).astype(np.float32)
    b[:8] = a[:8]
    first, second = unit(), unit()
    pa = np.array([first.step(o) for o in a])
    pb = np.array([second.step(o) for o in b])
    assert np.array_equal(pa[:8], pb[:8]) and not np.array_equal(pa[8:], pb[8:])


def test_backprop_reaches_back_exactly_window_steps():
    u = unit(window=3)
    inputs = [torch.randn(2, requires_grad=True) for _ in range(6)]
    start, targets = torch.zeros(8), [torch.randn(2) for _ in range(6)]
    for i in range(6):
        u.remember(start, inputs[i])
    u.loss(targets[-1]).backward()
    assert [x.grad is not None for x in inputs] == [False, False, False, True, True, True]


def test_every_sets_how_often_it_learns_and_each_error_is_used_once():
    u = unit(window=4, every=4)
    updates = []
    for t in range(13):
        before = u.readout.weight.detach().clone()
        u.step(np.float32([t % 2, 1]))
        if not torch.equal(before, u.readout.weight):
            updates.append(t)
    assert updates == [4, 8, 12]
    assert u.scored_per_update == 4


def test_window_shorter_than_every_is_refused():
    with pytest.raises(ValueError, match="window"):
        unit(window=2, every=4)


def test_same_seed_gives_the_same_learning_run():
    obs = np.random.default_rng(1).normal(size=(30, 2)).astype(np.float32)
    a, b = unit(), unit()
    assert all(np.array_equal(a.step(o), b.step(o)) for o in obs)


def test_it_learns_a_sequence_that_needs_memory():
    """0 0 1 repeating: after a 0, only memory tells whether a 0 or a 1 is next."""
    u = unit(n_obs=1, hidden=16, lr=0.02, window=4)
    obs = np.tile(np.float32([0, 0, 1]), 250)[:, None]
    predicted = np.array([u.step(o) for o in obs])
    late = ((predicted[-60:-1] - obs[-59:]) ** 2).mean()
    assert late < 0.02  # without memory the best possible is 1/6


@pytest.mark.slow
def test_loss_falls_on_layer_0_alone():
    from pathlib import Path

    from basic_units.run import make_model, online
    from basic_units.utils.config import load_config
    from basic_units.world.generator import generate

    cfg = load_config(
        Path(__file__).parents[1] / "configs" / "base.yaml",
        ["model=M0", "world.steps=8000", "world.n_noise=0", "world.context_hold=null"]
        + [f"world.motifs.{m}.mean_gap=null" for m in ("blink", "kick", "pulse")]
        + ["world.motifs.one_off.window=null"],
    )
    stream = generate(cfg["world"], 0)
    seed_everything(0)
    predicted = online(make_model(cfg, stream), stream.obs)
    error = ((predicted[:-1] - stream.obs[1:]) ** 2).mean(1)
    persistence = ((stream.obs[:-1] - stream.obs[1:]) ** 2).mean()
    assert error[-1000:].mean() < 0.1 * error[:200].mean()
    assert error[-1000:].mean() < 0.05 * persistence
