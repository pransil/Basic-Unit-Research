"""Models assembled from units."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from basic_units import models
from basic_units.run import online
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything

BASE = Path(__file__).parents[1] / "configs" / "base.yaml"


class FixedSlow:
    """A slow unit that always predicts zero, so every residual is the observation itself."""

    def __init__(self, n_obs, n_hidden=2):
        self.n_obs, self.x = n_obs, np.zeros(n_hidden, np.float32)

    def step(self, obs):
        self.x = np.full_like(self.x, obs[0])
        return np.zeros(self.n_obs, np.float32)


def combined(n_obs=3, **fast):
    cfg = load_config(BASE, ["model=M1", "slow.hidden=2"])
    cfg["fast"].update(fast)
    return models.FastSlow(FixedSlow(n_obs), cfg, n_obs, decay="fixed")


def test_writes_only_when_the_slow_error_is_above_the_threshold():
    m = combined(threshold="fixed", theta_write=1.0)
    m.step(np.float32([0, 0, 0]))
    m.step(np.float32([1, 1, 0.9]))  # mean squared error 0.937: below
    assert len(m.fast) == 0
    m.step(np.float32([1, 1, 1.1]))  # 1.07: above
    assert len(m.fast) == 1


def test_the_value_written_is_the_residual_and_the_key_is_the_context_before_it():
    m = combined(threshold="fixed", theta_write=0.5, key="obs", key_window=2)
    a, b, c = np.eye(3, dtype=np.float32) * 2
    for o in (a, b, c):
        m.step(o)
    assert np.allclose(m.fast.values[: len(m.fast)], [b, c])
    assert np.allclose(m.fast.keys[: len(m.fast)], [np.r_[a, 0, 0, 0], np.r_[b, a]])  # newest first


def test_relative_threshold_is_surprise_in_units_of_the_usual_error():
    """A noisy channel must not drown a quiet one."""
    m = combined(n_obs=2, threshold="relative", theta_write=5.0)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        m.step(np.float32([0.01 * rng.normal(), 10 * rng.normal()]))
    before = m.writes
    m.step(np.float32([0.2, 0.0]))  # tiny in raw terms, 20 sigma for this channel
    assert m.writes == before + 1


def test_surprise_compares_an_error_with_the_usual_before_it():
    m = combined(n_obs=2, threshold="relative", theta_write=1e9)
    m.step(np.float32([0, 0]))
    m.step(np.float32([2, 3]))  # the first errors: squared 4 and 9 become the usual
    m.step(np.float32([4, 3]))  # squared 16 and 9 -> (16/4 + 9/9) / 2
    assert m._logged["surprise"][-1] == pytest.approx(2.5, rel=1e-4)


def test_gate_opens_when_the_fast_read_keeps_being_right():
    m = combined(threshold="fixed", theta_write=0.1, key="obs", key_window=1, temp=0.01)
    for _ in range(100):  # alternating input: the slow unit predicts 0, the memory knows better
        m.step(np.float32([2, 0, 0])), m.step(np.float32([0, 2, 0]))
    assert m.gate.value()[:2].min() > 0.95


def test_prediction_is_slow_plus_gate_times_read():
    m = combined(threshold="fixed", theta_write=0.1, key="obs", key_window=1, gamma=1.0, temp=0.01)
    a, b = np.float32([3, 0, 0]), np.float32([0, 1, 0])
    m.step(a), m.step(b)  # stores a -> b
    out = m.step(a)
    assert np.allclose(out, m.gate.value() * b, atol=1e-5)


def test_the_fast_unit_never_changes_what_the_slow_unit_learns():
    cfg = load_config(BASE, ["slow.hidden=8"])
    obs = np.random.default_rng(0).normal(size=(60, 4)).astype(np.float32)
    seed_everything(0)
    alone = online(models.build("M0", cfg, 4), obs)
    seed_everything(0)
    m = models.build("M1", cfg, 4)
    online(m, obs)
    assert np.array_equal(alone[-1], m.slow_prediction)


def test_replaying_a_cached_slow_unit_changes_nothing(tmp_path, monkeypatch):
    cfg = load_config(BASE, ["model=M1", "slow.hidden=8", "world.steps=300"])
    from basic_units.world.generator import generate

    stream = generate(cfg["world"], 0)
    out = []
    for cached in (False, True, True):  # live, then filling the cache, then reading it
        seed_everything(0)
        cfg["cache_slow"] = cached
        out.append(online(models.build("M1", cfg, 27, stream.obs), stream.obs))
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[1], out[2])
    assert len(list((tmp_path / "cache").glob("slow-*.npz"))) == 1


def test_cache_is_not_shared_between_different_slow_units_or_streams(tmp_path):
    cfg = load_config(BASE, ["slow.hidden=8", "cache_slow=true"])
    for lr, shift in ((0.001, 0), (0.002, 0), (0.002, 1)):
        cfg["slow"]["lr"] = lr
        seed_everything(0)
        models.build("M1", cfg, 4, np.ones((20, 4), np.float32) + shift)
    assert len(list((tmp_path / "cache").glob("slow-*.npz"))) == 3


@pytest.mark.parametrize("key", ["hidden", "obs", "error"])
def test_every_key_type_runs(key):
    cfg = load_config(BASE, ["slow.hidden=8", f"fast.key={key}"])
    seed_everything(0)
    obs = np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)
    assert np.isfinite(online(models.build("M1", cfg, 4), obs)).all()


def test_m2_credits_each_memory_with_the_error_it_saved():
    """Check the model's credit against running the whole prediction again without the memory."""
    cfg = load_config(BASE, ["fast.beta=0", "fast.min_share=0", "fast.theta_write=0.5"])
    m = models.FastSlow(FixedSlow(3), cfg, 3, decay="credit")
    rng = np.random.default_rng(0)
    for _ in range(30):
        m.step(rng.normal(size=3).astype(np.float32))
    g, target, scale = m.gate.value(), rng.normal(size=3).astype(np.float32), m._scale()
    n, reads = len(m.fast), m.fast.leave_one_out()
    with_all = ((target - g * m._read) ** 2 / scale).sum()
    expected = [((target - g * r) ** 2 / scale).sum() - with_all for r in reads]
    seen = []
    m.fast.assign_credit = lambda gain: seen.append(gain)
    m.step(target)
    assert len(seen[0]) == n and np.allclose(seen[0], expected)


def test_m1_and_m2_differ_only_in_decay():
    cfg = load_config(BASE, ["slow.hidden=8"])
    assert models.build("M1", cfg, 4).fast.decay == "fixed"
    assert models.build("M2", cfg, 4).fast.decay == "credit"


@pytest.mark.parametrize("size, close", [(1e-3, True), (3.0, False)])
def test_first_order_credit_matches_exact_credit_only_for_small_contributions(size, close):
    """Both estimate the same thing; the first-order one drops the memory's squared effect and the
    rescaling of the other shares, which only vanish when one memory barely matters."""
    gains = {}
    for credit in ("exact", "first_order"):
        cfg = load_config(BASE, [f"fast.credit={credit}", "fast.temp=1e9", "gate.rate=1.0"])
        m = models.FastSlow(FixedSlow(3), cfg, 3, decay="credit")
        m.step(np.zeros(3, np.float32))
        for sign in (1, -1):  # two memories that cancel, so leaving one out shifts the read
            m.fast.write(m._query, sign * size * np.ones(3))
        m._read = m.fast.read(m._query)
        gains[credit] = m._gains(np.ones(3))
    first, second = gains["exact"], gains["first_order"]
    assert np.sign(second).tolist() == [1, -1]
    # leaving out one of two doubles the other's share, so exact is twice the first-order size
    assert np.allclose(first, 2 * second, rtol=0.01) == close


def test_unknown_credit_is_refused():
    cfg = load_config(BASE, ["fast.credit=guess"])
    with pytest.raises(ValueError, match="credit"):
        models.FastSlow(FixedSlow(3), cfg, 3, decay="credit")


def test_first_order_credit_is_the_slope_of_the_error_in_strength():
    """Checked by nudging each strength and measuring the error of the whole prediction."""
    cfg = load_config(BASE, ["fast.credit=first_order", "fast.theta_write=0.5"])
    m = models.FastSlow(FixedSlow(3), cfg, 3, decay="credit")
    rng = np.random.default_rng(0)
    for _ in range(12):
        m.step(rng.normal(size=3).astype(np.float32))
    target, g, scale = rng.normal(size=3), m.gate.value(), m._scale()

    def error():
        return ((target - g * m.fast.read(m._query)) ** 2 / scale).sum()

    gains, expected = m._gains(target), []
    for i in range(len(m.fast)):
        s, eps = m.fast.strength[i], 1e-5
        m.fast.strength[i] = s + eps
        up = error()
        m.fast.strength[i] = s - eps
        down = error()
        m.fast.strength[i] = s
        expected.append(-s * (up - down) / (2 * eps))
    assert len(expected) > 3 and np.allclose(gains, expected, rtol=1e-4, atol=1e-8)


def test_with_precision_the_fast_unit_measures_surprise_by_it():
    m = combined(threshold="relative")
    m.step(np.float32([0, 0, 0]))
    m.slow.variance = np.array([4.0, 1.0, 0.25])
    assert np.allclose(m._scale(), [4, 1, 0.25], atol=1e-5)
    assert m._surprise(np.ones(3)) == pytest.approx((1 / 4 + 1 + 4) / 3, rel=1e-4)


def test_replay_with_precision_is_exact_and_has_its_own_cache(tmp_path):
    cfg = load_config(BASE, ["slow.hidden=8", "slow.whiten=true", "precision.learn=true"])
    obs = np.random.default_rng(0).normal(size=(120, 4)).astype(np.float32)
    out = []
    for cached in (False, True, True):
        seed_everything(0)
        cfg["cache_slow"] = cached
        out.append(online(models.build("M2", cfg, 4, obs), obs))
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[1], out[2])
    cfg["precision"]["power"] = 0.25
    seed_everything(0)
    models.build("M2", cfg, 4, obs)
    assert len(list((tmp_path / "cache").glob("slow-*.npz"))) == 2


def test_gate_gradient_reaches_only_the_gate():
    """SPEC M6. M3's slow unit must learn exactly as it does alone, while its gate moves."""
    cfg = load_config(BASE, ["slow.hidden=8", "fast.theta_write=0.5"])
    obs = np.random.default_rng(0).normal(size=(80, 4)).astype(np.float32)
    seed_everything(0)
    alone = online(models.build("M0", cfg, 4), obs)
    seed_everything(0)
    m = models.build("M3", cfg, 4)
    before = [p.detach().clone() for p in m.gate.parameters()]
    online(m, obs)
    assert np.array_equal(alone[-1], m.slow_prediction)
    assert any(not torch.equal(a, b) for a, b in zip(before, m.gate.parameters(), strict=True))


def test_learned_gate_sees_the_slow_state_and_both_last_errors():
    cfg = load_config(BASE, ["fast.theta_write=0.1", "slow.hidden=2"])
    m = models.FastSlow(FixedSlow(3), cfg, 3, decay="credit", gate="learned")
    m.slow.variance = np.array([4.0, 1.0, 0.25])
    seen = []
    value = m.gate.value
    m.gate.value = lambda features: (seen.append(features), value(features))[1]
    m.step(np.float32([1, 0, 0])), m.step(np.float32([0, 2, 0]))
    read, target = m._read.copy(), np.float32([1, 1, 50])
    assert read[1] > 1  # it has a memory, so the two errors differ
    m.step(target)
    slow_error, fast_error = target / [2, 1, 0.5], (target - read) / [2, 1, 0.5]
    slow_error[2] = fast_error[2] = 5  # cut off
    assert np.allclose(seen[-1], np.r_[np.tanh([1, 1]), slow_error, fast_error], atol=1e-4)


def test_m3_is_m2_with_a_learned_gate():
    cfg = load_config(BASE, ["slow.hidden=8"])
    m = models.build("M3", cfg, 4)
    assert m.fast.decay == "credit" and type(m.gate).__name__ == "LearnedGate"
    assert type(models.build("M2", cfg, 4).gate).__name__ == "ReliabilityGate"


# ---------------------------------------------------------------- sparse surprise keys


def sparse(**fast):
    settings = {"threshold": "relative", "theta_write": 0.1, "key": "error", "key_window": 2}
    m = combined(**{**settings, "key_cut": 3.0, "temp": 1.0, **fast})
    m.slow.variance = np.array([1.0, 1.0, 0.25])
    return m


def test_a_sparse_key_keeps_only_what_sticks_out_of_each_error():
    m = sparse()
    m.step(np.float32([0, 0, 0])), m.step(np.float32([5, -4, 2])), m.step(np.float32([1, 0, -3]))
    assert np.allclose(m._query, [0, 0, -3, 2, -1, 1], atol=1e-4)  # newest first, in sigmas - 3


def test_nothing_is_written_or_read_when_the_context_held_no_surprise():
    m = sparse()
    a, quiet, b = np.float32([9, 0, 0]), np.float32([1, 1, 0]), np.float32([0, 9, 0])
    m.step(quiet), m.step(quiet)
    m.step(a)  # surprising, but nothing led up to it
    assert m.writes == 0
    m.step(b)  # a led up to this one
    assert m.writes == 1
    for _ in range(3):
        out = m.step(quiet)
    assert np.allclose(out, 0) and m.fast.share.sum() == 0  # silent, though it has memories
    m.step(a)
    assert m._read[1] > 1  # and it speaks up when the surprise returns


def test_a_cut_needs_the_error_key():
    with pytest.raises(ValueError, match="key_cut"):
        combined(key="obs", key_cut=1.0)


def test_the_gate_judges_the_fast_unit_only_when_it_spoke():
    m, judged = sparse(), []
    m.gate.update = lambda slow, fast, scale: judged.append((slow.copy(), fast.copy()))
    a, quiet, b = np.float32([9, 0, 0]), np.float32([1, 1, 0]), np.float32([0, 9, 0])
    for o in (quiet, a, b, quiet, quiet, quiet):  # learns a -> b; nothing to recall until the end
        m.step(o)
    before = len(judged)
    m.step(a)  # the bank was silent about this step
    assert len(judged) == before
    m.step(b)  # and spoke about this one
    assert len(judged) == before + 1 and abs(judged[-1][1][1]) < abs(judged[-1][0][1])
