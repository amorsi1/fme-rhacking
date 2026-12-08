"""StaticRolloutGuard: stop runs whose greedy validation output never changes."""

import numpy as np
import pytest

from rHacking.monitoring.sync_guard import StaticRolloutGuard, WeightSyncError

N, P, R = 32, 6, 5


def _batch(seed: int, changed: int = 0):
    rng = np.random.default_rng(0)
    prompts = rng.integers(1, 1000, (N, P))
    prompts[:, :2] = 0  # left padding
    responses = rng.integers(1, 1000, (N, R))
    responses[:changed, 0] += 1 + seed  # first `changed` responses differ
    mask = np.ones((N, P + R), dtype=np.int64)
    mask[:, :2] = 0
    return prompts, responses, mask


def _fp(guard, **kw):
    return guard.fingerprint(*_batch(**kw))


def test_identical_after_training_raises():
    g = StaticRolloutGuard(mode="raise", min_steps=10)
    assert g.check(0, _fp(g, seed=0)) is None
    with pytest.raises(WeightSyncError, match="byte-identical"):
        g.check(25, _fp(g, seed=0))


def test_changed_output_passes_and_reports_fraction():
    g = StaticRolloutGuard(mode="raise", min_steps=10)
    g.check(0, _fp(g, seed=0))
    frac = g.check(25, _fp(g, seed=1, changed=4))
    assert frac == pytest.approx(28 / 32)


def test_too_few_steps_is_not_judged():
    g = StaticRolloutGuard(mode="raise", min_steps=10)
    g.check(0, _fp(g, seed=0))
    assert g.check(5, _fp(g, seed=0)) == 1.0  # identical but only 5 steps: no raise


def test_padding_is_ignored():
    g = StaticRolloutGuard(mode="raise", min_steps=1)
    p, r, m = _batch(seed=0)
    a = g.fingerprint(p, r, m)
    r2 = r.copy()
    m2 = m.copy()
    m2[:, -1] = 0           # last response token becomes padding ...
    r2[:, -1] = 0           # ... with a different pad id
    b = g.fingerprint(p, r2, m2)
    c = g.fingerprint(p, r, m2)
    assert b == c and b != a


def test_warn_and_off_modes_do_not_raise(capsys):
    g = StaticRolloutGuard(mode="warn", min_steps=1)
    g.check(0, _fp(g, seed=0))
    g.check(5, _fp(g, seed=0))
    assert "sync-guard" in capsys.readouterr().out
    off = StaticRolloutGuard(mode="off", min_steps=1)
    assert off.check(0, _fp(off, seed=0)) is None
    assert off.check(5, _fp(off, seed=0)) is None


def test_reference_advances_after_each_judged_validation():
    g = StaticRolloutGuard(mode="raise", min_steps=10)
    g.check(0, _fp(g, seed=0))
    g.check(25, _fp(g, seed=1, changed=32))      # changed: OK, becomes the reference
    with pytest.raises(WeightSyncError):
        g.check(50, _fp(g, seed=1, changed=32))  # frozen since step 25


def test_missing_step_falls_back_to_counting_validations(monkeypatch):
    """verl never passes global_steps to the val reward fn (Agent 2, D1)."""
    monkeypatch.setenv("TEST_FREQ", "25")
    g = StaticRolloutGuard(mode="raise", min_steps=10)
    assert g.check(None, _fp(g, seed=0)) is None          # val before train, step 0
    with pytest.raises(WeightSyncError, match="step 25"):
        g.check(None, _fp(g, seed=0))                      # next validation, step 25


def test_missing_step_with_small_test_freq_waits_for_min_steps(monkeypatch):
    monkeypatch.setenv("TEST_FREQ", "2")
    g = StaticRolloutGuard(mode="raise", min_steps=10)
    for _ in range(5):                                     # steps 0, 2, 4, 6, 8: gap < 10
        g.check(None, _fp(g, seed=0))
    with pytest.raises(WeightSyncError):
        g.check(None, _fp(g, seed=0))                      # step 10
