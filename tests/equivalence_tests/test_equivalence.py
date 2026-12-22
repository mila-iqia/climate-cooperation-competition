"""rice_n must reproduce the rice_jax reference trajectories in goldens/.

Replays the recorded actions of every case and compares, step by step: the full state,
the rewards, the observations, the action masks and the done flags.

    uv run pytest tests/equivalence_tests                     # rice_n (the default)
    RICE_EQUIV_IMPL=rice_jax uv run --project rice_jax \\
        pytest tests/equivalence_tests                        # self-check of the harness

Cases rice_n cannot express yet are skipped (see `_equivalence._rice_n_adapter`).
`RICE_EQUIV_EXACT=1` demands bit-identical results instead of a few float32 ulps.
"""

from __future__ import annotations

import os
import warnings

import jax
import numpy as np
import pytest
from _equivalence import (
    CASES,
    AdapterNotAvailable,
    golden_path,
    load_golden,
    make_adapter,
    recorded_actions,
    rollout,
)

IMPL = os.environ.get("RICE_EQUIV_IMPL", "rice_n")
EXACT = os.environ.get("RICE_EQUIV_EXACT", "0") == "1"
# A few float32 ulps; the absolute tolerance is relative to the largest magnitude of the
# quantity over the episode, so near-zero entries (e.g. trade balances) don't fail on noise.
RTOL = 0.0 if EXACT else 1e-6
ATOL_SCALE = 0.0 if EXACT else 1e-6


@pytest.fixture(scope="module", params=CASES, ids=lambda c: c.name)
def replay(request):
    """(golden record, replayed record) for one case."""
    case = request.param
    if not golden_path(case).exists():
        pytest.fail(f"missing golden for {case.name}; run generate_goldens.py")
    golden, meta = load_golden(case)
    assert meta["backend"] == jax.default_backend(), (
        f"goldens were recorded on {meta['backend']}, running on {jax.default_backend()}"
    )
    if meta["jax"] != jax.__version__:
        warnings.warn(
            f"goldens were recorded with jax {meta['jax']}, running {jax.__version__}",
            stacklevel=1,
        )
    try:
        adapter = make_adapter(IMPL, case)
    except AdapterNotAvailable as e:
        pytest.skip(f"{IMPL}: {e}")
    actual = rollout(adapter, case, actions=recorded_actions(golden))
    yield golden, actual
    jax.clear_caches()


def _keys(record, prefix):
    return sorted(k for k in record if k.startswith(prefix))


def _assert_matches(key: str, actual: np.ndarray, expected: np.ndarray) -> None:
    """Compare a time-stacked quantity; report the first step that differs."""
    assert actual.shape == expected.shape, (
        f"{key}: shape {actual.shape}, expected {expected.shape}"
    )
    if expected.dtype == bool or np.issubdtype(expected.dtype, np.integer):
        bad = actual != expected
    else:
        actual = actual.astype(np.float64)
        expected = expected.astype(np.float64)
        scale = np.nanmax(np.abs(expected)) if expected.size else 0.0
        tol = ATOL_SCALE * scale + RTOL * np.abs(expected)
        bad = ~(
            (np.abs(actual - expected) <= tol)
            | (np.isnan(actual) & np.isnan(expected))
        )
    if not bad.any():
        return
    step = int(np.argwhere(bad)[0][0])
    diff = np.abs(actual[step].astype(np.float64) - expected[step].astype(np.float64))
    # state/obs/mask have the post-reset entry first; actions/rewards/flags don't
    where = (
        f"index {step} (0 = after reset)"
        if key.startswith(("state/", "obs/", "mask/"))
        else f"step {step}"
    )
    pytest.fail(
        f"{key}: first difference at {where} "
        f"({int(bad[step].sum())}/{bad[step].size} entries, max abs diff {diff.max():.3g})\n"
        f"  actual:   {actual[step]}\n  expected: {expected[step]}",
        pytrace=False,
    )


def _assert_all(golden, actual, prefix):
    keys = _keys(golden, prefix)
    assert keys, f"golden has no {prefix!r} entries"
    missing = [k for k in keys if k not in actual]
    assert not missing, f"{IMPL} does not provide: {missing}"
    for k in keys:
        _assert_matches(k, actual[k], golden[k])


def test_episode_length(replay):
    golden, actual = replay
    _assert_matches("truncated", actual["truncated"], golden["truncated"])
    _assert_matches("terminated", actual["terminated"], golden["terminated"])


def test_state(replay):
    _assert_all(*replay, "state/")


def test_rewards(replay):
    _assert_all(*replay, "reward/")


def test_observations(replay):
    _assert_all(*replay, "obs/")


def test_action_masks(replay):
    _assert_all(*replay, "mask/")
