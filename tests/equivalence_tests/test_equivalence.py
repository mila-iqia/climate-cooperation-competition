"""rice_n must reproduce the rice_jax reference trajectories in goldens/.

Replays the recorded actions of every case and compares, step by step: the full state,
the rewards, the observations, the action masks and the done flags.

    uv run pytest tests/equivalence_tests                     # rice_n (the default)
    RICE_EQUIV_IMPL=rice_jax uv run --project refactored_out/rice_jax \\
        python -m pytest tests/equivalence_tests                        # self-check of the harness

Floating-point quantities allow tight float32 roundoff; discrete export-limit masks allow
only differences at a level boundary within that same tolerance.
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
    """Compare a time-stacked quantity with float32 roundoff tolerance."""
    assert actual.shape == expected.shape, (
        f"{key}: shape {actual.shape}, expected {expected.shape}"
    )
    if expected.dtype.kind == "f":
        close = np.isclose(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=True)
    else:
        close = actual == expected
    bad = ~close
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


def _assert_all(golden, actual, prefix, skip=""):
    keys = [k for k in _keys(golden, prefix) if not (skip and k.endswith(skip))]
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
    golden, actual = replay
    _assert_all(golden, actual, "mask/", skip="/export_limit")
    started = golden["state/gross_output_all_regions"].min(axis=1) > 0
    for key in _keys(golden, "mask/"):
        if key.endswith("/export_limit"):
            actual_mask = actual[key][started]
            expected_mask = golden[key][started]
            differing = actual_mask != expected_mask
            if not differing.any():
                continue

            levels = np.arange(actual_mask.shape[-1]) / actual_mask.shape[-1]
            region = int(key.split("/")[1].removeprefix("region-"))
            near_actual = _export_limit_boundary(actual, started, levels)[:, region]
            near_expected = _export_limit_boundary(golden, started, levels)[:, region]
            boundary_difference = near_actual | near_expected
            assert not np.any(differing & ~boundary_difference), (
                f"{key}: mask differs away from a discrete export-limit boundary"
            )
            assert np.all(differing.sum(axis=-1) <= 1), (
                f"{key}: more than one level differs for a region"
            )


def _export_limit_boundary(
    record: dict[str, np.ndarray], started: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    output = record["state/gross_output_all_regions"][started]
    investment = record["state/investment_all_regions"][started]
    feasible = np.where(
        output > 0,
        np.clip((output - investment) / np.maximum(output, 1e-30), 0.0, 1.0),
        1.0,
    )
    return np.abs(feasible[..., None] - levels) <= 1e-6
