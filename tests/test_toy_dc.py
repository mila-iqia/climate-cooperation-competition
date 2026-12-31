"""Unit tests for Level-1 ToyDistributiveConflictEnv."""

import jax
import jax.numpy as jnp
import pytest

from rice_n.toy_dc import ToyDistributiveConflictEnv

KEY = jax.random.PRNGKey(0)


def _act(mu_levels, subsidy_levels=None):
    out = {}
    for i, m in enumerate(mu_levels):
        d = {"mitigation_rate": jnp.asarray(m, jnp.int32)}
        if subsidy_levels is not None:
            d["green_subsidy"] = jnp.asarray(subsidy_levels[i], jnp.int32)
        out[f"gov-{i:02d}"] = d
    return out


def test_toy_ca_null():
    """With capture=0 and sentiment_weight=0, reward equals log(consumption)."""
    env = ToyDistributiveConflictEnv(capture=0.0, sentiment_weight=0.0)
    _, state = env.reset_env(KEY)
    ts, next_state = env.step_env(KEY, state, _act([5, 2]))
    expected = jnp.log(next_state["consumption"])
    actual = jnp.stack([ts.reward["gov-00"], ts.reward["gov-01"]])
    assert jnp.allclose(actual, expected, atol=1e-6)


def test_toy_capture_blocks_mitigation():
    """When dirty sector dominates, higher capture lowers reward advantage of high mu."""
    env_low = ToyDistributiveConflictEnv(
        capture=0.0, sentiment_weight=0.5, clean_share_init=0.2
    )
    env_high = ToyDistributiveConflictEnv(
        capture=0.9, sentiment_weight=0.5, clean_share_init=0.2
    )
    _, s_low = env_low.reset_env(KEY)
    _, s_high = env_high.reset_env(KEY)

    ts_low_hi, _ = env_low.step_env(KEY, s_low, _act([8, 8]))
    ts_low_lo, _ = env_low.step_env(KEY, s_low, _act([0, 0]))
    adv_low = ts_low_hi.reward["gov-00"] - ts_low_lo.reward["gov-00"]

    ts_hi_hi, _ = env_high.step_env(KEY, s_high, _act([8, 8]))
    ts_hi_lo, _ = env_high.step_env(KEY, s_high, _act([0, 0]))
    adv_high = ts_hi_hi.reward["gov-00"] - ts_hi_lo.reward["gov-00"]

    assert adv_high < adv_low


def test_toy_coalition_tipping():
    """When clean sector dominates, even high capture rewards high mitigation."""
    env = ToyDistributiveConflictEnv(
        capture=0.8, sentiment_weight=0.5, clean_share_init=0.8
    )
    _, state = env.reset_env(KEY)
    ts_hi, _ = env.step_env(KEY, state, _act([8, 8]))
    ts_lo, _ = env.step_env(KEY, state, _act([0, 0]))
    assert ts_hi.reward["gov-00"] > ts_lo.reward["gov-00"]


def test_toy_sentiment_dynamics():
    """Higher temperature raises sentiment; higher abatement cost lowers it; stays in [0, 1]."""
    env = ToyDistributiveConflictEnv(capture=0.2, sentiment_weight=0.5)
    _, state = env.reset_env(KEY)

    # Higher starting temperature -> higher damages -> higher sentiment
    hot_state = {**state, "temperature": jnp.asarray(5.0, jnp.float32)}
    _, next_cool = env.step_env(KEY, state, _act([0, 0]))
    _, next_hot = env.step_env(KEY, hot_state, _act([0, 0]))
    assert jnp.all(next_hot["public_sentiment"] > next_cool["public_sentiment"])

    # Higher mitigation -> higher abatement cost + dirty lobbying -> lower sentiment at T=0
    _, next_costly = env.step_env(KEY, state, _act([9, 9]))
    assert jnp.all(next_costly["public_sentiment"] < next_cool["public_sentiment"])
    assert jnp.all((next_hot["public_sentiment"] >= 0.0) & (next_hot["public_sentiment"] <= 1.0))
    assert jnp.all((next_costly["public_sentiment"] >= 0.0) & (next_costly["public_sentiment"] <= 1.0))


def test_toy_fixed_mitigation_defector():
    """fixed_mitigation=(0.0, None) forces region 0 to mu=0 regardless of action."""
    env = ToyDistributiveConflictEnv(fixed_mitigation=(0.0, None))
    _, state = env.reset_env(KEY)
    _, next_state = env.step_env(KEY, state, _act([9, 7]))
    assert jnp.isclose(next_state["mitigation_rate"][0], 0.0)
    assert jnp.isclose(next_state["mitigation_rate"][1], 0.7)


def test_toy_jaxnasium_rollout():
    """Full episode rollout runs cleanly under jax.jit with finite outputs."""
    env = ToyDistributiveConflictEnv(
        num_regions=3, capture=(0.1, 0.5, 0.8), sentiment_weight=0.4, allow_subsidy=True
    )

    @jax.jit
    def rollout(key):
        obs, state = env.reset_env(key)

        def step(carry, k):
            s = carry
            ts, ns = env.step_env(k, s, _act([5, 3, 1], [2, 4, 0]))
            r = jnp.stack([ts.reward[a] for a in env.agents])
            return ns, (r, ts.truncated)

        keys = jax.random.split(key, env.horizon)
        final_state, (rewards, truncs) = jax.lax.scan(step, state, keys)
        return obs, final_state, rewards, truncs

    obs, final_state, rewards, truncs = rollout(KEY)
    assert rewards.shape == (env.horizon, 3)
    assert jnp.all(jnp.isfinite(rewards))
    assert bool(truncs[-1]) is True
    assert all(obs[a].shape == (9,) for a in env.agents)


def test_toy_validation():
    with pytest.raises(ValueError):
        ToyDistributiveConflictEnv(capture=1.5)
    with pytest.raises(ValueError):
        ToyDistributiveConflictEnv(num_regions=2, capture=(0.1, 0.2, 0.3))
