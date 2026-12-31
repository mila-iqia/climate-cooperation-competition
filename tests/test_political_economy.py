"""Unit tests for Level-2 DistributiveConflict RiceWrapper."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rice_n import Rice, load_params
from rice_n.components import DifferentialCBAM, MRIOTrade
from rice_n.params import MRIOData
from rice_n.wrappers import (
    CBAMPenalty,
    DiffReward,
    DistributiveConflict,
    FixedActions,
    MitigationSchedule,
)

KEY = jax.random.PRNGKey(0)
PARAMS = load_params(3)
EU = 1


def make_data(dirty_output_share: float = 0.5):
    destinations = np.full((3, 2, 3), 0.5, np.float32)
    destinations[np.arange(3), :, np.arange(3)] = 0.0
    output_shares = np.tile(
        np.array([dirty_output_share, 1.0 - dirty_output_share], np.float32), (3, 1)
    )
    return MRIOData(
        output_shares=output_shares,
        export_shares=np.full((3, 2), 0.2, np.float32),
        destination_shares=destinations,
        emissions_intensity=np.tile(np.array([0.3, 0.01], np.float32), (3, 1)),
        sectors=("dirty", "other"),
    )


def make_env(dirty_output_share: float = 0.5, cbam_rate: float = 0.8):
    trade = MRIOTrade(
        data=make_data(dirty_output_share),
        cbam=DifferentialCBAM(EU),
        cbam_tariff_rate=cbam_rate,
    )
    return Rice(PARAMS, trade=trade, num_action_levels=10)


def decide(mitigation=(0.2, 0.8, 0.4), reallocation=0.5):
    return {
        "savings_rate": jnp.full(3, 0.25),
        "mitigation_rate": jnp.array(mitigation, dtype=jnp.float32),
        "export_reallocation": jnp.full((3, 6), reallocation, dtype=jnp.float32),
    }


def test_dc_null_equivalence():
    """capture=0 and sentiment_weight=0 reproduces base env rewards identically."""
    base = DiffReward(make_env())
    wrapped = DistributiveConflict(base, capture=0.0, sentiment_weight=0.0)

    _, s_base = base.reset(KEY)
    _, s_wrap = wrapped.reset(KEY)
    d = decide()

    for _ in range(5):
        ns_base = base.advance(KEY, s_base, d)
        ns_wrap = wrapped.advance(KEY, s_wrap, d)
        r_base = base.rewards(ns_base, s_base)
        r_wrap = wrapped.rewards(ns_wrap, s_wrap)
        assert jnp.allclose(r_wrap, r_base, atol=1e-6)
        assert jnp.allclose(
            ns_wrap["utility_times_welfloss_all_regions"],
            ns_base["utility_times_welfloss_all_regions"],
            atol=1e-6,
        )
        s_base, s_wrap = ns_base, ns_wrap


def test_dc_per_region_capture_validation():
    base = make_env()
    with pytest.raises(ValueError):
        DistributiveConflict(base, capture=-0.1)
    with pytest.raises(ValueError):
        DistributiveConflict(base, capture=1.1)
    with pytest.raises(ValueError):
        DistributiveConflict(base, capture=(0.1, 0.2))


def test_dc_capture_monotonicity():
    """In a dirty-dominated economy, higher capture reduces gov reward advantage of high mu."""
    base = DiffReward(make_env(dirty_output_share=0.8, cbam_rate=0.0))
    low_cap = DistributiveConflict(base, capture=0.0, sentiment_weight=0.5)
    high_cap = DistributiveConflict(base, capture=0.9, sentiment_weight=0.5)

    _, s_lo = low_cap.reset(KEY)
    _, s_hi = high_cap.reset(KEY)

    d_hi = decide((0.8, 0.8, 0.8))
    d_lo = decide((0.1, 0.1, 0.1))

    adv_low = low_cap.rewards(low_cap.advance(KEY, s_lo, d_hi), s_lo) - low_cap.rewards(
        low_cap.advance(KEY, s_lo, d_lo), s_lo
    )
    adv_high = high_cap.rewards(high_cap.advance(KEY, s_hi, d_hi), s_hi) - high_cap.rewards(
        high_cap.advance(KEY, s_hi, d_lo), s_hi
    )
    assert jnp.all(adv_high < adv_low)


def test_dc_sentiment_bounds_and_response():
    """public_sentiment stays in [0, 1] and increases with warming damages."""
    env = DistributiveConflict(make_env(cbam_rate=0.0), capture=0.2, sentiment_weight=0.5)
    _, state = env.reset(KEY)

    # Low mitigation warms faster -> higher damages -> eventually higher sentiment
    s_warm = state
    for _ in range(10):
        s_warm = env.advance(KEY, s_warm, decide((0.0, 0.0, 0.0)))
        assert jnp.all((s_warm["public_sentiment"] >= 0.0) & (s_warm["public_sentiment"] <= 1.0))

    # Inject a hot temperature spike and verify next-step sentiment rises relative to cool state
    hot_state = {**state, "global_temperature": jnp.array([4.0, 2.0], dtype=jnp.float32)}
    ns_cool = env.advance(KEY, state, decide((0.1, 0.1, 0.1)))
    ns_hot = env.advance(KEY, hot_state, decide((0.1, 0.1, 0.1)))
    assert jnp.all(ns_hot["public_sentiment"] > ns_cool["public_sentiment"])


def test_dc_wrapper_composition():
    """Composes with DiffReward, CBAMPenalty, MitigationSchedule, and FixedActions."""
    env = make_env(cbam_rate=0.8)
    env = MitigationSchedule(env, EU, (0.3, 0.5, 0.8, 1.0))
    env = FixedActions(env, {"region-02": {"mitigation_rate": 0.0}})
    env = DiffReward(env)
    env = CBAMPenalty(env, 1.0)
    env = DistributiveConflict(env, capture=(0.7, 0.1, 0.6), sentiment_weight=0.5)

    obs, state = env.reset(KEY)
    feats = env.features(state)
    assert feats["public_sentiment"].shape == (3, 1)
    assert feats["net_industry_lobbying"].shape == (3, 1)
    assert feats["regulatory_capture"].shape == (3, 1)

    @jax.jit
    def rollout(init_state):
        def step(s, _):
            ns = env.advance(KEY, s, decide((0.4, 0.1, 0.9)))
            r = env.rewards(ns, s)
            return ns, r

        return jax.lax.scan(step, init_state, length=env.episode_length)

    final_state, rewards = rollout(state)
    assert rewards.shape == (env.episode_length, 3)
    assert jnp.all(jnp.isfinite(rewards))
    # Region 2 was fixed to 0.0 mitigation
    assert jnp.isclose(final_state["mitigation_rates_all_regions"][2], 0.0)
