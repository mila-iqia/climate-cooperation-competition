"""Unit tests for Level-2B HeterogeneousPoliticalRice (RL Gov + RL Dirty Industry)."""

import jax
import jax.numpy as jnp
import numpy as np

from rice_n import Rice, load_params
from rice_n.components import DifferentialCBAM, MRIOTrade
from rice_n.params import MRIOData
from rice_n.political_rice import HeterogeneousPoliticalRice
from rice_n.wrappers import DiffReward

KEY = jax.random.PRNGKey(0)


def _make_base():
    params = load_params(3)
    destinations = np.full((3, 2, 3), 0.5, np.float32)
    destinations[np.arange(3), :, np.arange(3)] = 0.0
    data = MRIOData(
        output_shares=np.tile(np.array([0.2, 0.8], np.float32), (3, 1)),
        export_shares=np.full((3, 2), 0.2, np.float32),
        destination_shares=destinations,
        emissions_intensity=np.tile(np.array([0.3, 0.01], np.float32), (3, 1)),
        sectors=("dirty", "other"),
    )
    trade = MRIOTrade(data=data, cbam=DifferentialCBAM(1), cbam_tariff_rate=0.8)
    return DiffReward(Rice(params, trade=trade, num_action_levels=10))


def _sample_action(env, mu_level=4, lobby_level=5):
    act = {}
    for a in env.gov_agents:
        act[a] = {
            "savings_rate": jnp.asarray(2, jnp.int32),
            "mitigation_rate": jnp.asarray(mu_level, jnp.int32),
        }
    for a in env.industry_agents:
        act[a] = {
            "export_reallocation": jnp.full((6,), 5, jnp.int32),
            "lobbying_effort": jnp.asarray(lobby_level, jnp.int32),
        }
    return act


def test_heterogeneous_spaces_and_rollout():
    env = HeterogeneousPoliticalRice(_make_base(), capture=(0.7, 0.1, 0.6))
    assert env.agents == [
        "gov-00",
        "gov-01",
        "gov-02",
        "dirty-00",
        "dirty-01",
        "dirty-02",
    ]

    @jax.jit
    def rollout(key):
        obs, state = env.reset_env(key)

        def step(s, k):
            ts, ns = env.step_env(k, s, _sample_action(env))
            r = jnp.stack([ts.reward[a] for a in env.agents])
            return ns, r

        keys = jax.random.split(key, 5)
        final_s, rewards = jax.lax.scan(step, state, keys)
        return obs, final_s, rewards

    obs, final_s, rewards = rollout(KEY)
    assert rewards.shape == (5, 6)
    assert jnp.all(jnp.isfinite(rewards))
    # Role flag differs between gov and dirty industry
    assert jnp.allclose(obs["gov-00"][-2:], jnp.array([1.0, 0.0]))
    assert jnp.allclose(obs["dirty-00"][-2:], jnp.array([0.0, 1.0]))


def test_dirty_lobbying_incentives_and_gov_capture():
    """Lobbying is wasteful at capture=0, profitable at capture=0.9 under high mu, and lowers gov reward."""
    env_uncap = HeterogeneousPoliticalRice(_make_base(), capture=0.0, sentiment_weight=0.2)
    _, s0 = env_uncap.reset_env(KEY)
    ts0_lo, _ = env_uncap.step_env(KEY, s0, _sample_action(env_uncap, mu_level=8, lobby_level=0))
    ts0_hi, _ = env_uncap.step_env(KEY, s0, _sample_action(env_uncap, mu_level=8, lobby_level=9))
    # At capture=0, lobbying strictly lowers dirty firm's own reward
    assert ts0_hi.reward["dirty-00"] < ts0_lo.reward["dirty-00"]

    env_cap = HeterogeneousPoliticalRice(_make_base(), capture=0.9, sentiment_weight=0.2)
    _, s1 = env_cap.reset_env(KEY)
    ts1_lo, _ = env_cap.step_env(KEY, s1, _sample_action(env_cap, mu_level=8, lobby_level=0))
    ts1_hi, _ = env_cap.step_env(KEY, s1, _sample_action(env_cap, mu_level=8, lobby_level=9))
    # At capture=0.9 under high mu, lobbying secures compliance exemptions -> higher dirty profit, lower gov reward
    assert ts1_hi.reward["dirty-00"] > ts1_lo.reward["dirty-00"]
    assert ts1_hi.reward["gov-00"] < ts1_lo.reward["gov-00"]
