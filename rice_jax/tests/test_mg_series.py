"""
tests/test_mg_series.py

Canonical null + invariant tests for the Phase 2M / Phase 2G builds:

  - G5: transfer_allocation="damages" (loss-and-damage allocation rule)
  - G1: club_fiscal_share (domestic carbon-price revenue pool)
  - member-exclusion patch (club-aware transfer recycling)
  - M1: MRIOClubMediator (learned mediator on the MRIO CBAM club)
  - M2 preview: new mediator reward modes on club.env.RiceClubMediator

Run from rice_jax/ with:
    conda activate rice-jax
    pytest tests/test_mg_series.py -v
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import optax
import pytest

from cbam.config.canonical_config import (
    CANONICAL_MRIO_ROOT,
    CANONICAL_YAML_DIR,
    EU_REGION_IDX,
    NUM_REGIONS as MRIO_NUM_REGIONS,
)
from rice_jax import MRIOClubCBAM, MRIOClubMediator, RiceMRIO
from rice_jax.mrio.scenarios import MEDIATOR
from rice_jax.utils import gini, i_to_agent_str, load_region_yamls

SEED = 0
KEY = jax.random.PRNGKey(SEED)

_NULL_CHECK_KEYS = [
    "global_temperature",
    "global_carbon_mass",
    "production_all_regions",
    "aggregate_consumption",
    "utility_all_regions",
    "utility_times_welfloss_all_regions",
    "transfer_received",
    "cbam_cost_all_regions",
]

_MRIO_KWARGS = dict(
    num_regions=MRIO_NUM_REGIONS,
    mrio_data_root=CANONICAL_MRIO_ROOT,
    mrio_trade=True,
    cbam_randomize=False,
    eu_region_idx=EU_REGION_IDX,
    dest_alloc_persistence=0.55,
    dest_alloc_baseline_decay=0.0,
    diff_reward_mode=True,
    num_discrete_action_levels=10,
    sectoral_welfloss=False,
    fixed_savings_rate=False,
    no_mitigation=False,
    sector_granularity="emissions-simple",
    welfare_loss_per_unit_tariff=5.0,
    eu_mitigation_schedule=None,
)


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mrio_params():
    return load_region_yamls(MRIO_NUM_REGIONS, yaml_dir=CANONICAL_YAML_DIR)


def _zero_actions(env):
    return optax.tree.zeros_like(env.sample_action(KEY))


def _set_action(actions, agent, key, level):
    actions[agent][key] = jnp.full_like(actions[agent][key], level)


def _default_actions(env, extra=None):
    """Zero actions with mild savings and heterogeneous mitigation."""
    actions = _zero_actions(env)
    for i in range(env.num_regions):
        agent = i_to_agent_str(i)
        _set_action(actions, agent, "savings_rate", 2)
        _set_action(actions, agent, "mitigation_rate", i + 1)
        if extra:
            for k, lvl in extra.items():
                if k in actions[agent]:
                    _set_action(actions, agent, k, lvl)
    return actions


def _step(env, state, actions):
    (_, reward, _, _, _), state = env.step_env(KEY, state, actions)
    return state, reward


def _rollout(env, actions, n):
    _, state = env.reset_env(KEY)
    for _ in range(n):
        state, reward = _step(env, state, actions)
    return state, reward


# ---------------------------------------------------------------------------
# G5 — damages allocation rule
# ---------------------------------------------------------------------------


class TestG5DamagesAllocation:
    def test_null_rs_zero_matches_burden(self, mrio_params):
        """revenue_share=0 ⇒ 'damages' is trajectory-identical to 'burden'."""
        base = RiceMRIO(
            region_params=mrio_params, cbam_tariff_rate=0.8,
            transfer_allocation="burden", revenue_share=0.0, **_MRIO_KWARGS,
        )
        dmg = RiceMRIO(
            region_params=mrio_params, cbam_tariff_rate=0.8,
            transfer_allocation="damages", revenue_share=0.0, **_MRIO_KWARGS,
        )
        a_base = _default_actions(base)
        a_dmg = _default_actions(dmg)
        _, s_base = base.reset_env(KEY)
        _, s_dmg = dmg.reset_env(KEY)
        for _ in range(3):
            s_base, _ = _step(base, s_base, a_base)
            s_dmg, _ = _step(dmg, s_dmg, a_dmg)
            for k in _NULL_CHECK_KEYS:
                assert jnp.allclose(s_base[k], s_dmg[k], atol=1e-6), k

    def test_mechanical_shares(self, mrio_params):
        """Transfers ∝ realized damage loss (1−D)·production; EU excluded."""
        env = RiceMRIO(
            region_params=mrio_params, cbam_tariff_rate=0.8,
            transfer_allocation="damages", revenue_share=1.0, **_MRIO_KWARGS,
        )
        state, _ = _rollout(env, _default_actions(env), 3)

        dmg_loss = (1.0 - state["damages_all_regions"]) * state[
            "production_all_regions"
        ]
        dmg_loss = dmg_loss.at[EU_REGION_IDX].set(0.0)
        share = dmg_loss / (dmg_loss.sum() + 1e-8)
        pool = state["cbam_cost_all_regions"].sum()
        expected = pool * share
        expected = expected.at[EU_REGION_IDX].set(0.0)

        assert pool > 0.0  # CBAM must actually bite for this test to mean anything
        assert jnp.allclose(state["transfer_received"], expected, rtol=1e-4), (
            state["transfer_received"], expected,
        )
        assert state["transfer_received"][EU_REGION_IDX] == 0.0


# ---------------------------------------------------------------------------
# G1 — domestic carbon-price revenue pool
# ---------------------------------------------------------------------------


class TestG1CarbonRevenuePool:
    def test_null_share_zero_matches_base(self, mrio_params):
        """club_fiscal_share=0 ⇒ bit-identical to base (key not even present)."""
        base = RiceMRIO(
            region_params=mrio_params, cbam_tariff_rate=0.8,
            revenue_share=1.0, transfer_allocation="equal", **_MRIO_KWARGS,
        )
        g1 = RiceMRIO(
            region_params=mrio_params, cbam_tariff_rate=0.8,
            revenue_share=1.0, transfer_allocation="equal",
            club_fiscal_share=0.0, **_MRIO_KWARGS,
        )
        _, s_base = base.reset_env(KEY)
        _, s_g1 = g1.reset_env(KEY)
        assert "carbon_revenue_contrib" not in s_g1  # state pytree unchanged
        a = _default_actions(base)
        for _ in range(3):
            s_base, _ = _step(base, s_base, a)
            s_g1, _ = _step(g1, s_g1, a)
            for k in _NULL_CHECK_KEYS:
                assert jnp.allclose(s_base[k], s_g1[k], atol=0.0), k

    def test_mechanical_contribution_and_budget(self, mrio_params):
        """contrib matches the closed form; pool disbursed to non-sponsors."""
        share = 0.5
        common = dict(
            region_params=mrio_params, cbam_tariff_rate=0.0,  # CBAM off: pool = G1 only
            revenue_share=1.0, transfer_allocation="equal", **_MRIO_KWARGS,
        )
        base = RiceMRIO(**common)
        g1 = RiceMRIO(club_fiscal_share=share, **common)

        a = _default_actions(base)
        s_base, _ = _rollout(base, a, 1)
        s_g1, _ = _rollout(g1, _default_actions(g1), 1)

        # Closed form: share · MAC(μ) · σ(1−μ)·production / 1000, EU-only sponsor.
        mu = s_g1["mitigation_rates_all_regions"]
        mac = g1._mac(mu, s_g1["activity_timestep"])
        residual = s_g1["intensity_all_regions"] * (1.0 - mu) * s_g1[
            "production_all_regions"
        ]
        expected = share * mac * residual / 1000.0
        sponsor = jnp.zeros(MRIO_NUM_REGIONS).at[EU_REGION_IDX].set(1.0)
        expected = expected * sponsor

        contrib = s_g1["carbon_revenue_contrib"]
        assert jnp.allclose(contrib, expected, rtol=1e-5)
        assert contrib[EU_REGION_IDX] > 0.0
        # Units sanity: implied carbon price inside a plausible band ($/tCO2).
        eu_price = mac[EU_REGION_IDX]
        assert 1.0 < eu_price < 600.0, eu_price

        # Budget: with CBAM off, all transfers are financed by the contribution.
        assert jnp.allclose(
            s_g1["transfer_received"].sum(), contrib.sum(), rtol=1e-5
        )
        assert s_g1["transfer_received"][EU_REGION_IDX] == 0.0

        # Fiscal outlay is real: EU consumption falls by exactly the contribution;
        # recipients gain their equal split.
        c_base = s_base["aggregate_consumption"]
        c_g1 = s_g1["aggregate_consumption"]
        assert jnp.allclose(
            c_g1[EU_REGION_IDX],
            c_base[EU_REGION_IDX] - contrib[EU_REGION_IDX],
            rtol=1e-5,
        )
        non_eu = jnp.arange(MRIO_NUM_REGIONS) != EU_REGION_IDX
        assert jnp.all(c_g1[non_eu] >= c_base[non_eu])


# ---------------------------------------------------------------------------
# M1 — MRIOClubMediator
# ---------------------------------------------------------------------------


def _mediator_env(mrio_params, **overrides):
    kwargs = dict(
        region_params=mrio_params, cbam_tariff_rate=0.8, **_MRIO_KWARGS,
    )
    kwargs.update(overrides)
    return MRIOClubMediator(**kwargs)


def _mediator_actions(env, join_mask=None, mitigation_levels=None):
    """Fixed actions for the mediator env (masks are NOT enforced here)."""
    actions = _zero_actions(env)
    for i in range(env.num_regions):
        agent = i_to_agent_str(i)
        _set_action(actions, agent, "savings_rate", 2)
        mit = mitigation_levels[i] if mitigation_levels is not None else i + 1
        _set_action(actions, agent, "mitigation_rate", mit)
        if join_mask is not None:
            _set_action(actions, agent, "club_join", join_mask[i])
    return actions


class TestM1ClubMediator:
    def test_structural_smoke(self, mrio_params):
        """Reset, matching obs shapes across roles, 2 full cycles, mediator reward."""
        env = _mediator_env(mrio_params)
        obs, state = env.reset_env(KEY)
        assert MEDIATOR in obs
        assert (
            obs[MEDIATOR].observation.shape
            == obs[i_to_agent_str(0)].observation.shape
        )
        actions = env.sample_action(KEY)
        for t in range(6):
            (obs, reward, _, _, _), state = env.step_env(KEY, state, actions)
            assert MEDIATOR in reward
            assert jnp.isfinite(reward[MEDIATOR])
        assert "club_revenue_share" in state

    def test_fixed_params_match_anchor_club(self, mrio_params):
        """Mediator with fixed (rate, 0) ≡ MRIOClubCBAM with anchor offering rate.

        Canonical M1 null: the mediator machinery reduces to the validated
        Phase 2E anchor-proposal club when the designed terms coincide.
        """
        rate_level = 5  # → club_rate = 0.5
        club = MRIOClubCBAM(
            region_params=mrio_params, cbam_tariff_rate=0.8, **_MRIO_KWARGS,
        )
        med = _mediator_env(
            mrio_params, fixed_club_params=(rate_level / 10.0, 0.0)
        )

        a_club = _default_actions(club)
        for i in range(club.num_regions):
            agent = i_to_agent_str(i)
            _set_action(a_club, agent, "proposal", rate_level)
            _set_action(a_club, agent, "proposal_decisions", 1)  # everyone joins
        a_med = _mediator_actions(med, join_mask=[1] * med.num_regions)

        _, s_club = club.reset_env(KEY)
        _, s_med = med.reset_env(KEY)
        for t in range(6):  # 2 full propose/evaluate/climate cycles
            s_club, r_club = _step(club, s_club, a_club)
            s_med, r_med = _step(med, s_med, a_med)
            assert jnp.array_equal(s_club["club_membership"], s_med["club_membership"])
            assert jnp.allclose(
                s_club["club_mitigation_rate"], s_med["club_mitigation_rate"]
            )
            for k in _NULL_CHECK_KEYS:
                assert jnp.allclose(s_club[k], s_med[k], atol=1e-6), (t, k)
            for i in range(club.num_regions):
                agent = i_to_agent_str(i)
                assert jnp.allclose(r_club[agent], r_med[agent], atol=1e-6)

    def test_revenue_share_routing(self, mrio_params):
        """club_revenue_share recycles the pool to non-members only, on budget."""
        rs = 0.5
        med = _mediator_env(
            mrio_params,
            fixed_club_params=(0.3, rs),
            transfer_allocation="equal",
        )
        # Half the regions join (EU always a member); non-members keep μ low so
        # the differential club CBAM actually levies a cost.
        join = [1 if i % 2 == 0 else 0 for i in range(med.num_regions)]
        mit = [2 if join[i] else 1 for i in range(med.num_regions)]
        actions = _mediator_actions(med, join_mask=join, mitigation_levels=mit)

        state, _ = _rollout(med, actions, 3)  # propose, evaluate, climate

        membership = state["club_membership"]
        assert bool(membership[EU_REGION_IDX])
        assert jnp.allclose(state["club_revenue_share"], rs)

        pool = state["cbam_cost_all_regions"].sum()
        assert pool > 0.0
        transfers = state["transfer_received"]
        assert jnp.all(transfers[membership] == 0.0)  # members never receive
        assert jnp.allclose(transfers.sum(), rs * pool, rtol=1e-5)
        assert jnp.all(transfers[~membership] > 0.0)  # equal split over outsiders

    @pytest.mark.parametrize(
        "mode", ["emissions", "members", "utilitarian", "rawlsian", "composite"]
    )
    def test_reward_modes(self, mrio_params, mode):
        env = _mediator_env(mrio_params, mediator_reward_mode=mode)
        actions = _mediator_actions(env, join_mask=[1] * env.num_regions)
        state, reward = _rollout(env, actions, 3)  # ends on a climate step

        r = reward[MEDIATOR]
        assert jnp.isfinite(r)
        if mode == "emissions":
            assert r == -state["global_emissions"] * env.mediator_reward_scale
            assert r < 0.0
        elif mode == "members":
            assert jnp.allclose(
                r, jnp.mean(state["club_membership"].astype(jnp.float32))
            )
        elif mode == "utilitarian":
            assert jnp.allclose(
                r, jnp.sum(state["utility_all_regions"]) * env.mediator_reward_scale
            )
        elif mode == "rawlsian":
            assert jnp.allclose(
                r, jnp.min(state["utility_all_regions"]) * env.mediator_reward_scale
            )
        elif mode == "composite":
            w_t, w_e, w_m = env.composite_weights
            pc = state["aggregate_consumption"] / (
                state["labor_all_regions"] + 1e-8
            )
            expected = (
                w_t * (-state["global_emissions"] * env.mediator_reward_scale)
                + w_e * (-gini(pc))
                + w_m * jnp.mean(state["club_membership"].astype(jnp.float32))
            )
            assert jnp.allclose(r, expected)


# ---------------------------------------------------------------------------
# M2 preview — new reward modes on the core club mediator
# ---------------------------------------------------------------------------


class TestM2PreviewCoreClub:
    CORE_NUM_REGIONS = 3

    @pytest.fixture(scope="class")
    def core_params(self):
        return load_region_yamls(self.CORE_NUM_REGIONS)

    @pytest.mark.parametrize("mode", ["utilitarian", "rawlsian", "composite"])
    def test_new_reward_modes(self, core_params, mode):
        from club.env import MEDIATOR as CORE_MEDIATOR
        from club.env import RiceClubMediator

        env = RiceClubMediator(
            region_params=core_params,
            num_regions=self.CORE_NUM_REGIONS,
            mediator_reward_mode=mode,
            fixed_club_params=(0.3, 0.2),
        )
        _, state = env.reset_env(KEY)
        actions = _zero_actions(env)
        for i in range(self.CORE_NUM_REGIONS):
            agent = i_to_agent_str(i)
            _set_action(actions, agent, "savings_rate", 2)
            _set_action(actions, agent, "mitigation_rate", i + 1)
            _set_action(actions, agent, "club_join", 1)
        for _ in range(3):
            state, reward = _step(env, state, actions)

        r = reward[CORE_MEDIATOR]
        assert jnp.isfinite(r)
        if mode == "utilitarian":
            assert jnp.allclose(
                r, jnp.sum(state["utility_all_regions"]) * env.mediator_reward_scale
            )
        elif mode == "rawlsian":
            assert jnp.allclose(
                r, jnp.min(state["utility_all_regions"]) * env.mediator_reward_scale
            )
        elif mode == "composite":
            w_t, w_e, w_m = env.composite_weights
            pc = state["aggregate_consumption"] / (
                state["labor_all_regions"] + 1e-8
            )
            expected = (
                w_t * (-state["global_emissions"] * env.mediator_reward_scale)
                + w_e * (-gini(pc))
                + w_m * jnp.mean(state["club_membership"])
            )
            assert jnp.allclose(r, expected)


# ---------------------------------------------------------------------------
# gini helper
# ---------------------------------------------------------------------------


def test_gini_known_values():
    assert jnp.allclose(gini(jnp.ones(5)), 0.0, atol=1e-6)
    # All mass on one unit of n → G = (n-1)/n
    assert jnp.allclose(gini(jnp.array([0.0, 0.0, 0.0, 1.0])), 0.75, atol=1e-4)
