import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_rice_n import KEY, run_episode

from rice_n import Rice, load_params
from rice_n.experiment import simulate
from rice_n.components import (
    ClubCBAM,
    DifferentialCBAM,
    FlatCBAM,
    MRIOTrade,
    TransitionCostAbatement,
    backstop_abatement_cost,
    by_effort,
    equally,
    marginal_abatement_cost,
)
from rice_n.params import MRIOData, load_mrio
from rice_n.wrappers import (
    CBAMClubs,
    CBAMPenalty,
    PLSShield,
    SectoralCBAMClubs,
    ActionWindow,
    DiffReward,
    MitigationSchedule,
)

PARAMS = load_params(3)
EU = 0


def make_data():
    """Three regions and two sectors, of which the first is dirty."""
    destinations = np.full((3, 2, 3), 0.5, np.float32)
    destinations[np.arange(3), :, np.arange(3)] = 0.0
    return MRIOData(
        output_shares=np.full((3, 2), 0.5, np.float32),
        export_shares=np.full((3, 2), 0.2, np.float32),
        destination_shares=destinations,
        emissions_intensity=np.tile(np.array([0.3, 0.01], np.float32), (3, 1)),
        sectors=("dirty", "other"),
    )


def make_env(cbam=DifferentialCBAM(EU), **kwargs):
    num_action_levels = kwargs.pop("num_action_levels", 10)
    transition_cost = kwargs.pop("transition_cost", 0.0)
    abatement_cost_fn = kwargs.pop("abatement_cost_fn", backstop_abatement_cost)
    abatement = TransitionCostAbatement(
        base_fn=abatement_cost_fn,
        coefficient=transition_cost,
    )
    trade = MRIOTrade(data=make_data(), cbam=cbam, **kwargs)
    return Rice(
        PARAMS,
        trade=trade,
        abatement_cost_fn=abatement,
        num_action_levels=num_action_levels,
    )


def decide(mitigation=(0.8, 0.1, 0.4), reallocation=0.5):
    return {
        "savings_rate": jnp.full(3, 0.2),
        "mitigation_rate": jnp.array(mitigation),
        "export_reallocation": jnp.full((3, 6), reallocation),
    }


def advance(env, decisions, steps=1):
    _, state = env.reset(KEY)
    for _ in range(steps):
        state = env.advance(KEY, state, decisions)
    return state


def test_exports_add_up():
    state = advance(make_env(), decide())
    flows = state["trade_flows"]
    exports = state["gross_output_all_regions"] * 0.2
    np.testing.assert_allclose(flows.sum(axis=(1, 2)), exports, rtol=1e-5)
    np.testing.assert_array_equal(jnp.diagonal(state["gross_imports"]), 0.0)
    np.testing.assert_allclose(state["dest_alloc_current"].sum(axis=2), 1.0, rtol=1e-5)


def test_reallocation_moves_exports():
    toward_eu = jnp.full((3, 2, 3), 0.5).at[1, 0, EU].set(1.0).reshape(3, -1)
    state = advance(make_env(), decide() | {"export_reallocation": toward_eu})
    shares = state["dest_alloc_current"]
    assert shares[1, 0, EU] > 0.9
    np.testing.assert_allclose(shares[1, 1, EU], 0.5, rtol=1e-5)


@pytest.mark.parametrize("cbam", [FlatCBAM(EU), DifferentialCBAM(EU)])
def test_cbam(cbam):
    state = advance(make_env(cbam), decide())
    cost = state["cbam_cost_all_regions"]
    assert cost[EU] == 0 and cost[1] > cost[2] > 0  # region 1 mitigates less
    np.testing.assert_allclose(state["cbam_revenue"][EU], cost.sum(), rtol=1e-5)
    off = advance(make_env(cbam, cbam_tariff_rate=0.0), decide())
    np.testing.assert_array_equal(off["cbam_cost_all_regions"], 0.0)


def test_differential_cbam_uses_physical_intensity_and_residual_emissions():
    env = make_env(DifferentialCBAM(EU))
    _, initial = env.reset(KEY)
    decisions = decide(mitigation=(0.8, 0.1, 0.4))
    state = env.advance(KEY, initial, decisions)
    trade_flows = state["trade_flows"]
    intensity = (
        env.trade.data.emissions_intensity
        * (initial["intensity_all_regions"] / PARAMS.xsigma_0)[:, None]
        * (1.0 - decisions["mitigation_rate"])[:, None]
    )
    prices = marginal_abatement_cost(
        PARAMS, decisions["mitigation_rate"], 1
    )
    gaps = jnp.maximum(prices[EU] - prices, 0.0).at[EU].set(0.0)
    expected = (
        trade_flows[:, EU]
        * intensity
        * (gaps / 1000.0)[:, None]
    ).sum(axis=1)
    np.testing.assert_allclose(state["cbam_cost_all_regions"], expected, rtol=1e-5)
    fully_mitigated = advance(
        env, decide(mitigation=(0.8, 1.0, 0.4))
    )
    assert fully_mitigated["cbam_cost_all_regions"][1] == 0.0


def test_mrio_trade_features_preserve_core_rice_observations():
    env = make_env()
    _, state = env.reset(KEY)
    state = env.advance(KEY, state, decide())
    features = env.features(state)
    for name in (
        "global_temperature",
        "global_carbon_mass",
        "mitigation_rates_all_regions",
        "capital_all_regions",
        "damages_all_regions",
        "trade_flows",
        "cbam_cost_all_regions",
        "cbam_tariff_rate",
    ):
        assert name in features


def test_trade_income_balances_cbam_revenue():
    env = make_env(revenue_share=0.5, allocation_fn=equally)
    state = advance(env, decide())
    np.testing.assert_allclose(
        state["trade_income_all_regions"].sum(), 0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        state["cbam_revenue"].sum(),
        state["cbam_cost_all_regions"].sum(),
        rtol=1e-5,
    )


def test_no_tariff_without_a_price_gap():
    state = advance(make_env(), decide(mitigation=(0.3, 0.3, 0.9)))
    # The regions have their own backstop price, so compare with a region that does more
    assert state["cbam_cost_all_regions"][2] == 0


def test_transfers():
    kwargs = {"revenue_share": 0.5, "allocation_fn": equally}
    state = advance(make_env(**kwargs), decide())
    pool = state["cbam_cost_all_regions"].sum() / 2
    expected = jnp.array([0.0, pool / 2, pool / 2])  # nothing to the importer
    np.testing.assert_allclose(state["transfer_received"], expected, rtol=1e-4)

    without = advance(make_env(), decide())
    more = state["aggregate_consumption"] - without["aggregate_consumption"]
    assert (more[1:] > 0).all()


def test_abatement_transfers_use_current_spending_and_enter_capital():
    transfers_env = make_env(
        revenue_share=1.0,
        allocation_fn=equally,
        transfers_for_abatement=True,
        importer_keeps_revenue=False,
    )
    baseline_env = make_env(importer_keeps_revenue=False)
    decisions = decide()
    _, initial = transfers_env.reset(KEY)
    state = transfers_env.advance(KEY, initial, decisions)
    baseline = advance(baseline_env, decisions)

    spending = (
        state["abatement_cost_all_regions"]
        * state["gross_output_all_regions"]
        / (1.0 - state["abatement_cost_all_regions"])
    )
    transfers = state["transfer_received"]
    assert (transfers[1:] > 0).all()
    assert (transfers <= spending + 1e-8).all()
    np.testing.assert_allclose(
        state["trade_income_all_regions"] - baseline["trade_income_all_regions"],
        transfers,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        state["investment_all_regions"] - baseline["investment_all_regions"],
        decisions["savings_rate"] * transfers,
        atol=1e-6,
    )


def test_transition_cost():
    env = make_env(transition_cost=10.0, cbam_tariff_rate=0.0)
    free = make_env(cbam_tariff_rate=0.0)
    _, initial = env.reset(KEY)
    state = env.advance(KEY, initial, decide())
    free_state = advance(free, decide())
    change = decide()["mitigation_rate"] - initial["mitigation_rates_all_regions"]
    transition_cost = 10.0 * (change / env.params.xDelta) ** 2
    remaining = jnp.clip(1.0 - transition_cost, 0.0, 1.0)
    np.testing.assert_allclose(
        state["gross_output_all_regions"],
        free_state["gross_output_all_regions"] * remaining,
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        state["investment_all_regions"],
        free_state["investment_all_regions"] * remaining,
        rtol=1e-6,
        atol=1e-6,
    )
    expected_capital = (
        jnp.power(1 - env.params.xdelta_K, env.params.xDelta)
        * initial["capital_all_regions"]
        + env.params.xDelta * state["investment_all_regions"]
    )
    np.testing.assert_allclose(
        state["capital_all_regions"], expected_capital, rtol=1e-6, atol=1e-6
    )


def test_transition_cost_null():
    baseline = advance(make_env(), decide())
    zero_cost = advance(make_env(transition_cost=0.0), decide())
    for baseline_leaf, zero_cost_leaf in zip(
        jax.tree.leaves(baseline), jax.tree.leaves(zero_cost), strict=True
    ):
        assert jnp.allclose(baseline_leaf, zero_cost_leaf, atol=1e-6)


def test_transition_cost_wraps_custom_abatement_fn():
    def no_abatement(params, state, mitigation_rate):
        return jnp.zeros_like(mitigation_rate)

    env = make_env(
        transition_cost=10.0,
        abatement_cost_fn=no_abatement,
        cbam_tariff_rate=0.0,
    )
    _, initial = env.reset(KEY)
    state = env.advance(KEY, initial, decide())
    change = decide()["mitigation_rate"] - initial["mitigation_rates_all_regions"]
    transition_cost = 10.0 * (change / env.params.xDelta) ** 2
    expected_output = (
        state["damages_all_regions"]
        * (1.0 - jnp.clip(transition_cost, 0.0, 1.0))
        * state["production_all_regions"]
    )
    np.testing.assert_allclose(
        state["gross_output_all_regions"], expected_output, rtol=1e-6, atol=1e-6
    )


def test_welfare_loss_is_not_for_clubs():
    with pytest.raises(ValueError, match="CBAMPenalty"):
        make_env(ClubCBAM(), welfare_loss_per_unit_tariff=1.0)


def test_cbam_clubs_reject_non_mrio_trade():
    with pytest.raises(ValueError, match="requires MRIOTrade"):
        CBAMClubs(Rice(PARAMS), anchors=(EU,))


def test_penalty():
    env = make_env()
    _, before = env.reset(KEY)
    after = env.advance(KEY, before, decide())
    difference = env.rewards(after, before) - CBAMPenalty(env, 2.0).rewards(after, before)
    np.testing.assert_allclose(
        difference, 2 * after["cbam_cost_all_regions"], atol=1e-6
    )


def test_mitigation_schedule():
    env = MitigationSchedule(make_env(), EU, (0.3, 0.6))
    rates = [advance(env, decide(), n)["mitigation_rates_all_regions"] for n in (1, 2, 3)]
    np.testing.assert_allclose([r[EU] for r in rates], [0.3, 0.6, 0.6])
    np.testing.assert_allclose([r[1] for r in rates], 0.1)


def test_random_cbam_rate_is_sampled_in_reset_state():
    from rice_n.wrappers import RandomCBAMRate

    env = RandomCBAMRate(make_env(), rates=(0.0, 0.7))
    _, state = env.reset(KEY)
    assert float(state["cbam_tariff_rate"]) in (0.0, 0.7)


def test_simulate():
    env = MitigationSchedule(make_env(), EU, (0.3, 0.6))
    policy = {"savings_rate": 0.2, "mitigation_rate": 0.1, "export_reallocation": 0.5}
    episode = simulate(env, policy)
    np.testing.assert_allclose(episode["mitigation_rates_all_regions"][-1], [0.6, 0.1, 0.1])


def test_club():
    env = CBAMClubs(make_env(ClubCBAM()), anchors=(EU,))
    accept = jnp.zeros((3, 3), dtype=int).at[2, EU].set(1)  # only region 2 joins
    decisions = decide(mitigation=(0.6, 0.0, 0.6)) | {
        "proposal": jnp.full(3, 0.6),
        "proposal_decisions": accept,
    }
    state = advance(env, decisions, steps=3)  # propose, evaluate, act
    np.testing.assert_array_equal(state["club_id"], [EU, -1, EU])
    cost = state["cbam_cost_all_regions"]
    assert cost[1] > 0 and cost[EU] == cost[2] == 0
    np.testing.assert_allclose(state["cbam_revenue"], [cost[1] / 2, 0, cost[1] / 2])
    # Members have to mitigate at the rate of the club
    lowest = env.action_masks(state)["mitigation_rate"].argmax(axis=1)
    np.testing.assert_array_equal(lowest, [6, 0, 6])


@pytest.mark.parametrize("levels", [10, None])
@pytest.mark.parametrize("scenario", ["cbam", "club", "sectoral_club"])
def test_episode(scenario, levels):
    clubs = {"club": CBAMClubs, "sectoral_club": SectoralCBAMClubs}
    env = make_env(
        ClubCBAM() if scenario in clubs else DifferentialCBAM(EU),
        num_action_levels=levels,
        revenue_share=0.5,
        allocation_fn=by_effort,
        transfers_for_abatement=True,
    )
    if scenario in clubs:
        env = clubs[scenario](env, anchors=(EU, 1))
    if levels:
        env = ActionWindow(env, 1)
    env = CBAMPenalty(DiffReward(env))
    rewards, truncated, states = run_episode(env)
    assert truncated[-1] and not truncated[:-1].any()
    for value in jax.tree.leaves((rewards, states)):
        assert jnp.isfinite(value).all()


def write_bundle(path):
    regions, sectors = 2, np.array(
        ["Agriculture", "Metal Products", "Construction"]
    )
    destinations = np.zeros((regions, len(sectors), regions), dtype=np.float32)
    destinations[0, :, 1] = 1.0
    destinations[1, :, 0] = 1.0
    bundle = {
        "regions": np.array(["A", "B"]),
        "sectors": sectors,
        "output_shares": np.full((regions, len(sectors)), 1 / 3, np.float32),
        "export_shares": np.full((regions, len(sectors)), 0.2, np.float32),
        "destination_shares": destinations,
        "intensity_direct_co2-fossil": np.full((regions, len(sectors)), 0.2, np.float32),
        "intensity_embodied_co2-fossil": np.full((regions, len(sectors)), 0.3, np.float32),
        "intensity_direct_ghg": np.full((regions, len(sectors)), 0.4, np.float32),
        "intensity_embodied_ghg": np.full((regions, len(sectors)), 0.5, np.float32),
        "metadata_json": np.array("{}"),
    }
    np.savez(path / "mrio_bundle.npz", **bundle)


@pytest.mark.parametrize(
    ("scope", "category", "expected"),
    [
        ("direct", "co2-fossil", 0.2),
        ("embodied", "co2-fossil", 0.3),
        ("direct", "ghg", 0.4),
        ("embodied", "ghg", 0.5),
    ],
)
def test_load_mrio_selects_scope_and_satellite(tmp_path, scope, category, expected):
    write_bundle(tmp_path)
    data = load_mrio(
        tmp_path, emissions_scope=scope, satellite_category=category
    )
    np.testing.assert_allclose(data.emissions_intensity, expected)
    assert data.emissions_scope == scope
    assert data.satellite_category == category


def test_load_mrio_groups_sectors_without_rescaling(tmp_path):
    write_bundle(tmp_path)
    data = load_mrio(tmp_path, sectors="dirty-specific")
    assert data.sectors == ("Metal Products", "Construction", "other")
    np.testing.assert_allclose(data.emissions_intensity, 0.2)
    np.testing.assert_allclose(data.output_shares.sum(axis=1), 1.0)


def test_cbam_club_pls_allows_defection_and_sanctions_via_cbam():
    env = PLSShield(
        CBAMClubs(
            make_env(ClubCBAM()), anchors=(EU,), enforce_mitigation_mask=False
        ),
        strength=0.8,
        mode="constant",
    )
    accept = jnp.zeros((3, 3), dtype=int).at[2, EU].set(1)  # region 2 joins EU club
    # Region 2 defects to 0.1 despite club proposal 0.6
    decisions = decide(mitigation=(0.6, 0.0, 0.1)) | {
        "proposal": jnp.full(3, 0.6),
        "proposal_decisions": accept,
    }
    state = advance(env, decisions, steps=3)
    masks = env.action_masks(state)["mitigation_rate"]
    np.testing.assert_allclose(masks[2, :6], 0.2, atol=1e-6)
    np.testing.assert_allclose(masks[2, 6:], 1.0, atol=1e-6)
    np.testing.assert_allclose(masks[1], 1.0, atol=1e-6)
    # Defecting club member 2 incurs CBAM cost; complying anchor EU does not
    assert state["cbam_cost_all_regions"][2] > 0
    assert state["cbam_cost_all_regions"][EU] == 0

