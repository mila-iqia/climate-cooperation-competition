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
from rice_n.params import (
    MRIOData,
    load_mrio,
    sector_scope_tiers,
)
from rice_n.wrappers import (
    CBAMClubs,
    CBAMPenalty,
    EndogenousCBAMDesign,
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
    data = kwargs.pop("data", make_data())
    abatement = TransitionCostAbatement(
        base_fn=abatement_cost_fn,
        coefficient=transition_cost,
    )
    trade = MRIOTrade(data=data, cbam=cbam, **kwargs)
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


def test_costly_diversion_null_matches_baseline():
    baseline = make_env()
    explicit_null = make_env(
        trade_demand_elasticity=None,
        diversion_cost_coef=0.0,
    )
    toward_row = jnp.full((3, 2, 3), 0.5).at[1, 0, 2].set(1.0).reshape(3, -1)
    decisions = decide() | {"export_reallocation": toward_row}
    _, baseline_state = baseline.reset(KEY)
    _, null_state = explicit_null.reset(KEY)
    for _ in range(3):
        baseline_state = baseline.advance(KEY, baseline_state, decisions)
        null_state = explicit_null.advance(KEY, null_state, decisions)
    for left, right in zip(
        jax.tree.leaves(baseline_state),
        jax.tree.leaves(null_state),
        strict=True,
    ):
        assert jnp.allclose(left, right, atol=1e-6)
    np.testing.assert_allclose(null_state["trade_prices"], 1.0, atol=1e-6)
    np.testing.assert_allclose(
        null_state["diversion_cost_all_regions"], 0.0, atol=1e-6
    )

    paid_null = advance(
        make_env(pay_for_trade=True, cbam_tariff_rate=0.0), decisions
    )
    imports = paid_null["gross_imports"]
    np.testing.assert_allclose(
        paid_null["trade_income_all_regions"],
        imports.sum(axis=0) - imports.sum(axis=1),
        atol=1e-5,
    )


def test_trade_demand_elasticity_validation():
    with pytest.raises(ValueError, match="pay_for_trade"):
        make_env(trade_demand_elasticity=2.0, pay_for_trade=False)
    for elasticity in (1.0, 0.5, 0.0, -1.0):
        with pytest.raises(ValueError, match="greater than 1"):
            make_env(
                trade_demand_elasticity=elasticity,
                pay_for_trade=True,
            )
    with pytest.raises(ValueError, match="non-negative"):
        make_env(diversion_cost_coef=-0.1)


def test_terms_of_trade_price_drop_and_conservation():
    env = make_env(
        pay_for_trade=True,
        trade_demand_elasticity=2.0,
        cbam_tariff_rate=0.0,
    )
    flat_price_env = make_env(pay_for_trade=True, cbam_tariff_rate=0.0)
    baseline_decisions = decide(reallocation=0.5)
    baseline = advance(env, baseline_decisions)
    flat_baseline = advance(flat_price_env, baseline_decisions)
    np.testing.assert_allclose(baseline["trade_prices"], 1.0, atol=1e-6)
    np.testing.assert_allclose(
        baseline["trade_income_all_regions"],
        flat_baseline["trade_income_all_regions"],
        atol=1e-6,
    )

    toward_row = jnp.full((3, 2, 3), 0.5).at[1, 0, 2].set(1.0).reshape(3, -1)
    diverted_decisions = baseline_decisions | {"export_reallocation": toward_row}
    state = advance(env, diverted_decisions)
    flat_diverted = advance(flat_price_env, diverted_decisions)
    assert state["trade_prices"][1, 2, 0] < 1.0
    assert state["trade_prices"][1, 0, 0] > 1.0
    # Diversion must reduce the diverting exporter's revenue and benefit RoW buyers
    assert (
        state["trade_income_all_regions"][1]
        < flat_diverted["trade_income_all_regions"][1]
    )
    assert (
        state["trade_income_all_regions"][2]
        > flat_diverted["trade_income_all_regions"][2]
    )
    np.testing.assert_allclose(
        state["trade_income_all_regions"].sum(), 0.0, atol=1e-5
    )


def test_quadratic_diversion_cost_formula_and_conservation():
    env = make_env(diversion_cost_coef=0.5, cbam_tariff_rate=0.0)
    free = make_env(cbam_tariff_rate=0.0)
    toward_row = jnp.full((3, 2, 3), 0.5).at[1, 0, 2].set(1.0).reshape(3, -1)
    decisions = decide() | {"export_reallocation": toward_row}
    state = advance(env, decisions)
    free_state = advance(free, decisions)
    assert "diversion_cost_all_regions" in env.features(state)

    cost = state["diversion_cost_all_regions"]
    assert cost[1] > 0.0
    np.testing.assert_allclose(np.asarray(cost)[[0, 2]], 0.0, atol=1e-6)

    exports = state["trade_flows"].sum(axis=1)
    change = state["dest_alloc_current"] - env.trade.data.destination_shares
    expected = (
        0.5
        * 0.5
        * (exports * jnp.square(change).sum(axis=2)).sum(axis=1)
    )
    np.testing.assert_allclose(cost, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        state["trade_income_all_regions"],
        free_state["trade_income_all_regions"] - cost,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        state["trade_income_all_regions"].sum(),
        -cost.sum(),
        atol=1e-5,
    )


def test_diversion_cost_hysteresis_across_steps():
    env = make_env(diversion_cost_coef=0.5, cbam_tariff_rate=0.0)
    toward_row = jnp.full((3, 2, 3), 0.5).at[1, 0, 2].set(1.0).reshape(3, -1)
    diverted = decide() | {"export_reallocation": toward_row}
    _, state = env.reset(KEY)

    state = env.advance(KEY, state, diverted)
    assert state["diversion_cost_all_regions"][1] > 0.0
    state = env.advance(KEY, state, diverted)
    np.testing.assert_allclose(
        state["diversion_cost_all_regions"], 0.0, atol=1e-6
    )
    state = env.advance(KEY, state, decide(reallocation=0.5))
    assert state["diversion_cost_all_regions"][1] > 0.0


def test_costly_diversion_jit_and_grad_finite():
    data = make_data()
    # Include a zero-baseline off-diagonal destination share as in real Eora2 bundles
    zero_dest = np.array(data.destination_shares, copy=True)
    zero_dest[1, 0, 0] = 1.0
    zero_dest[1, 0, 2] = 0.0
    sparse_data = MRIOData(
        output_shares=data.output_shares,
        export_shares=data.export_shares,
        destination_shares=zero_dest,
        emissions_intensity=data.emissions_intensity,
        sectors=data.sectors,
    )
    env = Rice(
        PARAMS,
        trade=MRIOTrade(
            data=sparse_data,
            cbam=DifferentialCBAM(EU),
            pay_for_trade=True,
            trade_demand_elasticity=2.0,
            diversion_cost_coef=0.5,
            cbam_tariff_rate=0.0,
        ),
    )
    _, initial = env.reset(KEY)

    def objective(reallocation):
        decisions = decide() | {"export_reallocation": reallocation}
        state = env.advance(KEY, initial, decisions)
        return state["aggregate_consumption"][1]

    for extreme in (0.0, 1.0):
        reallocation = (
            jnp.full((3, 2, 3), 0.5).at[1, 0, 2].set(extreme).reshape(3, -1)
        )
        value = jax.jit(objective)(reallocation)
        gradient = jax.jit(jax.grad(objective))(reallocation)
        assert jnp.isfinite(value)
        assert jnp.isfinite(gradient).all()
        assert jnp.any(gradient != 0.0)


def test_pay_for_trade_importer_budget_cap_prevents_negative_capital():
    # Flood a small importer (region 2) with all exports at high elasticity
    data = make_data()
    high_export_data = MRIOData(
        output_shares=data.output_shares,
        export_shares=np.full((3, 2), 0.8, np.float32),
        destination_shares=data.destination_shares,
        emissions_intensity=data.emissions_intensity,
        sectors=data.sectors,
    )
    env = Rice(
        PARAMS,
        trade=MRIOTrade(
            data=high_export_data,
            cbam=DifferentialCBAM(EU),
            pay_for_trade=True,
            trade_demand_elasticity=5.6,
            cbam_tariff_rate=0.0,
        ),
    )
    flood_r2 = jnp.full((3, 2, 3), 0.0).at[:, :, 2].set(1.0).reshape(3, -1)
    decisions = {
        "savings_rate": jnp.full(3, 0.5),
        "mitigation_rate": jnp.full(3, 0.1),
        "export_reallocation": flood_r2,
    }
    _, state = env.reset(KEY)
    for _ in range(5):
        state = env.advance(KEY, state, decisions)
        assert jnp.isfinite(state["capital_all_regions"]).all()
        assert (state["capital_all_regions"] > 0.0).all()
        assert (state["investment_all_regions"] >= 0.0).all()
        np.testing.assert_allclose(
            state["trade_income_all_regions"].sum(), 0.0, atol=1e-5
        )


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


def test_load_mrio_embodied_and_scope_tiers(tmp_path):
    cbam_sectors = (
        "Petroleum, Chemical and Non-Metallic Mineral Products",
        "Metal Products",
        "Electricity, Gas and Water",
    )
    dirty_sectors = (
        "Other Manufacturing",
        "Transport Equipment",
        "Construction",
        "Mining and Quarrying",
    )
    write_design_bundle(tmp_path, cbam_sectors + dirty_sectors + ("Other",))
    data = load_mrio(tmp_path, sectors="dirty-specific", load_embodied=True)

    assert data.embodied_emissions_intensity is not None
    assert np.isfinite(data.embodied_emissions_intensity).all()
    assert (data.embodied_emissions_intensity >= data.emissions_intensity).all()
    np.testing.assert_allclose(data.emissions_intensity, 0.2)
    np.testing.assert_allclose(data.embodied_emissions_intensity, 0.3)
    masks = sector_scope_tiers(data.sectors)
    assert masks.shape == (4, 8)
    assert len({tuple(row) for row in masks}) == 4
    np.testing.assert_array_equal(masks.sum(axis=1), [0, 3, 7, 8])

    cbam_specific = sector_scope_tiers(
        (*cbam_sectors, "other")
    )
    np.testing.assert_array_equal(cbam_specific[1], cbam_specific[2])


def write_design_bundle(path, sectors):
    sectors = np.asarray(sectors)
    regions = 2
    destinations = np.zeros((regions, len(sectors), regions), dtype=np.float32)
    destinations[0, :, 1] = 1.0
    destinations[1, :, 0] = 1.0
    np.savez(
        path / "mrio_bundle.npz",
        sectors=sectors,
        output_shares=np.full((regions, len(sectors)), 1 / len(sectors), np.float32),
        export_shares=np.full((regions, len(sectors)), 0.2, np.float32),
        destination_shares=destinations,
        **{
            f"intensity_{scope}_co2-fossil": np.full(
                (regions, len(sectors)), value, np.float32
            )
            for scope, value in (("direct", 0.2), ("embodied", 0.3))
        },
    )


def make_embodied_data():
    data = make_data()
    return MRIOData(
        output_shares=data.output_shares,
        export_shares=data.export_shares,
        destination_shares=data.destination_shares,
        emissions_intensity=data.emissions_intensity,
        sectors=("cbam", "dirty"),
        embodied_emissions_intensity=data.emissions_intensity + 0.2,
    )


def test_cbam_scope_and_depth_null_and_monotone():
    data = make_embodied_data()
    env = make_env(data=data)
    _, initial = env.reset(KEY)
    decisions = decide()

    baseline = env.advance(KEY, initial, decisions)
    direct_state = env.advance(
        KEY,
        {
            **initial,
            "sector_coverage": jnp.ones(data.num_sectors),
            "cbam_emissions_depth": jnp.asarray(0.0),
        },
        decisions,
    )
    np.testing.assert_allclose(
        direct_state["cbam_cost_all_regions"],
        baseline["cbam_cost_all_regions"],
        atol=1e-6,
    )

    masks = sector_scope_tiers(data.sectors)
    costs = []
    for mask in (masks[0], masks[1], masks[2], masks[3]):
        state = env.advance(
            KEY,
            {
                **initial,
                "sector_coverage": jnp.asarray(mask),
                "cbam_emissions_depth": jnp.asarray(1.0),
            },
            decisions,
        )
        costs.append(state["cbam_cost_all_regions"].sum())
    np.testing.assert_allclose(costs[0], 0.0, atol=1e-6)
    assert costs[1] <= costs[2] <= costs[3]

    embodied = env.advance(
        KEY,
        {
            **initial,
            "sector_coverage": jnp.ones(data.num_sectors),
            "cbam_emissions_depth": jnp.asarray(1.0),
        },
        decisions,
    )
    assert embodied["cbam_cost_all_regions"].sum() > direct_state[
        "cbam_cost_all_regions"
    ].sum()


def test_mrv_cost_null_and_conservation():
    data = make_embodied_data()
    no_mrv_env = make_env(data=data, mrv_cost_coef=0.0)
    mrv_env = make_env(
        data=data,
        mrv_cost_coef=0.008,
        mrv_scope_multiplier=2.0,
        mrv_depth_multiplier=3.0,
        diversion_cost_coef=0.5,
        pay_for_trade=True,
        trade_demand_elasticity=2.0,
    )
    decisions = decide()
    _, no_mrv_initial = no_mrv_env.reset(KEY)
    _, mrv_initial = mrv_env.reset(KEY)
    coverage = jnp.asarray(sector_scope_tiers(data.sectors)[3])
    mrv_initial = {
        **mrv_initial,
        "sector_coverage": coverage,
        "cbam_emissions_depth": jnp.asarray(0.0),
    }

    no_mrv = no_mrv_env.advance(KEY, no_mrv_initial, decisions)
    charged = mrv_env.advance(KEY, mrv_initial, decisions)
    np.testing.assert_allclose(no_mrv["mrv_cost_all_regions"], 0.0, atol=1e-6)
    cost = charged["mrv_cost_all_regions"]
    assert cost[EU] > 0.0
    np.testing.assert_allclose(np.asarray(cost)[1:], 0.0, atol=1e-6)
    np.testing.assert_allclose(
        charged["trade_income_all_regions"].sum(),
        -(
            charged["diversion_cost_all_regions"].sum()
            + charged["mrv_cost_all_regions"].sum()
        ),
        atol=1e-5,
    )

    none_scope = mrv_env.advance(
        KEY,
        {
            **mrv_initial,
            "sector_coverage": jnp.zeros(data.num_sectors),
        },
        decisions,
    )
    np.testing.assert_allclose(none_scope["mrv_cost_all_regions"], 0.0, atol=1e-6)

    costs_by_design = []
    for scope_index, depth in ((1, 0.0), (2, 0.0), (3, 0.0), (3, 1.0)):
        design_state = {
            **mrv_initial,
            "sector_coverage": jnp.asarray(
                sector_scope_tiers(data.sectors)[scope_index]
            ),
            "cbam_emissions_depth": jnp.asarray(depth),
        }
        design = mrv_env.advance(KEY, design_state, decisions)
        costs_by_design.append(design["mrv_cost_all_regions"].sum())
    assert costs_by_design[0] < costs_by_design[1] <= costs_by_design[2]
    assert costs_by_design[2] < costs_by_design[3]

    # Active CBAM still incurs MRV verification costs even when exporters fully mitigate
    zero_rev = mrv_env.advance(
        KEY, mrv_initial, decide(mitigation=(0.8, 1.0, 1.0))
    )
    np.testing.assert_allclose(zero_rev["cbam_revenue"], 0.0, atol=1e-6)
    assert zero_rev["mrv_cost_all_regions"][EU] > 0.0

    # Inactive CBAM (cbam_tariff_rate=0) incurs no MRV cost
    off_mrv = mrv_env.advance(
        KEY,
        {**mrv_initial, "cbam_tariff_rate": jnp.asarray(0.0)},
        decisions,
    )
    np.testing.assert_allclose(off_mrv["mrv_cost_all_regions"], 0.0, atol=1e-6)


def test_endogenous_cbam_design_wrapper_masks_and_step():
    data = make_embodied_data()
    masks = tuple(
        tuple(float(value) for value in row)
        for row in sector_scope_tiers(data.sectors)
    )
    with pytest.raises(ValueError, match="num_sectors"):
        EndogenousCBAMDesign(
            make_env(data=data),
            eu_region=EU,
            scope_masks=((0.0,), (1.0,)),
        )

    env = EndogenousCBAMDesign(
        make_env(data=data),
        eu_region=EU,
        scope_masks=masks,
    )
    _, initial = env.reset(KEY)
    action_masks = env.action_masks(initial)
    np.testing.assert_array_equal(action_masks["cbam_scope"][EU], True)
    np.testing.assert_array_equal(action_masks["cbam_depth"][EU], True)
    np.testing.assert_array_equal(action_masks["cbam_scope"][1:, 0], True)
    np.testing.assert_array_equal(action_masks["cbam_scope"][1:, 1:], False)
    np.testing.assert_array_equal(action_masks["cbam_depth"][1:, 0], True)
    np.testing.assert_array_equal(action_masks["cbam_depth"][1:, 1:], False)

    decisions = decide() | {
        "cbam_scope": jnp.array([3, 0, 0]),
        "cbam_depth": jnp.array([2, 0, 0]),
    }
    state = jax.jit(lambda current: env.advance(KEY, current, decisions))(initial)
    np.testing.assert_array_equal(state["sector_coverage"], masks[3])
    np.testing.assert_allclose(state["cbam_emissions_depth"], 1.0)
    np.testing.assert_array_equal(state["cbam_scope_choice"], 3)
    np.testing.assert_array_equal(state["cbam_depth_choice"], 2)
    assert all(
        jnp.isfinite(value).all() for value in jax.tree.leaves(state)
    )

    # Full jaxnasium rollout (action_space, observation_space, step_env)
    rewards, truncated, states = run_episode(env)
    assert truncated[-1] and not truncated[:-1].any()
    assert all(
        jnp.isfinite(value).all() for value in jax.tree.leaves((rewards, states))
    )

    # climate_weight > 0 responds dynamically to emissions under default DiceCarbon
    climate_env = EndogenousCBAMDesign(
        make_env(data=data),
        eu_region=EU,
        scope_masks=masks,
        climate_weight=0.1,
    )
    _, init_c = climate_env.reset(KEY)
    low_mit = climate_env.advance(
        KEY,
        init_c,
        decide(mitigation=(0.8, 0.1, 0.1))
        | {"cbam_scope": jnp.array([1, 0, 0]), "cbam_depth": jnp.array([0, 0, 0])},
    )
    high_mit = climate_env.advance(
        KEY,
        init_c,
        decide(mitigation=(0.8, 0.9, 0.9))
        | {"cbam_scope": jnp.array([1, 0, 0]), "cbam_depth": jnp.array([0, 0, 0])},
    )
    low_penalty = env.rewards(low_mit, init_c)[EU] - climate_env.rewards(low_mit, init_c)[EU]
    high_penalty = env.rewards(high_mit, init_c)[EU] - climate_env.rewards(high_mit, init_c)[EU]
    assert low_penalty > high_penalty > 0.0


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

