import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_rice_n import KEY, run_episode

from rice_n import load_params
from rice_n.experiment import simulate
from rice_n.extensions.mrio import (
    CBAMClubs,
    CBAMPenalty,
    ClubCBAM,
    DifferentialCBAM,
    FlatCBAM,
    MRIOData,
    RiceMRIO,
    SectoralCBAMClubs,
    by_effort,
    equally,
    load_mrio,
)
from rice_n.wrappers import ActionWindow, DiffReward, MitigationSchedule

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
    return RiceMRIO(PARAMS, data=make_data(), cbam=cbam, **kwargs)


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
    exports = state["production_all_regions"] * 0.2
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
    off = advance(make_env(cbam, cbam_tariff_rates=(0.0,)), decide())
    np.testing.assert_array_equal(off["cbam_cost_all_regions"], 0.0)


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
    np.testing.assert_allclose(more, expected, atol=1e-5)


def test_transition_cost():
    env, free = make_env(transition_cost=10.0), make_env()
    _, initial = env.reset(KEY)
    state = env.advance(KEY, initial, decide())
    free_state = advance(free, decide())
    change = decide()["mitigation_rate"] - initial["mitigation_rates_all_regions"]
    transition_cost = env.transition_cost * (change / env.params.xDelta) ** 2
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

    env = make_env(transition_cost=10.0, abatement_cost_fn=no_abatement)
    _, initial = env.reset(KEY)
    state = env.advance(KEY, initial, decide())
    change = decide()["mitigation_rate"] - initial["mitigation_rates_all_regions"]
    transition_cost = env.transition_cost * (change / env.params.xDelta) ** 2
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
        cbam_tariff_rates=(0.0, 1.0),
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


def write_tables(directory, sectors):
    """Region A and B; the numbers depend on the name of the sector, not on its place."""
    pd = pytest.importorskip("pandas")
    size = {"Metal Products": 10.0, "Agriculture": 20.0, "Construction": 40.0}
    index = pd.MultiIndex.from_product([["A", "B"], sectors], names=["region", "sector"])
    amount = np.array([size[s] for _, s in index])
    flows = np.outer(amount, np.ones(len(index))) / 60
    pd.DataFrame({"output": amount}, index=index).to_csv(directory / "x.txt", sep="\t")
    pd.DataFrame(flows, index, index).to_parquet(directory / "Z.parquet")
    demand = pd.MultiIndex.from_product([["A", "B"], ["use"]], names=["region", "category"])
    final = np.outer(amount**2, np.ones(2)) / 1000
    pd.DataFrame(final, index, demand).to_parquet(directory / "Y.parquet")
    kinds = pd.MultiIndex.from_tuples([("I-GHG-CO2 emissions", "x"), ("Other", "x")])
    emissions = np.stack([amount**2, amount])
    pd.DataFrame(emissions, kinds, index).to_parquet(directory / "Q_S.parquet")
    classes = pd.DataFrame({"Code": ["a", "b"], "RIG": [1, 2], "RI": ["A", "B"]})
    classes.to_csv(directory / "classes.csv", index=False)


@pytest.mark.parametrize("sectors", ["full", "cbam", "dirty-specific"])
def test_load_mrio(tmp_path, sectors):
    names = ["Metal Products", "Construction", "Agriculture"]
    loaded = []
    for i, order in enumerate([names, sorted(names)]):  # the order can't matter
        directory = tmp_path / str(i)
        directory.mkdir()
        write_tables(directory, order)
        loaded.append(load_mrio(directory, directory / "classes.csv", sectors))
    data, same = loaded
    assert data.sectors == same.sectors
    for a, b in zip(jax.tree.leaves(data), jax.tree.leaves(same), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    np.testing.assert_allclose(data.output_shares.sum(axis=1), 1.0, rtol=1e-6)

    if sectors == "full":  # emissions per output are proportional to the size
        assert data.sectors == ("Agriculture", "Construction", "Metal Products")
        expected = np.array([20, 40, 10]) / 70 * 3 * 0.1
        np.testing.assert_allclose(data.emissions_intensity[0], expected, rtol=1e-5)
