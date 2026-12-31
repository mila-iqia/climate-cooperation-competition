"""Unit tests for AgentTorch-in-JAX Large Population Model (`rice_n.lpm`)."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from rice_n.lpm import (
    FirmLobbyingSubstep,
    FirmProductionSubstep,
    PopulationRunner,
    PublicSentimentSubstep,
    aggregate_to_groups,
    disaggregate_mrio_to_firms,
)
from rice_n.params import MRIOData

KEY = jax.random.PRNGKey(0)


def _make_mrio():
    destinations = np.full((3, 2, 3), 0.5, np.float32)
    destinations[np.arange(3), :, np.arange(3)] = 0.0
    return MRIOData(
        output_shares=np.tile(np.array([0.15, 0.85], np.float32), (3, 1)),
        export_shares=np.full((3, 2), 0.25, np.float32),
        destination_shares=destinations,
        emissions_intensity=np.tile(np.array([0.4, 0.02], np.float32), (3, 1)),
        sectors=("dirty", "other"),
    )


def test_disaggregation_preserves_mrio_totals():
    """Firm outputs and weighted intensities match the parent MRIOData exactly."""
    data = _make_mrio()
    pop = disaggregate_mrio_to_firms(data, eu_idx=1, firms_per_region_sector=40, seed=42)
    assert pop.num_firms == 3 * 2 * 40

    rs_idx = pop.host_region * pop.num_sectors + pop.sector
    sec_out = aggregate_to_groups(pop.base_output, rs_idx, 6).reshape(3, 2)
    assert jnp.allclose(sec_out, data.output_shares, atol=1e-5)

    sec_em = aggregate_to_groups(
        pop.base_output * pop.emissions_intensity, rs_idx, 6
    ).reshape(3, 2)
    expected_em = data.output_shares * data.emissions_intensity
    assert jnp.allclose(sec_em, expected_em, atol=1e-5)


def test_large_population_10k_firms_jit_and_grad():
    """10,800 heterogeneous firms run under jax.jit AND support exact jax.grad through scan."""
    data = _make_mrio()
    # 3 regions * 2 sectors * 1800 firms = 10,800 firms, 43,200 sparse supply-chain edges
    pop = disaggregate_mrio_to_firms(
        data, eu_idx=1, firms_per_region_sector=1800, edges_per_firm=4, seed=7
    )
    assert pop.num_firms == 10800

    def loss_fn(params):
        carbon_price, lobby_strength = params
        runner = PopulationRunner(
            substeps=(
                FirmProductionSubstep(
                    pop=pop,
                    eu_idx=1,
                    carbon_price_scale=carbon_price,
                    abatement_cost_coef=jnp.asarray(0.5, jnp.float32),
                ),
                FirmLobbyingSubstep(pop=pop, lobby_strength=lobby_strength),
                PublicSentimentSubstep(),
            ),
            horizon=10,
        )
        init = pop.initial_state(
            regional_mitigation=jnp.array([0.3, 0.8, 0.4], jnp.float32),
            cbam_rate=0.8,
        )
        final_state, traj = runner.run(
            KEY, init, record_keys=("temperature", "regional_net_lobbying")
        )
        return final_state["temperature"] + 0.1 * jnp.square(
            traj["regional_net_lobbying"]
        ).mean()

    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    val, grads = val_and_grad((jnp.asarray(1.0, jnp.float32), jnp.asarray(1.0, jnp.float32)))
    assert jnp.isfinite(val)
    assert all(jnp.isfinite(g) for g in grads)
    # Higher carbon price reduces temperature -> negative gradient w.r.t. carbon_price
    assert float(grads[0]) < 0.0


def test_intra_sector_cleavage_and_mnc_lobbying():
    """Cleanest firm in dirty sector lobbies more pro-climate than dirtiest firm in same sector."""
    data = _make_mrio()
    pop = disaggregate_mrio_to_firms(
        data, eu_idx=1, firms_per_region_sector=50, intensity_log_std=0.8, seed=1
    )
    substep = FirmLobbyingSubstep(pop=pop, lobby_strength=jnp.asarray(1.0, jnp.float32))
    state = pop.initial_state(jnp.array([0.5, 0.8, 0.5], jnp.float32))
    next_state = substep(KEY, state)

    # Restrict to region 0, dirty sector (first 50 firms)
    dirty_r0_int = np.asarray(pop.emissions_intensity[:50])
    dirty_r0_lob = np.asarray(next_state["firm_lobbying"][:50])
    cleanest = int(np.argmin(dirty_r0_int))
    dirtiest = int(np.argmax(dirty_r0_int))
    assert dirty_r0_lob[cleanest] > dirty_r0_lob[dirtiest]


def test_scope3_upstream_abatement_propagation():
    """Scope-3 CBAM propagates abatement incentives backwards along supplier edges."""
    data = _make_mrio()
    pop = disaggregate_mrio_to_firms(data, eu_idx=1, firms_per_region_sector=50, seed=3)
    init = pop.initial_state(jnp.array([0.1, 0.9, 0.1], jnp.float32), cbam_rate=0.8)

    s1 = FirmProductionSubstep(
        pop=pop,
        eu_idx=1,
        carbon_price_scale=jnp.asarray(1.0, jnp.float32),
        abatement_cost_coef=jnp.asarray(0.8, jnp.float32),
        scope3_depth=0.0,
    )(KEY, init)
    s3 = FirmProductionSubstep(
        pop=pop,
        eu_idx=1,
        carbon_price_scale=jnp.asarray(1.0, jnp.float32),
        abatement_cost_coef=jnp.asarray(0.8, jnp.float32),
        scope3_depth=1.0,
    )(KEY, init)

    assert float(s3["firm_abatement"].mean()) > float(s1["firm_abatement"].mean())
    assert float(s3["temperature"]) < float(s1["temperature"])
