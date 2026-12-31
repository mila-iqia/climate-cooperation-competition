"""Heterogeneous firm-level MRIO population model (AgentTorch-in-JAX).

Supports M = 1,000 to 100,000+ heterogeneous firms embedded in an R-region, S-sector
MRIO economy, capturing three Level-3 mechanisms impossible in sectoral MRIO:
  1. Intra-sector political cleavage: clean vs. dirty firms in the *same* sector
     (e.g., EAF vs. BF-BOF steel) lobby in opposite directions on carbon pricing/CBAM.
  2. Market concentration & lobbying power (Olson 1965): Herfindahl / firm-size power.
  3. Multinational Corporations (MNCs): firms with `owner_region != host_region`
     can lobby in both host and home jurisdictions and face cross-border CBAM exposure.

Can be initialized either by disaggregating our existing Eora2 `MRIOData`
(`disaggregate_mrio_to_firms`) or by loading an enterprise-level sparse MRIO bundle
(`load_emrio_sparse`, compatible with EMRIO / EMERGING-GREI exports).
"""

from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray

from ..params.mrio import MRIOData
from .core import Substep, aggregate_to_groups, sparse_message_pass


class FirmPopulation(eqx.Module):
    """Struct-of-Arrays metadata for M heterogeneous firms."""

    num_firms: int = eqx.field(static=True)
    num_regions: int = eqx.field(static=True)
    num_sectors: int = eqx.field(static=True)
    host_region: Array  # [M] int32 — where the plant/emissions sit
    owner_region: Array  # [M] int32 — HQ / lobbying parent (MNC when != host_region)
    sector: Array  # [M] int32 — 0=dirty, 1=clean/other
    base_output: Array  # [M] float32 — baseline output share (sums to MRIO sector shares)
    emissions_intensity: Array  # [M] float32 — firm-specific tCO2 per $ output
    eu_export_share: Array  # [M] float32 — fraction of output exported to CBAM importer
    # Sparse firm-to-firm supply chain graph (for upstream Scope 3 / EMRIO)
    edge_src: Array  # [E] int32
    edge_dst: Array  # [E] int32
    edge_weight: Array  # [E] float32

    def initial_state(
        self,
        regional_mitigation: Array,
        cbam_rate: float = 0.0,
        sentiment_init: float = 0.6,
    ) -> dict[str, Array]:
        m, r = self.num_firms, self.num_regions
        return {
            "timestep": jnp.asarray(0, jnp.int32),
            "regional_mitigation": jnp.asarray(regional_mitigation, jnp.float32),
            "cbam_rate": jnp.asarray(cbam_rate, jnp.float32),
            "firm_output": self.base_output.astype(jnp.float32),
            "firm_abatement": jnp.zeros(m, jnp.float32),
            "firm_profit": jnp.zeros(m, jnp.float32),
            "firm_cbam_cost": jnp.zeros(m, jnp.float32),
            "firm_upstream_emissions": jnp.zeros(m, jnp.float32),
            "firm_lobbying": jnp.zeros(m, jnp.float32),  # >0 pro-climate, <0 anti-climate
            "regional_emissions": jnp.zeros(r, jnp.float32),
            "regional_net_lobbying": jnp.zeros(r, jnp.float32),
            "public_sentiment": jnp.full(r, sentiment_init, jnp.float32),
            "temperature": jnp.asarray(1.2, jnp.float32),
        }


def disaggregate_mrio_to_firms(
    data: MRIOData,
    eu_idx: int,
    firms_per_region_sector: int = 50,
    pareto_alpha: float = 1.5,
    intensity_log_std: float = 0.6,
    mnc_prob: float = 0.15,
    edges_per_firm: int = 4,
    seed: int = 0,
) -> FirmPopulation:
    """Disaggregate an Eora2 `MRIOData` into a globally balanced M-firm population.

    Preserves exact region-sector output totals (`segment_sum(base_output) == output_shares`)
    and mean sectoral emissions intensity while introducing realistic Pareto firm-size
    concentration, lognormal intra-sector intensity heterogeneity (e.g., EAF vs. BF-BOF),
    multinational ownership, and sparse firm-to-firm supply chain edges.
    """
    rng = np.random.default_rng(seed)
    r, s = int(data.output_shares.shape[0]), int(data.num_sectors)
    k = firms_per_region_sector
    m = r * s * k

    host_region = np.repeat(np.arange(r, dtype=np.int32), s * k)
    sector = np.tile(np.repeat(np.arange(s, dtype=np.int32), k), r)
    owner_region = host_region.copy()
    is_mnc = rng.random(m) < mnc_prob
    owner_region[is_mnc] = rng.integers(0, r, size=int(is_mnc.sum()), dtype=np.int32)

    base_output = np.zeros(m, dtype=np.float32)
    emissions_intensity = np.zeros(m, dtype=np.float32)
    eu_export_share = np.zeros(m, dtype=np.float32)

    for reg in range(r):
        for sec in range(s):
            sl = slice((reg * s + sec) * k, (reg * s + sec + 1) * k)
            raw_sizes = rng.pareto(pareto_alpha, size=k) + 1.0
            sizes = raw_sizes / raw_sizes.sum()
            base_output[sl] = sizes * float(data.output_shares[reg, sec])

            raw_int = rng.lognormal(mean=0.0, sigma=intensity_log_std, size=k)
            weighted_mean = float(np.sum(sizes * raw_int))
            emissions_intensity[sl] = (
                raw_int / max(weighted_mean, 1e-8) * float(data.emissions_intensity[reg, sec])
            )

            base_eu = float(data.export_shares[reg, sec] * data.destination_shares[reg, sec, eu_idx])
            jitter = rng.uniform(0.5, 1.5, size=k)
            eu_export_share[sl] = np.clip(base_eu * jitter, 0.0, 1.0)

    num_edges = m * edges_per_firm
    edge_dst = np.repeat(np.arange(m, dtype=np.int32), edges_per_firm)
    edge_src = rng.integers(0, m, size=num_edges, dtype=np.int32)
    raw_w = rng.uniform(0.05, 0.25, size=num_edges).astype(np.float32)
    w_sums = np.bincount(edge_dst, weights=raw_w, minlength=m)
    edge_weight = (raw_w / np.maximum(w_sums[edge_dst], 1e-8) * 0.35).astype(np.float32)

    return FirmPopulation(
        num_firms=m,
        num_regions=r,
        num_sectors=s,
        host_region=jnp.asarray(host_region),
        owner_region=jnp.asarray(owner_region),
        sector=jnp.asarray(sector),
        base_output=jnp.asarray(base_output),
        emissions_intensity=jnp.asarray(emissions_intensity),
        eu_export_share=jnp.asarray(eu_export_share),
        edge_src=jnp.asarray(edge_src),
        edge_dst=jnp.asarray(edge_dst),
        edge_weight=jnp.asarray(edge_weight),
    )


def load_emrio_sparse(npz_path: str | Path) -> FirmPopulation:
    """Load a preprocessed sparse enterprise-level MRIO `.npz` (EMRIO / EMERGING-GREI).

    Expected `.npz` keys:
      `host_region`, `owner_region`, `sector`, `base_output`, `emissions_intensity`,
      `eu_export_share`, `edge_src`, `edge_dst`, `edge_weight`, `num_regions`, `num_sectors`.
    """
    d = np.load(npz_path)
    host = jnp.asarray(d["host_region"], jnp.int32)
    return FirmPopulation(
        num_firms=int(host.shape[0]),
        num_regions=int(d["num_regions"]),
        num_sectors=int(d["num_sectors"]),
        host_region=host,
        owner_region=jnp.asarray(d["owner_region"], jnp.int32),
        sector=jnp.asarray(d["sector"], jnp.int32),
        base_output=jnp.asarray(d["base_output"], jnp.float32),
        emissions_intensity=jnp.asarray(d["emissions_intensity"], jnp.float32),
        eu_export_share=jnp.asarray(d["eu_export_share"], jnp.float32),
        edge_src=jnp.asarray(d["edge_src"], jnp.int32),
        edge_dst=jnp.asarray(d["edge_dst"], jnp.int32),
        edge_weight=jnp.asarray(d["edge_weight"], jnp.float32),
    )


class FirmProductionSubstep(Substep):
    """Vectorized firm abatement, Scope-1 + upstream Scope-3 emissions, CBAM, & profit."""

    pop: FirmPopulation
    eu_idx: int = eqx.field(static=True)
    carbon_price_scale: Array
    abatement_cost_coef: Array
    scope3_depth: float = eqx.field(static=True, default=0.3)

    def observe(self, state):
        mu_host = state["regional_mitigation"][self.pop.host_region]
        mu_eu = state["regional_mitigation"][self.eu_idx]
        return {
            "mu_host": mu_host,
            "mu_eu": mu_eu,
            "cbam_rate": state["cbam_rate"],
            "output": state["firm_output"],
        }

    def act(self, key: PRNGKeyArray, obs, state):
        gap = jnp.maximum(obs["mu_eu"] - obs["mu_host"], 0.0)
        is_non_eu = (self.pop.host_region != self.eu_idx).astype(jnp.float32)
        direct_cbam = obs["cbam_rate"] * gap * self.pop.eu_export_share * is_non_eu
        # Upstream Scope-3 pass-through: downstream EU-exporting buyers (`edge_dst`)
        # transmit border carbon-price pressure backwards to tier-1 suppliers (`edge_src`).
        upstream_cbam = self.scope3_depth * sparse_message_pass(
            direct_cbam,
            self.pop.edge_dst,
            self.pop.edge_src,
            self.pop.edge_weight,
            self.pop.num_firms,
        )
        effective_price = self.carbon_price_scale * (
            obs["mu_host"] + direct_cbam + upstream_cbam
        )
        optimal_a = jnp.clip(
            effective_price
            * self.pop.emissions_intensity
            / jnp.maximum(self.abatement_cost_coef, 1e-4),
            0.0,
            0.95,
        )
        return {"firm_abatement": optimal_a}

    def transition(self, key: PRNGKeyArray, state, actions):
        a = actions["firm_abatement"]
        out = state["firm_output"]
        direct_emissions = out * self.pop.emissions_intensity * (1.0 - a)

        upstream = sparse_message_pass(
            direct_emissions,
            self.pop.edge_src,
            self.pop.edge_dst,
            self.pop.edge_weight,
            self.pop.num_firms,
        )
        covered_emissions = direct_emissions + self.scope3_depth * upstream

        mu_host = state["regional_mitigation"][self.pop.host_region]
        mu_eu = state["regional_mitigation"][self.eu_idx]
        gap = jnp.maximum(mu_eu - mu_host, 0.0)
        is_non_eu = (self.pop.host_region != self.eu_idx).astype(jnp.float32)

        domestic_carbon_cost = self.carbon_price_scale * mu_host * direct_emissions
        cbam_cost = (
            state["cbam_rate"]
            * self.carbon_price_scale
            * gap
            * self.pop.eu_export_share
            * covered_emissions
            * is_non_eu
        )
        abatement_cost = 0.5 * self.abatement_cost_coef * out * jnp.square(a)
        profit = out - domestic_carbon_cost - cbam_cost - abatement_cost

        regional_emissions = aggregate_to_groups(
            direct_emissions, self.pop.host_region, self.pop.num_regions
        )
        next_temp = state["temperature"] + 0.05 * regional_emissions.sum()

        return {
            **state,
            "timestep": state["timestep"] + jnp.asarray(1, jnp.int32),
            "firm_abatement": a,
            "firm_profit": profit,
            "firm_cbam_cost": cbam_cost,
            "firm_upstream_emissions": upstream,
            "regional_emissions": regional_emissions,
            "temperature": next_temp,
        }


class FirmLobbyingSubstep(Substep):
    """Intra-sector cleavage & multinational lobbying aggregated to regional governments."""

    pop: FirmPopulation
    lobby_strength: Array
    concentration_exp: float = eqx.field(static=True, default=1.3)
    mnc_home_lobby_share: float = eqx.field(static=True, default=0.4)

    def observe(self, state):
        rs_idx = self.pop.host_region * self.pop.num_sectors + self.pop.sector
        num_rs = self.pop.num_regions * self.pop.num_sectors
        sum_int = aggregate_to_groups(
            self.pop.emissions_intensity * state["firm_output"], rs_idx, num_rs
        )
        sum_out = jnp.maximum(
            aggregate_to_groups(state["firm_output"], rs_idx, num_rs), 1e-8
        )
        rs_mean_int = (sum_int / sum_out)[rs_idx]
        return {
            "rs_mean_int": rs_mean_int,
            "output": state["firm_output"],
            "mu_host": state["regional_mitigation"][self.pop.host_region],
        }

    def act(self, key: PRNGKeyArray, obs, state):
        rel_clean = (obs["rs_mean_int"] - self.pop.emissions_intensity) / (
            obs["rs_mean_int"] + 1e-6
        )
        is_dirty = (self.pop.sector == 0).astype(jnp.float32)
        stance = jnp.tanh(rel_clean - 0.5 * is_dirty)
        power = jnp.power(jnp.maximum(obs["output"], 1e-8), self.concentration_exp)
        firm_lobby = self.lobby_strength * power * stance
        return {"firm_lobbying": firm_lobby}

    def transition(self, key: PRNGKeyArray, state, actions):
        fl = actions["firm_lobbying"]
        host_lobby = aggregate_to_groups(
            (1.0 - self.mnc_home_lobby_share) * fl,
            self.pop.host_region,
            self.pop.num_regions,
        )
        home_lobby = aggregate_to_groups(
            self.mnc_home_lobby_share * fl,
            self.pop.owner_region,
            self.pop.num_regions,
        )
        return {
            **state,
            "firm_lobbying": fl,
            "regional_net_lobbying": host_lobby + home_lobby,
        }


class PublicSentimentSubstep(Substep):
    """Regional public climate sentiment reacting to warming & anti-climate lobbying."""

    sentiment_decay: float = eqx.field(static=True, default=0.2)
    damage_coef: float = eqx.field(static=True, default=0.05)
    lobby_framing_coef: float = eqx.field(static=True, default=0.5)

    def observe(self, state):
        return {
            "sentiment": state["public_sentiment"],
            "temperature": state["temperature"],
            "net_lobby": state["regional_net_lobbying"],
        }

    def act(self, key: PRNGKeyArray, obs, state):
        return {}

    def transition(self, key: PRNGKeyArray, state, actions):
        warming = jnp.maximum(state["temperature"] - 1.2, 0.0)
        anti_lobby = jnp.maximum(-state["regional_net_lobbying"], 0.0)
        next_s = jnp.clip(
            (1.0 - self.sentiment_decay) * state["public_sentiment"]
            + self.damage_coef * jnp.square(warming)
            - self.lobby_framing_coef * anti_lobby,
            0.0,
            1.0,
        )
        return {**state, "public_sentiment": next_s}
