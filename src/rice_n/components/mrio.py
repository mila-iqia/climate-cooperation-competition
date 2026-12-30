"""Sectoral trade and carbon-border adjustments driven by MRIO data."""

from abc import abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .._base import Action
from ..params import RiceParams
from ..params.mrio import MRIOData
from .trade import TradeModel, TradeOutcome


class CBAMOutcome(NamedTuple):
    cost: Array  # [exporter]
    revenue: Array  # [importer]
    tariffs: Array  # [importer, exporter]


class CBAM(eqx.Module):
    @abstractmethod
    def __call__(
        self,
        params: RiceParams,
        data: MRIOData,
        state: dict,
        decisions: dict[str, Array],
        trade_flows: Array,
    ) -> CBAMOutcome:
        """Return exporter cost, importer revenue, and ad-valorem tariff rates."""


def marginal_abatement_cost(params, mitigation_rate, timestep):
    """Marginal backstop cost in dollars per tonne of CO2."""
    price = jnp.asarray(params.xp_b, jnp.float32)
    decline = jnp.asarray(params.xdelta_pb, jnp.float32)
    exponent = jnp.asarray(params.xtheta_2, jnp.float32)
    decay = jnp.power(jnp.maximum(1.0 - decline, 0.0), timestep - 1.0)
    return price * decay * jnp.power(jnp.maximum(mitigation_rate, 0.01), exponent - 1.0)


def _effective_intensity(params, data, state, mitigation_rate, scale_with_sigma):
    base_intensity = data.emissions_intensity
    if (
        "cbam_emissions_depth" in state
        and data.embodied_emissions_intensity is not None
    ):
        depth = jnp.clip(state["cbam_emissions_depth"], 0.0, 1.0)
        base_intensity = (
            (1.0 - depth) * data.emissions_intensity
            + depth * data.embodied_emissions_intensity
        )
    sigma_scale = (
        state["intensity_all_regions"] / jnp.maximum(params.xsigma_0, 1e-8)
        if scale_with_sigma
        else 1.0
    )
    remaining = jnp.clip(1.0 - mitigation_rate, 0.0, 1.0)
    intensity = base_intensity * (sigma_scale * remaining)[:, None]
    if "sector_coverage" in state:
        intensity = intensity * state["sector_coverage"][None, :]
    return intensity


def _outcome(trade_flows, pair_cost):
    imports = trade_flows.sum(axis=2).T
    return CBAMOutcome(
        cost=pair_cost.sum(axis=0),
        revenue=pair_cost.sum(axis=1),
        tariffs=jnp.clip(pair_cost / (imports + 1e-8), 0.0, 1.0),
    )


class FlatCBAM(CBAM):
    """Apply a specified carbon price to residual emissions imported by one region."""

    importer: int = eqx.field(static=True)
    carbon_price: float = eqx.field(static=True, default=100.0)
    scale_intensity_with_sigma: bool = eqx.field(static=True, default=True)

    def __call__(self, params, data, state, decisions, trade_flows):
        intensity = _effective_intensity(
            params,
            data,
            state,
            decisions["mitigation_rate"],
            self.scale_intensity_with_sigma,
        )
        cost = (
            trade_flows[:, self.importer]
            * intensity
            * (self.carbon_price * state["cbam_tariff_rate"] / 1000.0)
        ).sum(axis=1)
        pair_cost = jnp.zeros((params.num_regions, params.num_regions)).at[
            self.importer
        ].set(cost)
        return _outcome(trade_flows, pair_cost)


class DifferentialCBAM(CBAM):
    """Price the residual emissions of imports at the gap in marginal carbon prices."""

    importer: int = eqx.field(static=True)
    scale_intensity_with_sigma: bool = eqx.field(static=True, default=True)

    def __call__(self, params, data, state, decisions, trade_flows):
        mitigation = decisions["mitigation_rate"]
        price = marginal_abatement_cost(
            params, mitigation, state["activity_timestep"]
        )
        gap = jnp.maximum(price[self.importer] - price, 0.0)
        gap = gap.at[self.importer].set(0.0)
        intensity = _effective_intensity(
            params, data, state, mitigation, self.scale_intensity_with_sigma
        )
        cost = (
            trade_flows[:, self.importer]
            * intensity
            * (gap * state["cbam_tariff_rate"] / 1000.0)[:, None]
        ).sum(axis=1)
        pair_cost = jnp.zeros((params.num_regions, params.num_regions)).at[
            self.importer
        ].set(cost)
        return _outcome(trade_flows, pair_cost)


class ClubCBAM(CBAM):
    """Apply each club's agreed carbon price to imports from lower-price exporters."""

    scale_intensity_with_sigma: bool = eqx.field(static=True, default=True)

    def __call__(self, params, data, state, decisions, trade_flows):
        n = params.num_regions
        club_ids = jnp.arange(n)
        club_id = state["club_id"]
        members = club_id[None, :] == club_ids[:, None]
        club_size = members.sum(axis=1)
        price = marginal_abatement_cost(
            params, decisions["mitigation_rate"], state["activity_timestep"]
        )
        proposed_price = marginal_abatement_cost(
            params, state["proposals"], state["activity_timestep"]
        )
        gaps = jnp.maximum(proposed_price[:, None] - price[None, :], 0.0)
        gaps = gaps.at[club_ids, club_ids].set(0.0)
        intensity = _effective_intensity(
            params,
            data,
            state,
            decisions["mitigation_rate"],
            self.scale_intensity_with_sigma,
        )
        rates = gaps * state["cbam_tariff_rate"] / 1000.0
        club_pair_cost = jnp.einsum(
            "eis,es,ce->cie", trade_flows, intensity, rates
        ) * members[:, :, None]
        pair_cost = club_pair_cost.sum(axis=0)
        club_revenue = club_pair_cost.sum(axis=(1, 2)) / jnp.maximum(club_size, 1)
        revenue = (members.T * club_revenue).sum(axis=1)
        imports = trade_flows.sum(axis=2).T
        return CBAMOutcome(
            cost=pair_cost.sum(axis=0),
            revenue=revenue,
            tariffs=jnp.clip(pair_cost / (imports + 1e-8), 0.0, 1.0),
        )


def by_burden(cost, mitigation_rate, output):
    """Allocate revenue in proportion to CBAM costs."""
    return cost


def by_effort(cost, mitigation_rate, output):
    """Allocate revenue in proportion to mitigation effort."""
    return mitigation_rate


def by_vulnerability(cost, mitigation_rate, output):
    """Allocate revenue in proportion to CBAM cost per unit of output."""
    return cost / (output + 1e-8)


def by_effort_and_vulnerability(cost, mitigation_rate, output):
    """Allocate revenue in proportion to effort times vulnerability."""
    return mitigation_rate * by_vulnerability(cost, mitigation_rate, output)


def equally(cost, mitigation_rate, output):
    """Allocate revenue equally across eligible regions."""
    return jnp.ones_like(cost)


class MRIOTrade(TradeModel):
    """Replace the default trade model with MRIO sector flows and CBAM accounting."""

    data: MRIOData = eqx.field(kw_only=True)
    cbam: CBAM = eqx.field(kw_only=True)
    cbam_tariff_rate: float = eqx.field(static=True, default=1.0)
    welfare_loss_per_unit_tariff: float = eqx.field(static=True, default=0.0)
    max_reallocation: float = eqx.field(static=True, default=3.0)
    persistence: float = eqx.field(static=True, default=0.0)
    revenue_share: float = eqx.field(static=True, default=0.0)
    revenue_multiplier: float = eqx.field(static=True, default=1.0)
    allocation_fn: Callable = eqx.field(static=True, default=by_burden)
    transfers_for_abatement: bool = eqx.field(static=True, default=False)
    importer_keeps_revenue: bool = eqx.field(static=True, default=True)
    pay_for_trade: bool = eqx.field(static=True, default=False)
    trade_demand_elasticity: float | None = eqx.field(static=True, default=None)
    diversion_cost_coef: float = eqx.field(static=True, default=0.0)
    mrv_cost_coef: float = eqx.field(static=True, default=0.0)
    mrv_scope_multiplier: float = eqx.field(static=True, default=2.0)
    mrv_depth_multiplier: float = eqx.field(static=True, default=3.0)

    def __check_init__(self):
        if self.num_regions <= 1:
            raise ValueError("MRIO trade requires at least two regions")
        if not 0.0 <= self.revenue_share <= 1.0:
            raise ValueError("revenue_share must be between 0 and 1")
        if not 0.0 <= self.persistence <= 1.0:
            raise ValueError("persistence must be between 0 and 1")
        if isinstance(self.cbam, ClubCBAM) and self.welfare_loss_per_unit_tariff:
            raise ValueError("Use CBAMPenalty with clubs, not a welfare loss")
        if self.trade_demand_elasticity is not None:
            if self.trade_demand_elasticity <= 1.0:
                raise ValueError(
                    "trade_demand_elasticity must be greater than 1"
                )
            if not self.pay_for_trade:
                raise ValueError(
                    "trade_demand_elasticity requires pay_for_trade=True"
                )
        if self.diversion_cost_coef < 0.0:
            raise ValueError("diversion_cost_coef must be non-negative")
        if self.mrv_cost_coef < 0.0:
            raise ValueError("mrv_cost_coef must be non-negative")
        if self.mrv_scope_multiplier < 0.0:
            raise ValueError("mrv_scope_multiplier must be non-negative")
        if self.mrv_depth_multiplier < 0.0:
            raise ValueError("mrv_depth_multiplier must be non-negative")

    @property
    def num_regions(self) -> int:
        return int(self.data.output_shares.shape[0])

    def actions(self, num_regions):
        if num_regions != self.num_regions:
            raise ValueError("MRIO data region count must match the Rice parameters")
        return {
            "export_reallocation": Action(
                (self.data.num_sectors * num_regions,)
            )
        }

    def initial_state(self, params):
        n, sectors = params.num_regions, self.data.num_sectors
        zeros = jnp.zeros(n)
        return {
            "cbam_tariff_rate": jnp.asarray(self.cbam_tariff_rate),
            "production_by_sector": jnp.zeros((n, sectors)),
            "dest_alloc_current": jnp.asarray(self.data.destination_shares),
            "trade_flows": jnp.zeros((n, n, sectors)),
            "gross_imports": jnp.zeros((n, n)),
            "imports_minus_tariffs": jnp.zeros((n, n)),
            "import_tariffs": jnp.zeros((n, n)),
            "cbam_cost_all_regions": zeros,
            "cbam_revenue": zeros,
            "transfer_received": zeros,
            "trade_income_all_regions": zeros,
            "trade_prices": jnp.ones((n, n, sectors)),
            "diversion_cost_all_regions": zeros,
            "mrv_cost_all_regions": zeros,
        }

    def action_masks(self, params, state, num_levels):
        return {
            "export_reallocation": jnp.ones(
                (params.num_regions, self.data.num_sectors * params.num_regions, num_levels),
                dtype=bool,
            )
        }

    def destination_shares(self, state, reallocation):
        base = jnp.asarray(self.data.destination_shares)
        anchor = (1.0 - self.persistence) * base + self.persistence * state[
            "dest_alloc_current"
        ]
        delta = (reallocation * 2.0 - 1.0) * self.max_reallocation
        delta = delta.reshape(base.shape)
        no_self_trade = ~jnp.eye(self.num_regions, dtype=bool)[:, None, :]
        logits = jnp.where(no_self_trade, jnp.log(anchor + 1e-10) + delta, -1e9)
        return jax.nn.softmax(logits, axis=2)

    def destination_prices(self, destinations):
        """Reduced-form inverse demand relative to baseline destination shares.

        The elasticity is a sensitivity parameter informed by trade-elasticity
        evidence, not an Eora-estimated destination-demand elasticity. This does
        not solve an Armington import-demand equilibrium.
        """
        if self.trade_demand_elasticity is None:
            return jnp.ones(
                (self.num_regions, self.num_regions, self.data.num_sectors)
            )
        # [LITERATURE NEEDED: destination-specific inverse-demand form for EITE goods]
        base = jnp.asarray(self.data.destination_shares)
        # A small baseline floor keeps newly opened destinations finite.
        ratio = jnp.maximum(destinations, 1e-8) / jnp.maximum(base, 1e-8)
        prices = jnp.power(ratio, -1.0 / self.trade_demand_elasticity)
        return prices.transpose(0, 2, 1)

    def diversion_cost(self, state, exports, destinations):
        """Sensitivity-only quadratic resource cost of changing destination shares.

        The functional form is a proposed reduced-form adaptation, not a calibrated
        estimate of aggregate EITE switching costs.
        """
        if self.diversion_cost_coef == 0.0:
            return jnp.zeros(self.num_regions)
        # [LITERATURE NEEDED: aggregate EITE bilateral share-adjustment cost]
        change = destinations - state["dest_alloc_current"]
        return (
            0.5
            * self.diversion_cost_coef
            * (exports * jnp.square(change).sum(axis=2)).sum(axis=1)
        )

    def mrv_cost(self, state, cbam, trade_flows):
        """MRV and border-compliance cost scaled to covered import value.

        Functional form:
            c0 * (1 + alpha * s^2) * (1 + beta * d^2) * sum_{j, k in covered} M_{j,r,k}

        Literature anchors:
        - Low (Pure MRV: c0=0.004, alpha=1.0, beta=2.0): European Commission
          SWD(2025) 87 §2.3.1 (post-Omnibus actual-data importer cost 0.55–0.82%
          of covered imports; 2.5–6.6x actual-vs-default multiplier).
        - Central (MRV + RoO/customs friction: c0=0.008, alpha=2.0, beta=3.0):
          SWD(2025) 87 + Cadot & de Melo (2007) / Cadot et al. (2017) (3.4–5%
          average RoO ad-valorem equivalent rising for multi-tier manufacturing);
          Böhringer et al. (2022); Bellora & Fontagné (2023).
        - High (Total NTB friction: c0=0.015, alpha=2.5, beta=4.0): World Bank
          AFTA value-added compliance thresholds (10–25% AVE).
        """
        if self.mrv_cost_coef == 0.0:
            return jnp.zeros(self.num_regions)
        coverage = state.get(
            "sector_coverage", jnp.ones(self.data.num_sectors)
        )
        depth = jnp.clip(
            state.get("cbam_emissions_depth", jnp.asarray(0.0)), 0.0, 1.0
        )
        scope_frac = coverage.mean()
        ave_rate = (
            self.mrv_cost_coef
            * (1.0 + self.mrv_scope_multiplier * jnp.square(scope_frac))
            * (1.0 + self.mrv_depth_multiplier * jnp.square(depth))
        )
        covered_imports = (trade_flows * coverage[None, None, :]).sum(
            axis=(0, 2)
        )
        if hasattr(self.cbam, "importer"):
            is_importer = (
                jnp.arange(self.num_regions) == self.cbam.importer
            ) & (state["cbam_tariff_rate"] > 0.0)
        else:
            is_importer = cbam.revenue > 0.0
        return jnp.where(is_importer, ave_rate * covered_imports, 0.0)

    def _transfers_and_income(
        self, params, decisions, cbam, gross_output, abatement_cost
    ):
        weights = self.allocation_fn(
            cbam.cost,
            decisions["mitigation_rate"],
            gross_output,
        )
        eligible = cbam.revenue <= 0.0
        weights = jnp.where(eligible, jnp.maximum(weights, 0.0), 0.0)
        weight_sum = weights.sum()
        has_recipients = weight_sum > 0.0
        share = jnp.where(has_recipients, self.revenue_share, 0.0)
        pool = cbam.cost.sum() * self.revenue_multiplier
        transfers = share * pool * weights / jnp.maximum(weight_sum, 1e-8)
        if self.transfers_for_abatement:
            spending = (
                abatement_cost
                * gross_output
                / jnp.maximum(1.0 - abatement_cost, 1e-8)
            )
            transfers = jnp.minimum(transfers, spending)

        retained = (
            cbam.revenue * (1.0 - share)
            if self.importer_keeps_revenue
            else jnp.zeros(params.num_regions)
        )
        income = -cbam.cost + retained + transfers
        return transfers, income

    def step(
        self, params, state, decisions, gross_output, investment, abatement_cost
    ):
        sectoral_output = self.data.output_shares * gross_output[:, None]
        destinations = self.destination_shares(
            state, decisions["export_reallocation"]
        )
        exports = sectoral_output * self.data.export_shares
        export_total = exports.sum(axis=1)
        available = jnp.maximum(gross_output - investment, 0.0)
        scale = jnp.minimum(1.0, available / (export_total + 1e-8))
        exports = exports * scale[:, None]
        trade_flows = (exports[:, :, None] * destinations).transpose(0, 2, 1)
        prices = self.destination_prices(destinations)
        diversion_cost = self.diversion_cost(state, exports, destinations)
        if self.pay_for_trade:
            valued_flows = prices * trade_flows
            # Importers cannot spend more on imports than available domestic resources.
            import_scale = jnp.minimum(
                1.0, available / (valued_flows.sum(axis=(0, 2)) + 1e-8)
            )
            trade_flows = trade_flows * import_scale[None, :, None]
            valued_flows = valued_flows * import_scale[None, :, None]
        imports = trade_flows.sum(axis=2).T
        cbam = self.cbam(params, self.data, state, decisions, trade_flows)
        mrv_cost = self.mrv_cost(state, cbam, trade_flows)
        transfers, income = self._transfers_and_income(
            params, decisions, cbam, gross_output, abatement_cost
        )
        if self.pay_for_trade:
            export_revenue = valued_flows.sum(axis=(1, 2))
            import_expenditure = valued_flows.sum(axis=(0, 2))
            income = income + export_revenue - import_expenditure
        income = income - diversion_cost - mrv_cost

        welfare_multiplier = jnp.clip(
            1.0
            - cbam.cost
            / (gross_output + 1e-8)
            * self.welfare_loss_per_unit_tariff,
            0.0,
            1.0,
        )
        return TradeOutcome(
            gross_imports=imports,
            net_imports=imports,
            welfare_multiplier=welfare_multiplier,
            income=income,
            state={
                "production_by_sector": sectoral_output,
                "dest_alloc_current": destinations,
                "trade_flows": trade_flows,
                "gross_imports": imports,
                "imports_minus_tariffs": imports,
                "import_tariffs": cbam.tariffs,
                "cbam_cost_all_regions": cbam.cost,
                "cbam_revenue": cbam.revenue,
                "transfer_received": transfers,
                "trade_income_all_regions": income,
                "trade_prices": prices,
                "diversion_cost_all_regions": diversion_cost,
                "mrv_cost_all_regions": mrv_cost,
            },
        )

    def features(self, state):
        n = self.num_regions
        local = {
            "trade_flows": state["trade_flows"],
            "dest_alloc_current": state["dest_alloc_current"],
            "cbam_cost_all_regions": state["cbam_cost_all_regions"],
            "transfer_received": state["transfer_received"],
            "trade_income_all_regions": state["trade_income_all_regions"],
        }
        if self.diversion_cost_coef > 0.0:
            local["diversion_cost_all_regions"] = state[
                "diversion_cost_all_regions"
            ]
        if self.mrv_cost_coef > 0.0:
            local["mrv_cost_all_regions"] = state["mrv_cost_all_regions"]
        shared = {
            "cbam_revenue": state["cbam_revenue"],
            "cbam_tariff_rate": state["cbam_tariff_rate"],
            "revenue_share": jnp.asarray(self.revenue_share),
        }
        return {
            **{name: value.reshape(n, -1) for name, value in local.items()},
            **{
                name: jnp.tile(value.reshape(1, -1), (n, 1))
                for name, value in shared.items()
            },
        }
