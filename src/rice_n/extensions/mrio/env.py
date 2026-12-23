from collections.abc import Callable
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..._base import Action
from ...components import NoTrade, TradeModel
from ...params import RiceParams
from ...rice import Rice
from .cbam import CBAM, ClubCBAM, by_burden
from .data import MRIOData


class _TransitionCostAbatement(eqx.Module):
    base_fn: Callable
    coefficient: float
    cost_of_decreases: bool = eqx.field(static=True)

    def __call__(
        self, params: RiceParams, state: dict, mitigation_rate: Array
    ) -> Array:
        base_cost = self.base_fn(params, state, mitigation_rate)
        change = mitigation_rate - state["mitigation_rates_all_regions"]
        if not self.cost_of_decreases:
            change = jnp.maximum(change, 0.0)
        transition_cost = self.coefficient * (
            change / float(params.xDelta)
        ) ** 2
        remaining = jnp.clip(1.0 - transition_cost, 0.0, 1.0)
        return 1.0 - (1.0 - base_cost) * remaining


class RiceMRIO(Rice):
    """`Rice` with trade per sector: regions decide where their exports go, not how much.

        data = load_mrio("eora_agg_9", "CountryClass_9.csv", sectors="dirty")
        env = RiceMRIO(load_params("setup_9"), data=data, cbam=DifferentialCBAM(importer=3))

    The cost of the tariffs is `cbam_cost_all_regions`. It has no effect by itself: either
    put a `CBAMPenalty` around the env, or set `welfare_loss_per_unit_tariff`.

    `export_reallocation` has a value per (sector, destination): 0.5 keeps the share of
    the base year, more or less sends more or less there.
    """

    data: MRIOData = eqx.field(kw_only=True)
    cbam: CBAM = eqx.field(kw_only=True)
    trade: TradeModel = NoTrade()  # replaced by the trade below

    cbam_tariff_rates: tuple[float, ...] = (1.0,)
    """Every episode uses one of these, at random. Regions observe which."""
    welfare_loss_per_unit_tariff: float = 0.0

    # Trade
    max_reallocation: float = 3.0  # in logits
    persistence: float = 0.0  # weight of the previous shares versus the base year
    baseline_decay: float = 0.0  # if > 0, the weight of the base year declines

    # Cost of changing the mitigation rate: share of output per (change per year)^2
    transition_cost: float = 0.0
    transition_cost_of_decreases: bool = eqx.field(static=True, default=True)

    # Tariff revenue that goes back to the exporters
    revenue_share: float = 0.0
    revenue_multiplier: float = 1.0  # > 1: topped up with other climate finance
    allocation_fn: Callable = by_burden
    transfers_for_abatement: bool = eqx.field(static=True, default=False)
    """Transfers can only pay for abatement, instead of adding to consumption."""

    def __check_init__(self):
        if isinstance(self.cbam, ClubCBAM) and self.welfare_loss_per_unit_tariff:
            raise ValueError("Use a CBAMPenalty with clubs, not a welfare loss")

    def actions(self):
        reallocation = Action((self.data.num_sectors * self.num_regions,))
        return {**super().actions(), "export_reallocation": reallocation}

    def initial_state(self, key):
        n, sectors = self.num_regions, self.data.num_sectors
        rates = jnp.array(self.cbam_tariff_rates)
        zeros = jnp.zeros(n)
        return {
            **super().initial_state(key),
            "cbam_tariff_rate": rates[jax.random.randint(key, (), 0, len(rates))],
            "production_by_sector": jnp.zeros((n, sectors)),
            "dest_alloc_current": self.data.destination_shares,
            "trade_flows": jnp.zeros((n, n, sectors)),
            "gross_imports": jnp.zeros((n, n)),
            "imports_minus_tariffs": jnp.zeros((n, n)),
            "import_tariffs": jnp.zeros((n, n)),
            "cbam_cost_all_regions": zeros,
            "cbam_revenue": zeros,
            "transfer_received": zeros,
        }

    def transition(self, key, state, decisions):
        # Inject MRIO cost into Rice's pre-investment abatement-cost stage.
        env = replace(
            self,
            abatement_cost_fn=_TransitionCostAbatement(
                self.abatement_cost_fn,
                self.transition_cost,
                self.transition_cost_of_decreases,
            ),
        )
        state = super(RiceMRIO, env).transition(key, state, decisions)
        output = state["gross_output_all_regions"]
        investment = state["investment_all_regions"]

        # Trade
        production = self.data.output_shares * state["production_all_regions"][:, None]
        destinations = self.destination_shares(state, decisions["export_reallocation"])
        exports = production * self.data.export_shares
        trade_flows = (exports[:, :, None] * destinations).transpose(0, 2, 1)
        imports = trade_flows.sum(axis=2).T  # [importer, exporter]
        cbam = self.cbam(self.params, self.data, state, trade_flows)
        transfers = self.transfers(state, cbam)

        # Consumption, which replaces the one without trade
        extra_consumption = transfers
        if self.transfers_for_abatement:
            abatement = state["abatement_cost_all_regions"]
            spent = abatement * (output / jnp.maximum(1.0 - abatement, 1e-8))
            subsidy = jnp.minimum(transfers, spent)
            savings_rate = investment / jnp.maximum(output, 1e-8)
            output = output + subsidy
            investment = investment + savings_rate * subsidy
            extra_consumption = 0.0
        domestic = output - investment - imports.sum(axis=0)
        consumption = self.consumption_fn(jnp.maximum(domestic, 1e-8), imports)
        consumption = consumption + extra_consumption
        utility = self.utility_fn(self.params, state, consumption)

        return {
            **state,
            "production_by_sector": production,
            "dest_alloc_current": destinations,
            "trade_flows": trade_flows,
            "gross_imports": imports,
            "imports_minus_tariffs": imports,  # tariffs don't take any goods
            "import_tariffs": cbam.tariffs,
            "cbam_cost_all_regions": cbam.cost,
            "cbam_revenue": cbam.revenue,
            "transfer_received": transfers,
            "aggregate_consumption": consumption,
            "utility_all_regions": utility,
            "utility_times_welfloss_all_regions": utility
            * self.welfare_multiplier(state, imports, cbam.tariffs),
        }

    def destination_shares(self, state, reallocation):
        """Where the exports of each sector go, [region, sector, destination]."""
        n = self.num_regions
        base_year = jnp.asarray(self.data.destination_shares)
        weight = 1.0 - self.persistence
        if self.baseline_decay > 0:
            steps = self.baseline_decay * state["activity_timestep"]
            weight = jnp.power(jnp.maximum(weight, 1e-10), steps)
            anchor = weight * base_year + (1.0 - weight) * state["dest_alloc_current"]
        else:
            anchor = weight * base_year + self.persistence * state["dest_alloc_current"]

        change = (reallocation * 2.0 - 1.0) * self.max_reallocation
        itself = jnp.eye(n, dtype=bool)[:, None, :]
        logits = jnp.where(itself, -1e9, jnp.log(anchor + 1e-10))
        return jax.nn.softmax(logits + change.reshape(base_year.shape), axis=2)

    def transfers(self, state, cbam):
        weights = self.allocation_fn(
            cbam.cost,
            state["mitigation_rates_all_regions"],
            state["gross_output_all_regions"],
        )
        weights = jnp.where(cbam.revenue > 0, 0.0, weights)  # not to who collects it
        share = weights / (weights.sum() + 1e-8)
        pool = cbam.cost.sum() * self.revenue_multiplier
        return self.revenue_share * pool * share

    def welfare_multiplier(self, state, imports, tariffs):
        output = state["gross_output_all_regions"]
        taxed_exports = jnp.where(tariffs > 0, imports, 0.0).sum(axis=0)
        tariffs_paid = taxed_exports / (output + 1e-8) * tariffs.sum(axis=0)
        loss = tariffs_paid * self.welfare_loss_per_unit_tariff
        return jnp.clip(1.0 - loss, 0.0, 1.0)

    def features(self, state):
        n = self.num_regions
        own = {
            "gross_output": state["gross_output_all_regions"],
            "utility": state["utility_all_regions"],
            "trade_flows": state["trade_flows"],
            "dest_alloc": state["dest_alloc_current"],
            "cbam_cost": state["cbam_cost_all_regions"],
            "transfer_received": state["transfer_received"],
        }
        shared = {
            "activity_timestep": state["activity_timestep"],
            "cbam_revenue": state["cbam_revenue"],
            "cbam_tariff_rate": state["cbam_tariff_rate"],
            "revenue_share": jnp.asarray(self.revenue_share),
        }
        return {
            **{k: v.reshape(n, -1) for k, v in own.items()},
            **{k: jnp.tile(v.reshape(1, -1), (n, 1)) for k, v in shared.items()},
        }

    def action_masks(self, state):
        size = self.data.num_sectors * self.num_regions
        shape = (self.num_regions, size, self.num_action_levels)
        everything = jnp.ones(shape, dtype=bool)
        return {**super().action_masks(state), "export_reallocation": everything}
