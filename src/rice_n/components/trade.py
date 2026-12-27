"""Trade models: what regions decide about trade, and the flows that follow from it.

Matrices are indexed [importer, exporter].
"""

from abc import abstractmethod
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from .._base import Action
from ..params import RiceParams


class TradeOutcome(NamedTuple):
    gross_imports: Array
    net_imports: Array  # what arrives after tariffs, enters consumption
    welfare_multiplier: Array  # per region, applied to utility
    state: dict  # state entries to update
    income: Array | None = None  # net trade, tariff, or transfer income


class TradeModel(eqx.Module):
    @abstractmethod
    def actions(self, num_regions: int) -> dict[str, Action]:
        """The trade actions of each region."""

    @abstractmethod
    def initial_state(self, params: RiceParams) -> dict: ...

    @abstractmethod
    def step(
        self,
        params: RiceParams,
        state: dict,
        decisions: dict[str, Array],
        gross_output: Array,
        investment: Array,
        abatement_cost: Array,
    ) -> TradeOutcome: ...

    @abstractmethod
    def action_masks(
        self, params: RiceParams, state: dict, num_levels: int
    ) -> dict[str, Array]:
        """The allowed levels, as {action: [region, *action.shape, level]}."""

    def features(self, state: dict) -> dict:
        """Trade state observed by regions, as {name: [region, size]}."""
        return {}


class NoTrade(TradeModel):
    def actions(self, num_regions):
        return {}

    def initial_state(self, params):
        return {}

    def action_masks(self, params, state, num_levels):
        return {}

    def step(self, params, state, decisions, gross_output, investment, abatement_cost):
        n = params.num_regions
        no_flows = jnp.zeros((n, n))
        return TradeOutcome(no_flows, no_flows, jnp.ones(n), {})


class BidLimitTrade(TradeModel):
    """Regions bid for imports, limit their exports and put tariffs on imports.

    - `import_bid`: imports from each region, as a share of the importer's own output
    - `import_tariff`: tariff on each region
    - `export_limit`: maximum exports, as a share of own output

    Trade is not paid for but builds up a balance; a debt reduces a region's imports.
    Tariffs cost the exporter welfare (Nordhaus 2015), exports gain it welfare.
    """

    init_capital_multiplier: float = 10.0
    balance_interest_rate: float = 0.1
    welfare_loss_per_unit_tariff: float = 0.4
    welfare_gain_per_unit_exported: float = 0.4
    apply_welfloss: bool = True  # False also switches off the gain
    apply_welfgain: bool = True

    def actions(self, num_regions):
        return {
            "import_bid": Action((num_regions,)),
            "import_tariff": Action((num_regions,)),
            "export_limit": Action(),
        }

    def initial_state(self, params):
        n = params.num_regions
        return {
            "current_balance_all_regions": jnp.zeros(n),
            "import_bids_all_regions": params.ximport,
            "import_tariffs_all_regions": jnp.zeros((n, n)),
            "gross_imports": jnp.zeros((n, n)),
            "imports_minus_tariffs": jnp.zeros((n, n)),
            "export_limit_all_regions": params.xexport,
        }

    def action_masks(self, params, state, num_levels):
        n = params.num_regions
        no_action = jnp.arange(num_levels) == 0
        not_self = ~jnp.eye(n, dtype=bool)[:, :, None] | no_action

        output = state["gross_output_all_regions"]
        investment = state["investment_all_regions"]
        feasible = jnp.where(  # there is no output yet before the first step
            output > 0, jnp.clip((output - investment) / output, 0.0, 1.0), 1.0
        )
        levels = jnp.arange(num_levels) / num_levels
        return {
            "import_bid": not_self,
            "import_tariff": not_self,
            "export_limit": levels <= feasible[:, None],
        }

    def step(self, params, state, decisions, gross_output, investment, abatement_cost):
        itself = jnp.eye(params.num_regions, dtype=bool)
        bids = jnp.where(itself, 0.0, decisions["import_bid"])
        tariffs = decisions["import_tariff"]
        export_limit = decisions["export_limit"]

        balance = state["current_balance_all_regions"] * (
            1 + self.balance_interest_rate
        )
        gross_imports = self.gross_imports(
            params, bids, export_limit, balance, gross_output, investment
        )
        net_imports = gross_imports * (1 - tariffs)
        trade_balance = params.xDelta * (
            jnp.sum(gross_imports, axis=0) - jnp.sum(gross_imports, axis=1)
        )
        return TradeOutcome(
            gross_imports=gross_imports,
            net_imports=net_imports,
            welfare_multiplier=self.welfare_multiplier(
                gross_output, gross_imports, net_imports, tariffs
            ),
            state={
                "current_balance_all_regions": balance + trade_balance,
                "import_bids_all_regions": bids,
                "import_tariffs_all_regions": tariffs,
                "gross_imports": gross_imports,
                "imports_minus_tariffs": net_imports,
                "export_limit_all_regions": export_limit,
            },
        )

    def gross_imports(
        self, params, bids, export_limit, balance, gross_output, investment
    ) -> Array:
        # Regions can't bid for more than their own output, less if they are in debt
        total_bids = jnp.sum(bids, axis=1, keepdims=True) + 1e-8
        budget = gross_output[:, None]
        desired = jnp.where(
            total_bids * budget > budget, bids / total_bids * budget, bids * budget
        )
        debt_ratio = jnp.clip(
            balance * self.init_capital_multiplier / params.xK_0, -1.0, 0.0
        )
        desired *= (1 + debt_ratio)[:, None]

        # Exporters scale everyone down when they can't meet all demand
        max_exports = jnp.where(
            export_limit * gross_output <= gross_output - investment,
            export_limit * gross_output,
            gross_output - investment,
        )
        desired_exports = jnp.sum(desired, axis=0) + 1e-8
        return jnp.where(
            desired_exports > max_exports,
            desired / desired_exports * max_exports,
            desired,
        )

    def welfare_multiplier(
        self, gross_output, gross_imports, net_imports, tariffs
    ) -> Array:
        if not self.apply_welfloss:
            return jnp.ones_like(gross_output)
        multiplier = 1 - (
            (gross_imports * tariffs).sum(axis=0)
            / gross_output
            * self.welfare_loss_per_unit_tariff
        )
        if self.apply_welfgain:
            multiplier += (
                net_imports.sum(axis=0)
                / gross_output
                * self.welfare_gain_per_unit_exported
            )
        return multiplier
