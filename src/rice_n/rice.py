from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp

from ._base import Action, RiceBase
from .components import (
    ArmingtonConsumption,
    BidLimitTrade,
    CarbonModel,
    DiceCarbon,
    DiceTemperature,
    TemperatureModel,
    TradeModel,
    backstop_abatement_cost,
    crra_utility,
    dice_damages,
)
from .params import RiceParams


class Rice(RiceBase):
    """Every region decides on its savings, mitigation and trade; its reward is its welfare.

    env = Rice(load_params(7), damage_fn=quadratic_damages, trade=NoTrade())
    """

    params: RiceParams

    damage_fn: Callable = dice_damages
    abatement_cost_fn: Callable = backstop_abatement_cost
    consumption_fn: Callable = ArmingtonConsumption()
    utility_fn: Callable = crra_utility
    trade: TradeModel = BidLimitTrade()
    carbon: CarbonModel = DiceCarbon()
    temperature: TemperatureModel = DiceTemperature()

    num_action_levels: int | None = eqx.field(static=True, default=10)
    """With `num_action_levels=n` rates are discrete, 0, 1/n, ... (with masking). If `None` they are continuous in [0, 1] (no masking)."""
    info_fn: Callable | None = None  # info_fn(state, decisions, rewards) -> dict

    @property
    def num_regions(self) -> int:
        return self.params.num_regions

    @property
    def episode_length(self) -> int:
        return self.params.xN

    def actions(self):
        return {
            "savings_rate": Action(),
            "mitigation_rate": Action(),
            **self.trade.actions(self.num_regions),
        }

    def initial_state(self, key):
        p = self.params
        zeros = jnp.zeros(self.num_regions)
        return {
            "current_timestep": 0,  # steps of the environment
            "activity_timestep": 0,  # steps of the world
            "current_simulation_year": p.xt_0,
            "savings_all_regions": p.xsaving_0,
            "mitigation_rates_all_regions": p.xmitigation_0,
            "capital_all_regions": p.xK_0,
            "labor_all_regions": p.xL_0,
            "production_factor_all_regions": p.xA_0,
            "intensity_all_regions": p.xsigma_0,
            "production_all_regions": zeros,
            "gross_output_all_regions": zeros,
            "investment_all_regions": zeros,
            "aggregate_consumption": zeros,
            "abatement_cost_all_regions": zeros,
            "damages_all_regions": zeros,
            "utility_all_regions": zeros,
            "utility_times_welfloss_all_regions": zeros,
            **self.trade.initial_state(p),
            **self.carbon.initial_state(p),
            **self.temperature.initial_state(p),
        }

    def transition(self, key, state, decisions):
        """The climate-economy step: advance the world by `params.xDelta` years.

        A wrapper can add `decisions["transfers"]`: income per region, for consumption.
        """
        p = self.params
        years = p.xDelta
        t = state["activity_timestep"] + 1
        state = {**state, "activity_timestep": t}

        savings_rate = decisions["savings_rate"]
        mitigation_rate = decisions["mitigation_rate"]
        capital = state["capital_all_regions"]
        labor = state["labor_all_regions"]
        productivity = state["production_factor_all_regions"]
        intensity = state["intensity_all_regions"]

        # Output, minus what climate damages and abatement take
        production = (
            productivity
            * jnp.power(capital, p.xgamma)
            * jnp.power(labor / 1000, 1 - p.xgamma)
        )
        damages = self.damage_fn(p, state)  # the share that remains
        abatement_cost = self.abatement_cost_fn(p, state, mitigation_rate)
        gross_output = damages * (1 - abatement_cost) * production

        # Output is invested, exported or consumed
        investment = savings_rate * gross_output
        trade = self.trade.step(
            p, state, decisions, gross_output, investment, abatement_cost
        )
        exports = trade.gross_imports.sum(axis=0)
        if trade.income is None:
            domestic = (
                gross_output
                - investment
                - exports
                + decisions.get("transfers", 0.0)
            )
        else:
            trade_income = jnp.asarray(trade.income)
            investment = investment + savings_rate * trade_income
            domestic = (
                gross_output
                - investment
                - exports
                + trade_income
                + decisions.get("transfers", 0.0)
            )
        consumption = self.consumption_fn(
            jnp.maximum(domestic, 1e-8), trade.net_imports
        )
        utility = self.utility_fn(p, state, consumption)

        # Emissions warm the climate
        emissions = intensity * (1 - mitigation_rate) * production
        carbon = self.carbon.step(p, state, emissions)
        temperature = self.temperature.step(p, state, carbon["global_carbon_mass"])

        # What the next step starts with
        next_capital = jnp.power(1 - p.xdelta_K, years) * capital + years * investment
        next_labor = labor * jnp.power((1 + p.xL_a) / (1 + labor), p.xl_g)
        next_productivity = productivity * (
            jnp.exp(0.0033) + p.xg_A * jnp.exp(-p.xdelta_A * years * (t - 1))
        )
        next_intensity = intensity * jnp.exp(
            -p.xg_sigma * jnp.power(1 - p.xdelta_sigma, years * (t - 1)) * years
        )

        return {
            **state,
            "current_simulation_year": state["current_simulation_year"] + years,
            "savings_all_regions": savings_rate,
            "mitigation_rates_all_regions": mitigation_rate,
            "capital_all_regions": next_capital,
            "labor_all_regions": next_labor,
            "production_factor_all_regions": next_productivity,
            "intensity_all_regions": next_intensity,
            "production_all_regions": production,
            "gross_output_all_regions": gross_output,
            "investment_all_regions": investment,
            "aggregate_consumption": consumption,
            "abatement_cost_all_regions": abatement_cost,
            "damages_all_regions": damages,
            "utility_all_regions": utility,
            "utility_times_welfloss_all_regions": utility * trade.welfare_multiplier,
            **trade.state,
            **carbon,
            **temperature,
        }

    def features(self, state):
        seen_by_all = {
            "activity_timestep": state["activity_timestep"],
            "mitigation_rates_all_regions": state["mitigation_rates_all_regions"],
            **self.carbon.features(state),
            **self.temperature.features(state),
        }
        seen_by_region_itself = [
            "production_factor_all_regions",
            "intensity_all_regions",
            "damages_all_regions",
            "abatement_cost_all_regions",
            "production_all_regions",
            "utility_all_regions",
            "capital_all_regions",
            "labor_all_regions",
            "gross_output_all_regions",
            "investment_all_regions",
            "aggregate_consumption",
        ]
        n = self.num_regions
        return {
            **{k: jnp.tile(v.reshape(1, -1), (n, 1)) for k, v in seen_by_all.items()},
            **{k: state[k].reshape(n, 1) for k in seen_by_region_itself},
            **self.trade.features(state),
        }

    def action_masks(self, state):
        n, levels = self.num_regions, self.num_action_levels
        return {
            "savings_rate": jnp.ones((n, levels), dtype=bool),
            "mitigation_rate": jnp.ones((n, levels), dtype=bool),
            **self.trade.action_masks(self.params, state, levels),
        }

    def rewards(self, state, prev_state):
        return state["utility_times_welfloss_all_regions"]

    def info(self, state, decisions, rewards):
        return self.info_fn(state, decisions, rewards) if self.info_fn else {}
