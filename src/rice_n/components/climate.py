"""Carbon cycles and temperature models.

A carbon model turns emissions into an atmospheric carbon mass, a temperature model turns
that into warming. Both return the state entries they update. All of them assume 5-year steps.
"""

from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp
import optimistix as optx
from jaxtyping import Array

from ..params import RiceParams

GTCO2_PER_YEAR_TO_GTC_PER_STEP = 1.36388  # 5 / 3.67


class CarbonModel(eqx.Module):
    def initial_state(self, params: RiceParams) -> dict:
        """Every carbon model has all entries, also those it does not use."""
        reservoirs = jnp.array(
            [params.xM_R1_0, params.xM_R2_0, params.xM_R3_0, params.xM_R4_0]
        )
        return {
            "global_carbon_mass": jnp.array(
                [params.xM_AT_0, params.xM_UP_0, params.xM_LO_0]
            ),
            "global_land_emissions": 0.0,
            "global_emissions": params.xEInd_0 + params.xEL_0,
            "global_alpha": params.xalpha_0,
            "global_carbon_reservoirs": reservoirs,
            "global_cumulative_emissions": params.xEcum_0,
            "global_cumulative_land_emissions": params.xEcumL_0,
            "global_acc_pert_carb_stock": (
                params.xEcum_0
                + params.xEcumL_0
                - (params.xM_R1_0 + params.xM_R2_0 + params.xM_R3_0 + params.xM_R4_0)
            ),
        }

    @abstractmethod
    def step(self, params: RiceParams, state: dict, emissions: Array) -> dict:
        """`emissions`: industrial emissions per region, in GtCO2 per year."""

    @abstractmethod
    def features(self, state: dict) -> dict:
        """What all regions observe."""

    def land_emissions(self, params: RiceParams, state: dict) -> Array:
        """Land use emissions, split equally over the regions."""
        return (
            params.xE_L0
            * jnp.power(1 - params.xdelta_EL, state["activity_timestep"] - 1)
            / params.num_regions
        )


class DiceCarbon(CarbonModel):
    """DICE-2016R-style three-reservoir carbon cycle with linear diffusion."""

    def step(self, params, state, emissions):
        land_emissions = self.land_emissions(params, state)
        total = jnp.sum(emissions + land_emissions)
        return {
            "global_land_emissions": land_emissions,
            "global_carbon_mass": (
                jnp.dot(jnp.asarray(params.xPhi_M), state["global_carbon_mass"])
                + jnp.dot(jnp.asarray(params.xB_M), total)
            ),
        }

    def features(self, state):
        return {k: state[k] for k in ("global_carbon_mass", "global_land_emissions")}


class FairCarbon(CarbonModel):
    """Four-reservoir FaIR v1.3 carbon cycle with state-dependent time-scale scaling."""

    def alpha(self, params: RiceParams, state: dict, share: Array, tau: Array) -> Array:
        return solve_for_alpha(
            state["global_alpha"],
            share,
            tau,
            params.irf0,
            params.irC,
            params.irT,
            state["global_acc_pert_carb_stock"],
            state["global_temperature"][0],
        )

    def next_reservoirs(
        self, reservoirs: Array, share: Array, tau: Array, alpha: Array, total: Array
    ) -> Array:
        # Five yearly steps, written as a partial geometric series.
        rate = 1.0 / (alpha * tau)
        decay = jnp.exp(-5.0 * rate)
        series = jnp.exp(-rate) * jnp.expm1(-5.0 * rate) / jnp.expm1(-rate)
        return (
            reservoirs * decay
            + share * total / 5.0 * GTCO2_PER_YEAR_TO_GTC_PER_STEP * series
        )

    def step(self, params, state, emissions):
        share = jnp.array([params.xM_a0, params.xM_a1, params.xM_a2, params.xM_a3])
        tau = jnp.array([params.xM_t0, params.xM_t1, params.xM_t2, params.xM_t3])
        alpha = self.alpha(params, state, share, tau)

        land_emissions = self.land_emissions(params, state)
        total = jnp.sum(emissions + land_emissions)

        # The cumulative emissions lag one step behind
        cumulative = (
            state["global_cumulative_emissions"]
            + (
                state["global_emissions"]
                - params.num_regions * state["global_land_emissions"]
            )
            * GTCO2_PER_YEAR_TO_GTC_PER_STEP
        )
        cumulative_land = (
            state["global_cumulative_land_emissions"]
            + state["global_land_emissions"]
            * params.num_regions
            * GTCO2_PER_YEAR_TO_GTC_PER_STEP
        )
        reservoirs = self.next_reservoirs(
            state["global_carbon_reservoirs"], share, tau, alpha, total
        )
        in_atmosphere = jnp.sum(reservoirs)
        return {
            "global_alpha": alpha,
            "global_land_emissions": land_emissions,
            "global_emissions": total,
            "global_cumulative_emissions": cumulative,
            "global_cumulative_land_emissions": cumulative_land,
            "global_carbon_reservoirs": reservoirs,
            "global_acc_pert_carb_stock": cumulative + cumulative_land - in_atmosphere,
            "global_carbon_mass": state["global_carbon_mass"]
            .at[0]
            .set(params.xM_AT_1750 + in_atmosphere),
        }

    def features(self, state):
        names = (
            "global_land_emissions",
            "global_emissions",
            "global_alpha",
            "global_carbon_reservoirs",
            "global_cumulative_emissions",
            "global_cumulative_land_emissions",
            "global_acc_pert_carb_stock",
        )
        atmosphere = state["global_carbon_mass"][0]
        return {"global_carbon_mass": atmosphere, **{k: state[k] for k in names}}


class AR5Carbon(FairCarbon):
    """IPCC AR5 impulse-response carbon cycle without state-dependent time-scale feedback."""

    def alpha(self, params, state, share, tau):
        return 1.0

    def features(self, state):
        features = super().features(state)
        del features["global_alpha"]
        return features


class DFairCarbon(FairCarbon):
    """Continuous-emissions DFaIR carbon cycle with emissions spread over each step."""

    def next_reservoirs(self, reservoirs, share, tau, alpha, total):
        return reservoirs * jnp.exp(
            -5 / (tau * alpha)
        ) + share * total / 5 * GTCO2_PER_YEAR_TO_GTC_PER_STEP * tau * alpha * (
            -jnp.expm1(-5.0 / (alpha * tau))
        )


def solve_for_alpha(prev_alpha, share, tau, irf0, irC, irT, carbon_stock, temperature):
    """Find the alpha for which the 100-year impulse response matches its target."""

    def objective(inverse_alpha, _):
        response = share * tau * -jnp.expm1(-100.0 * inverse_alpha / tau)
        return jnp.sum(response) - inverse_alpha * (
            irf0 + irC * carbon_stock + irT * temperature
        )

    solution = optx.root_find(
        objective,
        optx.Bisection(rtol=1e-4, atol=1e-4),
        1.0 / prev_alpha,
        options={"lower": 0.01, "upper": 100},
    )
    return 1.0 / solution.value


class TemperatureModel(eqx.Module):
    @abstractmethod
    def initial_temperature(self, params: RiceParams) -> Array:
        """Atmosphere and lower ocean, degrees above pre-industrial."""

    def initial_state(self, params: RiceParams) -> dict:
        return {
            "global_temperature": self.initial_temperature(params),
            "global_temperature_boxes": jnp.array([params.xT_LO_0, params.xT_UO_0]),
            "global_exogenous_emissions": 0.0,
        }

    @abstractmethod
    def step(self, params: RiceParams, state: dict, carbon_mass: Array) -> dict:
        """`carbon_mass`: the new `global_carbon_mass`; `state` still has the old one."""

    def features(self, state: dict) -> dict:
        """What all regions observe."""
        names = ("global_temperature", "global_exogenous_emissions")
        return {k: state[k] for k in names}

    def forcing(
        self, params: RiceParams, state: dict, carbon_mass: Array
    ) -> tuple[Array, Array]:
        """Total and non-CO2 radiative forcing."""
        f_0, f_1 = params.xf_0, params.xf_1
        exogenous = f_0 + jnp.minimum(
            f_1 - f_0, (f_1 - f_0) / params.xt_f * (state["activity_timestep"] - 1)
        )
        total = (
            params.xF_2x
            * jnp.log(carbon_mass[0] / jnp.asarray(params.xM_AT_1750))
            / jnp.log(2)
            + exogenous
        )
        return total, exogenous


class DiceTemperature(TemperatureModel):
    """DICE-2016R-style two-box temperature response."""

    def initial_temperature(self, params):
        return jnp.array([params.xT_AT_0, params.xT_LO_0])

    def step(self, params, state, carbon_mass):
        forcing, exogenous = self.forcing(params, state, carbon_mass)
        return {
            "global_exogenous_emissions": exogenous,
            "global_temperature": (
                jnp.dot(jnp.asarray(params.xPhi_T), state["global_temperature"])
                + jnp.dot(jnp.asarray(params.xB_T), forcing)
            ),
        }


class FairTemperature(TemperatureModel):
    """FaIR two-box temperature response."""

    def initial_temperature(self, params):
        return jnp.array([params.xT_AT_0_FaIR, params.xT_LO_0_FaIR])

    def step(self, params, state, carbon_mass):
        forcing, exogenous = self.forcing(params, state, carbon_mass)
        upper_0, lower_0 = state["global_temperature"]
        feedback = params.xF_2x / params.xT_2x

        upper = upper_0
        for _ in range(4):
            upper = upper + 1 / params.xT_1 * (
                (forcing - feedback * upper) - params.xT_3 * (upper - lower_0)
            )
        lower = lower_0 + 5 * params.xT_3 / params.xT_4 * (upper_0 - lower_0)
        return {
            "global_exogenous_emissions": exogenous,
            "global_temperature": jnp.array([upper, lower]),
        }


class DFairTemperature(TemperatureModel):
    """DFaIR two-box temperature response with exponential box relaxation."""

    def initial_temperature(self, params):
        return jnp.array([params.xT_LO_0 + params.xT_UO_0, params.xT_LO_0])

    def step(self, params, state, carbon_mass):
        forcing, exogenous = self.forcing(params, state, carbon_mass)
        response_time = jnp.array([params.xT_LO_rt, params.xT_UO_rt])
        equilibrium = jnp.array([params.xT_LO_tq, params.xT_UO_tq])
        boxes = state["global_temperature_boxes"] * jnp.exp(
            -5 / response_time
        ) + equilibrium * forcing * -jnp.expm1(-5.0 / response_time)
        return {
            "global_exogenous_emissions": exogenous,
            "global_temperature_boxes": boxes,
            "global_temperature": jnp.array([jnp.sum(boxes), 0]),
        }

    def features(self, state):
        return {
            **super().features(state),
            "global_temperature": state["global_temperature"][0],
            "global_temperature_boxes": state["global_temperature_boxes"],
        }
