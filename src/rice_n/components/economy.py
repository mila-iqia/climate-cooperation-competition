"""Damages, abatement cost, consumption and utility. Each can be replaced by any function with the same arguments.

`state` will hold the values at the start of the step,
except `activity_timestep`, which counts this step (1, 2, ...).
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from ..params import RiceParams


def dice_damages(params: RiceParams, state: dict) -> Array:
    """The share of output that remains after climate damages."""
    temperature = state["global_temperature"][0]
    return 1 / (
        1
        + params.xa_1 * temperature
        + params.xa_2 * jnp.power(temperature, params.xa_3)
    )


def quadratic_damages(params: RiceParams, state: dict) -> Array:
    """`dmg_function="updated"` in rice_jax."""
    temperature = state["global_temperature"][0]
    remaining = 1 - (params.xa_updated * (temperature**2)) / 100
    return jnp.broadcast_to(remaining, (params.num_regions,))


def backstop_abatement_cost(
    params: RiceParams, state: dict, mitigation_rate: Array
) -> Array:
    """The share of output spent on mitigation."""
    cost_of_full_mitigation = (
        params.xp_b
        / (1000 * params.xtheta_2)
        * jnp.power(1 - params.xdelta_pb, state["activity_timestep"] - 1)
        * state["intensity_all_regions"]
    )
    return cost_of_full_mitigation * jnp.pow(mitigation_rate, params.xtheta_2)


class ArmingtonConsumption(eqx.Module):
    """CES aggregate of domestic goods and the imports from every other region."""

    preference_for_domestic: float = 0.5
    substitution_rate: float = 0.5

    def __call__(self, domestic: Array, net_imports: Array) -> Array:
        rate = self.substitution_rate
        num_others = net_imports.shape[0] - 1
        preference_per_import = (1 - self.preference_for_domestic) / num_others
        from_domestic = self.preference_for_domestic * domestic**rate
        from_imports = jnp.sum(
            preference_per_import * jnp.pow(net_imports + 1e-8, rate), axis=1
        )
        return (from_domestic + from_imports) ** (1 / rate)


def crra_utility(params: RiceParams, state: dict, consumption: Array) -> Array:
    population = state["labor_all_regions"] / 1000.0
    return (
        population
        * (jnp.power(consumption / population + 1e-0, 1 - params.xalpha) - 1)
        / (1 - params.xalpha)
    )
