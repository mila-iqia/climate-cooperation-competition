"""Carbon border tariffs, and how their revenue is shared.

`state` is the one after the climate-economy step, so with the current mitigation rates.
"""

from abc import abstractmethod
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ...params import RiceParams
from .data import MRIOData


class CBAMOutcome(NamedTuple):
    cost: Array  # [exporter]
    revenue: Array  # [importer]
    tariffs: Array  # [importer, exporter]; for clubs before the emissions intensity


class CBAM(eqx.Module):
    @abstractmethod
    def __call__(
        self, params: RiceParams, data: MRIOData, state: dict, trade_flows: Array
    ) -> CBAMOutcome:
        """`trade_flows` are [exporter, importer, sector]."""


def marginal_abatement_cost(params, mitigation_rate, t):
    """Of the backstop technology; mitigation counts as at least 1%."""
    price = jnp.asarray(params.xp_b, jnp.float32)
    decline = jnp.asarray(params.xdelta_pb, jnp.float32)
    exponent = jnp.asarray(params.xtheta_2, jnp.float32)
    decay = jnp.power(jnp.maximum(1.0 - decline, 0.0), t - 1.0)
    return price * decay * jnp.power(jnp.maximum(mitigation_rate, 0.01), exponent - 1.0)


def _one_importer(importer, trade_flows, cost):
    n = len(cost)
    imports = trade_flows.sum(axis=2)[:, importer]
    rate = jnp.clip(cost / (imports + 1e-8), 0.0, 1.0)
    return CBAMOutcome(
        cost=cost,
        revenue=jnp.zeros(n).at[importer].set(cost.sum()),
        tariffs=jnp.zeros((n, n)).at[importer].set(rate),
    )


class FlatCBAM(CBAM):
    """One region taxes the emissions in its imports, at `cbam_tariff_rate`."""

    importer: int = eqx.field(static=True)

    def __call__(self, params, data, state, trade_flows):
        remaining = jnp.clip(1.0 - state["mitigation_rates_all_regions"], 0.0, 1.0)
        intensity = data.emissions_intensity * remaining[:, None]
        exports = trade_flows[:, self.importer]
        cost = (exports * intensity * state["cbam_tariff_rate"]).sum(axis=1)
        return _one_importer(self.importer, trade_flows, cost)


class DifferentialCBAM(CBAM):
    """One region taxes imports for the gap between its own carbon price and the exporter's.

    That price is the marginal abatement cost. `cbam_tariff_rate` scales the tariff: 1 is
    the full gap, 0 switches it off.
    """

    importer: int = eqx.field(static=True)

    def __call__(self, params, data, state, trade_flows):
        price = marginal_abatement_cost(
            params, state["mitigation_rates_all_regions"], state["activity_timestep"]
        )
        own = price[self.importer]
        gap = jnp.clip((own - price) / jnp.maximum(own, 1e-8), 0.0, 1.0)
        rate = gap.at[self.importer].set(0.0) * jnp.clip(
            state["cbam_tariff_rate"], 0.0, 1.0
        )
        exports = trade_flows[:, self.importer]
        cost = (exports * data.emissions_intensity * rate[:, None]).sum(axis=1)
        return _one_importer(self.importer, trade_flows, cost)


class ClubCBAM(CBAM):
    """Clubs tax imports from outside, for the gap to the carbon price of the club.

    Needs `CBAMClubs` around the env. Members share the revenue equally.
    """

    def __call__(self, params, data, state, trade_flows):
        n = params.num_regions
        t = state["activity_timestep"]
        price = marginal_abatement_cost(
            params, state["mitigation_rates_all_regions"], t
        )
        intensity = data.emissions_intensity
        if "sector_coverage" in state:
            intensity = intensity * state["sector_coverage"].astype(jnp.float32)

        # Clubs are numbered by the region they are built around; other numbers are empty
        cost, revenue, tariffs = jnp.zeros(n), jnp.zeros(n), jnp.zeros((n, n))
        for club in range(n):
            member = state["club_id"] == club
            agreed = jnp.full(n, state["proposals"][club])
            club_price = marginal_abatement_cost(params, agreed, t)[club]
            gap = (club_price - price) / jnp.maximum(club_price, 1e-8)
            rate = jnp.where(member, 0.0, jnp.clip(gap, 0.0, 1.0))
            exports = jnp.einsum("eis,i->es", trade_flows, member.astype(jnp.float32))
            club_cost = (exports * intensity * rate[:, None]).sum(axis=1)
            size = jnp.maximum(member.astype(jnp.float32).sum(), 1.0)
            cost += club_cost
            revenue += member * (club_cost.sum() / size)
            tariffs += member[:, None] * rate
        return CBAMOutcome(cost, revenue, tariffs)


# --- How the revenue is divided over the regions: any function with these arguments.
# Regions that collect tariffs are left out, and the rest is normalised. ---


def by_burden(cost, mitigation_rate, output):
    """Who pays more tariffs gets more back."""
    return cost


def by_effort(cost, mitigation_rate, output):
    return mitigation_rate


def by_vulnerability(cost, mitigation_rate, output):
    return cost / (output + 1e-8)


def by_effort_and_vulnerability(cost, mitigation_rate, output):
    return mitigation_rate * (cost / (output + 1e-8))


def equally(cost, mitigation_rate, output):
    return jnp.ones(np.shape(cost))
