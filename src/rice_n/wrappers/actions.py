"""Wrappers that restrict what regions decide."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .._base import Action
from ._base import RiceWrapper


class FixedActions(RiceWrapper):
    """Takes decisions out of the regions' hands and fixes them, for all regions or for some.

        FixedActions(env, {"savings_rate": 0.2})
        FixedActions(env, {"region-00": {"savings_rate": 0.2, "import_tariff": 0.1}})

    Values are rates (or choices). For all regions they broadcast to [region, *shape], for
    one region to its own action: an `import_tariff` is one value, or one per partner.

    Actions fixed for all regions disappear from the action space; with
    `keep_in_action_space` they stay, without effect (e.g. to use a policy that was trained
    with them).
    Actions fixed for some regions always stay, so that all regions keep the same
    action space.
    """

    values: dict[str, Array | float | dict[str, Array | float]]
    keep_in_action_space: bool = eqx.field(static=True, default=False)

    def __check_init__(self):
        for_all, per_region = self._split_values()
        names = for_all.keys() | {name for v in per_region.values() for name in v}
        if unknown := names - self._env.actions().keys():
            raise ValueError(f"No such actions or regions: {sorted(unknown)}")

    def _split_values(self):
        per_region = {k: v for k, v in self.values.items() if k in self.agents}
        for_all = {k: v for k, v in self.values.items() if k not in self.agents}
        return for_all, per_region

    def actions(self):
        actions = self._env.actions()
        if self.keep_in_action_space:
            return actions
        return {k: v for k, v in actions.items() if k not in self.values}

    def transition(self, key, state, decisions):
        actions = self._env.actions()
        for_all, per_region = self._split_values()
        decisions = dict(decisions)
        for name, value in for_all.items():
            shape = (self.num_regions, *actions[name].shape)
            decisions[name] = jnp.broadcast_to(jnp.asarray(value), shape)
        for agent, values in per_region.items():
            region = self.agents.index(agent)
            for name, value in values.items():
                decisions[name] = decisions[name].at[region].set(value)
        return self._env.transition(key, state, decisions)

    def action_masks(self, state):
        masks = self._env.action_masks(state)
        return {name: masks[name] for name in self.actions()}


class MitigationSchedule(RiceWrapper):
    """One region follows a fixed path of mitigation rates; the last one is kept.

    Its action stays in the action space, without effect.
    """

    region: int = eqx.field(static=True)
    rates: tuple[float, ...] = eqx.field(static=True)

    def transition(self, key, state, decisions):
        step = jnp.minimum(state["activity_timestep"], len(self.rates) - 1)
        rates = jnp.asarray(decisions["mitigation_rate"])
        rates = rates.at[self.region].set(jnp.array(self.rates)[step])
        return self._env.transition(key, state, {**decisions, "mitigation_rate": rates})


class RandomCBAMRate(RiceWrapper):
    """Samples a CBAM tariff rate at the start of each episode."""

    rates: tuple[float, ...] = eqx.field(static=True, default=(0.0, 1.0))

    def __check_init__(self):
        if not self.rates:
            raise ValueError("RandomCBAMRate needs at least one rate")
        if any(rate < 0.0 or rate > 1.0 for rate in self.rates):
            raise ValueError("CBAM rates must be between 0 and 1")
        if not hasattr(self._env.trade, "cbam_tariff_rate"):
            raise ValueError("RandomCBAMRate requires a trade model with a CBAM rate")

    def initial_state(self, key):
        state_key, rate_key = jax.random.split(key)
        state = self._env.initial_state(state_key)
        rates = jnp.asarray(self.rates)
        index = jax.random.randint(rate_key, (), 0, len(self.rates))
        return {**state, "cbam_tariff_rate": rates[index]}


class EndogenousCBAMDesign(RiceWrapper):
    """Let one region choose the CBAM sector scope and emissions depth."""

    eu_region: int = eqx.field(static=True)
    scope_masks: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    depth_levels: tuple[float, ...] = eqx.field(
        static=True, default=(0.0, 0.5, 1.0)
    )
    # [LITERATURE NEEDED: normative calibration of a global-emissions reward weight]
    climate_weight: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        if not 0 <= self.eu_region < self.num_regions:
            raise ValueError("eu_region must identify a region in the wrapped environment")
        if not hasattr(self._env.trade, "data"):
            raise ValueError("EndogenousCBAMDesign requires MRIOTrade")
        if len(self.scope_masks) < 2 or any(
            len(mask) == 0 or len(mask) != len(self.scope_masks[0])
            for mask in self.scope_masks
        ):
            raise ValueError("scope_masks must contain Core and non-empty equal-width rows")
        if len(self.scope_masks[0]) != self._env.trade.data.num_sectors:
            raise ValueError(
                "scope_masks width must match trade.data.num_sectors"
            )
        if not self.depth_levels or any(
            not 0.0 <= depth <= 1.0 for depth in self.depth_levels
        ):
            raise ValueError("depth_levels must be non-empty and between 0 and 1")
        if self.climate_weight < 0.0:
            raise ValueError("climate_weight must be non-negative")

    def actions(self):
        return {
            **self._env.actions(),
            "cbam_scope": Action(num_choices=len(self.scope_masks)),
            "cbam_depth": Action(num_choices=len(self.depth_levels)),
        }

    def action_masks(self, state):
        masks = self._env.action_masks(state)
        scope_mask = jnp.broadcast_to(
            (jnp.arange(len(self.scope_masks)) == 0)[None, :],
            (self.num_regions, len(self.scope_masks)),
        )
        depth_mask = jnp.broadcast_to(
            (jnp.arange(len(self.depth_levels)) == 0)[None, :],
            (self.num_regions, len(self.depth_levels)),
        )
        return {
            **masks,
            "cbam_scope": scope_mask.at[self.eu_region].set(True),
            "cbam_depth": depth_mask.at[self.eu_region].set(True),
        }

    def initial_state(self, key):
        state = self._env.initial_state(key)
        return {
            **state,
            "sector_coverage": jnp.asarray(self.scope_masks[1], dtype=jnp.float32),
            "cbam_emissions_depth": jnp.asarray(
                self.depth_levels[0], dtype=jnp.float32
            ),
            "cbam_scope_choice": jnp.asarray(1, dtype=jnp.int32),
            "cbam_depth_choice": jnp.asarray(0, dtype=jnp.int32),
        }

    def transition(self, key, state, decisions):
        scope_idx = decisions["cbam_scope"][self.eu_region]
        depth_idx = decisions["cbam_depth"][self.eu_region]
        scopes = jnp.asarray(self.scope_masks, dtype=jnp.float32)
        depths = jnp.asarray(self.depth_levels, dtype=jnp.float32)
        state = {
            **state,
            "sector_coverage": scopes[scope_idx],
            "cbam_emissions_depth": depths[depth_idx],
            "cbam_scope_choice": scope_idx,
            "cbam_depth_choice": depth_idx,
        }
        inner_decisions = {
            k: v
            for k, v in decisions.items()
            if k not in ("cbam_scope", "cbam_depth")
        }
        return self._env.transition(key, state, inner_decisions)

    def features(self, state):
        n = self.num_regions
        return {
            **self._env.features(state),
            "sector_coverage": jnp.tile(
                state["sector_coverage"].reshape(1, -1), (n, 1)
            ),
            "cbam_emissions_depth": jnp.tile(
                state["cbam_emissions_depth"].reshape(1, 1), (n, 1)
            ),
        }

    def rewards(self, state, prev_state):
        rewards = self._env.rewards(state, prev_state)
        if self.climate_weight == 0.0:
            return rewards
        # Compute realized step emissions directly so DiceCarbon (which does not
        # update state["global_emissions"]) and FairCarbon behave identically.
        industrial = jnp.sum(
            prev_state["intensity_all_regions"]
            * (1.0 - state["mitigation_rates_all_regions"])
            * state["production_all_regions"]
        )
        global_emissions = (
            industrial + self.num_regions * state["global_land_emissions"]
        )
        return rewards.at[self.eu_region].add(
            -self.climate_weight * global_emissions
        )


class ActionWindow(RiceWrapper):
    """Limits how many levels savings, mitigation and export limit can move per step.

    Goes around wrappers that set a minimum mitigation rate: if that minimum is out of
    reach, regions have to move towards it.
    """

    size: int = eqx.field(static=True, default=1)

    def __check_init__(self):
        if self.num_action_levels is None:
            raise ValueError(
                "ActionWindow works on masks, so it needs discrete actions"
            )

    def action_masks(self, state):
        masks = dict(self._env.action_masks(state))
        levels = jnp.arange(self.num_action_levels)
        for name, previous in (
            ("savings_rate", "savings_all_regions"),
            ("mitigation_rate", "mitigation_rates_all_regions"),
            ("export_limit", "export_limit_all_regions"),
        ):
            if name not in masks:
                continue
            current = jnp.round(state[previous] * self.num_action_levels)[:, None]
            window = jnp.abs(levels - current) <= self.size
            mask = masks[name] & window
            if name == "mitigation_rate":
                upwards = (levels > current) & window
                mask = jnp.where(mask.any(axis=1, keepdims=True), mask, upwards)
            masks[name] = mask
        return masks


class OptimalMitigation(RiceWrapper):
    """Keeps the mitigation rate of all regions between a minimum and a maximum.

    An `ActionWindow` has to go around it. It then takes the regions there step by step.
    """

    minimum_mitigation_rate: float = 0.9
    maximum_mitigation_rate: float = 0.9

    def __check_init__(self):
        if self.num_action_levels and not self._allowed_levels().any():
            raise ValueError(
                f"None of the {self.num_action_levels} levels is between "
                f"{self.minimum_mitigation_rate} and {self.maximum_mitigation_rate}"
            )

    def _allowed_levels(self):
        rates = np.arange(self.num_action_levels) / self.num_action_levels
        low, high = self.minimum_mitigation_rate, self.maximum_mitigation_rate
        return (rates >= low - 1e-6) & (rates <= high + 1e-6)

    def transition(self, key, state, decisions):
        if self.num_action_levels is None:  # otherwise the action mask enforces it
            rate = jnp.clip(
                decisions["mitigation_rate"],
                self.minimum_mitigation_rate,
                self.maximum_mitigation_rate,
            )
            decisions = {**decisions, "mitigation_rate": rate}
        return self._env.transition(key, state, decisions)

    def action_masks(self, state):
        masks = self._env.action_masks(state)
        mitigation = masks["mitigation_rate"] & self._allowed_levels()
        return {**masks, "mitigation_rate": mitigation}


class MaxExport(RiceWrapper):
    """Regions always choose the highest export limit they can. Goes around `ActionWindow`."""

    def transition(self, key, state, decisions):
        if self.num_action_levels is None:  # otherwise the action mask enforces it
            # The trade model caps this at what is left after investment
            decisions = {**decisions, "export_limit": jnp.ones(self.num_regions)}
        return self._env.transition(key, state, decisions)

    def action_masks(self, state):
        masks = self._env.action_masks(state)
        levels = jnp.arange(self.num_action_levels)
        allowed = jnp.where(masks["export_limit"], levels, -1)
        highest = allowed.max(axis=1, keepdims=True)
        return {**masks, "export_limit": levels == highest}
