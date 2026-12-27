"""Wrappers that change the reward."""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from .._base import RiceBase
from ._base import RiceWrapper


class DiffReward(RiceWrapper):
    """The reward is the change in welfare since the previous step."""

    def rewards(self, state, prev_state):
        welfare = "utility_times_welfloss_all_regions"
        return state[welfare] - prev_state[welfare]


class RelativeReward(RiceWrapper):
    """Subtracts the reward that a fixed policy gets at the same point in the episode.

    `decisions` is that policy, as rates (or choices); what is left out is 0.
    """

    baseline: Float[Array, "steps regions"]

    def __init__(
        self, env: RiceBase, decisions: dict[str, Array | float] | None = None
    ):
        if decisions is None:
            decisions = {"savings_rate": 0.25}
        policy = {
            name: jnp.broadcast_to(
                jnp.asarray(decisions.get(name, 0 if action.num_choices else 0.0)),
                (env.num_regions, *action.shape),
            )
            for name, action in env.actions().items()
        }
        key = jax.random.PRNGKey(0)

        def step(state, _):
            new_state = env.advance(key, state, policy)
            return new_state, env.rewards(new_state, state)

        _, state = env.reset(key)
        _, self.baseline = jax.lax.scan(step, state, length=env.episode_length)
        self._env = env

    def rewards(self, state, prev_state):
        baseline = self.baseline[prev_state["current_timestep"]]
        return self._env.rewards(state, prev_state) - baseline


class CBAMPenalty(RiceWrapper):
    """Subtract CBAM costs from reward on steps that advance the climate model."""

    weight: float = 1.0

    def rewards(self, state, prev_state):
        advanced = state["activity_timestep"] > prev_state["activity_timestep"]
        cost = jnp.where(advanced, state["cbam_cost_all_regions"], 0.0)
        return self._env.rewards(state, prev_state) - self.weight * cost

    def features(self, state):
        weight = jnp.full((self.num_regions, 1), self.weight)
        return {**self._env.features(state), "cbam_lambda": weight}
