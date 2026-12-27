from abc import abstractmethod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jaxnasium as jym
from jaxtyping import Array


class Action(NamedTuple):
    """An action of one region: a rate in [0, 1], or a choice out of `num_choices`."""

    shape: tuple[int, ...] = ()
    num_choices: int | None = None


class RiceBase(jym.Environment):
    """An environment with one agent per region.

    In those, all regions are stacked in the first axis. The state is one flat dict, to which wrappers can add their own entries.
    """

    @abstractmethod
    def actions(self) -> dict[str, Action]:
        """What each region decides on."""

    @abstractmethod
    def initial_state(self, key) -> dict[str, Array]: ...

    @abstractmethod
    def transition(
        self, key, state: dict[str, Array], decisions: dict[str, Array]
    ) -> dict[str, Array]:
        """The next state. Decisions have shape [region, *action.shape]."""

    @abstractmethod
    def features(self, state: dict[str, Array]) -> dict[str, Array]:
        """What each region observes, as {name: [region, size]}."""

    @abstractmethod
    def action_masks(self, state: dict[str, Array]) -> dict[str, Array]:
        """The allowed levels, as {action: [region, *action.shape, level]}."""

    @abstractmethod
    def rewards(self, state: dict[str, Array], prev_state: dict[str, Array]) -> Array:
        """The reward per region for getting from `prev_state` to `state`."""

    @abstractmethod
    def info(
        self, state: dict[str, Array], decisions: dict[str, Array], rewards
    ) -> dict:
        """Anything to log."""

    def mitigation_floor(self, state: dict[str, Array]) -> Array:
        """The minimum mitigation rate each region is committed to, shape [region]."""
        return jnp.zeros(self.num_regions, dtype=jnp.float32)

    def levels_from(self, minimum_rate) -> Array:
        """For action masks: the levels of at least `minimum_rate`, [*minimum_rate.shape, level].

        Has a small tolerance, as rates are rounded: (0.8 - 0.7) * 10 is just above 1.
        """
        minimum = jnp.asarray(minimum_rate)[..., None] * self.num_action_levels
        return jnp.arange(self.num_action_levels) >= minimum - 1e-3

    # --- The jaxnasium API, in terms of the above ---

    @property
    def multi_agent(self) -> bool:
        return True

    @property
    def agents(self) -> list[str]:
        return [f"region-{i:02d}" for i in range(self.num_regions)]

    def reset_env(self, key):
        state = {
            k: jnp.asarray(v, dtype=jnp.result_type(v))
            for k, v in self.initial_state(key).items()
        }
        return self._observe(state), state

    def step_env(self, key, state, action):
        decisions = self._to_decisions(action)
        new_state = self.advance(key, state, decisions)
        rewards = self.rewards(new_state, state)
        timestep = jym.TimeStep(
            observation=self._observe(new_state),
            reward=dict(zip(self.agents, rewards)),
            terminated=jnp.array(False),
            truncated=new_state["activity_timestep"] >= self.params.xN,
            info=dict(self.info(new_state, decisions, rewards)),
        )
        return timestep, new_state

    def advance(self, key, state, decisions):
        """A step on decisions instead of actions, returning only the state."""
        new_state = self.transition(key, state, decisions)
        new_state["current_timestep"] = state["current_timestep"] + 1
        return {k: jnp.asarray(v, dtype=state[k].dtype) for k, v in new_state.items()}

    @property
    def action_space(self):
        def space(action: Action) -> jym.Space:
            n = action.num_choices or self.num_action_levels
            if n is None:
                return jym.Box(0.0, 1.0, action.shape)
            if action.shape == ():
                return jym.Discrete(n)
            return jym.MultiDiscrete([n] * action.shape[0])

        spaces = {name: space(action) for name, action in self.actions().items()}
        return {agent: dict(spaces) for agent in self.agents}

    @property
    def observation_space(self):
        def space(obs: jym.AgentObservation) -> jym.AgentObservation:
            return jym.AgentObservation(
                jym.Box(-9999, 9999, obs.observation.shape, obs.observation.dtype),
                jax.tree.map(
                    lambda m: jym.Box(0, 1, m.shape, m.dtype), obs.action_mask
                ),
            )

        observations, _ = jax.eval_shape(self.reset_env, jax.random.PRNGKey(0))
        return {agent: space(obs) for agent, obs in observations.items()}

    def _to_decisions(self, actions):
        def to_rate(value):
            if self.num_action_levels is None:
                return jnp.clip(value, 0.0, 1.0)
            return value / self.num_action_levels

        decisions = {}
        for name, action in self.actions().items():
            values = [actions[agent][name] for agent in self.agents]
            if action.num_choices is None:
                values = [to_rate(v) for v in values]
            decisions[name] = jnp.stack(values)
        return decisions

    def _observe(self, state):
        features = self.features(state)
        flat = jnp.concatenate(
            [features[name].astype(jnp.float32) for name in sorted(features)], axis=1
        )
        masks = None if self.num_action_levels is None else self.action_masks(state)
        return {
            agent: jym.AgentObservation(flat[i], jax.tree.map(lambda m: m[i], masks))
            for i, agent in enumerate(self.agents)
        }
