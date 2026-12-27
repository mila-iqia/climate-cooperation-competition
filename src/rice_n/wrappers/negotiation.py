import equinox as eqx
import jax
import jax.numpy as jnp

from .._base import Action
from ._base import RiceWrapper

CLIMATE, PROPOSE, EVALUATE = 0, 1, 2


class Negotiation(RiceWrapper):
    """Bilateral negotiation on mitigation, in two extra steps before every model step.

    1. Propose: every region promises a mitigation rate to, and asks one from, each other region.
    2. Evaluate: every region accepts or rejects the proposals it got.
    3. The world advances. Regions mitigate at least the highest rate they agreed to.

    Regions always output all actions; the ones that don't belong to the stage are ignored.
    """

    enforce_mitigation_mask: bool = eqx.field(static=True, default=True)

    @property
    def episode_length(self) -> int:
        return 3 * self._env.episode_length

    def actions(self):
        n = self.num_regions
        return {
            **self._env.actions(),
            "proposal_ask": Action((n,)),
            "proposal_promise": Action((n,)),
            "proposal_decisions": Action((n,), num_choices=2),
        }

    def initial_state(self, key):
        n = self.num_regions
        return {
            **self._env.initial_state(key),
            "negotiation_stage": jnp.array(PROPOSE, dtype=jnp.int32),
            "minimum_mitigation_rate_all_regions": jnp.zeros(n),
            "promised_mitigation_rate": jnp.zeros((n, n)),
            "requested_mitigation_rate": jnp.zeros((n, n)),
            "proposal_decisions": jnp.zeros((n, n), dtype=bool),
        }

    def transition(self, key, state, decisions):
        if self.num_action_levels is None:  # otherwise the action mask enforces it
            floor = state["minimum_mitigation_rate_all_regions"]
            rate = jnp.maximum(decisions["mitigation_rate"], floor)
            decisions = {**decisions, "mitigation_rate": rate}

        stage = state["negotiation_stage"]
        new_state = jax.lax.switch(
            stage,
            [
                lambda: self._env.transition(key, state, decisions),
                lambda: self.propose(state, decisions),
                lambda: self.evaluate(state, decisions),
            ],
        )
        return {**new_state, "negotiation_stage": (stage + 1) % 3}

    def propose(self, state, decisions):
        return {
            **state,
            "promised_mitigation_rate": decisions["proposal_promise"],
            "requested_mitigation_rate": decisions["proposal_ask"],
        }

    def evaluate(self, state, decisions):
        # [proposer, receiver]
        accepted = decisions["proposal_decisions"].T.astype(bool)
        by_proposer = state["promised_mitigation_rate"] * accepted
        by_receiver = state["requested_mitigation_rate"] * accepted
        return {
            **state,
            "proposal_decisions": accepted,
            "minimum_mitigation_rate_all_regions": jnp.max(
                jnp.maximum(by_proposer, by_receiver.T), axis=1
            ),
        }

    def rewards(self, state, prev_state):
        advanced = prev_state["negotiation_stage"] == CLIMATE
        return jnp.where(advanced, self._env.rewards(state, prev_state), 0.0)

    def features(self, state):
        n = self.num_regions
        both_sides = {
            name: jnp.concatenate([state[name], state[name].T], axis=1)
            for name in (
                "promised_mitigation_rate",
                "requested_mitigation_rate",
                "proposal_decisions",
            )
        }
        return {
            **self._env.features(state),
            **both_sides,
            "negotiation_stage": jnp.full((n, 1), state["negotiation_stage"]),
            "minimum_mitigation_rate_all_regions": state[
                "minimum_mitigation_rate_all_regions"
            ][:, None],
        }

    def mitigation_floor(self, state):
        return jnp.maximum(
            self._env.mitigation_floor(state),
            state["minimum_mitigation_rate_all_regions"],
        )

    def action_masks(self, state):
        n, num_levels = self.num_regions, self.num_action_levels
        masks = self._env.action_masks(state)
        levels = jnp.arange(num_levels)
        mitigation = masks["mitigation_rate"]
        if self.enforce_mitigation_mask:
            mitigation = mitigation & self.levels_from(
                state["minimum_mitigation_rate_all_regions"]
            )
        not_self = ~jnp.eye(n, dtype=bool)[:, :, None] | (levels == 0)
        return {
            **masks,
            "mitigation_rate": mitigation,
            "proposal_ask": not_self,
            "proposal_promise": not_self,
            "proposal_decisions": jnp.ones((n, n, 2), dtype=bool),
        }
