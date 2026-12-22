"""Climate clubs: members mitigate more, and put tariffs on those who don't."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .._base import Action
from ._base import RiceWrapper
from .negotiation import Negotiation


class BasicClub(RiceWrapper):
    """A club with fixed members, that mitigate at least `mitigation_rate`.

    Members put a tariff on every region that mitigated less in the previous step, of at
    least the difference. With `free_trade_among_members` they put none on each other.

    Goes around an `ActionWindow` to have members mitigate this much from the first step,
    or inside it to have them move there step by step.
    """

    members: tuple[int, ...] = eqx.field(
        static=True, default=(0, 2, 4, 5, 6, 7, 8, 12, 15)
    )  # regions that don't exist are ignored
    mitigation_rate: float = 0.8
    free_trade_among_members: bool = eqx.field(static=True, default=False)

    def __check_init__(self):
        levels = self.num_action_levels
        if levels and self.mitigation_rate > (levels - 1) / levels:
            raise ValueError(
                f"The highest mitigation rate with {levels} levels is {(levels - 1) / levels}"
            )

    @property
    def is_member(self) -> np.ndarray:
        return np.isin(np.arange(self.num_regions), self.members)

    def transition(self, key, state, decisions):
        if self.num_action_levels is None:  # otherwise the action mask enforces it
            member = self.is_member
            mitigation = decisions["mitigation_rate"]
            tariffs = decisions["import_tariff"]
            shortfall = self.mitigation_rate - state["mitigation_rates_all_regions"]
            member_tariffs = jnp.maximum(tariffs, shortfall)
            if self.free_trade_among_members:
                member_tariffs = jnp.where(member, 0.0, member_tariffs)
            decisions = {
                **decisions,
                "mitigation_rate": jnp.where(
                    member, jnp.maximum(mitigation, self.mitigation_rate), mitigation
                ),
                "import_tariff": jnp.where(member[:, None], member_tariffs, tariffs),
            }
        return self._env.transition(key, state, decisions)

    def features(self, state):
        return {
            **self._env.features(state),
            "is_club_member": jnp.asarray(self.is_member)[:, None],
        }

    def action_masks(self, state):
        masks = self._env.action_masks(state)
        num_levels, member = self.num_action_levels, self.is_member
        levels = jnp.arange(num_levels)

        club_level = self.mitigation_rate * num_levels
        shortfall = club_level - state["mitigation_rates_all_regions"] * num_levels
        member_tariffs = levels >= shortfall[:, None]  # [partner, level]
        if self.free_trade_among_members:
            member_tariffs = jnp.where(member[:, None], levels == 0, member_tariffs)
        return {
            **masks,
            "mitigation_rate": jnp.where(
                member[:, None], levels >= club_level, masks["mitigation_rate"]
            ),
            "import_tariff": jnp.where(
                member[:, None, None], member_tariffs, masks["import_tariff"]
            ),
        }


class BasicClubTariffAmbition(Negotiation):
    """Regions negotiate on a mitigation rate, and put tariffs on those who mitigate less.

    1. Propose: every region proposes one mitigation rate to all others.
    2. Evaluate: every region accepts or rejects each proposal.
    3. The world advances. Regions mitigate at least the highest rate they agreed to. Their
       tariff on a region that mitigated less than that in the previous step is at least
       the difference; on all others it is 0.
    """

    def actions(self):
        return {
            **self._env.actions(),
            "proposal": Action(),
            "proposal_decisions": Action((self.num_regions,), num_choices=2),
        }

    def initial_state(self, key):
        state = super().initial_state(key)
        del state["promised_mitigation_rate"], state["requested_mitigation_rate"]
        return {**state, "proposals": jnp.zeros(self.num_regions)}

    def transition(self, key, state, decisions):
        if self.num_action_levels is None:  # otherwise the action mask enforces it
            shortfall = self.shortfall(state)
            tariffs = jnp.maximum(decisions["import_tariff"], shortfall)
            tariffs = jnp.where(shortfall > 0, tariffs, 0.0)
            decisions = {**decisions, "import_tariff": tariffs}
        return super().transition(key, state, decisions)

    def shortfall(self, state):
        """How much less a region mitigated than what each region agreed to, [region, partner]."""
        agreed = state["minimum_mitigation_rate_all_regions"][:, None]
        return agreed - state["mitigation_rates_all_regions"]

    def propose(self, state, decisions):
        return {**state, "proposals": decisions["proposal"]}

    def evaluate(self, state, decisions):
        # BUG, kept from rice_jax (PENDING_FIXES.md 4.8): new proposals made in this step
        # replace the ones that were observed. Delete this line to fix it.
        state = self.propose(state, decisions)

        # BUG, kept from rice_jax (PENDING_FIXES.md 4.12): this binds a region to the
        # proposals of those who accepted *its* proposal. Delete the `.T` to fix it.
        accepted = decisions["proposal_decisions"].T.astype(bool)
        return {
            **state,
            "proposal_decisions": accepted,
            "minimum_mitigation_rate_all_regions": jnp.max(
                state["proposals"] * accepted, axis=1
            ),
        }

    def features(self, state):
        n = self.num_regions
        decisions = state["proposal_decisions"]
        return {
            **self._env.features(state),
            "proposals": jnp.tile(state["proposals"], (n, 1)),
            "proposal_decisions": jnp.concatenate([decisions, decisions.T], axis=1),
            "negotiation_stage": jnp.full((n, 1), state["negotiation_stage"]),
            "minimum_mitigation_rate_all_regions": state[
                "minimum_mitigation_rate_all_regions"
            ][:, None],
        }

    def action_masks(self, state):
        n, num_levels = self.num_regions, self.num_action_levels
        masks = self._env.action_masks(state)
        levels = jnp.arange(num_levels)
        floor = state["minimum_mitigation_rate_all_regions"][:, None] * num_levels
        shortfall = (self.shortfall(state) * num_levels)[:, :, None]
        return {
            **masks,
            "mitigation_rate": masks["mitigation_rate"] & (levels >= floor),
            "import_tariff": jnp.where(shortfall > 0, levels >= shortfall, levels == 0),
            "proposal": jnp.ones((n, num_levels), dtype=bool),
            "proposal_decisions": jnp.ones((n, n, 2), dtype=bool),
        }
