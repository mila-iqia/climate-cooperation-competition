import equinox as eqx
import jax.numpy as jnp

from ..._base import Action
from ...wrappers import Negotiation, RiceWrapper


class CBAMPenalty(RiceWrapper):
    """Subtracts the tariffs a region paid from its reward. Goes around `DiffReward`."""

    weight: float = 1.0

    def rewards(self, state, prev_state):
        advanced = state["activity_timestep"] > prev_state["activity_timestep"]
        cost = jnp.where(advanced, state["cbam_cost_all_regions"], 0.0)
        return self._env.rewards(state, prev_state) - self.weight * cost

    def features(self, state):
        weight = jnp.full((self.num_regions, 1), self.weight)
        return {**self._env.features(state), "cbam_lambda": weight}


class CBAMClubs(Negotiation):
    """Clubs that share a mitigation rate and a border tariff. Needs `cbam=ClubCBAM()`.

    1. Propose: the anchor of every club proposes its mitigation rate.
    2. Evaluate: every region accepts or rejects each club, and joins the one with the
       highest rate it accepted. Anchors stay in their own club.
    3. The world advances. Members mitigate at least the rate of their club.
    """

    anchors: tuple[int, ...] = eqx.field(static=True, kw_only=True)
    proposal_schedule: tuple[float, ...] | None = eqx.field(
        static=True, default=None, kw_only=True
    )
    """The rate that the first anchor proposes in every step, instead of choosing it."""

    def actions(self):
        return {
            **self._env.actions(),
            "proposal": Action(),
            "proposal_decisions": Action((self.num_regions,), num_choices=2),
        }

    def initial_state(self, key):
        n = self.num_regions
        anchors = jnp.array(self.anchors)
        club_id = jnp.full(n, -1).at[anchors].set(anchors)  # -1: not in a club
        return {
            **self._env.initial_state(key),
            "negotiation_stage": jnp.array(1, dtype=jnp.int32),
            "minimum_mitigation_rate_all_regions": jnp.zeros(n),
            "proposals": jnp.zeros(n),
            "club_id": club_id,
        }

    def propose(self, state, decisions):
        proposals = decisions["proposal"]
        if self.proposal_schedule is not None:
            t = jnp.minimum(state["activity_timestep"], len(self.proposal_schedule) - 1)
            rate = jnp.array(self.proposal_schedule)[t]
            if levels := self.num_action_levels:  # what members can choose
                rate = jnp.minimum(rate, (levels - 1) / levels)
            proposals = proposals.at[self.anchors[0]].set(rate)
        return {**state, "proposals": proposals}

    def evaluate(self, state, decisions):
        n, proposals = self.num_regions, state["proposals"]
        accepted = decisions["proposal_decisions"].astype(bool)  # [region, club]
        club_id, rate = jnp.full(n, -1), jnp.full(n, -1.0)
        for club in self.anchors:
            join = accepted[:, club] & (proposals[club] > rate)
            club_id = jnp.where(join, club, club_id)
            rate = jnp.where(join, proposals[club], rate)
        anchors = jnp.array(self.anchors)
        club_id = club_id.at[anchors].set(anchors)
        floor = jnp.where(club_id >= 0, proposals[club_id], 0.0)
        return {
            **state,
            "club_id": club_id,
            "minimum_mitigation_rate_all_regions": floor,
        }

    def features(self, state):
        n = self.num_regions
        floor = state["minimum_mitigation_rate_all_regions"]
        shared = {
            "negotiation_stage": (state["negotiation_stage"] - 1) % 3,
            "proposals": state["proposals"],
            "club_id": state["club_id"],
            "club_membership": state["club_id"] >= 0,
            "club_mitigation_rate": floor,
        }
        return {
            **self._env.features(state),
            **{k: jnp.tile(v.reshape(1, -1), (n, 1)) for k, v in shared.items()},
            "own_min_mitigation": floor[:, None],
        }

    def action_masks(self, state):
        n, num_levels = self.num_regions, self.num_action_levels
        masks = self._env.action_masks(state)
        floor = state["minimum_mitigation_rate_all_regions"][:, None] * num_levels
        allowed = jnp.arange(num_levels) >= floor
        return {
            **masks,
            "mitigation_rate": masks["mitigation_rate"] & allowed,
            "proposal": jnp.ones((n, num_levels), dtype=bool),
            "proposal_decisions": jnp.ones((n, n, 2), dtype=bool),
        }


class SectoralCBAMClubs(CBAMClubs):
    """The first anchor also decides which sectors the tariffs apply to."""

    def actions(self):
        vote = Action((self.data.num_sectors,), num_choices=2)
        return {**super().actions(), "coverage_vote": vote}

    def initial_state(self, key):
        coverage = jnp.ones(self.data.num_sectors, dtype=bool)
        return {**super().initial_state(key), "sector_coverage": coverage}

    def propose(self, state, decisions):
        coverage = decisions["coverage_vote"][self.anchors[0]].astype(bool)
        return {**super().propose(state, decisions), "sector_coverage": coverage}

    def features(self, state):
        coverage = jnp.tile(state["sector_coverage"], (self.num_regions, 1))
        return {**super().features(state), "sector_coverage": coverage}

    def action_masks(self, state):
        shape = (self.num_regions, self.data.num_sectors, 2)
        votes = jnp.ones(shape, dtype=bool)
        return {**super().action_masks(state), "coverage_vote": votes}
