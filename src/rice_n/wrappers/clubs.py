"""Climate clubs: members mitigate more, and put tariffs on those who don't."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .._base import Action
from ..components.mrio import MRIOTrade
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
    free_trade_among_members: bool = eqx.field(static=True, default=True)
    enforce_mitigation_mask: bool = eqx.field(static=True, default=True)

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

    def mitigation_floor(self, state):
        member_floor = jnp.where(self.is_member, self.mitigation_rate, 0.0)
        return jnp.maximum(self._env.mitigation_floor(state), member_floor)

    def action_masks(self, state):
        masks = self._env.action_masks(state)
        member = self.is_member
        shortfall = self.mitigation_rate - state["mitigation_rates_all_regions"]
        member_tariffs = self.levels_from(shortfall)  # [partner, level]
        if self.free_trade_among_members:
            no_tariff = jnp.arange(self.num_action_levels) == 0
            if self.enforce_mitigation_mask:
                exempt = member
            else:
                # Under soft enforcement (e.g. PLS), defecting members lose tariff exemption
                # on subsequent steps (Nordhaus 2015 climate-club sanction).
                exempt = member & (
                    (state["activity_timestep"] == 0) | (shortfall <= 1e-3)
                )
            member_tariffs = jnp.where(exempt[:, None], no_tariff, member_tariffs)
        mitigation = masks["mitigation_rate"]
        if self.enforce_mitigation_mask:
            mitigation = jnp.where(
                member[:, None],
                self.levels_from(self.mitigation_rate),
                mitigation,
            )
        return {
            **masks,
            "mitigation_rate": mitigation,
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
        accepted = decisions["proposal_decisions"].astype(bool)  # [region, proposer]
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
        mitigation = masks["mitigation_rate"]
        if self.enforce_mitigation_mask:
            mitigation = mitigation & self.levels_from(
                state["minimum_mitigation_rate_all_regions"]
            )
        tariffs = self.levels_from(self.shortfall(state))
        no_tariff = jnp.arange(num_levels) == 0
        return {
            **masks,
            "mitigation_rate": mitigation,
            "import_tariff": jnp.where(tariffs[:, :, :1], no_tariff, tariffs),
            "proposal": jnp.ones((n, num_levels), dtype=bool),
            "proposal_decisions": jnp.ones((n, n, 2), dtype=bool),
        }


class CBAMClubs(Negotiation):
    """Negotiate CBAM clubs, then apply their agreed mitigation floor."""

    anchors: tuple[int, ...] = eqx.field(static=True, kw_only=True)
    proposal_schedule: tuple[float, ...] | None = eqx.field(
        static=True, default=None, kw_only=True
    )

    def __check_init__(self):
        if not self.anchors:
            raise ValueError("CBAMClubs needs at least one anchor")
        if any(anchor < 0 or anchor >= self.num_regions for anchor in self.anchors):
            raise ValueError("CBAM club anchors must be valid region indices")
        if not isinstance(self._env.trade, MRIOTrade):
            raise ValueError("CBAMClubs requires MRIOTrade")

    @property
    def episode_length(self):
        return 3 * self._env.episode_length

    def actions(self):
        return {
            **self._env.actions(),
            "proposal": Action(),
            "proposal_decisions": Action((self.num_regions,), num_choices=2),
        }

    def initial_state(self, key):
        n = self.num_regions
        anchors = jnp.asarray(self.anchors)
        club_id = jnp.full(n, -1).at[anchors].set(anchors)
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
            step = jnp.minimum(state["activity_timestep"], len(self.proposal_schedule) - 1)
            rate = jnp.asarray(self.proposal_schedule)[step]
            if self.num_action_levels is not None:
                rate = jnp.minimum(rate, (self.num_action_levels - 1) / self.num_action_levels)
            proposals = proposals.at[self.anchors[0]].set(rate)
        return {**state, "proposals": proposals}

    def evaluate(self, state, decisions):
        n = self.num_regions
        accepted = decisions["proposal_decisions"].astype(bool)
        club_id, rate = jnp.full(n, -1), jnp.full(n, -1.0)
        for club in self.anchors:
            join = accepted[:, club] & (state["proposals"][club] > rate)
            club_id = jnp.where(join, club, club_id)
            rate = jnp.where(join, state["proposals"][club], rate)
        anchors = jnp.asarray(self.anchors)
        club_id = club_id.at[anchors].set(anchors)
        floor = jnp.where(club_id >= 0, state["proposals"][jnp.maximum(club_id, 0)], 0.0)
        return {
            **state,
            "club_id": club_id,
            "minimum_mitigation_rate_all_regions": floor,
        }

    def transition(self, key, state, decisions):
        if self.num_action_levels is None:
            floor = state["minimum_mitigation_rate_all_regions"]
            decisions = {
                **decisions,
                "mitigation_rate": jnp.maximum(decisions["mitigation_rate"], floor),
            }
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

    def rewards(self, state, prev_state):
        advanced = prev_state["negotiation_stage"] == 0
        return jnp.where(advanced, self._env.rewards(state, prev_state), 0.0)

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
            **{name: jnp.tile(value.reshape(1, -1), (n, 1)) for name, value in shared.items()},
            "own_min_mitigation": floor[:, None],
        }

    def action_masks(self, state):
        n, levels = self.num_regions, self.num_action_levels
        masks = self._env.action_masks(state)
        mitigation = masks["mitigation_rate"]
        if self.enforce_mitigation_mask:
            mitigation = mitigation & self.levels_from(
                state["minimum_mitigation_rate_all_regions"]
            )
        return {
            **masks,
            "mitigation_rate": mitigation,
            "proposal": jnp.ones((n, levels), dtype=bool),
            "proposal_decisions": jnp.ones((n, n, 2), dtype=bool),
        }


class SectoralCBAMClubs(CBAMClubs):
    """Let the first club anchor choose CBAM-covered sectors."""

    def actions(self):
        sectors = self._env.trade.data.num_sectors
        return {
            **super().actions(),
            "coverage_vote": Action((sectors,), num_choices=2),
        }

    def initial_state(self, key):
        return {
            **super().initial_state(key),
            "sector_coverage": jnp.ones(
                self._env.trade.data.num_sectors, dtype=bool
            ),
        }

    def propose(self, state, decisions):
        coverage = decisions["coverage_vote"][self.anchors[0]].astype(bool)
        return {
            **super().propose(state, decisions),
            "sector_coverage": coverage,
        }

    def features(self, state):
        coverage = jnp.tile(state["sector_coverage"], (self.num_regions, 1))
        return {**super().features(state), "sector_coverage": coverage}

    def action_masks(self, state):
        sectors = self._env.trade.data.num_sectors
        votes = jnp.ones((self.num_regions, sectors, 2), dtype=bool)
        return {**super().action_masks(state), "coverage_vote": votes}
