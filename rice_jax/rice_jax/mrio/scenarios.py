"""MRIO/CBAM endogenous-club scenario subclasses."""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxnasium as jym
import numpy as np
from jaxnasium import Discrete, MultiDiscrete

from ..core.scenarios import (
    apply_themis_settlement,
    resolve_themis_membership,
)
from ..utils import gini, i_to_agent_str
from .env import RiceMRIO

MEDIATOR = "mediator"
# "mediator" < "region-XX" in sorted pytree key order, so the mediator is
# row 0 in the stacked per-action arrays produced by `process_actions`.
_MED = 0


class _MRIOClubBase(RiceMRIO):
    """Base class for single-club MRIO negotiation scenarios.

    A single open-accession club is anchored on ``eu_region_idx`` (always a
    member).  Each stage:

    - **propose**  : every region announces a candidate club mitigation rate
      in ``state["proposals"]`` (the anchor's entry is the club's offer).
    - **evaluate** : every region votes accept/reject on the anchor's offer;
      accepters join the club.  Members are bound to mitigate at least the
      club rate via ``minimum_mitigation_rate_all_regions``.
    - **climate**  : RiceMRIO step runs; ``_postprocess_cbam`` levies CBAM on
      non-members' exports *to members*, using the club rate as the reference
      MAC (differential-CBAM gap, Nordhaus 2017 MAC curve).

    Literature: Nordhaus (2015) climate-club accession dynamics; differential
    CBAM rate = (MAC_club − MAC_r)/MAC_club (EU CBAM Reg. 2023/956 Art. 9).
    """

    # negotiation must be on for the 3-stage propose/evaluate/climate cycle
    negotiation_on: bool = True
    # clubs need the MAC-gap CBAM and the additive (RCPO) penalty channel
    cbam_tariff_mode: str = eqx.field(static=True, default="differential")
    reward_mode: str = eqx.field(static=True, default="additive_cbam")
    cbam_lambda_init: float = eqx.field(static=True, default=1.0)

    # ------------------------------------------------------------------ state
    def _get_initial_state(self, key) -> dict:
        state = super()._get_initial_state(key)
        N = self.num_regions
        # Drop the unused promise/ask channels from base negotiation.
        state.pop("promised_mitigation_rate", None)
        state.pop("requested_mitigation_rate", None)
        # Candidate club rate announced by every region (anchor's entry is used).
        state["proposals"] = jnp.zeros(N, dtype=jnp.float32)
        # Boolean membership mask; anchor is always a member.
        state["club_membership"] = (
            jnp.zeros(N, dtype=jnp.bool_).at[self.eu_region_idx].set(True)
        )
        # Current binding club mitigation rate (scalar for single club).
        state["club_mitigation_rate"] = jnp.float32(0.0)
        return state

    # ------------------------------------------------------------------ stages
    def step_propose(self, state: dict, actions: dict) -> dict:
        if not self.negotiation_on:
            raise ValueError("Negotiation is not enabled")
        state = state.copy()
        proposals = actions["proposal"]  # (N,) in [0, 1) after process_actions
        # Credible-anchor commitment: when an EU mitigation schedule is given
        # (EU Climate Law 2021/1119 net-zero ramp), pin the EU core's club offer
        # to the scheduled rate so the club's reference MAC cannot self-collapse
        # to a low-ambition equilibrium (the learned-proposal failure mode).
        # Capped at (D-1)/D so the binding mitigation floor stays expressible on
        # the discrete grid (level D does not exist, so a 1.0 floor is infeasible).
        if self.eu_mitigation_schedule is not None:
            D = self.num_discrete_action_levels
            sched = jnp.array(self.eu_mitigation_schedule, dtype=jnp.float32)
            t_idx = jnp.clip(
                jnp.int32(state["activity_timestep"]), 0, sched.shape[0] - 1
            )
            eu_rate = jnp.minimum(sched[t_idx], (D - 1.0) / D)
            proposals = proposals.at[self.eu_region_idx].set(eu_rate)
        state["proposals"] = proposals
        return state

    def step_evaluate_proposals(self, state: dict, actions: dict) -> dict:
        if not self.negotiation_on:
            raise ValueError("Negotiation is not enabled")
        state = state.copy()
        proposals = state["proposals"]                              # (N,)
        club_rate = proposals[self.eu_region_idx]                   # scalar — club offer
        # decisions[decider, target]; we read the column voting on the anchor.
        decisions = actions["proposal_decisions"] > 0              # (N, N) bool
        joins = decisions[:, self.eu_region_idx]                   # (N,) bool
        membership = joins.at[self.eu_region_idx].set(True)        # anchor always in
        # Members are bound to the club rate; non-members keep floor 0.
        mmr = jnp.where(membership, club_rate, 0.0)                # (N,)
        state["club_membership"] = membership
        state["club_mitigation_rate"] = club_rate
        state["minimum_mitigation_rate_all_regions"] = mmr
        return state

    # ------------------------------------------------------------------ CBAM
    def _postprocess_cbam(
        self, state, trade_flows, gross_imports_mrio, mitigation_rates,
        cbam_tariff_matrix, cbam_revenue, cbam_cost_raw,
    ):
        """Levy CBAM on non-members' exports to club members.

        Singleton club {anchor} with club_rate = μ_anchor reproduces the base
        RiceMRIO single-EU differential CBAM exactly (canonical null condition).
        """
        N = self.num_regions
        t = state["activity_timestep"]
        mu = (
            mitigation_rates
            if mitigation_rates is not None
            else state["mitigation_rates_all_regions"]
        )
        membership = state["club_membership"]                       # (N,) bool
        club_rate = state["club_mitigation_rate"]                   # scalar
        member_f = membership.astype(jnp.float32)                   # (N,)

        # Reference MAC = club's MAC evaluated at the club rate.
        mac_ref = self._mac(jnp.full(N, club_rate), t)[self.eu_region_idx]
        mac_r = self._mac(mu, t)                                     # (N,)
        tau = jnp.clip((mac_ref - mac_r) / jnp.maximum(mac_ref, 1e-8), 0.0, 1.0)
        tau = jnp.where(membership, 0.0, tau)                       # members exempt

        # Exports from each region to club members, by sector.
        club_exports = jnp.einsum("rds,d->rs", trade_flows, member_f)  # (N, NS)

        intensity = jnp.array(self.emissions_intensity)             # (N, NS)
        coverage = state.get("sector_coverage", None)               # (NS,) or None
        if coverage is not None:
            intensity = intensity * coverage.astype(jnp.float32)[None, :]

        cbam_cost = (club_exports * intensity * tau[:, None]).sum(axis=1)  # (N,)

        n_members = jnp.maximum(member_f.sum(), 1.0)
        cbam_revenue = member_f * (cbam_cost.sum() / n_members)     # equal split
        cbam_tariff_matrix = member_f[:, None] * tau[None, :]       # (N, N) logging
        return cbam_tariff_matrix, cbam_revenue, cbam_cost

    # ------------------------------------------------------------------ reward
    def generate_rewards(self, new_state: dict, old_state: dict) -> dict:
        rewards = super().generate_rewards(new_state, old_state)
        if self.reward_mode != "additive_cbam":
            return rewards
        # The additive −λ·cost penalty must apply once per 3-stage cycle, on the
        # climate stage only.  On propose/evaluate stages ΔU=0 but the persisted
        # cbam_cost would otherwise be double/triple-counted; add it back there.
        is_climate = (new_state["current_timestep"] % 3) == 0
        lam = new_state["cbam_lambda"]
        cbam_cost = new_state["cbam_cost_all_regions"]              # (N,)
        add_back = jnp.where(is_climate, 0.0, lam * cbam_cost)      # (N,)
        return {
            i_to_agent_str(i): rewards[i_to_agent_str(i)] + add_back[i]
            for i in range(self.num_regions)
        }

    # ------------------------------------------------------------------ action space
    @property
    def action_space(self) -> dict:
        spaces = super().action_space  # RiceMRIO mrio actions per agent
        N = self.num_regions
        D = self.num_discrete_action_levels
        for agent_id in range(N):
            astr = i_to_agent_str(agent_id)
            spaces[astr]["proposal"] = Discrete(D)                 # candidate club rate
            spaces[astr]["proposal_decisions"] = MultiDiscrete([2] * N)  # accept/reject
        return spaces

    def generate_action_masks(self, state: dict) -> dict:
        mask = super().generate_action_masks(state)
        N = self.num_regions
        D = self.num_discrete_action_levels
        for agent_id in range(N):
            astr = i_to_agent_str(agent_id)
            mask[astr]["proposal"] = np.ones(D, dtype=np.float32)
            mask[astr]["proposal_decisions"] = np.ones((N, 2), dtype=np.float32)
        return mask

    # ------------------------------------------------------------------ observation
    def generate_observation(self, state: dict[str, Any]) -> dict[str, Any]:
        obs = super().generate_observation(state)  # RiceMRIO compact obs
        stage = jnp.float32(state["current_timestep"] % 3)
        for agent_id in range(self.num_regions):
            astr = i_to_agent_str(agent_id)
            obs[astr]["negotiation_stage"] = stage
            obs[astr]["proposals"] = state["proposals"]
            obs[astr]["club_membership"] = state["club_membership"].astype(jnp.float32)
            obs[astr]["club_mitigation_rate"] = state["club_mitigation_rate"]
            obs[astr]["own_min_mitigation"] = (
                state["minimum_mitigation_rate_all_regions"][agent_id]
            )
        return obs


class MRIOClubCBAM(_MRIOClubBase):
    """B1 — Open-accession single CBAM club.

    The plain single-club design: one club anchored on ``eu_region_idx`` that
    any region may join by accepting the club's mitigation rate.  Members face
    no CBAM; non-members pay a MAC-gap CBAM on their exports to members.
    A singleton club {anchor} with club_rate = μ_anchor is bit-identical to the
    base RiceMRIO single-EU differential CBAM (canonical null condition).
    """



class MRIOSectoralClub(_MRIOClubBase):
    """B2 — Single club with negotiated sectoral CBAM coverage.

    Extends the open-accession club with a per-sector coverage vote: the
    anchor decides which sectors the CBAM applies to (``state["sector_coverage"]``).
    Uncovered sectors are exempt from the border levy, modelling the staged
    sectoral rollout of the EU CBAM (Reg. 2023/956 Annex I — initially iron &
    steel, cement, aluminium, fertilisers, electricity, hydrogen).
    """

    def _get_initial_state(self, key) -> dict:
        state = super()._get_initial_state(key)
        # All sectors covered by default (anchor can switch them off each round).
        state["sector_coverage"] = jnp.ones(self.num_sectors, dtype=jnp.bool_)
        return state

    @property
    def action_space(self) -> dict:
        spaces = super().action_space
        NS = self.num_sectors
        for agent_id in range(self.num_regions):
            astr = i_to_agent_str(agent_id)
            spaces[astr]["coverage_vote"] = MultiDiscrete([2] * NS)  # per-sector on/off
        return spaces

    def generate_action_masks(self, state: dict) -> dict:
        mask = super().generate_action_masks(state)
        NS = self.num_sectors
        for agent_id in range(self.num_regions):
            astr = i_to_agent_str(agent_id)
            mask[astr]["coverage_vote"] = np.ones((NS, 2), dtype=np.float32)
        return mask

    def step_propose(self, state: dict, actions: dict) -> dict:
        state = super().step_propose(state, actions)
        # The anchor sets sectoral coverage; >0 vote ⇒ sector is covered.
        state["sector_coverage"] = actions["coverage_vote"][self.eu_region_idx] > 0
        return state

    def generate_observation(self, state: dict[str, Any]) -> dict[str, Any]:
        obs = super().generate_observation(state)
        for agent_id in range(self.num_regions):
            astr = i_to_agent_str(agent_id)
            obs[astr]["sector_coverage"] = state["sector_coverage"].astype(jnp.float32)
        return obs


class MRIOMultiClub(_MRIOClubBase):
    """B3 — Competing CBAM clubs.

    Multiple clubs, each anchored on a fixed *core* region (``club_cores``).
    Every region may join at most one club (the accepted core offering the
    highest mitigation rate).  An exporter pays each club it is *not* a member
    of, on its exports to that club's members, at that club's MAC-gap rate.

    This models overlapping/competing carbon clubs and accession competition
    (cf. Hagen & Schneider 2021; Farrokhi & Lashkaripour 2024 on coalition
    structure under carbon tariffs).  With a single core equal to
    ``eu_region_idx`` it reduces to :class:`MRIOClubCBAM`.
    """

    # Fixed anchor regions for the competing clubs. Empty ⇒ fall back to the
    # single ``eu_region_idx`` core (degenerate single-club case).
    club_cores: tuple = eqx.field(static=True, default=())

    def _cores(self) -> list:
        return list(self.club_cores) if self.club_cores else [self.eu_region_idx]

    def _get_initial_state(self, key) -> dict:
        state = super()._get_initial_state(key)
        N = self.num_regions
        # club_id[r] = core index of r's club, or -1 if unaffiliated. Cores
        # belong to their own clubs from the start.
        club_id = jnp.full(N, -1, dtype=jnp.int32)
        for c in self._cores():
            club_id = club_id.at[c].set(c)
        state["club_id"] = club_id
        state["club_membership"] = club_id >= 0
        state["club_mitigation_rate"] = jnp.zeros(N, dtype=jnp.float32)
        return state

    def step_evaluate_proposals(self, state: dict, actions: dict) -> dict:
        if not self.negotiation_on:
            raise ValueError("Negotiation is not enabled")
        state = state.copy()
        N = self.num_regions
        proposals = state["proposals"]                     # (N,)
        decisions = actions["proposal_decisions"] > 0      # (N, N) decider×target
        club_id = jnp.full(N, -1, dtype=jnp.int32)
        best_rate = jnp.full(N, -1.0, dtype=jnp.float32)
        for c in self._cores():
            accept_c = decisions[:, c]                      # (N,) who accepts core c
            rate_c = proposals[c]                           # scalar
            take = accept_c & (rate_c > best_rate)          # join the highest-rate club
            club_id = jnp.where(take, c, club_id)
            best_rate = jnp.where(take, rate_c, best_rate)
        for c in self._cores():
            club_id = club_id.at[c].set(c)                  # cores stay in own club
        membership = club_id >= 0
        # Per-region binding rate = the rate of the club it belongs to.
        safe_id = jnp.clip(club_id, 0, N - 1)
        club_rate_per_region = jnp.where(membership, proposals[safe_id], 0.0)
        state["club_id"] = club_id
        state["club_membership"] = membership
        state["club_mitigation_rate"] = club_rate_per_region
        state["minimum_mitigation_rate_all_regions"] = club_rate_per_region
        return state

    def _postprocess_cbam(
        self, state, trade_flows, gross_imports_mrio, mitigation_rates,
        cbam_tariff_matrix, cbam_revenue, cbam_cost_raw,
    ):
        N = self.num_regions
        t = state["activity_timestep"]
        mu = (
            mitigation_rates
            if mitigation_rates is not None
            else state["mitigation_rates_all_regions"]
        )
        proposals = state["proposals"]
        club_id = state["club_id"]
        mac_r = self._mac(mu, t)                            # (N,)
        intensity = jnp.array(self.emissions_intensity)    # (N, NS)
        total_cost = jnp.zeros(N, dtype=jnp.float32)
        revenue = jnp.zeros(N, dtype=jnp.float32)
        matrix = jnp.zeros((N, N), dtype=jnp.float32)
        for c in self._cores():
            members = club_id == c                          # (N,) bool, incl. core c
            member_f = members.astype(jnp.float32)
            rate_c = proposals[c]
            mac_ref = self._mac(jnp.full(N, rate_c), t)[c]  # scalar
            tau = jnp.clip((mac_ref - mac_r) / jnp.maximum(mac_ref, 1e-8), 0.0, 1.0)
            tau = jnp.where(members, 0.0, tau)              # members exempt from club c
            club_exports = jnp.einsum("rds,d->rs", trade_flows, member_f)  # (N, NS)
            cost_c = (club_exports * intensity * tau[:, None]).sum(axis=1)  # (N,)
            total_cost = total_cost + cost_c
            n_members = jnp.maximum(member_f.sum(), 1.0)
            revenue = revenue + member_f * (cost_c.sum() / n_members)
            matrix = matrix + member_f[:, None] * tau[None, :]
        return matrix, revenue, total_cost

    def generate_observation(self, state: dict[str, Any]) -> dict[str, Any]:
        obs = super().generate_observation(state)
        for agent_id in range(self.num_regions):
            astr = i_to_agent_str(agent_id)
            obs[astr]["club_id"] = state["club_id"].astype(jnp.float32)
        return obs


class MRIOClubMediator(_MRIOClubBase):
    """M1 — Learned mediator designs the CBAM club (Phase 2M).

    Replaces the anchor-proposes mechanism of :class:`_MRIOClubBase` with a
    dedicated ``"mediator"`` agent that proposes the club's terms each
    negotiation cycle:

    - ``club_rate``          — mitigation floor required of members (the club's
      reference MAC for the border levy);
    - ``club_revenue_share`` — fraction of the club CBAM pool recycled to
      **non-members** through the Phase 2B transfer machinery (allocation rule
      per ``transfer_allocation``, disbursement per ``transfer_mode``).  The
      mediator thereby trades off the member rebate (join incentive) against
      outsider finance (mitigation incentive).

    Regions no longer propose; they only accept/reject via ``club_join``.
    Stage cycle (current_timestep % 3): 0 = climate/economy, 1 = mediator
    proposes, 2 = regions vote.  Membership is re-decided every cycle, with
    the anchor (``eu_region_idx``) always a member.

    The mediator joins the agent dict with the same action/obs structure as
    regions (required by ``process_actions`` and the shared-policy PPO);
    role-irrelevant slots are pinned via action masks and a ``role_flag``
    observation feature differentiates roles (same pattern as
    ``club.env.RiceClubMediator``).

    Literature:
    - Nordhaus (2015, AER 105(4)) — club penalty/accession dynamics.
    - Zheng et al. (2022, Sci. Adv.) AI Economist — two-level RL mechanism
      design (planner + agents).
    - Ivanov et al. (2023) "Mediated Multi-Agent RL" — learned-mediator concept.
    - Adler et al. (2017, Nat. Clim. Change) — prioritarian objectives
      (``rawlsian`` reward mode).
    """

    # {"emissions","members","utilitarian","rawlsian","composite"}
    mediator_reward_mode: str = eqx.field(static=True, default="emissions")
    mediator_reward_scale: float = eqx.field(static=True, default=0.01)
    # (club_rate, club_revenue_share) in [0,1]; bypasses the mediator policy
    # when set (sanity/null experiments).
    fixed_club_params: tuple | None = eqx.field(static=True, default=None)
    # (w_temp, w_equity, w_members) for mediator_reward_mode="composite":
    #   w_temp·(−emissions·scale) + w_equity·(−Gini(C/capita)) + w_members·mean(membership)
    composite_weights: tuple = eqx.field(static=True, default=(1.0, 1.0, 0.0))
    # When True and eu_mitigation_schedule is set, the mediator's offer is
    # floored at the scheduled EU rate (credible-anchor ablation; EU Climate
    # Law 2021/1119 ramp) — same cap as _MRIOClubBase at (D-1)/D.
    mediator_schedule_floor: bool = eqx.field(static=True, default=False)

    def __check_init__(self):
        if not self.negotiation_on:
            raise ValueError("MRIOClubMediator requires negotiation_on=True")

    @property
    def agent_keys(self) -> list[str]:
        return [i_to_agent_str(i) for i in range(self.num_regions)] + [MEDIATOR]

    # ------------------------------------------------------------------ spaces
    @property
    def action_space(self) -> dict:
        # Region MRIO actions + club actions, identical structure for every
        # agent (required by process_actions); masks pin role-irrelevant slots.
        region_actions = RiceMRIO.action_space.fget(self)[i_to_agent_str(0)]
        D = self.num_discrete_action_levels
        actions = {
            **region_actions,
            "club_join": Discrete(2),            # regions only
            "club_rate": Discrete(D),            # mediator only
            "club_revenue_share": Discrete(D),   # mediator only
        }
        return {agent: actions for agent in self.agent_keys}

    @property
    def observation_space(self) -> dict:
        obs, _ = self.reset(jax.random.PRNGKey(0))

        def agent_space(agent_obs):
            return jym.AgentObservation(
                observation=jym.Box(
                    low=-9999,
                    high=9999,
                    shape=agent_obs.observation.shape,
                    dtype=agent_obs.observation.dtype,
                ),
                action_mask=jax.tree.map(
                    lambda m: jym.Box(low=0, high=1, shape=m.shape, dtype=m.dtype),
                    agent_obs.action_mask,
                ),
            )

        return {agent: agent_space(obs[agent]) for agent in self.agent_keys}

    # ------------------------------------------------------------------ state
    def _get_initial_state(self, key) -> dict:
        state = super()._get_initial_state(key)
        # Live recycled fraction designed by the mediator; overrides the static
        # revenue_share field inside step 6b (see RiceMRIO transfer block).
        state["club_revenue_share"] = jnp.float32(0.0)
        return state

    # ------------------------------------------------------------------ stages
    def step_propose(self, state: dict, actions: dict) -> dict:
        if not self.negotiation_on:
            raise ValueError("Negotiation is not enabled")
        # copy: lax.switch branches share the closed-over state dict
        state = state.copy()
        # process_actions already divided levels by num_discrete_action_levels
        club_rate = actions["club_rate"][_MED].astype(jnp.float32)
        club_rs = actions["club_revenue_share"][_MED].astype(jnp.float32)
        if self.fixed_club_params is not None:
            # derive from traced values: fresh scalar consts become jaxpr
            # Literals, which break eager lax.switch in step_env
            club_rate = club_rate * 0.0 + self.fixed_club_params[0]
            club_rs = club_rs * 0.0 + self.fixed_club_params[1]
        if self.mediator_schedule_floor and self.eu_mitigation_schedule is not None:
            D = self.num_discrete_action_levels
            sched = jnp.array(self.eu_mitigation_schedule, dtype=jnp.float32)
            t_idx = jnp.clip(
                jnp.int32(state["activity_timestep"]), 0, sched.shape[0] - 1
            )
            club_rate = jnp.maximum(club_rate, jnp.minimum(sched[t_idx], (D - 1.0) / D))
        # Broadcast into the inherited proposals vector (anchor entry binds).
        state["proposals"] = jnp.full(
            self.num_regions, club_rate, dtype=jnp.float32
        )
        state["club_revenue_share"] = club_rs
        return state

    def step_evaluate_proposals(self, state: dict, actions: dict) -> dict:
        if not self.negotiation_on:
            raise ValueError("Negotiation is not enabled")
        state = state.copy()
        joins = actions["club_join"][_MED + 1 :] > 0           # (N,) region rows
        membership = joins.at[self.eu_region_idx].set(True)    # anchor always in
        club_rate = state["proposals"][self.eu_region_idx]     # mediator's offer
        state["club_membership"] = membership
        state["club_mitigation_rate"] = club_rate
        state["minimum_mitigation_rate_all_regions"] = jnp.where(
            membership, club_rate, 0.0
        )
        return state

    def step_climate_and_economy(
        self, state: dict[str, Any], actions: dict[str, Any]
    ) -> dict[str, Any]:
        # Slice the mediator (row 0) off the stacked per-action arrays; the
        # climate/economy step is regions-only.
        region_actions = {k: v[_MED + 1 :] for k, v in actions.items()}
        return super().step_climate_and_economy(state, region_actions)

    def calc_global_carbon_mass(
        self, state: dict, productions, mitigation_rates
    ) -> tuple:
        global_carbon_mass, carbon_updates = super().calc_global_carbon_mass(
            state, productions, mitigation_rates
        )
        if "global_emissions" not in carbon_updates:
            # carbon_model="base" never updates global_emissions (frozen at its
            # initial value), which would make the mediator emissions reward a
            # constant; recompute it exactly as the base branch does internally
            land_emissions = (
                self.region_params.xE_L0
                * (1 - self.region_params.xdelta_EL)
                ** (state["activity_timestep"] - 1)
                / self.num_regions
            )
            aux_m_all_regions = (
                state["intensity_all_regions"] * (1 - mitigation_rates) * productions
                + land_emissions
            )
            carbon_updates["global_emissions"] = jnp.sum(aux_m_all_regions)
        return global_carbon_mass, carbon_updates

    # ------------------------------------------------------------- obs & masks
    def generate_observation(self, state: dict[str, Any]) -> dict[str, Any]:
        obs = RiceMRIO.generate_observation(self, state)  # regions, compact MRIO
        club_features = {
            "club_membership": state["club_membership"].astype(jnp.float32),
            "club_mitigation_rate": state["club_mitigation_rate"],
            "club_revenue_share": state["club_revenue_share"],
            # stage of the NEXT step, which this observation informs
            "next_stage": jax.nn.one_hot((state["current_timestep"] + 1) % 3, 3),
        }
        min_mit = state["minimum_mitigation_rate_all_regions"]
        for agent_id in range(self.num_regions):
            astr = i_to_agent_str(agent_id)
            obs[astr].update(club_features)
            obs[astr]["own_membership"] = state["club_membership"][agent_id].astype(
                jnp.float32
            )
            obs[astr]["own_min_mitigation"] = min_mit[agent_id]
            obs[astr]["role_flag"] = jnp.float32(0.0)
        # Same feature keys/shapes as regions so flattened obs lengths match.
        region0 = obs[i_to_agent_str(0)]
        obs[MEDIATOR] = {
            **{k: jnp.zeros_like(v) for k, v in region0.items()},
            # Globals/publics the mediator genuinely observes:
            "activity_timestep": state["activity_timestep"],
            "cbam_revenue": state["cbam_revenue"],
            "cbam_tariff_rate": state["cbam_tariff_rate"],
            "cbam_lambda": state["cbam_lambda"],
            **club_features,
            "role_flag": jnp.float32(1.0),
        }
        return obs

    def generate_action_masks(self, state: dict) -> dict:
        mask = RiceMRIO.generate_action_masks(self, state)  # regions, MRIO masks
        D = self.num_discrete_action_levels
        N = self.num_regions
        NS = self.num_sectors
        pin0 = np.concatenate([[1.0], np.zeros(D - 1)]).astype(np.float32)

        for agent_id in range(N):
            m = mask[i_to_agent_str(agent_id)]
            m["club_join"] = np.ones(2, dtype=np.float32)
            m["club_rate"] = pin0.copy()           # mediator-only slot
            m["club_revenue_share"] = pin0.copy()  # mediator-only slot

        # Mediator: climate-action slots pinned (sliced off anyway); club
        # design slots free; join pinned to "stay out".
        med: dict = {
            "export_reallocation": np.tile(pin0, (NS * N, 1)),
            "club_join": np.array([1.0, 0.0], dtype=np.float32),
            "club_rate": np.ones(D, dtype=np.float32),
            "club_revenue_share": np.ones(D, dtype=np.float32),
        }
        if not self.fixed_savings_rate:
            med["savings_rate"] = pin0.copy()
        if not self.no_mitigation:
            med["mitigation_rate"] = pin0.copy()
        mask[MEDIATOR] = med
        return mask

    # ----------------------------------------------------------------- rewards
    def generate_rewards(self, new_state: dict, old_state: dict) -> dict:
        rewards = super().generate_rewards(new_state, old_state)
        membership = new_state["club_membership"].astype(jnp.float32)
        if self.mediator_reward_mode == "members":
            # Nordhaus (2015) participation objective.
            mediator_reward = jnp.mean(membership)
        elif self.mediator_reward_mode == "emissions":
            # Absolute (not diff) reward; a worst-case-baseline offset would be
            # action-independent and leave the policy gradient unchanged.
            mediator_reward = (
                -new_state["global_emissions"] * self.mediator_reward_scale
            )
        elif self.mediator_reward_mode == "utilitarian":
            mediator_reward = (
                jnp.sum(new_state["utility_all_regions"]) * self.mediator_reward_scale
            )
        elif self.mediator_reward_mode == "rawlsian":
            # Min-utility limit of prioritarianism (Adler et al. 2017).
            mediator_reward = (
                jnp.min(new_state["utility_all_regions"]) * self.mediator_reward_scale
            )
        elif self.mediator_reward_mode == "composite":
            w_temp, w_equity, w_members = self.composite_weights
            consumption_pc = new_state["aggregate_consumption"] / (
                new_state["labor_all_regions"] + 1e-8
            )
            mediator_reward = (
                w_temp * (-new_state["global_emissions"] * self.mediator_reward_scale)
                + w_equity * (-gini(consumption_pc))
                + w_members * jnp.mean(membership)
            )
        else:
            raise ValueError(
                f"Unknown mediator_reward_mode: {self.mediator_reward_mode}"
            )
        rewards[MEDIATOR] = mediator_reward
        return rewards


class ThemisRiceMRIO(RiceMRIO):
    """RiceMRIO with the Themis carbon-payment overlay (Rasmussen 2025).

    Same mechanism as :class:`~rice_jax.core.scenarios.ThemisRice` (see there
    for membership modes and units). Composable with CBAM channels; for a
    pure Themis study run with ``cbam_tariff_rate=0`` / ``revenue_share=0``.
    """

    themis_price_schedule: tuple = eqx.field(static=True, default=(0.0,))
    themis_membership_mode: str = eqx.field(static=True, default="action")
    themis_fixed_membership: tuple | None = eqx.field(static=True, default=None)

    @property
    def action_space(self) -> dict:
        spaces = super().action_space
        return {
            agent: {**acts, "themis_join": Discrete(2)}
            for agent, acts in spaces.items()
        }

    def _get_initial_state(self, key):
        state = super()._get_initial_state(key)
        state["themis_membership_all_regions"] = jnp.zeros(self.num_regions)
        state["themis_payments_all_regions"] = jnp.zeros(self.num_regions)
        state["themis_emissions_all_regions"] = jnp.zeros(self.num_regions)
        state["themis_price"] = jnp.float32(self.themis_price_schedule[0])
        return state

    def step_climate_and_economy(
        self, state: dict[str, Any], actions: dict[str, Any]
    ) -> dict[str, Any]:
        membership = resolve_themis_membership(self, actions)
        new_state = super().step_climate_and_economy(state, actions)
        # RiceMRIO's own utility recompute used post-step labor → pass new_state.
        return apply_themis_settlement(
            self, state, new_state, membership, utility_state=new_state
        )

    def generate_observation(self, state: dict[str, Any]) -> dict[str, Any]:
        obs = super().generate_observation(state)
        for agent_id in range(self.num_regions):
            agent = obs[i_to_agent_str(agent_id)]
            agent["themis_membership"] = state["themis_membership_all_regions"]
            agent["themis_price"] = state["themis_price"]
            agent["own_themis_payment"] = state["themis_payments_all_regions"][
                agent_id
            ]
        return obs

    def generate_action_masks(self, state: dict[str, Any]) -> dict[str, Any]:
        # The MRIO mask dict is built explicitly (not from action_space), so
        # the themis_join entry must be added here for structural consistency.
        mask = super().generate_action_masks(state)
        join_mask = (
            np.ones(2, dtype=np.float32)
            if self.themis_membership_mode == "action"
            else np.array([1.0, 0.0], dtype=np.float32)  # ignored → pin to 0
        )
        for agent_id in range(self.num_regions):
            mask[i_to_agent_str(agent_id)]["themis_join"] = join_mask
        return mask
    