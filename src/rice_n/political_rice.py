"""Level-2B heterogeneous MARL: explicit RL Governments + RL Dirty Industry.

Splits each region into two distinct RL agents over a `Rice` + `MRIOTrade` economy:
  - `gov-XX`: chooses `mitigation_rate` and `savings_rate`; rewarded by capture-weighted
    public welfare/sentiment + net industry lobbying (Grossman & Helpman 1994).
  - `dirty-XX`: chooses `export_reallocation` (trade diversion!) and `lobbying_effort`;
    rewarded by dirty-sector profit net of abatement, CBAM cost, and lobbying spend.

Literature anchors:
- Aklin & Mildenberger (2020), Global Environmental Politics 20(4): 4-27.
- Grossman & Helpman (1994), AER 84(4): 833-850.
- Olson (1965), The Logic of Collective Action.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxnasium as jym
from jaxtyping import Array

from ._base import RiceBase


class HeterogeneousPoliticalRice(jym.Environment):
    """Two-role MARL environment (`gov-XX` and `dirty-XX`) over `Rice` + `MRIOTrade`.

    Clean/non-EITE sector lobbying and public climate sentiment evolve dynamically
    inside the environment, while both regional governments and dirty-sector
    incumbents are full RL agents with distinct action spaces and rewards.
    """

    env: RiceBase
    capture: float | tuple[float, ...] = eqx.field(static=True, default=0.5)
    sentiment_weight: float = eqx.field(static=True, default=0.5)
    sentiment_init: float = eqx.field(static=True, default=0.6)
    sentiment_decay: float = eqx.field(static=True, default=0.2)
    sentiment_damage_coef: float = eqx.field(static=True, default=5.0)
    sentiment_cost_coef: float = eqx.field(static=True, default=3.0)
    sentiment_lobby_coef: float = eqx.field(static=True, default=0.3)
    lobby_cost_coef: float = eqx.field(static=True, default=0.12)
    capture_exemption_coef: float = eqx.field(static=True, default=0.7)
    cbam_lobby_relief: float = eqx.field(static=True, default=8.0)
    lobby_scale: float = eqx.field(static=True, default=1.5)
    clean_lobby_weight: float = eqx.field(static=True, default=0.1)
    transfer_lobby_weight: float = eqx.field(static=True, default=20.0)
    dirty_sector_idx: int = eqx.field(static=True, default=0)
    reward_scale: float = eqx.field(static=True, default=1.0)

    def __check_init__(self):
        actions = self.env.actions()
        required = {"mitigation_rate", "savings_rate", "export_reallocation"}
        if missing := required - actions.keys():
            raise ValueError(
                f"HeterogeneousPoliticalRice requires MRIOTrade env with actions {sorted(missing)}"
            )
        if isinstance(self.capture, tuple):
            if len(self.capture) != self.num_regions:
                raise ValueError("capture tuple length must match num_regions")
            caps = self.capture
        else:
            caps = (self.capture,)
        if any(not (0.0 <= float(c) <= 1.0) for c in caps):
            raise ValueError("capture must be in [0, 1]")

    @property
    def num_regions(self) -> int:
        return self.env.num_regions

    @property
    def num_action_levels(self) -> int:
        return self.env.num_action_levels

    @property
    def multi_agent(self) -> bool:
        return True

    @property
    def gov_agents(self) -> list[str]:
        return [f"gov-{i:02d}" for i in range(self.num_regions)]

    @property
    def industry_agents(self) -> list[str]:
        return [f"dirty-{i:02d}" for i in range(self.num_regions)]

    @property
    def agents(self) -> list[str]:
        return self.gov_agents + self.industry_agents

    def _capture_array(self) -> Array:
        return jnp.broadcast_to(
            jnp.asarray(self.capture, dtype=jnp.float32), (self.num_regions,)
        )

    @property
    def action_space(self):
        levels = self.num_action_levels
        realloc_dim = self.env.actions()["export_reallocation"].shape[0]
        gov_space = {
            "savings_rate": jym.Discrete(levels),
            "mitigation_rate": jym.Discrete(levels),
        }
        ind_space = {
            "export_reallocation": jym.MultiDiscrete([levels] * realloc_dim),
            "lobbying_effort": jym.Discrete(levels),
        }
        spaces = {a: dict(gov_space) for a in self.gov_agents}
        spaces.update({a: dict(ind_space) for a in self.industry_agents})
        return spaces

    @property
    def observation_space(self):
        observations, _ = jax.eval_shape(self.reset_env, jax.random.PRNGKey(0))
        return {
            agent: jym.Box(-9999.0, 9999.0, obs.shape, obs.dtype)
            for agent, obs in observations.items()
        }

    def _observe(self, state: dict[str, Array]) -> dict[str, Array]:
        n = self.num_regions
        base_feats = self.env.features(state)
        extra = {
            "public_sentiment": state["public_sentiment"].reshape(n, 1),
            "dirty_lobbying": state["dirty_lobbying"].reshape(n, 1),
            "clean_lobbying": state["clean_lobbying"].reshape(n, 1),
            "regulatory_capture": self._capture_array().reshape(n, 1),
        }
        all_feats = {**base_feats, **extra}
        flat = jnp.concatenate(
            [all_feats[k].astype(jnp.float32) for k in sorted(all_feats)], axis=1
        )
        # Append a 1-hot role flag ([1, 0] for gov, [0, 1] for dirty industry)
        gov_flag = jnp.broadcast_to(jnp.array([1.0, 0.0], jnp.float32), (n, 2))
        ind_flag = jnp.broadcast_to(jnp.array([0.0, 1.0], jnp.float32), (n, 2))
        gov_obs = jnp.concatenate([flat, gov_flag], axis=1)
        ind_obs = jnp.concatenate([flat, ind_flag], axis=1)
        obs = {a: gov_obs[i] for i, a in enumerate(self.gov_agents)}
        obs.update({a: ind_obs[i] for i, a in enumerate(self.industry_agents)})
        return obs

    def reset_env(self, key):
        n = self.num_regions
        base_state = {
            k: jnp.asarray(v, dtype=jnp.result_type(v))
            for k, v in self.env.initial_state(key).items()
        }
        state = {
            **base_state,
            "public_sentiment": jnp.full(n, self.sentiment_init, jnp.float32),
            "dirty_lobbying": jnp.zeros(n, jnp.float32),
            "clean_lobbying": jnp.zeros(n, jnp.float32),
            "dirty_profit": jnp.zeros(n, jnp.float32),
        }
        return self._observe(state), state

    def step_env(self, key, state, action):
        levels = float(self.num_action_levels)
        savings = jnp.stack(
            [jnp.asarray(action[a]["savings_rate"], jnp.float32) / levels for a in self.gov_agents]
        )
        mitigation = jnp.stack(
            [jnp.asarray(action[a]["mitigation_rate"], jnp.float32) / levels for a in self.gov_agents]
        )
        reallocation = jnp.stack(
            [
                jnp.asarray(action[a]["export_reallocation"], jnp.float32) / levels
                for a in self.industry_agents
            ]
        )
        lobby_effort = jnp.stack(
            [
                jnp.asarray(action[a]["lobbying_effort"], jnp.float32) / levels
                for a in self.industry_agents
            ]
        )

        decisions = {
            "savings_rate": savings,
            "mitigation_rate": mitigation,
            "export_reallocation": reallocation,
        }
        next_base = self.env.advance(key, state, decisions)
        base_gov_reward = self.env.rewards(next_base, state)
        # Use realized mitigation from next_base so wrappers like MitigationSchedule apply
        mitigation = next_base["mitigation_rates_all_regions"]

        # Sectoral accounting
        gross_output = jnp.maximum(next_base["gross_output_all_regions"], 1e-8)
        prod_sec = next_base["production_by_sector"]
        total_sec = jnp.maximum(prod_sec.sum(axis=1), 1e-8)
        dirty_share = prod_sec[:, self.dirty_sector_idx] / total_sec
        clean_share = 1.0 - dirty_share
        dirty_output = prod_sec[:, self.dirty_sector_idx]

        abatement_frac = next_base["abatement_cost_all_regions"]
        cbam_cost = next_base["cbam_cost_all_regions"]
        cbam_frac = cbam_cost / gross_output
        transfer_frac = next_base["transfer_received"] / gross_output
        damage_loss = jnp.clip(1.0 - next_base["damages_all_regions"], 0.0, 1.0)

        # Industry profit (normalized by gross output for scale stability across regions).
        # Following Mildenberger (2020) & Grossman-Helpman (1994), lobbying a captured
        # government (kappa > 0) secures EITE carbon-compliance rebates / free allowances
        # `exemption = capture_exemption_coef * kappa * lobby_effort`, making lobbying
        # individually rational under high capture while strictly wasteful at kappa = 0.
        kappa = self._capture_array()
        compliance_burden = 0.25 * mitigation + 2.0 * abatement_frac
        exemption = jnp.clip(self.capture_exemption_coef * kappa * lobby_effort, 0.0, 0.85)
        net_burden = compliance_burden * (1.0 - exemption)
        lobby_spend_frac = 0.5 * self.lobby_cost_coef * dirty_share * jnp.square(lobby_effort)
        dirty_profit = (
            dirty_share * (1.0 - net_burden) - cbam_frac - lobby_spend_frac
        )

        # Lobbying signals: structural EITE opposition amplified by active RL lobbying effort.
        dirty_lobby = self.lobby_scale * jnp.maximum(
            0.0,
            dirty_share * (0.3 + 0.7 * lobby_effort) * (mitigation + abatement_frac)
            - self.cbam_lobby_relief * cbam_frac,
        )
        clean_lobby = self.lobby_scale * (
            self.clean_lobby_weight * clean_share * mitigation
            + self.transfer_lobby_weight * transfer_frac
        )
        net_lobby = clean_lobby - dirty_lobby

        # Public climate sentiment dynamics
        next_sentiment = jnp.clip(
            (1.0 - self.sentiment_decay) * state["public_sentiment"]
            + self.sentiment_damage_coef * damage_loss
            - self.sentiment_cost_coef * (abatement_frac + cbam_frac)
            - self.sentiment_lobby_coef * dirty_lobby,
            0.0,
            1.0,
        )

        # Government reward: capture-weighted public support + net industry lobbying
        public_bonus = self.sentiment_weight * next_sentiment * mitigation * self.reward_scale
        gov_rewards = (1.0 - kappa) * (base_gov_reward + public_bonus) + kappa * (
            net_lobby * self.reward_scale
        )
        ind_rewards = dirty_profit * self.reward_scale

        new_state = {
            **next_base,
            "public_sentiment": next_sentiment,
            "dirty_lobbying": dirty_lobby,
            "clean_lobbying": clean_lobby,
            "dirty_profit": dirty_profit,
        }
        reward_dict = {a: gov_rewards[i] for i, a in enumerate(self.gov_agents)}
        reward_dict.update({a: ind_rewards[i] for i, a in enumerate(self.industry_agents)})

        timestep = jym.TimeStep(
            observation=self._observe(new_state),
            reward=reward_dict,
            terminated=jnp.array(False),
            truncated=new_state["activity_timestep"] >= self.env.episode_length,
            info={},
        )
        return timestep, new_state
