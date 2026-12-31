"""Level-1 toy dynamic game comparing Collective Action vs. Distributive Conflict.

Literature anchors:
- Aklin & Mildenberger (2020), Global Environmental Politics 20(4): 4-27 —
  Strong Collective Action (SCA1-3) vs. Distributive Conflict (DC1-3).
- Grossman & Helpman (1994), AER 84(4): 833-850 — lobbying / regulatory capture.
- Meckling et al. (2015), Science 349(6253): 1170-1171 — winning coalitions /
  endogenous clean-sector growth.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxnasium as jym
from jaxtyping import Array


class ToyDistributiveConflictEnv(jym.Environment):
    """Multi-region dynamic climate political-economy toy game.

    Each region is controlled by a government agent (`gov-00`, `gov-01`, ...).
    Setting `capture=0.0` and `sentiment_weight=0.0` recovers a pure unitary
    Collective Action (CA) baseline where each region maximizes log consumption.
    """

    num_regions: int = eqx.field(static=True, default=2)
    horizon: int = eqx.field(static=True, default=20)
    num_action_levels: int = eqx.field(static=True, default=10)

    # Political-economy parameters
    capture: float | tuple[float, ...] = eqx.field(static=True, default=0.0)
    sentiment_weight: float = eqx.field(static=True, default=0.0)
    sentiment_init: float = eqx.field(static=True, default=0.6)
    sentiment_decay: float = eqx.field(static=True, default=0.2)
    sentiment_damage_coef: float = eqx.field(static=True, default=1.5)
    sentiment_cost_coef: float = eqx.field(static=True, default=1.0)
    sentiment_lobby_coef: float = eqx.field(static=True, default=0.3)

    # Policy levers & shocks
    cbam_rate: float = eqx.field(static=True, default=0.0)
    cbam_importer: int = eqx.field(static=True, default=0)
    allow_subsidy: bool = eqx.field(static=True, default=False)
    fixed_mitigation: tuple[float | None, ...] | None = eqx.field(
        static=True, default=None
    )

    # [LITERATURE NEEDED: toy calibration constants for stylized dynamic game]
    damage_coef: float = eqx.field(static=True, default=0.008)
    abatement_cost_coef: float = eqx.field(static=True, default=0.35)
    clean_share_init: float = eqx.field(static=True, default=0.30)
    clean_growth_coef: float = eqx.field(static=True, default=0.015)
    clean_subsidy_growth_coef: float = eqx.field(static=True, default=0.12)
    clean_lobby_weight: float = eqx.field(static=True, default=0.55)
    cbam_lobby_relief: float = eqx.field(static=True, default=0.8)
    lobby_scale: float = eqx.field(static=True, default=1.0)

    def __check_init__(self):
        if self.num_regions < 2:
            raise ValueError("num_regions must be at least 2")
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        if self.num_action_levels < 2:
            raise ValueError("num_action_levels must be at least 2")
        if isinstance(self.capture, tuple):
            if len(self.capture) != self.num_regions:
                raise ValueError(
                    f"capture tuple length ({len(self.capture)}) must match num_regions ({self.num_regions})"
                )
            caps = self.capture
        else:
            caps = (self.capture,)
        if any(not (0.0 <= float(c) <= 1.0) for c in caps):
            raise ValueError("capture must be in [0, 1]")
        if self.sentiment_weight < 0.0:
            raise ValueError("sentiment_weight must be non-negative")
        if not (0.0 <= self.sentiment_init <= 1.0):
            raise ValueError("sentiment_init must be in [0, 1]")
        if not (0.0 <= self.sentiment_decay <= 1.0):
            raise ValueError("sentiment_decay must be in [0, 1]")
        if self.cbam_rate < 0.0:
            raise ValueError("cbam_rate must be non-negative")
        if not (0 <= self.cbam_importer < self.num_regions):
            raise ValueError("cbam_importer out of range")
        if self.fixed_mitigation is not None and len(self.fixed_mitigation) != self.num_regions:
            raise ValueError("fixed_mitigation length must match num_regions")

    def _capture_array(self) -> Array:
        return jnp.broadcast_to(
            jnp.asarray(self.capture, dtype=jnp.float32), (self.num_regions,)
        )

    @property
    def multi_agent(self) -> bool:
        return True

    @property
    def agents(self) -> list[str]:
        return [f"gov-{i:02d}" for i in range(self.num_regions)]

    @property
    def action_space(self):
        per_agent = {"mitigation_rate": jym.Discrete(self.num_action_levels)}
        if self.allow_subsidy:
            per_agent["green_subsidy"] = jym.Discrete(self.num_action_levels)
        return {agent: dict(per_agent) for agent in self.agents}

    @property
    def observation_space(self):
        space = jym.Box(-9999.0, 9999.0, (9,), jnp.float32)
        return {agent: space for agent in self.agents}

    def _observe(self, state: dict[str, Array]) -> dict[str, Array]:
        n = self.num_regions
        t_frac = jnp.full(n, state["timestep"] / float(self.horizon), jnp.float32)
        temp = jnp.full(n, state["temperature"], jnp.float32)
        damages = jnp.full(n, state["damages"], jnp.float32)
        mean_mu = jnp.full(n, state["mitigation_rate"].mean(), jnp.float32)
        kappa = self._capture_array()
        obs = jnp.stack(
            [
                t_frac,
                temp,
                damages,
                state["clean_share"],
                state["public_sentiment"],
                kappa,
                mean_mu,
                state["mitigation_rate"],
                state["cbam_cost"],
            ],
            axis=1,
        )
        return {agent: obs[i] for i, agent in enumerate(self.agents)}

    def reset_env(self, key):
        n = self.num_regions
        state = {
            "timestep": jnp.asarray(0, jnp.int32),
            "temperature": jnp.asarray(0.0, jnp.float32),
            "damages": jnp.asarray(0.0, jnp.float32),
            "clean_share": jnp.full(n, self.clean_share_init, jnp.float32),
            "public_sentiment": jnp.full(n, self.sentiment_init, jnp.float32),
            "mitigation_rate": jnp.zeros(n, jnp.float32),
            "green_subsidy": jnp.zeros(n, jnp.float32),
            "consumption": jnp.ones(n, jnp.float32),
            "utility": jnp.zeros(n, jnp.float32),
            "cbam_cost": jnp.zeros(n, jnp.float32),
            "dirty_lobbying": jnp.zeros(n, jnp.float32),
            "clean_lobbying": jnp.zeros(n, jnp.float32),
            "net_industry_lobbying": jnp.zeros(n, jnp.float32),
        }
        return self._observe(state), state

    def step_env(self, key, state, action):
        n = self.num_regions
        mu = jnp.stack(
            [
                jnp.asarray(action[agent]["mitigation_rate"], jnp.float32)
                / float(self.num_action_levels)
                for agent in self.agents
            ]
        )
        if self.fixed_mitigation is not None:
            fixed_mask = jnp.array([v is not None for v in self.fixed_mitigation])
            fixed_vals = jnp.array(
                [0.0 if v is None else float(v) for v in self.fixed_mitigation],
                dtype=jnp.float32,
            )
            mu = jnp.where(fixed_mask, fixed_vals, mu)

        if self.allow_subsidy:
            subsidy = jnp.stack(
                [
                    jnp.asarray(action[agent]["green_subsidy"], jnp.float32)
                    / float(self.num_action_levels)
                    for agent in self.agents
                ]
            )
        else:
            subsidy = jnp.zeros(n, jnp.float32)

        # 1. Global emissions & temperature
        clean_share = state["clean_share"]
        dirty_share = 1.0 - clean_share
        emissions = dirty_share * (1.0 - mu)
        next_temp = state["temperature"] + emissions.mean()
        next_damages = jnp.minimum(0.9, self.damage_coef * jnp.square(next_temp))

        # 2. Costs, CBAM, & consumption
        abatement_cost = self.abatement_cost_coef * dirty_share * jnp.square(mu)
        subsidy_cost = 0.10 * jnp.square(subsidy)
        gap = jnp.maximum(mu[self.cbam_importer] - mu, 0.0)
        cbam_cost = (
            self.cbam_rate * gap * dirty_share * (1.0 - mu)
        ).at[self.cbam_importer].set(0.0)

        # Multiplicative Nordhaus/DICE consumption form avoids additive floor singularities
        net_domestic = jnp.maximum(0.10, 1.0 - abatement_cost - subsidy_cost - cbam_cost)
        consumption = jnp.maximum(0.02, (1.0 - next_damages) * net_domestic)
        utility = jnp.log(consumption)

        # 3. Analytical industry lobbying (Grossman & Helpman 1994; Olson 1965) & coalition evolution
        # CBAM exposure erodes dirty-sector opposition when foreign importer prices carbon higher.
        is_exporter = (jnp.arange(n) != self.cbam_importer).astype(jnp.float32)
        cbam_pressure = (
            self.cbam_lobby_relief * self.cbam_rate * gap * dirty_share * is_exporter
        )
        dirty_lobby = self.lobby_scale * jnp.maximum(
            0.0, dirty_share * mu - cbam_pressure
        )
        clean_lobby = (
            self.lobby_scale
            * self.clean_lobby_weight
            * clean_share
            * (mu + 0.8 * subsidy)
        )
        net_lobby = clean_lobby - dirty_lobby
        next_clean_share = jnp.clip(
            clean_share
            + self.clean_growth_coef * (mu - 0.3)
            + self.clean_subsidy_growth_coef * subsidy,
            0.05,
            0.95,
        )

        # 4. Public sentiment dynamics
        next_sentiment = jnp.clip(
            (1.0 - self.sentiment_decay) * state["public_sentiment"]
            + self.sentiment_damage_coef * next_damages
            - self.sentiment_cost_coef * (abatement_cost + subsidy_cost)
            - self.sentiment_lobby_coef * dirty_lobby,
            0.0,
            1.0,
        )

        # 5. Government reward (exact CA null when capture=0 and sentiment_weight=0)
        kappa = self._capture_array()
        v_pub = utility + self.sentiment_weight * next_sentiment * mu
        rewards = (1.0 - kappa) * v_pub + kappa * net_lobby

        next_t = state["timestep"] + jnp.asarray(1, jnp.int32)
        new_state = {
            "timestep": next_t,
            "temperature": next_temp,
            "damages": next_damages,
            "clean_share": next_clean_share,
            "public_sentiment": next_sentiment,
            "mitigation_rate": mu,
            "green_subsidy": subsidy,
            "consumption": consumption,
            "utility": utility,
            "cbam_cost": cbam_cost,
            "dirty_lobbying": dirty_lobby,
            "clean_lobbying": clean_lobby,
            "net_industry_lobbying": net_lobby,
        }
        timestep = jym.TimeStep(
            observation=self._observe(new_state),
            reward=dict(zip(self.agents, rewards)),
            terminated=jnp.array(False),
            truncated=next_t >= self.horizon,
            info={},
        )
        return timestep, new_state
