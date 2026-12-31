"""Political-economy wrappers for Collective Action vs. Distributive Conflict.

Literature anchors:
- Aklin & Mildenberger (2020), Global Environmental Politics 20(4): 4-27 —
  Distributive Conflict (DC1-3) vs. Strong Collective Action (SCA1-3).
- Grossman & Helpman (1994), AER 84(4): 833-850 — lobbying & regulatory capture.
- Meckling et al. (2015), Science 349(6253): 1170-1171 — clean/dirty coalitions.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from ._base import RiceWrapper


class DistributiveConflict(RiceWrapper):
    """Domestic distributive conflict layer over a Rice + MRIOTrade environment.

    Separates regional government political utility from unitary social welfare by
    weighting public climate sentiment against sectoral (dirty vs. clean) lobbying,
    modulated by per-region regulatory capture.

    Canonical null condition:
        When `capture=0.0` and `sentiment_weight=0.0`, `rewards()` returns
        `self._env.rewards(state, prev_state)` identically (`atol=1e-6`).
    """

    capture: float | tuple[float, ...] = eqx.field(static=True, default=0.0)
    sentiment_weight: float = eqx.field(static=True, default=0.0)
    sentiment_init: float = eqx.field(static=True, default=0.6)
    sentiment_decay: float = eqx.field(static=True, default=0.2)
    # [LITERATURE NEEDED: empirical calibration of public climate salience & backlash elasticities]
    sentiment_damage_coef: float = eqx.field(static=True, default=5.0)
    sentiment_cost_coef: float = eqx.field(static=True, default=3.0)
    sentiment_lobby_coef: float = eqx.field(static=True, default=0.2)
    lobby_scale: float = eqx.field(static=True, default=1.0)
    # Olson (1965) concentration asymmetry: diffuse non-EITE GDP ("other") lobbies
    # with lower per-dollar organizational efficiency than concentrated EITE incumbents,
    # whereas earmarked green transfers mobilize pro-climate constituencies (Meckling et al. 2015)
    # and CBAM border exposure softens exporter resistance to domestic carbon pricing.
    clean_lobby_weight: float = eqx.field(static=True, default=0.1)
    transfer_lobby_weight: float = eqx.field(static=True, default=20.0)
    cbam_lobby_relief: float = eqx.field(static=True, default=8.0)
    dirty_sector_idx: int = eqx.field(static=True, default=0)
    clean_sector_idx: int = eqx.field(static=True, default=1)
    reward_scale: float = eqx.field(static=True, default=1.0)

    def __check_init__(self):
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
        if self.lobby_scale < 0.0:
            raise ValueError("lobby_scale must be non-negative")
        if self.clean_lobby_weight < 0.0:
            raise ValueError("clean_lobby_weight must be non-negative")
        if self.reward_scale <= 0.0:
            raise ValueError("reward_scale must be positive")

    def _capture_array(self) -> Array:
        return jnp.broadcast_to(
            jnp.asarray(self.capture, dtype=jnp.float32), (self.num_regions,)
        )

    def initial_state(self, key):
        n = self.num_regions
        return {
            **self._env.initial_state(key),
            "public_sentiment": jnp.full(n, self.sentiment_init, dtype=jnp.float32),
            "dirty_lobbying": jnp.zeros(n, dtype=jnp.float32),
            "clean_lobbying": jnp.zeros(n, dtype=jnp.float32),
            "net_industry_lobbying": jnp.zeros(n, dtype=jnp.float32),
        }

    def transition(self, key, state, decisions):
        next_state = self._env.transition(key, state, decisions)
        n = self.num_regions
        gross_output = jnp.maximum(next_state["gross_output_all_regions"], 1e-8)
        mu = next_state["mitigation_rates_all_regions"]
        abatement_frac = next_state["abatement_cost_all_regions"]
        # In Rice, damages_all_regions is the remaining output share 1 / (1 + a*T^2).
        damage_loss = jnp.clip(1.0 - next_state["damages_all_regions"], 0.0, 1.0)

        if "production_by_sector" in next_state:
            prod_sec = next_state["production_by_sector"]
            total_sec = jnp.maximum(prod_sec.sum(axis=1), 1e-8)
            dirty_share = prod_sec[:, self.dirty_sector_idx] / total_sec
            clean_share = 1.0 - dirty_share
        else:
            dirty_share = jnp.full(n, 0.5, dtype=jnp.float32)
            clean_share = jnp.full(n, 0.5, dtype=jnp.float32)

        cbam_frac = (
            next_state["cbam_cost_all_regions"] / gross_output
            if "cbam_cost_all_regions" in next_state
            else jnp.zeros(n, dtype=jnp.float32)
        )
        transfer_frac = (
            next_state["transfer_received"] / gross_output
            if "transfer_received" in next_state
            else jnp.zeros(n, dtype=jnp.float32)
        )

        # Analytical sectoral lobbying (Grossman & Helpman 1994; Olson 1965), normalized by GDP.
        dirty_lobby = self.lobby_scale * jnp.maximum(
            0.0,
            dirty_share * (mu + abatement_frac) - self.cbam_lobby_relief * cbam_frac,
        )
        clean_lobby = self.lobby_scale * (
            self.clean_lobby_weight * clean_share * mu
            + self.transfer_lobby_weight * transfer_frac
        )
        net_lobby = clean_lobby - dirty_lobby

        # Public climate sentiment update.
        prev_s = state["public_sentiment"]
        next_s = jnp.clip(
            (1.0 - self.sentiment_decay) * prev_s
            + self.sentiment_damage_coef * damage_loss
            - self.sentiment_cost_coef * (abatement_frac + cbam_frac)
            - self.sentiment_lobby_coef * dirty_lobby,
            0.0,
            1.0,
        )

        return {
            **next_state,
            "public_sentiment": next_s,
            "dirty_lobbying": dirty_lobby,
            "clean_lobbying": clean_lobby,
            "net_industry_lobbying": net_lobby,
        }

    def rewards(self, state, prev_state):
        base_reward = self._env.rewards(state, prev_state)
        kappa = self._capture_array()
        mu = state["mitigation_rates_all_regions"]
        public_bonus = (
            self.sentiment_weight * state["public_sentiment"] * mu * self.reward_scale
        )
        lobby_term = state["net_industry_lobbying"] * self.reward_scale
        return (1.0 - kappa) * (base_reward + public_bonus) + kappa * lobby_term

    def features(self, state):
        n = self.num_regions
        return {
            **self._env.features(state),
            "public_sentiment": state["public_sentiment"].reshape(n, 1),
            "net_industry_lobbying": state["net_industry_lobbying"].reshape(n, 1),
            "regulatory_capture": self._capture_array().reshape(n, 1),
        }
