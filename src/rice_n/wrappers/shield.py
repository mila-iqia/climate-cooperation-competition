"""Probabilistic Logic Shield (PLS) wrapper for soft mitigation enforcement.

Follows Yang et al. (2023), *Safe Reinforcement Learning via Probabilistic Logic Shields*:
for a region with mitigation commitment `floor`, discrete mitigation levels below `floor`
are assigned a safety weight in [0, 1] rather than hard-masked to zero, so the shielded
policy samples pi_+(a | s) proportional to P(safe | a, s) * pi(a | s).
"""

from typing import Literal

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from ._base import RiceWrapper

PLSMode = Literal["constant", "graded"]


def mitigation_safety_weights(
    floor: Array,
    num_action_levels: int,
    strength: float = 0.8,
    mode: PLSMode = "constant",
) -> Array:
    """Safety weights P(safe | a, s) for discrete mitigation levels, shape [region, level].

    - `strength == 0.0` returns all ones (null shield).
    - `strength == 1.0` with `mode == "constant"` returns binary {0, 1} weights
      matching `RiceBase.levels_from(floor)`.
    - `mode == "graded"` scales the downweight linearly with relative shortfall below `floor`.
    """
    floor = jnp.asarray(floor, dtype=jnp.float32)[:, None]
    levels = jnp.arange(num_action_levels, dtype=jnp.float32)[None, :] / num_action_levels
    below = levels < floor - 1e-3 / num_action_levels
    if mode == "constant":
        return jnp.where(below, 1.0 - strength, 1.0).astype(jnp.float32)
    if mode == "graded":
        shortfall = jnp.maximum(floor - levels, 0.0)
        rel_shortfall = jnp.where(floor > 1e-6, shortfall / jnp.maximum(floor, 1e-6), 0.0)
        return jnp.where(below, 1.0 - strength * rel_shortfall, 1.0).astype(jnp.float32)
    raise ValueError(f"Unknown PLS mode: {mode!r}; expected 'constant' or 'graded'")


class PLSShield(RiceWrapper):
    """Apply Probabilistic Logic Shield weights to `mitigation_rate` action masks.

    Goes outside wrappers that set boolean hard masks (such as `ActionWindow`, `BasicClub`,
    `Negotiation`, `BasicClubTariffAmbition`, or `CBAMClubs` with `enforce_mitigation_mask=False`).
    Hard constraints from inner wrappers remain enforced as 0.0 weights; below-floor mitigation
    actions are multiplied by `mitigation_safety_weights`.

    Pair with `rice_n.experiment.ShieldedCategoricalLayer` in PPO's `actor_kwargs`.
    """

    strength: float = eqx.field(static=True, default=0.8)
    mode: PLSMode = eqx.field(static=True, default="constant")

    def __check_init__(self):
        if self.num_action_levels is None:
            raise ValueError("PLSShield requires discrete actions (num_action_levels != None)")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"PLSShield strength must be in [0, 1], got {self.strength}")
        if self.mode not in ("constant", "graded"):
            raise ValueError(f"PLSShield mode must be 'constant' or 'graded', got {self.mode!r}")

    def action_masks(self, state):
        masks = {
            name: jnp.asarray(mask, dtype=jnp.float32)
            for name, mask in self._env.action_masks(state).items()
        }
        if "mitigation_rate" in masks:
            floor = self._env.mitigation_floor(state)
            weights = mitigation_safety_weights(
                floor, self.num_action_levels, self.strength, self.mode
            )
            masks["mitigation_rate"] = masks["mitigation_rate"] * weights
        return masks
