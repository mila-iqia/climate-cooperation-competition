"""Core AgentTorch-in-JAX abstractions: Substeps, Runner, and Sparse Message Passing.

Mirrors AgentTorch's composable SubstepObservation / SubstepAction / SubstepTransition
architecture (Chopra et al., MIT Media Lab) using pure JAX pytrees (Struct-of-Arrays)
and Equinox modules so that 10,000+ heterogeneous agents compile into a single fused
XLA `jax.lax.scan` kernel and remain end-to-end differentiable via `jax.grad`.
"""

from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


def aggregate_to_groups(
    values: Array, group_idx: Array, num_groups: int
) -> Array:
    """Aggregate per-agent tensor `[M, ...]` into `[num_groups, ...]` via segment_sum."""
    return jax.ops.segment_sum(values, group_idx, num_segments=num_groups)


def sparse_message_pass(
    node_values: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_weight: Array,
    num_nodes: int,
) -> Array:
    """Sparse supply-chain message passing: sum_src (edge_weight * node_values[src]) -> dst.

    Supports EMRIO-scale sparse firm-to-firm transaction graphs without dense O(M^2) memory.
    """
    messages = node_values[edge_src] * edge_weight
    return jax.ops.segment_sum(messages, edge_dst, num_segments=num_nodes)


class Substep(eqx.Module):
    """Base class for a composable, differentiable population substep.

    Follows AgentTorch's 3-phase decomposition:
      1. `observe(state)` -> per-agent observations
      2. `act(key, obs, state)` -> per-agent actions (deterministic or reparameterized)
      3. `transition(key, state, actions)` -> next state dict (never mutates in place)
    """

    @abstractmethod
    def observe(self, state: dict[str, Array]) -> dict[str, Array]:
        """Extract tensors needed by this substep."""

    @abstractmethod
    def act(
        self, key: PRNGKeyArray, obs: dict[str, Array], state: dict[str, Array]
    ) -> dict[str, Array]:
        """Compute vectorized actions for all agents in the population."""

    @abstractmethod
    def transition(
        self, key: PRNGKeyArray, state: dict[str, Array], actions: dict[str, Array]
    ) -> dict[str, Array]:
        """Return updated state dict."""

    def __call__(self, key: PRNGKeyArray, state: dict[str, Array]) -> dict[str, Array]:
        k_act, k_trans = jax.random.split(key)
        obs = self.observe(state)
        actions = self.act(k_act, obs, state)
        return self.transition(k_trans, state, actions)


class PopulationRunner(eqx.Module):
    """Executes a tuple of `Substep`s over `horizon` steps via `jax.lax.scan`.

    Fully compatible with `jax.jit`, `jax.vmap` (parallel worlds/seeds), and
    `jax.grad` / `jax.value_and_grad` (differentiable calibration & policy optimization).
    """

    substeps: tuple[Substep, ...]
    horizon: int = eqx.field(static=True)

    def step(self, key: PRNGKeyArray, state: dict[str, Array]) -> dict[str, Array]:
        keys = jax.random.split(key, len(self.substeps))
        for k, substep in zip(keys, self.substeps):
            state = substep(k, state)
        return state

    def run(
        self,
        key: PRNGKeyArray,
        initial_state: dict[str, Array],
        record_keys: tuple[str, ...] | None = None,
    ) -> tuple[dict[str, Array], dict[str, Array]]:
        """Run `horizon` steps and return `(final_state, trajectory)`.

        Pass `record_keys` to store only selected summary tensors per step (saving memory
        when `M` is large, e.g., 10k-100k firms).
        """
        keys = jax.random.split(key, self.horizon)

        def _scan_body(state, k):
            next_state = self.step(k, state)
            if record_keys is None:
                rec = next_state
            else:
                rec = {name: next_state[name] for name in record_keys}
            return next_state, rec

        return jax.lax.scan(_scan_body, initial_state, keys)
