import distrax
import jax
import jax.numpy as jnp
from jaxnasium.algorithms.core import CategoricalLayer, mean_episode_returns
from jaxnasium.algorithms.core._input_output import _forward_per_dimension
from jaxtyping import Array, PRNGKeyArray


def apply_pls_weights(logits: Array, weights: Array) -> Array:
    """Reweight discrete action logits by PLS safety weights in [0, 1].

    Computes `logits + log(weights)` for `weights > 0` and `-1e9` for `weights == 0`,
    yielding `pi_+(a | s) propto weights(a | s) * pi(a | s)` (Yang et al., 2023).
    Binary {0, 1} (or boolean) weights reduce identically to hard action masking.
    """
    w = jnp.asarray(weights, dtype=logits.dtype)
    safe_log_w = jnp.log(jnp.where(w > 0.0, w, 1.0))
    return jnp.where(w > 0.0, logits + safe_log_w, -1e9)


class ShieldedCategoricalLayer(CategoricalLayer):
    """Categorical policy head supporting both binary action masks and soft PLS weights.

    Pass via `PPO(..., actor_kwargs={"discrete_output_layer": ShieldedCategoricalLayer})`.
    """

    def __call__(self, x, action_mask=None, *, key: PRNGKeyArray | None = None):
        logits = _forward_per_dimension(self.layers, x, key=key)
        if action_mask is not None:
            logits = jax.tree.map(apply_pls_weights, logits, action_mask)
        return distrax.Categorical(logits=logits, dtype=self.dtype)


def print_returns(key, runner_state, metrics, iteration, num_iterations):
    """A jaxnasium callback: prints the mean return per region.

    Agents are saved with their callbacks, by name. So one of your own has to be in a
    module that can be imported, not in the script itself.
    """
    returns = mean_episode_returns(metrics)

    def show(returns, iteration):
        values = "  ".join(f"{value:7.3f}" for value in returns.values())
        print(f"{int(iteration):6d}/{num_iterations}  mean returns: {values}")

    jax.debug.callback(show, returns, iteration)
