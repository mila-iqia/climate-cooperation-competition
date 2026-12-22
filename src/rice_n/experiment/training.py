import jax
from jaxnasium.algorithms.core import mean_episode_returns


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
