"""An episode is a dict {name: array [step, ...]}.

It has the full state after every step, the `rewards` [step, region], and what the regions
decided, as `decisions.<action>` [step, region, *action.shape].
"""

import json
from pathlib import Path

import equinox as eqx
import jax
import numpy as np


def _everything(state, decisions, rewards) -> dict:
    decisions = {f"decisions.{name}": value for name, value in decisions.items()}
    return {**state, **decisions, "rewards": rewards}


@eqx.filter_jit
def _play(env, agent, key):
    def step(carry, _):
        key, obs, state = carry
        key, action_key, step_key = jax.random.split(key, 3)
        action = agent.get_action(action_key, obs)
        timestep, state = env.step(step_key, state, action)
        return (key, timestep.observation, state), timestep.info["episode"]

    obs, state = env.reset(key)
    return jax.lax.scan(step, (key, obs, state), length=env.episode_length)[1]


def play(env, agent, key) -> dict[str, np.ndarray]:
    """One episode with a trained agent, or anything with a `get_action(key, obs)`.

    `env` has the same wrappers as in training, including those of jaxnasium.
    """

    def info_fn(*args):
        return {"episode": _everything(*args)}

    env = eqx.tree_at(
        lambda e: e.info_fn, env, info_fn, is_leaf=lambda leaf: leaf is None
    )
    return jax.tree.map(np.asarray, _play(env, agent, key))


def simulate(env, decisions) -> dict[str, np.ndarray]:
    """One episode in which all regions stick to the same decisions, without any agent.

    `decisions` are rates or choices, {action: value}; what is left out is 0.
    """
    policy = {
        name: np.broadcast_to(
            np.asarray(decisions.get(name, 0), int if action.num_choices else float),
            (env.num_regions, *action.shape),
        )
        for name, action in env.actions().items()
    }
    key = jax.random.PRNGKey(0)  # unused

    def step(state, _):
        new_state = env.advance(key, state, policy)
        rewards = env.rewards(new_state, state)
        return new_state, _everything(new_state, policy, rewards)

    _, state = env.reset_env(key)
    episode = jax.lax.scan(step, state, length=env.episode_length)[1]
    return jax.tree.map(np.asarray, episode)


def world_steps(episode) -> dict[str, np.ndarray]:
    """Only the steps in which the world advanced, so without those of a negotiation."""
    advanced = np.diff(episode["activity_timestep"], prepend=0) > 0
    return {name: values[advanced] for name, values in episode.items()}


def save_episode(path: str | Path, episode, **metadata) -> None:
    """Saves an episode as JSON, with any `metadata` next to it."""
    values = {name: np.asarray(value).tolist() for name, value in episode.items()}
    Path(path).write_text(json.dumps({**metadata, "episode": values}, default=str))


def load_episode(path: str | Path) -> dict[str, np.ndarray]:
    values = json.loads(Path(path).read_text())["episode"]
    return {name: np.array(value) for name, value in values.items()}
