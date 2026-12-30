"""Tests for the custom negotiation tutorial (`docs/tutorials/opt_in_negotiation.py`)."""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxnasium as jym
import numpy as np
import pytest
from jaxnasium.algorithms import PPO

from rice_n import Rice, load_params, wrappers
from rice_n.experiment import play, simulate, world_steps

TUTORIAL_PATH = (
    Path(__file__).resolve().parents[1] / "docs" / "tutorials" / "opt_in_negotiation.py"
)
_spec = importlib.util.spec_from_file_location("opt_in_negotiation", TUTORIAL_PATH)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

OptInNegotiation = _mod.OptInNegotiation
make_tutorial_env = _mod.make_tutorial_env
CLIMATE, OPT_IN, PROPOSE, EVALUATE = (
    _mod.CLIMATE,
    _mod.OPT_IN,
    _mod.PROPOSE,
    _mod.EVALUATE,
)

PARAMS = load_params(3)
KEY = jax.random.PRNGKey(0)


def _zero_decisions(env):
    return {
        name: jnp.zeros((env.num_regions, *action.shape))
        for name, action in env.actions().items()
    }


def _run_round(env, opt_in, proposals, answers):
    """Run OPT_IN -> PROPOSE -> EVALUATE and return the resulting state."""
    zeros = _zero_decisions(env)
    _, state = env.reset(KEY)
    assert int(state["negotiation_stage"]) == OPT_IN

    # Step 1: OPT_IN
    state = env.advance(KEY, state, zeros | {"opt_in": jnp.asarray(opt_in)})
    assert int(state["negotiation_stage"]) == PROPOSE

    # Step 2: PROPOSE
    state = env.advance(KEY, state, zeros | proposals)
    assert int(state["negotiation_stage"]) == EVALUATE

    # Step 3: EVALUATE (proposals submitted during evaluate must be ignored)
    ignored = {name: jnp.full_like(value, 0.9) for name, value in proposals.items()}
    state = env.advance(
        KEY,
        state,
        zeros | ignored | {"proposal_decisions": jnp.asarray(answers)},
    )
    assert int(state["negotiation_stage"]) == CLIMATE
    return state


def test_opt_out_null_leaves_floor_at_zero():
    env = OptInNegotiation(Rice(PARAMS))
    proposals = {
        "proposal_promise": jnp.full((3, 3), 0.5),
        "proposal_ask": jnp.full((3, 3), 0.7),
    }
    state = _run_round(env, [0, 0, 0], proposals, np.ones((3, 3), dtype=int))
    np.testing.assert_array_equal(state["opted_in"], [False, False, False])
    np.testing.assert_array_equal(state["minimum_mitigation_rate_all_regions"], 0.0)


def test_partial_opt_in_binds_only_participating_pair():
    # Regions 0 and 1 opt in; region 2 sits out.
    # Region 0 promises 0.2 to 1 and asks 0.6 from 1.
    # Region 2's proposals (0.8) must be ignored even though everyone answers 1.
    env = OptInNegotiation(Rice(PARAMS))
    proposals = {
        "proposal_promise": jnp.array(
            [[0.0, 0.2, 0.8], [0.0, 0.0, 0.8], [0.8, 0.8, 0.0]]
        ),
        "proposal_ask": jnp.array(
            [[0.0, 0.6, 0.8], [0.0, 0.0, 0.8], [0.8, 0.8, 0.0]]
        ),
    }
    state = _run_round(env, [1, 1, 0], proposals, np.ones((3, 3), dtype=int))
    np.testing.assert_array_equal(state["opted_in"], [True, True, False])
    np.testing.assert_allclose(
        state["minimum_mitigation_rate_all_regions"], [0.2, 0.6, 0.0]
    )


@pytest.mark.parametrize("levels", [10, None])
def test_negotiated_floor_enforced_discrete_and_continuous(levels):
    env = OptInNegotiation(Rice(PARAMS, num_action_levels=levels))
    proposals = {
        "proposal_promise": jnp.zeros((3, 3)).at[0, 1].set(0.4),
        "proposal_ask": jnp.zeros((3, 3)).at[0, 1].set(0.5),
    }
    state = _run_round(env, [1, 1, 0], proposals, [[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(
        state["minimum_mitigation_rate_all_regions"], [0.4, 0.5, 0.0]
    )

    if levels is not None:
        allowed = env.action_masks(state)["mitigation_rate"]
        np.testing.assert_array_equal(allowed[0], np.arange(10) >= 4)
        np.testing.assert_array_equal(allowed[1], np.arange(10) >= 5)
        np.testing.assert_array_equal(allowed[2], np.ones(10, dtype=bool))
    else:
        # Advance through CLIMATE step with zero mitigation decision -> clamped to floor
        state = env.advance(KEY, state, _zero_decisions(env))
        np.testing.assert_allclose(
            state["mitigation_rates_all_regions"], [0.4, 0.5, 0.0]
        )


def test_rewards_only_on_climate_step():
    env = OptInNegotiation(Rice(PARAMS))
    obs, state = env.reset(KEY)
    step_rewards = []
    for i in range(4):
        action = env.sample_action(jax.random.PRNGKey(i))
        timestep, state = env.step(KEY, state, action)
        step_rewards.append(np.array([float(v) for v in timestep.reward.values()]))

    # Steps 0 (OPT_IN), 1 (PROPOSE), 2 (EVALUATE) have zero reward; step 3 (CLIMATE) is non-zero
    for s in range(3):
        np.testing.assert_array_equal(step_rewards[s], 0.0)
    assert np.all(step_rewards[3] != 0.0)


def test_full_stack_spaces_simulate_and_world_steps():
    env = make_tutorial_env(num_regions=3)
    assert env.episode_length == 80  # 4 * 20

    obs, _ = env.reset(KEY)
    for agent, space in env.observation_space.items():
        assert space.observation.shape == obs[agent].observation.shape
    masks = obs["region-00"].action_mask
    assert masks.keys() == env.action_space["region-00"].keys()
    # Every mask row must have at least one valid choice
    for mask in masks.values():
        assert bool(jnp.all(mask.any(axis=-1)))

    episode = simulate(
        env,
        {
            "savings_rate": 0.25,
            "mitigation_rate": 0.2,
            "opt_in": np.array([1, 1, 0]),
            "proposal_promise": np.array(
                [[0.0, 0.4, 0.5], [0.3, 0.0, 0.5], [0.5, 0.5, 0.0]]
            ),
            "proposal_ask": np.array(
                [[0.0, 0.6, 0.5], [0.2, 0.0, 0.5], [0.5, 0.5, 0.0]]
            ),
            "proposal_decisions": np.ones((3, 3), dtype=int),
        },
    )
    world = world_steps(episode)
    assert len(episode["current_timestep"]) == 80
    assert len(world["current_timestep"]) == 20
    np.testing.assert_allclose(
        world["minimum_mitigation_rate_all_regions"][0], [0.4, 0.6, 0.0]
    )


def test_ppo_training_and_play_smoke():
    train_env = jym.LogWrapper(
        jym.StackActionSpaceWrapper(make_tutorial_env(num_regions=3))
    )
    ppo = PPO(total_timesteps=2_000, num_envs=2, num_steps=20)
    train_key, play_key = jax.random.split(KEY)
    agent, _ = jym.precompile(ppo.train, train_key, train_env)()
    episode = play(train_env, agent, play_key)
    world = world_steps(episode)
    assert len(world["current_timestep"]) == 20
    assert np.all(np.isfinite(world["global_temperature"]))
