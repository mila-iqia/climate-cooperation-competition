"""`rice_n.experiment` and `main.py`; training and plots."""

import dataclasses
import importlib.util
import itertools
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxnasium as jym
import numpy as np
import pytest

from rice_n import Rice, load_params, wrappers

pytest.importorskip("matplotlib").use("agg")
pytest.importorskip("jaxnasium.algorithms", exc_type=ImportError)

from rice_n import experiment

KEY = jax.random.PRNGKey(0)
POLICY = {
    "savings_rate": 0.2,
    "mitigation_rate": 0.3,
    "export_limit": 0.3,
    "import_bid": 0.1,
}


class RandomAgent:
    def __init__(self, env):
        self.env = env

    def get_action(self, key, obs):
        return self.env.sample_action(key)


@pytest.fixture(scope="module")
def main():
    path = Path(__file__).parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_play_through_jaxnasium_wrappers():
    env = wrappers.DiffReward(wrappers.Negotiation(Rice(load_params(3))))
    wrapped = jym.LogWrapper(jym.StackActionSpaceWrapper(env))
    episode = experiment.play(wrapped, RandomAgent(wrapped), KEY)
    assert len(episode["rewards"]) == env.episode_length == 60
    assert episode["activity_timestep"][-1] == 20  # not the state after the auto-reset

    world = experiment.world_steps(episode)
    np.testing.assert_array_equal(world["activity_timestep"], np.arange(1, 21))
    np.testing.assert_allclose(
        world["decisions.savings_rate"], world["savings_all_regions"]
    )
    welfare = world["utility_times_welfloss_all_regions"][-1]
    np.testing.assert_allclose(episode["rewards"].sum(axis=0), welfare, rtol=1e-4)


def test_simulate_and_save(tmp_path):
    episode = experiment.simulate(Rice(load_params(3)), POLICY)
    np.testing.assert_allclose(episode["mitigation_rates_all_regions"], 0.3)
    experiment.save_episode(tmp_path / "x.json", episode, config={"seed": 1})
    loaded = experiment.load_episode(tmp_path / "x.json")
    assert loaded.keys() == episode.keys()
    for name in episode:
        np.testing.assert_array_equal(loaded[name], episode[name])


@pytest.mark.parametrize("n", [3, 20])
def test_plots(n, tmp_path):
    episode = experiment.simulate(Rice(load_params(n)), POLICY)
    returns = {f"region-{i:02d}": np.r_[np.nan, np.arange(9.0)] for i in range(n)}
    experiment.plot_episode(episode).savefig(tmp_path / "episode.png")
    experiment.plot_trade(episode).savefig(tmp_path / "trade.png")
    experiment.plot_training(returns, 100).savefig(tmp_path / "training.png")


def test_every_scenario_can_be_built_and_stepped(main):
    config = main.Config()
    scenarios = ["default", "optimal_mitigation", "basic_club", "max_export"]
    scenarios.append("basic_club_tariff_ambition")
    for scenario, levels in itertools.product(scenarios, (10, None)):
        env = main.make_env(
            dataclasses.replace(config, scenario=scenario, action_levels=levels)
        )
        _, state = env.reset(KEY)
        eqx.filter_jit(env.step)(KEY, state, env.sample_action(KEY))


def test_main(main, tmp_path):
    ppo = main.PPOSettings(total_timesteps=80, num_envs=2, num_steps=20, num_epochs=1)
    config = main.Config(ppo=ppo, episodes=1, output_dir=tmp_path / "trained")
    main.main(config)
    (trained,) = config.output_dir.iterdir()
    assert (trained / "episode_0_trade.png").exists()

    again = dataclasses.replace(
        config, load_agent=trained / "agent", output_dir=tmp_path / "loaded"
    )
    main.main(again)
    (loaded,) = again.output_dir.iterdir()
    before, after = (
        experiment.load_episode(run / "episode_0.json") for run in (trained, loaded)
    )
    for name in before:
        np.testing.assert_allclose(after[name], before[name], rtol=1e-5)


def test_shielded_categorical_layer_pls_renormalization_and_hard_mask():
    from jaxnasium.algorithms.core import CategoricalLayer

    space = jym.Discrete(5)
    base = CategoricalLayer(4, space, key=KEY)
    shielded = experiment.ShieldedCategoricalLayer(4, space, key=KEY)
    x = jnp.array([0.3, -0.7, 1.2, 0.5])

    # Binary mask matches stock CategoricalLayer identically
    binary = jnp.array([0, 0, 1, 1, 1], dtype=jnp.float32)
    np.testing.assert_allclose(
        shielded(x, action_mask=binary).probs,
        base(x, action_mask=binary).probs,
        atol=1e-6,
    )

    # Soft PLS weights satisfy exact renormalization: pi_+(a) = w(a) * pi(a) / Z
    weights = jnp.array([0.0, 0.2, 0.5, 1.0, 1.0], dtype=jnp.float32)
    base_probs = shielded(x, action_mask=None).probs
    expected = (weights * base_probs) / jnp.sum(weights * base_probs)
    np.testing.assert_allclose(
        shielded(x, action_mask=weights).probs, expected, atol=1e-6
    )

    # Gradients through zero-weighted actions remain finite (no NaN from log(0))
    def loss(layer):
        return -layer(x, action_mask=weights).log_prob(jnp.array(3))

    grads = eqx.filter_grad(loss)(shielded)
    assert jax.tree.all(jax.tree.map(lambda g: jnp.isfinite(g).all(), grads))


def test_main_pls_train_save_and_reload(main, tmp_path):
    with pytest.raises(ValueError, match="discrete actions"):
        main.make_env(main.Config(enforcement="pls", action_levels=None))

    ppo = main.PPOSettings(total_timesteps=80, num_envs=2, num_steps=20, num_epochs=1)
    config = main.Config(
        scenario="basic_club",
        enforcement="pls",
        pls_strength=0.8,
        pls_mode="graded",
        ppo=ppo,
        episodes=1,
        output_dir=tmp_path / "trained_pls",
    )
    main.main(config)
    (trained,) = config.output_dir.iterdir()
    assert (trained / "agent").exists()

    reloaded = dataclasses.replace(
        config, load_agent=trained / "agent", output_dir=tmp_path / "loaded_pls"
    )
    main.main(reloaded)
    (loaded,) = reloaded.output_dir.iterdir()
    before, after = (
        experiment.load_episode(run / "episode_0.json") for run in (trained, loaded)
    )
    for name in before:
        np.testing.assert_allclose(after[name], before[name], rtol=1e-5)

