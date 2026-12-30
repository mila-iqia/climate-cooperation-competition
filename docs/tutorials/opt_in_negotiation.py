"""Tutorial companion script: 3-step Opt-In Bilateral Negotiation wrapper for RICE-N.

Run directly with:
    uv run python docs/tutorials/opt_in_negotiation.py
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxnasium as jym
import numpy as np
from jaxnasium.algorithms import PPO

from rice_n import Rice, load_params, wrappers
from rice_n._base import Action
from rice_n.experiment import play, simulate, world_steps

CLIMATE, OPT_IN, PROPOSE, EVALUATE = 0, 1, 2, 3


class OptInNegotiation(wrappers.RiceWrapper):
    """Bilateral negotiation with an explicit opt-in stage before every climate step.

    Stage cycle (4 environment steps per climate-economy step):
    1. OPT_IN:   Each region decides whether to join this round's negotiations (0 or 1).
    2. PROPOSE:  Opted-in regions propose mitigation promises and asks to other opted-in regions.
    3. EVALUATE: Opted-in regions accept or reject the proposals they received.
    4. CLIMATE:  The world advances; each region mitigates at least its agreed floor.
    """

    enforce_mitigation_mask: bool = eqx.field(static=True, default=True)

    @property
    def episode_length(self) -> int:
        return 4 * self._env.episode_length

    def actions(self):
        n = self.num_regions
        return {
            **self._env.actions(),
            "opt_in": Action(num_choices=2),
            "proposal_ask": Action((n,)),
            "proposal_promise": Action((n,)),
            "proposal_decisions": Action((n,), num_choices=2),
        }

    def initial_state(self, key):
        n = self.num_regions
        return {
            **self._env.initial_state(key),
            "negotiation_stage": jnp.array(OPT_IN, dtype=jnp.int32),
            "opted_in": jnp.zeros(n, dtype=bool),
            "minimum_mitigation_rate_all_regions": jnp.zeros(n),
            "promised_mitigation_rate": jnp.zeros((n, n)),
            "requested_mitigation_rate": jnp.zeros((n, n)),
            "proposal_decisions": jnp.zeros((n, n), dtype=bool),
        }

    def transition(self, key, state, decisions):
        # In continuous mode (num_action_levels=None), masks are disabled so clamp here.
        if self.num_action_levels is None:
            floor = state["minimum_mitigation_rate_all_regions"]
            rate = jnp.maximum(decisions["mitigation_rate"], floor)
            decisions = {**decisions, "mitigation_rate": rate}

        stage = state["negotiation_stage"]
        new_state = jax.lax.switch(
            stage,
            [
                lambda: self._env.transition(key, state, decisions),
                lambda: self.opt_in(state, decisions),
                lambda: self.propose(state, decisions),
                lambda: self.evaluate(state, decisions),
            ],
        )
        return {**new_state, "negotiation_stage": (stage + 1) % 4}

    def opt_in(self, state, decisions):
        return {
            **state,
            "opted_in": decisions["opt_in"].astype(bool),
        }

    def _active_pairs(self, state):
        """[proposer, receiver] pairs where both distinct regions opted in."""
        n = self.num_regions
        opted = state["opted_in"]
        return (~jnp.eye(n, dtype=bool)) & opted[:, None] & opted[None, :]

    def propose(self, state, decisions):
        active = self._active_pairs(state)
        return {
            **state,
            "promised_mitigation_rate": jnp.where(
                active, decisions["proposal_promise"], 0.0
            ),
            "requested_mitigation_rate": jnp.where(
                active, decisions["proposal_ask"], 0.0
            ),
        }

    def evaluate(self, state, decisions):
        # [proposer, receiver]: receiver j decides on proposal from proposer i -> transpose
        active = self._active_pairs(state)
        accepted = decisions["proposal_decisions"].T.astype(bool) & active
        by_proposer = state["promised_mitigation_rate"] * accepted
        by_receiver = state["requested_mitigation_rate"] * accepted
        return {
            **state,
            "proposal_decisions": accepted,
            "minimum_mitigation_rate_all_regions": jnp.max(
                jnp.maximum(by_proposer, by_receiver.T), axis=1
            ),
        }

    def rewards(self, state, prev_state):
        advanced = prev_state["negotiation_stage"] == CLIMATE
        return jnp.where(advanced, self._env.rewards(state, prev_state), 0.0)

    def features(self, state):
        n = self.num_regions
        both_sides = {
            name: jnp.concatenate([state[name], state[name].T], axis=1)
            for name in (
                "promised_mitigation_rate",
                "requested_mitigation_rate",
                "proposal_decisions",
            )
        }
        return {
            **self._env.features(state),
            **both_sides,
            "negotiation_stage": jnp.full((n, 1), state["negotiation_stage"]),
            "opted_in": jnp.tile(state["opted_in"].reshape(1, n), (n, 1)),
            "minimum_mitigation_rate_all_regions": state[
                "minimum_mitigation_rate_all_regions"
            ][:, None],
        }

    def mitigation_floor(self, state):
        return jnp.maximum(
            self._env.mitigation_floor(state),
            state["minimum_mitigation_rate_all_regions"],
        )

    def action_masks(self, state):
        n, num_levels = self.num_regions, self.num_action_levels
        masks = self._env.action_masks(state)
        levels = jnp.arange(num_levels)

        mitigation = masks["mitigation_rate"]
        if self.enforce_mitigation_mask:
            mitigation = mitigation & self.levels_from(
                state["minimum_mitigation_rate_all_regions"]
            )

        active = self._active_pairs(state)
        proposal_mask = active[:, :, None] | (levels == 0)
        decision_mask = active[:, :, None] | (jnp.arange(2) == 0)

        return {
            **masks,
            "mitigation_rate": mitigation,
            "opt_in": jnp.ones((n, 2), dtype=bool),
            "proposal_ask": proposal_mask,
            "proposal_promise": proposal_mask,
            "proposal_decisions": decision_mask,
        }


def make_tutorial_env(num_regions: int = 3):
    """Build the full wrapper stack around Rice."""
    env = Rice(load_params(num_regions))
    env = OptInNegotiation(env)
    env = wrappers.ActionWindow(env, size=1)
    env = wrappers.DiffReward(env)
    return env


def main():
    # 1. Deterministic rollout with simulate()
    env = make_tutorial_env(num_regions=3)
    episode = simulate(
        env,
        {
            "savings_rate": 0.25,
            "mitigation_rate": 0.2,
            "opt_in": np.array([1, 1, 0]),  # regions 0 and 1 opt in; region 2 sits out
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
    print(f"Total env steps: {len(episode['current_timestep'])} (world steps: {len(world['current_timestep'])})")
    print("Agreed mitigation floors (step 1):", world["minimum_mitigation_rate_all_regions"][0])
    print("Final global temperature (°C):", round(float(world["global_temperature"][-1, 0]), 2))

    # 2. Short PPO training smoke run
    train_env = jym.LogWrapper(jym.StackActionSpaceWrapper(make_tutorial_env(num_regions=3)))
    ppo = PPO(total_timesteps=20_000, num_envs=4, num_steps=40)
    train_key, play_key = jax.random.split(jax.random.PRNGKey(0))
    agent, _ = jym.precompile(ppo.train, train_key, train_env)()

    trained_episode = play(train_env, agent, play_key)
    trained_world = world_steps(trained_episode)
    print("Trained episode mean opt-in rate per region:", trained_episode["opted_in"].mean(axis=0).round(2))
    print("Trained episode mean mitigation per region:", trained_world["mitigation_rates_all_regions"].mean(axis=0).round(2))


if __name__ == "__main__":
    main()
