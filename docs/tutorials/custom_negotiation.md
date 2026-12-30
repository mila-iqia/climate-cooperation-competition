# Tutorial: Extending RICE-N with Custom Negotiation Protocols

This tutorial walks you through extending RICE-N (`src/rice_n/`) by implementing a new negotiation protocol as a `RiceWrapper`.

By the end, you will understand how the wrapper architecture works and have a working **3-step Opt-In Bilateral Negotiation** protocol (`OptInNegotiation`) that you can simulate, test, and train with PPO.

The complete runnable code lives in [opt_in_negotiation.py](./opt_in_negotiation.py), and an interactive step-by-step notebook version is available in [custom_negotiation.ipynb](./custom_negotiation.ipynb). You can run the script right away with:

```bash
uv run python docs/tutorials/opt_in_negotiation.py
```

---

## 1. How RICE-N Is Structured

RICE-N separates the **climate-economy equations** from the **interaction rules**:

```
Rice (src/rice_n/rice.py)
  ├── components/   Swap equations: climate, damages, utility, abatement, trade
  └── wrappers/     Layer rules around the model: negotiation, clubs, action limits, rewards
```

- **Use a `component`** when you want to change *how the world works* (a new damage curve, carbon cycle, or trade model).
- **Use a `RiceWrapper`** when you want to change *what agents can do, when they act, what they observe, or how they are rewarded*.

All environments and wrappers inherit from `RiceBase` (`src/rice_n/_base.py`), which keeps every region stacked on axis `0` and stores everything in one flat `state: dict[str, Array]`. A `RiceWrapper` (`src/rice_n/wrappers/_base.py`) forwards every method to `self._env`, so you only override the hooks your protocol needs:

| Method / Property | Purpose |
|---|---|
| `episode_length` | Total environment steps per episode |
| `actions()` | Extra actions each region chooses (`dict[str, Action]`) |
| `initial_state(key)` | Extra entries added to the flat `state` dict |
| `transition(key, state, decisions)` | How `state` advances on each step |
| `rewards(state, prev_state)` | Per-region reward `[num_regions]` |
| `features(state)` | Extra observations per region (`{name: [num_regions, size]}`) |
| `mitigation_floor(state)` | Minimum mitigation commitment per region `[num_regions]` |
| `action_masks(state)` | Allowed discrete levels per action (`{name: [num_regions, *shape, levels]}`) |

---

## 2. How Built-In Bilateral `Negotiation` Works

Before writing our own protocol, look at the standard 2-step bilateral negotiation in `src/rice_n/wrappers/negotiation.py`.

Every 5-year climate step is split into **3 environment steps**:

```
PROPOSE (1) ──▶ EVALUATE (2) ──▶ CLIMATE (0) ──▶ PROPOSE (1) ──▶ ...
```

1. **PROPOSE**: Each region outputs `proposal_promise` and `proposal_ask` (both shape `(n,)` — one rate per partner).
2. **EVALUATE**: Each region outputs `proposal_decisions` (shape `(n,)`, binary accept/reject). Accepted pairs set each region's `minimum_mitigation_rate_all_regions`.
3. **CLIMATE**: `self._env.transition(key, state, decisions)` runs the actual 5-year RICE step, with `mitigation_rate` constrained to at least the agreed floor.

Key patterns used in `Negotiation`:
- **Fixed action space**: Regions always output *all* actions at every step; actions that do not belong to the current stage are ignored.
- **JAX-compatible stage dispatch**: `jax.lax.switch(stage, [...])` selects the branch inside `jax.jit` (a Python `if state["negotiation_stage"] == ...` would fail under JIT tracing).
- **Zero reward during negotiation**: `rewards()` returns `0.0` on negotiation steps and delegates to `self._env.rewards()` only on the `CLIMATE` step.

---

## 3. Designing Our Protocol: Opt-In Bilateral Negotiation

Let's extend bilateral negotiation with a simple new stage: **before proposing, regions decide whether to opt into negotiations at all**.

Our 4-step cycle per climate step becomes:

```
OPT_IN (1) ──▶ PROPOSE (2) ──▶ EVALUATE (3) ──▶ CLIMATE (0) ──▶ OPT_IN (1) ──▶ ...
```

Rules:
1. **OPT_IN**: Each region chooses `opt_in ∈ {0, 1}` (0 = sit out, 1 = participate).
2. **PROPOSE**: Regions propose `(proposal_promise, proposal_ask)` to each partner. Proposals are only active between pairs where **both** distinct regions opted in.
3. **EVALUATE**: Regions accept or reject proposals (`proposal_decisions ∈ {0, 1}`). Only accepted proposals between two opted-in regions raise `minimum_mitigation_rate_all_regions`.
4. **CLIMATE**: The inner `Rice` environment advances by 5 years, enforcing each region's agreed mitigation floor.

---

## 4. Step-by-Step Implementation

### Step 1: Subclass `RiceWrapper` and declare stages

`RiceWrapper` is an Equinox module (`eqx.Module`), so configuration flags use `eqx.field(static=True, ...)`.

```python
import equinox as eqx
import jax
import jax.numpy as jnp

from rice_n import wrappers
from rice_n._base import Action

CLIMATE, OPT_IN, PROPOSE, EVALUATE = 0, 1, 2, 3


class OptInNegotiation(wrappers.RiceWrapper):
    enforce_mitigation_mask: bool = eqx.field(static=True, default=True)

    @property
    def episode_length(self) -> int:
        # 3 negotiation steps + 1 climate step = 4 env steps per world step
        return 4 * self._env.episode_length
```

### Step 2: Add actions with `actions()`

Each entry in `actions()` is an `Action(shape, num_choices)`:
- `num_choices=None` (default): a rate in `[0, 1]` (discretized into `num_action_levels` levels, or continuous if `num_action_levels=None`).
- `num_choices=k`: a discrete choice in `{0, ..., k - 1}` (not scaled by `num_action_levels`).

```python
    def actions(self):
        n = self.num_regions
        return {
            **self._env.actions(),
            "opt_in": Action(num_choices=2),          # scalar: 0 or 1
            "proposal_ask": Action((n,)),             # one rate per partner
            "proposal_promise": Action((n,)),         # one rate per partner
            "proposal_decisions": Action((n,), num_choices=2),  # accept/reject per partner
        }
```

### Step 3: Initialize protocol state in `initial_state(key)`

Extend the wrapped environment's state dict with our new keys. Note that `RiceBase.advance` preserves each key's initial `dtype` on every step, so set `dtype=jnp.int32` / `dtype=bool` explicitly here.

```python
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
```

### Step 4: Implement stage transitions with `jax.lax.switch`

In `transition(key, state, decisions)`, every value in `decisions` has shape `[num_regions, *action.shape]`.

```python
    def transition(self, key, state, decisions):
        # When num_action_levels is None (continuous mode), action masks are off,
        # so enforce the agreed mitigation floor directly on decisions.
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
        return {**state, "opted_in": decisions["opt_in"].astype(bool)}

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
        # decisions["proposal_decisions"][j, i] is receiver j's answer to proposer i.
        # Transpose so index [i, j] is [proposer, receiver].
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
```

### Step 5: Zero out rewards on negotiation steps

Only the `CLIMATE` step advances the economy and produces welfare rewards:

```python
    def rewards(self, state, prev_state):
        advanced = prev_state["negotiation_stage"] == CLIMATE
        return jnp.where(advanced, self._env.rewards(state, prev_state), 0.0)
```

### Step 6: Expose protocol state to agents in `features(state)`

Every entry in `features(state)` must have shape `[num_regions, size]`. Regions need to see the current `negotiation_stage`, who `opted_in`, proposals sent and received, and their current `minimum_mitigation_rate_all_regions`:

```python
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
```

### Step 7: Enforce commitments via `mitigation_floor` and `action_masks`

In discrete mode (`num_action_levels=10`), `action_masks(state)` restricts which levels each region can pick. We also override `mitigation_floor(state)` so downstream wrappers (such as `PLSShield`) know about our negotiated commitments.

```python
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

        # For inactive pairs (self or anyone who opted out), allow only level 0 / reject.
        # Every mask row must keep at least one True entry to avoid NaN in sampling.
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
```

---

## 5. Composing Wrappers (Order Matters)

Wrappers compose from the inside out:

```python
from rice_n import Rice, load_params, wrappers

env = Rice(load_params(3))
env = OptInNegotiation(env)                 # 1. Negotiation protocol
env = wrappers.ActionWindow(env, size=1)    # 2. Smoothness window (wraps negotiation!)
env = wrappers.DiffReward(env)              # 3. Reward shaping
```

Why this order?
- **`ActionWindow` goes outside `OptInNegotiation`**: if an agreed mitigation floor is more than `size` levels above a region's previous mitigation, `ActionWindow` detects the empty intersection and forces the region to step upward toward the floor instead of producing an all-False mask.
- **`DiffReward` goes outside `OptInNegotiation`**: on negotiation steps `utility_times_welfloss_all_regions` does not change, so `DiffReward` naturally yields `0.0` on negotiation steps and the welfare delta on `CLIMATE` steps.
- **Jaxnasium wrappers go on the very outside** (around all `RiceWrapper`s) right before training:
  ```python
  import jaxnasium as jym

  train_env = jym.StackActionSpaceWrapper(env)
  train_env = jym.LogWrapper(train_env)
  ```

---

## 6. Testing Your Protocol Before Training

Always verify your protocol with deterministic rollouts before spending compute on RL training.

### Quick simulation with `simulate()` and `world_steps()`

`simulate(env, decisions)` runs a full episode with fixed decisions, and `world_steps(episode)` strips out the negotiation sub-steps so you can inspect or plot the 20 climate-economy steps cleanly:

```python
import numpy as np
from rice_n.experiment import simulate, world_steps

episode = simulate(
    env,
    {
        "savings_rate": 0.25,
        "mitigation_rate": 0.2,
        "opt_in": np.array([1, 1, 0]),  # regions 0 and 1 join; region 2 sits out
        "proposal_promise": np.array([[0.0, 0.4, 0.5], [0.3, 0.0, 0.5], [0.5, 0.5, 0.0]]),
        "proposal_ask": np.array([[0.0, 0.6, 0.5], [0.2, 0.0, 0.5], [0.5, 0.5, 0.0]]),
        "proposal_decisions": np.ones((3, 3), dtype=int),
    },
)
world = world_steps(episode)
print(world["minimum_mitigation_rate_all_regions"][0])  # [0.4, 0.6, 0.0]
```

Notice that region 2's floor is `0.0` even though `proposal_decisions` was all ones — because region 2 opted out!

### Sanity checks to always write in `pytest`

See `tests/test_tutorial_negotiation.py` for the full test suite covering:
1. **Opt-out null case**: when all regions set `opt_in = 0`, all agreed floors stay `0.0`.
2. **Partial opt-in**: deals between opted-in regions bind; deals involving an opted-out region are ignored.
3. **Discrete and continuous modes**: both `num_action_levels=10` (via `action_masks`) and `num_action_levels=None` (via `transition` clamping) enforce the floor.
4. **Reward timing**: rewards are `0.0` on `OPT_IN`, `PROPOSE`, and `EVALUATE`, and non-zero only on `CLIMATE`.
5. **Space consistency**: `env.observation_space` and `env.action_space` match `env.reset(key)` shapes and keys.

Run the tests with:

```bash
uv run pytest tests/test_tutorial_negotiation.py
```

---

## 7. Training with PPO and Wiring into `main.py`

Once your wrapper passes unit tests, training with jaxnasium's `PPO` works without any changes to the algorithm:

```python
import jax
import jaxnasium as jym
from jaxnasium.algorithms import PPO
from rice_n.experiment import play, plot_episode

train_env = jym.LogWrapper(jym.StackActionSpaceWrapper(env))
ppo = PPO(total_timesteps=20_000, num_envs=4, num_steps=40)
train_key, play_key = jax.random.split(jax.random.PRNGKey(0))
agent, returns = jym.precompile(ppo.train, train_key, train_env)()

episode = play(train_env, agent, play_key)
plot_episode(episode).savefig("opt_in_episode.png")
```

To make your protocol available from the CLI (`uv run main.py --scenario opt_in_negotiation`):
1. Put `OptInNegotiation` in `src/rice_n/wrappers/negotiation.py` and re-export it in `src/rice_n/wrappers/__init__.py`.
2. Add `"opt_in_negotiation"` to `Config.scenario` and instantiate `wrappers.OptInNegotiation(env, enforce_mitigation_mask=hard_mask)` inside `make_env()` in `main.py`.

---

## 8. Common Pitfalls

- **Never use Python `if` on dynamic state inside `transition()`**: `state["negotiation_stage"]` is a traced JAX array under `jax.jit`. Use `jax.lax.switch` or `jnp.where`.
- **Mark non-array fields `static=True`**: `RiceWrapper` is an Equinox module; booleans, ints, tuples, and strings must use `eqx.field(static=True, ...)`.
- **Never return an all-`False` action mask**: Always leave at least one valid level (such as level `0` / reject) enabled, even for inactive actions or stages.
- **State dtypes are locked at `initial_state()`**: `RiceBase.advance()` casts every updated state entry back to `state[k].dtype`. Initialize integer stages with `dtype=jnp.int32` and flags with `dtype=bool`.
- **Use `world_steps(episode)` for analysis**: Multi-stage protocols multiply `episode_length` (4× here); `world_steps()` filters to only the steps where `activity_timestep` advanced.
