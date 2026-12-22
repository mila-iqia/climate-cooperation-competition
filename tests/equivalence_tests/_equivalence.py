"""Shared machinery for the rice_jax -> rice_n equivalence tests.

Everything in this folder is temporary: it exists to show that `rice_n` reproduces
`rice_jax` (as on the `Refactor` branch) and is deleted together with `refactored_out/rice_jax/`.

The flow:
  1. `generate_goldens.py` runs each case in `CASES` with **rice_jax** and writes the full
     trajectory (actions, states, observations, action masks, rewards, done flags) to
     `goldens/<case>.npz`.
  2. `test_equivalence.py` replays the recorded actions with **rice_n** (or rice_jax, as a
     self-check) and compares every recorded quantity step by step.

An implementation is plugged in through an *adapter* (`make_adapter`). Adapters translate
the rice_jax-style case description into an env of that implementation and translate its
states / observations back into rice_jax names, so `rice_n` itself never needs any
compatibility code.

Nothing is jitted. Then every operation runs by itself, in the order of the source, so
equal formulas give equal bits and the comparison can be exact. Under jit XLA fuses and
reorders differently in every program, which moves results by a few ulps.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

# CPU only: goldens are device-specific (GPU results differ in the last bits) and the
# laptop GPU is often busy. This only works if jax has not been imported yet, so
# conftest.py and generate_goldens.py set it first; this is a fallback.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import _mrio
import numpy as np

GOLDEN_DIR = Path(__file__).parent / "goldens"

# --------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Case:
    """One recorded episode.

    `scenario` is the rice_jax class; `env_kwargs` are its field names. Adapters translate
    both.
    `policy` is "random" (uniform over the actions allowed by the action mask) or
    "fixed" (a deterministic schedule, see `fixed_action`; ignores the mask).
    `num_steps` cuts the episode short (None: until truncated/terminated).
    """

    name: str
    num_regions: int
    env_kwargs: dict = dataclasses.field(default_factory=dict)
    policy: str = "random"
    seed: int = 0
    num_steps: int | None = None
    scenario: str = "Rice"


CASES: list[Case] = [
    # Base model, default settings
    Case("base_3_random", 3),
    Case("base_7_random", 7),
    Case("base_20_random", 20),
    Case("base_3_fixed", 3, policy="fixed"),
    Case("base_20_fixed", 20, policy="fixed"),
    # No trade
    Case("notrade_3_random", 3, {"disable_trading": True}),
    Case("notrade_7_fixed", 7, {"disable_trading": True}, policy="fixed"),
    # Climate model variants
    # FaIR: the alpha root finder breaks down in the last steps on this branch (depending
    # on the trajectory it raises "root is not contained in [lower, upper]" or the
    # temperature becomes NaN), see PENDING_FOR_REFACTOR.md A5. Only the first 18 steps are kept.
    Case("fair_3_random", 3, {"carbon_model": "FaIR", "temperature_calibration": "FaIR"}, num_steps=18),
    Case("fair_3_fixed", 3, {"carbon_model": "FaIR", "temperature_calibration": "FaIR"}, policy="fixed", num_steps=18),
    Case("dfair_7_random", 7, {"carbon_model": "DFaIR", "temperature_calibration": "DFaIR"}),
    Case("dfair_3_fixed", 3, {"carbon_model": "DFaIR", "temperature_calibration": "DFaIR"}, policy="fixed"),
    Case("ar5_3_random", 3, {"carbon_model": "AR5"}),
    Case("dmg_updated_3_random", 3, {"dmg_function": "updated"}),
    # Rewards and trade-welfare switches
    Case("level_reward_3_random", 3, {"diff_reward_mode": False}),
    Case("no_welfloss_3_random", 3, {"apply_welfloss": False}),
    Case("no_welfgain_3_fixed", 3, {"apply_welfgain": False}, policy="fixed"),
    # Action interface
    Case("window_3_random", 3, {"action_window_size": 1}),
    Case("levels20_3_random", 3, {"num_discrete_action_levels": 20}),
    Case(
        "workshop_7_random",
        7,
        {"action_window_size": 1, "preference_for_domestic": 0.9},
    ),
    # Scenarios (subclasses in rice_jax, wrappers in rice_n)
    Case("club_3_random", 3, scenario="BasicClub"),
    Case("club_20_random", 20, {"action_window_size": 1}, scenario="BasicClub"),
    Case("max_export_3_random", 3, scenario="MaxExport"),
    Case("max_export_7_random", 7, {"action_window_size": 1}, scenario="MaxExport"),
    Case("max_export_fixed_savings_3_random", 3, scenario="MaxExportFixedSavings"),
    # NOTE: Negotiation and BasicClubTariffAmbition are not covered: rice_n deliberately does
    # something else (tests/test_rice_n.py tests them).
    # NOTE: OptimalMitigation is not covered: it does nothing in rice_jax
    # (PENDING_FOR_REFACTOR.md D2).
    # NOTE: relative_reward_mode=True is not covered: it crashes at construction in
    # rice_jax (PENDING_FOR_REFACTOR.md D1).
]

if _mrio.TABLES.exists():
    CASES += [
        Case(f"mrio_{name}", 9, kwargs, seed=seed, scenario=scenario)
        for name, (scenario, kwargs, seed) in _mrio.SPECS.items()
    ]

CASES_BY_NAME = {c.name: c for c in CASES}
assert len(CASES_BY_NAME) == len(CASES), "duplicate case names"


def golden_path(case: Case) -> Path:
    return GOLDEN_DIR / f"{case.name}.npz"


# --------------------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class Adapter:
    """A uniform view on one implementation, in rice_jax terms.

    - `reset() -> (obs, state)` and `step(state, actions) -> (obs, rewards, terminated,
      truncated, state)` use the implementation's own objects; `actions` are rice_jax-style
      `{agent: {action_name: int array}}`.
    - `state_dict(state)` -> `{rice_jax_state_key: array}` (keys the implementation does not
      have may be left out; the tests report them as missing).
    - `obs_dict(obs)` -> `{agent: (flat observation vector, {action_name: mask})}`.
    - `rewards` from `step` are `{agent: scalar}`.
    """

    reset: Callable[[], tuple[Any, Any]]
    step: Callable[[Any, dict], tuple[Any, dict, Any, Any, Any]]
    state_dict: Callable[[Any], dict[str, np.ndarray]]
    obs_dict: Callable[[Any], dict[str, tuple[np.ndarray, dict[str, np.ndarray]]]]


class AdapterNotAvailable(Exception):
    """The implementation (or its adapter) does not support this case yet."""


def make_adapter(impl: str, case: Case) -> Adapter:
    if impl == "rice_jax":
        return _rice_jax_adapter(case)
    if impl == "rice_n":
        return _rice_n_adapter(case)
    raise ValueError(f"unknown implementation {impl!r}")


def _jym_obs_dict(obs) -> dict:
    """jaxnasium `{agent: AgentObservation(observation, action_mask)}` -> plain numpy."""
    return {
        agent: (
            np.asarray(o.observation),
            {k: np.asarray(m) for k, m in o.action_mask.items()},
        )
        for agent, o in obs.items()
    }


def _rice_jax_adapter(case: Case) -> Adapter:
    try:
        from rice_jax.core import scenarios
        from rice_jax.utils import load_region_yamls
    except ImportError as e:
        raise AdapterNotAvailable(f"rice_jax not importable: {e}") from e

    if case.name.startswith("mrio_"):
        env = _mrio.build_rice_jax(case)
    else:
        env = getattr(scenarios, case.scenario)(
            region_params=load_region_yamls(case.num_regions),
            num_regions=case.num_regions,
            **case.env_kwargs,
        )
    key = jax.random.PRNGKey(case.seed)  # Rice is deterministic; the key is unused

    def reset():
        # The reset state holds numpy float64 arrays, which jit would convert
        obs, state = env.reset_env(key)
        return obs, jax.tree.map(jnp.asarray, state)

    def step(state, actions):
        (obs, rewards, terminated, truncated, _info), state = env.step_env(key, state, actions)
        return obs, rewards, terminated, truncated, state

    def state_dict(state):
        return {k: np.asarray(v) for k, v in state.items()}

    return Adapter(reset, step, state_dict, _jym_obs_dict)


def _build_rice_n(case: Case):
    """The rice_n env for `case.env_kwargs` (field names of the rice_jax `Rice`)."""
    from rice_n import Rice, components, load_params, wrappers

    kwargs = dict(case.env_kwargs)
    carbon = {
        "base": components.DiceCarbon,
        "FaIR": components.FairCarbon,
        "DFaIR": components.DFairCarbon,
        "AR5": components.AR5Carbon,
    }[kwargs.pop("carbon_model", "base")]
    temperature = {
        "base": components.DiceTemperature,
        "FaIR": components.FairTemperature,
        "DFaIR": components.DFairTemperature,
    }[kwargs.pop("temperature_calibration", "base")]
    damage_fn = {
        "base": components.dice_damages,
        "updated": components.quadratic_damages,
    }[kwargs.pop("dmg_function", "base")]
    env = Rice(
        load_params(case.num_regions),
        damage_fn=damage_fn,
        carbon=carbon(),
        temperature=temperature(),
        consumption_fn=components.ArmingtonConsumption(
            preference_for_domestic=kwargs.pop("preference_for_domestic", 0.5)
        ),
        trade=components.BidLimitTrade(
            apply_welfloss=kwargs.pop("apply_welfloss", True),
            apply_welfgain=kwargs.pop("apply_welfgain", True),
        ),
        num_action_levels=kwargs.pop("num_discrete_action_levels", 10),
    )
    if kwargs.pop("disable_trading", False):
        # rice_jax keeps the trade actions in the action space
        no_trade = {"import_bid": 0.0, "import_tariff": 0.0, "export_limit": 0.0}
        env = wrappers.FixedActions(env, no_trade, keep_in_action_space=True)
    scenario = case.scenario.removesuffix("FixedSavings")
    if case.scenario.endswith("FixedSavings"):
        env = wrappers.FixedActions(env, {"savings_rate": 0.2}, keep_in_action_space=True)
    if window := kwargs.pop("action_window_size", 0):
        env = wrappers.ActionWindow(env, window)
    if scenario == "BasicClub":
        levels = kwargs.pop("club_mitigation_rate", 8)
        env = wrappers.BasicClub(
            env,
            mitigation_rate=levels / env.num_action_levels,
            free_trade_among_members=False,  # does nothing in rice_jax
        )
    if scenario == "MaxExport":
        env = wrappers.MaxExport(env)
    if kwargs.pop("diff_reward_mode", True):
        env = wrappers.DiffReward(env)
    if kwargs:
        raise AdapterNotAvailable(f"not translated to rice_n: {sorted(kwargs)}")
    return env


def _rice_jax_observation(env, state: dict, observation: np.ndarray) -> np.ndarray:
    """Adds the entries that regions only observe in rice_jax, because they never change."""
    parts, start = {}, 0
    features = env.features(state)
    for name in sorted(features):
        size = features[name].shape[1]
        parts[name] = observation[start : start + size]
        start += size
    assert start == len(observation)
    parts["capital_depreciation_all_regions"] = np.zeros(1)
    for name, value in state.items():
        if name.startswith("global_"):
            value = np.ravel(value)
            seen = parts.get(name, value[:0])
            parts[name] = np.concatenate([seen, value[len(seen) :]])
    return np.concatenate([parts[name] for name in sorted(parts)]).astype(np.float32)


def _rice_n_adapter(case: Case) -> Adapter:
    is_mrio = case.name.startswith("mrio_")
    env = _mrio.build_rice_n(case) if is_mrio else _build_rice_n(case)
    key = jax.random.PRNGKey(case.seed)

    # Entries that rice_jax always has: never updated by its base model, and
    # those of the negotiation (constant when it is off)
    n = case.num_regions
    constant = {
        "capital_depreciation_all_regions": np.zeros(n),
        "import_tariffs": np.zeros((n, n)),
        "normalized_import_bids_all_regions": np.zeros((n, n)),
        "negotiation_stage": np.array(0),
        "minimum_mitigation_rate_all_regions": np.zeros(n),
        "promised_mitigation_rate": np.zeros((n, n)),
        "requested_mitigation_rate": np.zeros((n, n)),
        "proposal_decisions": np.zeros((n, n), dtype=bool),
    }

    def reset():
        return env.reset_env(key)

    def step(state, actions):
        timestep, state = env.step_env(key, state, actions)
        obs, rewards, terminated, truncated, _info = timestep
        return obs, rewards, terminated, truncated, state

    def state_dict(state):
        extra = _mrio.rice_jax_state(env, state) if is_mrio else {}
        return constant | extra | {k: np.asarray(v) for k, v in state.items()}

    def reset_with_state():
        obs, state = reset()
        return (obs, state), state

    def step_with_state(state, actions):
        obs, *rest, state = step(state, actions)
        return (obs, state), *rest, state

    def obs_dict(obs_and_state):
        obs, state = obs_and_state
        to_rice_jax = _mrio.rice_jax_observation if is_mrio else _rice_jax_observation
        return {
            agent: (to_rice_jax(env, state, vector), masks)
            for agent, (vector, masks) in _jym_obs_dict(obs).items()
        }

    return Adapter(reset_with_state, step_with_state, state_dict, obs_dict)


# --------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------


def fixed_action(t: int, agent_idx: int, name: str, mask: np.ndarray) -> np.ndarray:
    """Deterministic action schedule, independent of the state and the mask.

    Exercises every channel: savings 30%, mitigation ramping from 0 to the top level over
    the episode, export limit 30%, import bids of 20% to every other region, and a 20%
    tariff on the next region. Levels scale with the number of action levels.
    """
    levels = mask.shape[-1]
    shape = mask.shape[:-1]
    if name == "savings_rate":
        value = round(0.3 * levels)
    elif name == "mitigation_rate":
        value = min(t // 2, levels - 1)
    elif name == "export_limit":
        value = round(0.3 * levels)
    elif name == "import_bid":
        value = np.full(shape, round(0.2 * levels))
        value[agent_idx] = 0
    elif name == "import_tariff":
        value = np.zeros(shape, int)
        num_regions = shape[0]
        value[(agent_idx + 1) % num_regions] = round(0.2 * levels)
    else:
        value = np.zeros(shape, int)
    return np.broadcast_to(np.asarray(value, np.int32), shape).copy()


def random_action(rng: np.random.Generator, mask: np.ndarray) -> np.ndarray:
    """Uniform over the allowed levels (last axis of `mask`); all levels if none allowed."""
    mask = np.asarray(mask, bool)
    mask = np.where(mask.any(axis=-1, keepdims=True), mask, True)
    scores = np.where(mask, rng.random(mask.shape), -1.0)
    return scores.argmax(axis=-1).astype(np.int32)


# --------------------------------------------------------------------------------------
# Rollout
# --------------------------------------------------------------------------------------


def _record_obs(record: dict, obs: dict) -> None:
    for agent, (vec, masks) in obs.items():
        record.setdefault(f"obs/{agent}", []).append(vec)
        for name, m in masks.items():
            record.setdefault(f"mask/{agent}/{name}", []).append(m)


def _eager_switch(index, branches):
    """`jax.lax.switch`, op by op: the real one compiles its branches, also outside jit.

    Runs all branches in order, as tracing does. That matters: in rice_jax they change the
    same dict in place.
    """
    # tree.map copies: a later branch may change the dict that an earlier one returned
    results = [jax.tree.map(jnp.asarray, branch()) for branch in branches]
    return results[int(index)]


@mock.patch.object(jax.lax, "switch", _eager_switch)
def rollout(adapter: Adapter, case: Case, actions: dict[str, np.ndarray] | None = None):
    """Run one episode and return `{flat_key: array stacked over time}`.

    Keys: `state/<k>` and `obs/<agent>`, `mask/<agent>/<action>` (T + 1 entries, the
    first after reset); `action/<agent>/<name>`, `reward/<agent>`, `terminated`,
    `truncated` (T entries).

    With `actions=None` the actions are generated by `case.policy` (used to make the
    goldens); otherwise the recorded `action/...` arrays are replayed. The episode ends
    at the first `truncated`/`terminated`, after `case.num_steps`, or (when replaying)
    after the recorded number of steps.
    """
    rng = np.random.default_rng(case.seed)
    record: dict[str, list] = {}

    obs, state = adapter.reset()
    for k, v in adapter.state_dict(state).items():
        record.setdefault(f"state/{k}", []).append(v)
    obs = adapter.obs_dict(obs)
    _record_obs(record, obs)

    agents = list(obs)
    num_steps = case.num_steps if actions is None else len(actions["terminated"])
    t = 0
    while True:
        step_actions = {}
        for i, agent in enumerate(agents):
            step_actions[agent] = {}
            for name, mask in obs[agent][1].items():
                if actions is not None:
                    a = actions[f"action/{agent}/{name}"][t]
                elif case.policy == "fixed":
                    a = fixed_action(t, i, name, mask)
                elif case.policy == "random":
                    a = random_action(rng, mask)
                else:
                    raise ValueError(case.policy)
                step_actions[agent][name] = np.asarray(a, np.int32)
                record.setdefault(f"action/{agent}/{name}", []).append(step_actions[agent][name])

        obs, rewards, terminated, truncated, state = adapter.step(
            state, jax.tree.map(jnp.asarray, step_actions)
        )
        obs = adapter.obs_dict(obs)
        _record_obs(record, obs)
        for k, v in adapter.state_dict(state).items():
            record.setdefault(f"state/{k}", []).append(v)
        for agent in agents:
            record.setdefault(f"reward/{agent}", []).append(np.asarray(rewards[agent]))
        record.setdefault("terminated", []).append(np.asarray(terminated))
        record.setdefault("truncated", []).append(np.asarray(truncated))

        t += 1
        if num_steps is not None and t >= num_steps:
            break
        if actions is None and (bool(terminated) or bool(truncated)):
            break
        if t > 10_000:
            raise RuntimeError("episode does not end")

    return {k: np.stack(v) for k, v in record.items()}


# --------------------------------------------------------------------------------------
# Golden IO
# --------------------------------------------------------------------------------------


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True
        ).strip()
    except Exception:
        return "unknown"


def save_golden(case: Case, record: dict[str, np.ndarray]) -> Path:
    meta = {
        "case": dataclasses.asdict(case),
        "jax": jax.__version__,
        "numpy": np.__version__,
        "backend": jax.default_backend(),
        "git_commit": _git_commit(),
    }
    GOLDEN_DIR.mkdir(exist_ok=True)
    path = golden_path(case)
    np.savez_compressed(path, __meta__=np.array(json.dumps(meta)), **record)
    return path


def load_golden(case: Case) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(golden_path(case), allow_pickle=False) as data:
        record = {k: data[k] for k in data.files if k != "__meta__"}
        meta = json.loads(str(data["__meta__"]))
    return record, meta


def recorded_actions(record: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v for k, v in record.items() if k.startswith("action/") or k == "terminated"}
