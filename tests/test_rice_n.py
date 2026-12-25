from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxnasium as jym
import numpy as np
import pytest

from rice_n import Rice, load_params
from rice_n.components import (
    AR5Carbon,
    DFairCarbon,
    DFairTemperature,
    DiceCarbon,
    DiceTemperature,
    FairCarbon,
    FairTemperature,
    NoTrade,
    dice_damages,
    quadratic_damages,
)
from rice_n.wrappers import (
    ActionWindow,
    BasicClub,
    BasicClubTariffAmbition,
    DiffReward,
    FixedActions,
    MaxExport,
    Negotiation,
    OptimalMitigation,
    PLSShield,
    RelativeReward,
    RiceWrapper,
    mitigation_safety_weights,
)

KEY = jax.random.PRNGKey(0)
PARAMS = load_params(3)
DECISIONS = {
    "savings_rate": jnp.full(3, 0.2),
    "mitigation_rate": jnp.full(3, 0.3),
    "export_limit": jnp.full(3, 0.3),
    "import_bid": 0.2 * (1 - jnp.eye(3)),
    "import_tariff": jnp.zeros((3, 3)),
}


def simulate(env, decisions=DECISIONS, steps=5):
    """All states of a run in which the regions stick to `decisions`."""

    def step(state, _):
        state = env.advance(KEY, state, decisions)
        return state, state

    _, state = env.reset(KEY)
    return jax.lax.scan(step, state, length=steps)[1]


def random_action(env, state, key):
    """Random, but allowed by the action masks."""
    if env.num_action_levels is None:
        return env.sample_action(key)
    masks = env.action_masks(state)
    levels = {
        name: jax.random.categorical(jax.random.fold_in(key, i), jnp.log(mask))
        for i, (name, mask) in enumerate(masks.items())
    }
    return {
        agent: {k: v[i] for k, v in levels.items()}
        for i, agent in enumerate(env.agents)
    }


def run_episode(env, seed=0):
    """Random actions through the public API (`step` auto-resets), jitted."""

    def step(state, key):
        timestep, state = env.step(key, state, random_action(env, state, key))
        return state, (timestep.reward, timestep.truncated, state)

    _, state = env.reset(KEY)
    keys = jax.random.split(jax.random.PRNGKey(seed), env.episode_length)
    return eqx.filter_jit(lambda s, k: jax.lax.scan(step, s, k))(state, keys)[1]


# --- Parameters ---


@pytest.mark.parametrize("n", [3, 7, 20])
def test_presets(n):
    params = load_params(n)
    assert params.num_regions == n
    assert params.ximport.shape == (n, n)


def test_vulnerability_nine_region_params():
    region_dir = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "rice_n"
        / "params"
        / "9_regions_vuln"
    )
    params = load_params(region_dir)
    assert params.num_regions == 9
    assert params.ximport.shape == (9, 9)


def test_params_from_directory(tmp_path):
    region = "_RICE_CONSTANT: {xK_0: %s, xM_AT_0: %s, ximport: {'1': 0.1, '2': 0.2}}"
    (tmp_path / "1.yml").write_text(region % (10, 900))
    (tmp_path / "2.yml").write_text(region % (20, 900))
    params = load_params(tmp_path)
    np.testing.assert_array_equal(params.xK_0, [10, 20])
    assert params.xM_AT_0 == 900
    assert params.xA_0.shape == (2,)

    (tmp_path / "2.yml").write_text(region % (20, 901))
    with pytest.raises(ValueError, match="xM_AT_0 is shared"):
        load_params(tmp_path)
    (tmp_path / "2.yml").write_text("_RICE_CONSTANT: {typo: 1}")
    with pytest.raises(ValueError, match="typo"):
        load_params(tmp_path)


# --- The climate-economy step ---


def test_scan_matches_eager():
    env = Rice(PARAMS)
    _, state = env.reset(KEY)
    for _ in range(5):
        state = env.advance(KEY, state, DECISIONS)
    scanned = jax.tree.map(lambda x: x[-1], simulate(env))
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, 1e-4, 1e-4), scanned, state
    )


def test_gradient_with_respect_to_params():
    @eqx.filter_grad
    def grad(params):
        return simulate(Rice(params))["utility_all_regions"].sum()

    grads = grad(PARAMS)
    assert (grads.xa_2 < 0).all()  # more damages, less utility
    assert jax.tree.all(jax.tree.map(lambda g: jnp.isfinite(g).all(), grads))


@pytest.mark.parametrize(
    ("carbon", "temperature", "expected"),
    [
        (FairCarbon(), FairTemperature(), 4.40),
        (AR5Carbon(), DiceTemperature(), 4.34),
        (DFairCarbon(), DFairTemperature(), 3.86),
    ],
)
def test_fair_family_float32_rollout_is_finite(carbon, temperature, expected):
    env = Rice(PARAMS, carbon=carbon, temperature=temperature, trade=NoTrade())
    decisions = {
        "savings_rate": jnp.full(3, 0.25, dtype=jnp.float32),
        "mitigation_rate": jnp.zeros(3, dtype=jnp.float32),
    }
    _, state = env.reset(KEY)
    for _ in range(PARAMS.xN):
        state = env.advance(KEY, state, decisions)

    temperature_2115 = state["global_temperature"][0]
    assert jnp.isfinite(temperature_2115)
    np.testing.assert_allclose(temperature_2115, expected, atol=0.12, rtol=0.0)


def test_custom_parts():
    def twice_as_bad(params, state):
        return 1 - 2 * (1 - dice_damages(params, state))

    base, custom, quadratic = (
        simulate(Rice(PARAMS, damage_fn=fn), steps=1)["damages_all_regions"]
        for fn in (dice_damages, twice_as_bad, quadratic_damages)
    )
    np.testing.assert_allclose(1 - custom, 2 * (1 - base), rtol=1e-4)
    assert (quadratic != base).all()


def test_no_trade_equals_zero_trade():
    zero = DECISIONS | {"import_bid": jnp.zeros((3, 3)), "export_limit": jnp.zeros(3)}
    without = simulate(Rice(PARAMS, trade=NoTrade()))
    for name in ("aggregate_consumption", "utility_times_welfloss_all_regions"):
        np.testing.assert_allclose(
            without[name], simulate(Rice(PARAMS), zero)[name], rtol=1e-6
        )


def test_transfers_are_consumed():
    base = simulate(Rice(PARAMS), steps=1)
    transfers = jnp.array([1.0, 0.0, 0.0])
    helped = simulate(Rice(PARAMS), DECISIONS | {"transfers": transfers}, steps=1)
    gain = (helped["aggregate_consumption"] - base["aggregate_consumption"])[0]
    assert gain[0] > 0
    np.testing.assert_array_equal(gain[1:], 0)
    np.testing.assert_array_equal(
        helped["capital_all_regions"], base["capital_all_regions"]
    )


def test_wrapper_can_change_decisions():
    class TariffFloor(RiceWrapper):
        def transition(self, key, state, decisions):
            tariff = jnp.maximum(decisions["import_tariff"], 0.1)
            return self._env.transition(
                key, state, decisions | {"import_tariff": tariff}
            )

    state = simulate(TariffFloor(Rice(PARAMS)), steps=1)
    np.testing.assert_allclose(state["import_tariffs_all_regions"][0], 0.1)


# --- Environment and wrappers ---


def full_stack(num_action_levels=10):
    env = Rice(
        PARAMS,
        carbon=DFairCarbon(),
        temperature=DFairTemperature(),
        num_action_levels=num_action_levels,
    )
    env = Negotiation(env)
    if num_action_levels:
        env = ActionWindow(env)
    return DiffReward(env)


@pytest.mark.parametrize("levels", [10, None])
def test_episode_through_public_api(levels):
    env = full_stack(levels)
    rewards, truncated, states = run_episode(env)
    assert env.episode_length == 60
    np.testing.assert_array_equal(np.flatnonzero(truncated), [59])
    assert all(jnp.isfinite(r).all() for r in rewards.values())
    assert states["activity_timestep"][-2:].tolist() == [19, 0]  # auto-reset
    assert states["negotiation_stage"][-1] == 1  # by the wrapper, not the inner env


def test_spaces_match_observations_and_actions():
    for env in (full_stack(), full_stack(None)):
        obs, _ = env.reset(KEY)
        for agent, space in env.observation_space.items():
            assert space.observation.shape == obs[agent].observation.shape
        masks = obs["region-00"].action_mask
        if env.num_action_levels:
            assert masks.keys() == env.action_space["region-00"].keys()
        else:
            assert masks is None
            assert isinstance(env.action_space["region-00"]["savings_rate"], jym.Box)


def test_two_environments_in_one_process():
    for n in (3, 3, 7):
        env = Rice(load_params(n))
        _, state = eqx.filter_jit(env.reset)(KEY)
        eqx.filter_jit(env.step)(KEY, state, env.sample_action(KEY))


def test_continuous_equals_discrete_at_the_same_rates():
    discrete, continuous = Rice(PARAMS), Rice(PARAMS, num_action_levels=None)
    levels = discrete.sample_action(KEY)
    rates = jax.tree.map(lambda x: x / 10, levels)
    states = []
    for env, action in ((discrete, levels), (continuous, rates)):
        _, state = env.reset(KEY)
        states.append(env.step(KEY, state, action)[1])
    jax.tree.map(np.testing.assert_array_equal, *states)


@pytest.mark.parametrize("levels", [10, None])
def test_negotiated_floor_binds(levels):
    env = Negotiation(Rice(PARAMS, num_action_levels=levels))
    _, state = env.reset(KEY)
    accept_all = {
        name: jnp.zeros((3, *action.shape)) for name, action in env.actions().items()
    } | {
        "proposal_ask": 0.5 * (1 - jnp.eye(3)),
        "proposal_decisions": 1 - jnp.eye(3, dtype=int),
    }
    for _ in range(2):
        state = env.advance(KEY, state, accept_all)
    np.testing.assert_allclose(state["minimum_mitigation_rate_all_regions"], 0.5)
    if levels:
        allowed = env.action_masks(state)["mitigation_rate"]
        np.testing.assert_array_equal(allowed, [np.arange(10) >= 5] * 3)
    else:
        state = env.advance(KEY, state, accept_all)
        np.testing.assert_allclose(state["mitigation_rates_all_regions"], 0.5)


def negotiate(env, proposals, answers):
    """The state after proposing and evaluating; all other decisions are 0."""
    nothing = {k: jnp.zeros((3, *a.shape)) for k, a in env.actions().items()}
    _, state = env.reset(KEY)
    state = env.advance(KEY, state, nothing | proposals)
    # What regions propose while they evaluate should not matter
    ignored = {name: jnp.full_like(value, 0.9) for name, value in proposals.items()}
    answers = {"proposal_decisions": jnp.array(answers)}
    return env.advance(KEY, state, nothing | ignored | answers)


def test_negotiation_binds_to_what_was_accepted():
    # Region 0 promises 0.2 to region 1, and asks 0.6 from it
    proposals = {
        "proposal_promise": jnp.zeros((3, 3)).at[0, 1].set(0.2),
        "proposal_ask": jnp.zeros((3, 3)).at[0, 1].set(0.6),
    }
    env = Negotiation(Rice(PARAMS))
    accepted = negotiate(env, proposals, [[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    floor = accepted["minimum_mitigation_rate_all_regions"]
    np.testing.assert_allclose(floor, [0.2, 0.6, 0.0])
    rejected = negotiate(env, proposals, [[0, 1, 1], [0, 0, 1], [1, 1, 0]])
    np.testing.assert_array_equal(rejected["minimum_mitigation_rate_all_regions"], 0)


def test_tariff_ambition_binds_to_what_was_accepted():
    env = BasicClubTariffAmbition(Rice(PARAMS))
    proposals = {"proposal": jnp.array([0.3, 0.5, 0.7])}
    # Region 0 accepts the proposal of 1, region 1 those of 0 and 2, region 2 none
    state = negotiate(env, proposals, [[0, 1, 0], [1, 0, 1], [0, 0, 0]])
    floor = state["minimum_mitigation_rate_all_regions"]
    np.testing.assert_allclose(floor, [0.5, 0.7, 0.0])


def test_rewards_only_when_the_world_advances():
    env = Negotiation(Rice(PARAMS))
    rewards = jnp.stack(list(run_episode(env)[0].values()))
    stages = rewards.reshape(3, -1, 3)  # [region, step of the world, stage]
    np.testing.assert_array_equal(stages[:, :, :2], 0)
    assert (stages[:, :, 2] != 0).any(axis=1).all()


@pytest.mark.parametrize("levels", [10, 20, 100])
def test_levels_from(levels):
    env = Rice(PARAMS, num_action_levels=levels)
    rates = jnp.arange(levels) / levels
    np.testing.assert_array_equal(env.levels_from(rates).argmax(axis=1), range(levels))
    difference = np.subtract.outer(np.arange(levels), np.arange(levels))
    lowest = env.levels_from(rates[:, None] - rates).argmax(axis=2)
    np.testing.assert_array_equal(lowest, np.maximum(difference, 0))
    # Between two levels: the one above
    assert env.levels_from(0.501 if levels == 100 else 0.51).argmax() == levels // 2 + 1


def test_exports_in_the_first_step():
    env = Rice(PARAMS)
    _, state = env.reset(KEY)
    assert env.action_masks(state)["export_limit"].all()
    exports = simulate(env, steps=1)["gross_imports"].sum(axis=1)
    assert (exports > 0).all()


@pytest.mark.parametrize(
    "carbon, temperature",
    [
        (DiceCarbon(), DiceTemperature()),
        (FairCarbon(), FairTemperature()),
        (DFairCarbon(), DFairTemperature()),
        (AR5Carbon(), DiceTemperature()),
    ],
)
def test_all_observations_change(carbon, temperature):
    env = Rice(PARAMS, carbon=carbon, temperature=temperature)
    features = jax.vmap(env.features)(simulate(env, steps=4))
    for name, values in features.items():
        if name != "mitigation_rates_all_regions":  # decided by the regions
            assert (jnp.ptp(values, axis=0) > 0).all(), name


def test_fixed_actions():
    env = FixedActions(Rice(PARAMS), {"savings_rate": 0.23})
    assert "savings_rate" not in env.action_space["region-00"]
    _, state = env.reset(KEY)
    _, state = env.step(KEY, state, env.sample_action(KEY))
    np.testing.assert_allclose(state["savings_all_regions"], 0.23)
    with pytest.raises(ValueError, match="typo"):
        FixedActions(env, {"typo": 0.2})


def test_fixed_actions_for_some_regions():
    tariffs = jnp.array([0.1, 0.0, 0.3])
    free = Rice(PARAMS)
    fixed = FixedActions(
        free,
        {
            "region-00": {"savings_rate": 0.23},
            "region-01": {"import_tariff": tariffs, "mitigation_rate": 0.0},
        },
    )
    assert fixed.action_space == free.action_space

    _, state = free.reset(KEY)
    action = free.sample_action(KEY)
    expected = eqx.filter_jit(free.step)(KEY, state, action)[1]
    actual = eqx.filter_jit(fixed.step)(KEY, state, action)[1]
    for name, region, value in (
        ("savings_all_regions", 0, 0.23),
        ("import_tariffs_all_regions", 1, tariffs),
        ("mitigation_rates_all_regions", 1, 0.0),
    ):
        np.testing.assert_allclose(actual[name], expected[name].at[region].set(value))

    for wrong in ({"region-09": {"savings_rate": 0.2}}, {"region-00": {"typo": 0.2}}):
        with pytest.raises(ValueError, match="No such actions or regions"):
            FixedActions(free, wrong)


@pytest.mark.parametrize("levels", [10, None])
def test_optimal_mitigation(levels):
    env = OptimalMitigation(Rice(PARAMS, num_action_levels=levels), 0.5, 0.7)
    states = run_episode(DiffReward(env))[2]
    rates = states["mitigation_rates_all_regions"][:-1]  # the last one is a reset
    assert (rates >= 0.5 - 1e-6).all() and (rates <= 0.7 + 1e-6).all()
    assert rates.max() > rates.min()


def test_optimal_mitigation_within_a_window():
    env = ActionWindow(OptimalMitigation(Rice(PARAMS), 0.3, 0.3))
    rates = run_episode(env)[2]["mitigation_rates_all_regions"][:-1]
    np.testing.assert_allclose(rates[:4, 0], [0.1, 0.2, 0.3, 0.3], rtol=1e-6)
    with pytest.raises(ValueError, match="None of the 10 levels"):
        OptimalMitigation(Rice(PARAMS), 0.91, 0.99)


def test_max_export():
    states = {
        levels: run_episode(MaxExport(Rice(PARAMS, num_action_levels=levels)))[2]
        for levels in (10, None)
    }
    np.testing.assert_allclose(states[None]["export_limit_all_regions"][:-1], 1.0)

    env = MaxExport(Rice(PARAMS))
    allowed = env.action_masks(jax.tree.map(lambda x: x[4], states[10]))["export_limit"]
    np.testing.assert_array_equal(allowed.sum(axis=1), 1)
    np.testing.assert_allclose(
        states[10]["export_limit_all_regions"][5], allowed.argmax(axis=1) / 10
    )


@pytest.mark.parametrize("free_trade", [False, True])
@pytest.mark.parametrize("levels", [10, None])
def test_basic_club(levels, free_trade):
    env = BasicClub(
        Rice(PARAMS, num_action_levels=levels),
        members=(0, 2, 11),
        mitigation_rate=0.6,
        free_trade_among_members=free_trade,
    )
    states = run_episode(env)[2]
    rates = states["mitigation_rates_all_regions"][:-1]
    tariffs = states["import_tariffs_all_regions"][:-1]
    assert (rates[:, [0, 2]] >= 0.6 - 1e-6).all()
    assert rates[:, 1].min() < 0.6
    shortfall = 0.6 - rates[:-1, 1]
    assert (tariffs[1:, 0, 1] >= shortfall - 1e-6).all()
    assert (tariffs[1:, 1] < 0.6 - rates[:-1]).any()  # not a member
    assert (tariffs[:, 0, 2] == 0).all() == free_trade


def test_basic_club_has_free_trade_by_default():
    env = BasicClub(Rice(PARAMS), members=(0, 2))
    assert env.free_trade_among_members


@pytest.mark.parametrize("levels", [10, None])
def test_basic_club_tariff_ambition(levels):
    env = BasicClubTariffAmbition(Rice(PARAMS, num_action_levels=levels))
    states = run_episode(env)[2]
    world = jax.tree.map(lambda x: x[2:-1:3], states)  # the steps of the world
    agreed = states["minimum_mitigation_rate_all_regions"][1:-1:3]
    rates = world["mitigation_rates_all_regions"]
    assert agreed.max() > 0
    assert (rates >= agreed[: len(rates)] - 1e-6).all()

    before = rates[:-1][:, None, :]  # what each partner did in the previous step
    shortfall = agreed[1 : len(rates)][:, :, None] - before
    tariffs = world["import_tariffs_all_regions"][1:]
    assert (tariffs >= shortfall - 1e-6).all()
    np.testing.assert_array_equal(tariffs[shortfall < -1e-6], 0)


def test_relative_reward_is_zero_for_the_baseline():
    env = RelativeReward(DiffReward(Rice(PARAMS)), {"savings_rate": 0.2})
    policy = {
        name: jnp.zeros((3, *action.shape)) for name, action in env.actions().items()
    } | {"savings_rate": jnp.full(3, 0.2)}
    _, state = env.reset(KEY)
    for _ in range(3):
        new_state = env.advance(KEY, state, policy)
        np.testing.assert_allclose(env.rewards(new_state, state), 0, atol=1e-4)
        state = new_state


# --- Probabilistic Logic Shield (PLS) ---


@pytest.mark.parametrize("mode", ["constant", "graded"])
def test_pls_safety_weights_null_and_bounds(mode):
    floor = jnp.array([0.0, 0.5, 0.8])
    null_w = mitigation_safety_weights(floor, 10, strength=0.0, mode=mode)
    np.testing.assert_array_equal(null_w, 1.0)

    w = mitigation_safety_weights(floor, 10, strength=0.8, mode=mode)
    np.testing.assert_array_equal(w[0], 1.0)  # zero floor -> no downweight
    np.testing.assert_array_equal(w[1, 5:], 1.0)
    np.testing.assert_array_equal(w[2, 8:], 1.0)
    assert (w[1, :5] < 1.0).all() and (w[1, :5] > 0.0).all()
    if mode == "constant":
        np.testing.assert_allclose(w[1, :5], 0.2, atol=1e-6)
    else:
        np.testing.assert_allclose(w[1, 0], 0.2, atol=1e-6)
        assert (jnp.diff(w[1, :6]) > 0).all()


def test_pls_strength_one_constant_matches_hard_mask():
    hard = BasicClub(Rice(PARAMS), members=(0, 2), mitigation_rate=0.6)
    soft = PLSShield(
        BasicClub(
            Rice(PARAMS),
            members=(0, 2),
            mitigation_rate=0.6,
            enforce_mitigation_mask=False,
        ),
        strength=1.0,
        mode="constant",
    )
    _, state = hard.reset(KEY)
    np.testing.assert_array_equal(
        soft.action_masks(state)["mitigation_rate"],
        hard.action_masks(state)["mitigation_rate"].astype(jnp.float32),
    )


def test_pls_basic_club_soft_weights_and_defector_sanction():
    club = BasicClub(
        Rice(PARAMS),
        members=(0, 2),
        mitigation_rate=0.6,
        free_trade_among_members=True,
        enforce_mitigation_mask=False,
    )
    env = PLSShield(club, strength=0.8, mode="constant")
    _, state = env.reset(KEY)
    masks = env.action_masks(state)
    # Members (0, 2) get soft 0.2 weights below 0.6; non-member (1) stays 1.0
    np.testing.assert_allclose(masks["mitigation_rate"][0, :6], 0.2, atol=1e-6)
    np.testing.assert_allclose(masks["mitigation_rate"][0, 6:], 1.0, atol=1e-6)
    np.testing.assert_allclose(masks["mitigation_rate"][1], 1.0, atol=1e-6)
    # At t=0 members are exempt from free-trade tariffs
    np.testing.assert_array_equal(masks["import_tariff"][0, 2, 0], 1.0)
    np.testing.assert_array_equal(masks["import_tariff"][0, 2, 1:], 0.0)

    # Region 0 complies (0.6), region 2 defects (0.2)
    next_state = env.advance(
        KEY, state, DECISIONS | {"mitigation_rate": jnp.array([0.6, 0.0, 0.2])}
    )
    next_masks = env.action_masks(next_state)
    # Member 0 must now tariff defecting member 2 by at least shortfall 0.4 (level 4)
    np.testing.assert_array_equal(next_masks["import_tariff"][0, 2, :4], 0.0)
    np.testing.assert_array_equal(next_masks["import_tariff"][0, 2, 4:], 1.0)
    # Complying member 0 remains exempt from tariffs by member 2
    np.testing.assert_array_equal(next_masks["import_tariff"][2, 0, 0], 1.0)
    np.testing.assert_array_equal(next_masks["import_tariff"][2, 0, 1:], 0.0)


def test_pls_with_tariff_ambition_and_action_window():
    inner = BasicClubTariffAmbition(Rice(PARAMS), enforce_mitigation_mask=False)
    env = PLSShield(ActionWindow(inner, size=1), strength=0.75, mode="constant")
    proposals = {"proposal": jnp.array([0.5, 0.5, 0.5])}
    state = negotiate(inner, proposals, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    # Region 0 agreed to 0.5 while starting at 0.0; window allows levels {0, 1}
    w = env.action_masks(state)["mitigation_rate"]
    np.testing.assert_allclose(w[0, :2], 0.25, atol=1e-6)  # in window, below floor
    np.testing.assert_array_equal(w[0, 2:], 0.0)  # outside window -> hard 0
    np.testing.assert_allclose(w[1, :2], 1.0, atol=1e-6)  # no floor -> unpenalized


def test_pls_validation_errors():
    with pytest.raises(ValueError, match="discrete actions"):
        PLSShield(Rice(PARAMS, num_action_levels=None))
    with pytest.raises(ValueError, match="strength"):
        PLSShield(Rice(PARAMS), strength=1.5)
    with pytest.raises(ValueError, match="mode"):
        PLSShield(Rice(PARAMS), mode="invalid")

