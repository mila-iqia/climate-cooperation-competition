"""Train PPO on RICE-N, then save and plot some episodes.

    uv run main.py --regions 7 --negotiation --ppo.total-timesteps 5_000_000

Everything ends up in `outputs/<time>_<scenario>/`. For a scenario of your own, change
`make_env`.
"""

import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import jax
import jaxnasium as jym
import numpy as np
import tyro
from jaxnasium.algorithms import PPO, RLAgent
from jaxnasium.algorithms.core import Callback

from rice_n import Rice, components, load_params, wrappers
from rice_n.params import load_mrio
from rice_n.experiment import (
    ShieldedCategoricalLayer,
    play,
    plot_episode,
    plot_trade,
    plot_training,
    print_returns,
    save_episode,
)

CARBON = {
    "DICE": components.DiceCarbon,
    "FaIR": components.FairCarbon,
    "DFaIR": components.DFairCarbon,
    "AR5": components.AR5Carbon,
}
TEMPERATURE = {
    "DICE": components.DiceTemperature,
    "FaIR": components.FairTemperature,
    "DFaIR": components.DFairTemperature,
}
DAMAGES = {
    "dice": components.dice_damages,
    "quadratic": components.quadratic_damages,
}
# The mitigation of the EU in the CBAM scenarios, per step
EU_SCHEDULE = (0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.80, 0.90, 1.0)


@dataclass
class PPOSettings:
    """Arguments of jaxnasium's PPO."""

    total_timesteps: int = 2_000_000
    learning_rate_start: float = 2.5e-4
    learning_rate_end: float | None = None  # None: constant
    ent_coef_start: float = 0.01
    ent_coef_end: float | None = None  # None: constant
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_grad_norm: float = 1.0
    clip_coef: float = 0.2
    clip_coef_vf: float = 0.5
    vf_coef: float = 0.5
    num_steps: int = 100  # per environment, per iteration
    num_minibatches: int = 4
    num_epochs: int = 4
    num_envs: int = 16
    normalize_observations: bool = True
    normalize_rewards: bool = False


@dataclass
class MRIOSettings:
    """For CBAM scenarios; tables points to an aggregated Eora2 bundle."""

    tables: Path | None = None  # directory containing mrio_bundle.npz
    sectors: Literal["full", "cbam", "cbam-specific", "dirty", "dirty-specific"] = (
        "dirty"
    )
    emissions_scope: Literal["direct", "embodied"] = "direct"
    satellite_category: Literal["co2-fossil", "ghg"] = "co2-fossil"
    eu: int = 3  # the region with the border tariff, or that starts the club
    penalty: float = 1.0  # weight of the tariffs in the reward
    persistence: float = 0.55
    transition_cost: float = 10.0
    pay_for_trade: bool = False
    trade_demand_elasticity: float | None = None
    diversion_cost_coef: float = 0.0


@dataclass
class Config:
    regions: Literal[3, 7, 20] = 3
    params_dir: Path | None = None  # your own region yamls, instead of `regions`
    scenario: Literal[
        "default",
        "optimal_mitigation",
        "basic_club",
        "basic_club_tariff_ambition",
        "max_export",
        "cbam",
        "cbam_club",
    ] = "default"
    negotiation: bool = False  # bilateral; the tariff ambition club has its own
    trade: bool = True
    fixed_savings_rate: float | None = None

    carbon: Literal["DICE", "FaIR", "DFaIR", "AR5"] = "DICE"
    temperature: Literal["DICE", "FaIR", "DFaIR"] = "DICE"
    damages: Literal["dice", "quadratic"] = "dice"
    preference_for_domestic: float = 0.9

    action_levels: int | None = 10  # None: continuous actions
    action_window: int = 1  # 0: no window
    enforcement: Literal["hard_mask", "pls"] = "hard_mask"
    pls_strength: float = 0.8  # downweight for below-floor mitigation in [0, 1]
    pls_mode: Literal["constant", "graded"] = "constant"
    diff_reward: bool = True
    relative_reward: bool = False

    mrio: MRIOSettings = field(default_factory=MRIOSettings)
    ppo: PPOSettings = field(default_factory=PPOSettings)
    seed: int = 0
    episodes: int = 3  # to save and plot
    load_agent: Path | None = None  # an `agent` file, instead of training
    output_dir: Path = Path("outputs")


def make_env(config: Config) -> Rice | wrappers.RiceWrapper:
    if config.enforcement == "pls" and config.action_levels is None:
        raise ValueError("PLS enforcement requires discrete actions (action_levels != None)")
    hard_mask = config.enforcement == "hard_mask"
    parts = dict(
        params=load_params(config.params_dir or config.regions),
        damage_fn=DAMAGES[config.damages],
        carbon=CARBON[config.carbon](),
        temperature=TEMPERATURE[config.temperature](),
        consumption_fn=components.ArmingtonConsumption(config.preference_for_domestic),
        num_action_levels=config.action_levels,
    )
    is_cbam = config.scenario in ("cbam", "cbam_club")
    if is_cbam:
        env = make_mrio_env(config, parts)
    else:
        trade = components.BidLimitTrade() if config.trade else components.NoTrade()
        env = Rice(**parts, trade=trade)

    if config.fixed_savings_rate is not None:
        env = wrappers.FixedActions(env, {"savings_rate": config.fixed_savings_rate})
    if config.scenario == "optimal_mitigation":
        env = wrappers.OptimalMitigation(env)

    if config.scenario == "basic_club_tariff_ambition":
        env = wrappers.BasicClubTariffAmbition(
            env, enforce_mitigation_mask=hard_mask
        )
    elif config.scenario == "cbam_club":
        env = wrappers.CBAMClubs(
            env,
            anchors=(config.mrio.eu,),
            proposal_schedule=EU_SCHEDULE,
            enforce_mitigation_mask=hard_mask,
        )
    elif config.negotiation:
        env = wrappers.Negotiation(env, enforce_mitigation_mask=hard_mask)

    if config.action_window and config.action_levels:
        env = wrappers.ActionWindow(env, config.action_window)

    if config.scenario == "basic_club":
        env = wrappers.BasicClub(env, enforce_mitigation_mask=hard_mask)
    if config.scenario == "max_export":
        env = wrappers.MaxExport(env)

    if config.enforcement == "pls":
        env = wrappers.PLSShield(
            env, strength=config.pls_strength, mode=config.pls_mode
        )

    if config.diff_reward:
        env = wrappers.DiffReward(env)
    if config.relative_reward:
        env = wrappers.RelativeReward(env)
    if is_cbam:
        env = wrappers.CBAMPenalty(env, config.mrio.penalty)
    return env


def make_mrio_env(config: Config, parts: dict):
    settings = config.mrio
    if not (config.params_dir and settings.tables):
        raise SystemExit(
            "The CBAM scenarios need --params-dir and --mrio.tables pointing to an Eora2 bundle"
        )
    club = config.scenario == "cbam_club"
    env = Rice(
        **{
            **parts,
            "abatement_cost_fn": components.TransitionCostAbatement(
                coefficient=settings.transition_cost
            ),
        },
        trade=components.MRIOTrade(
            data=load_mrio(
                settings.tables,
                sectors=settings.sectors,
                emissions_scope=settings.emissions_scope,
                satellite_category=settings.satellite_category,
            ),
            cbam=components.ClubCBAM()
            if club
            else components.DifferentialCBAM(settings.eu),
            persistence=settings.persistence,
            pay_for_trade=settings.pay_for_trade,
            trade_demand_elasticity=settings.trade_demand_elasticity,
            diversion_cost_coef=settings.diversion_cost_coef,
        ),
    )
    return wrappers.MitigationSchedule(env, settings.eu, EU_SCHEDULE)


def main(config: Config):
    output = config.output_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{config.scenario}"
    output.mkdir(parents=True)
    settings = dataclasses.asdict(config)
    (output / "config.json").write_text(json.dumps(settings, indent=2, default=str))

    env = make_env(config)
    env = jym.StackActionSpaceWrapper(env)  # trains faster
    env = jym.LogWrapper(env)  # for the returns during training
    train_key, eval_key, play_key = jax.random.split(jax.random.PRNGKey(config.seed), 3)

    if config.load_agent:
        agent = RLAgent.load(str(config.load_agent))
    else:
        actor_kwargs = (
            {"discrete_output_layer": ShieldedCategoricalLayer}
            if config.enforcement == "pls"
            else {}
        )
        ppo = PPO(
            **vars(config.ppo),
            actor_kwargs=actor_kwargs,
            callbacks=(Callback(print_returns, 0.05),),
        )
        agent, returns = jym.precompile(ppo.train, train_key, env)()
        agent.save(str(output / "agent"))
        returns = {region: np.asarray(values) for region, values in returns.items()}
        np.savez(output / "training.npz", **returns)
        plot_training(returns, ppo.batch_size).savefig(output / "training.png", dpi=150)

    returns = agent.evaluate(eval_key, env, num_eval_episodes=1)
    print("Return per region, always choosing the most likely action:")
    print({region: round(value.item(), 3) for region, value in returns.items()})

    for i, key in enumerate(jax.random.split(play_key, config.episodes)):
        episode = play(env, agent, key)
        save_episode(output / f"episode_{i}.json", episode, config=settings)
        plot_episode(episode).savefig(output / f"episode_{i}.png", dpi=150)
        if config.trade:
            plot_trade(episode).savefig(output / f"episode_{i}_trade.png", dpi=150)
    print(f"Saved to {output}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    jym.enable_compilation_cache()  # in ~/.cache/jaxnasium
    main(tyro.cli(Config, description=__doc__))
