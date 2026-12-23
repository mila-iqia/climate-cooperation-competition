"""Shield-strength sweep on the basic-club-tariff-ambition scenario.

Dose-response experiment: hard action-mask (BasicClubTariffAmbition) vs a grid
of PLS shield strengths (PLSClubTariffAmbition, constant mode). Strength 0.0 is
the tariff-only arm (safety weights all ones -> no shield, no mask; the floor
only triggers the inherited tariff-ambition sanction). Strength 1.0 is the soft
limit of the hard mask (weights clipped to 1e-8).

Usage (from rice_jax/):

    conda run -n rice-jax python pls_club/experiments/run_shield_strength_sweep.py \
        --timesteps 200000 --seeds 0,1,2 --num-regions 7 --eval-episodes 10 \
        --strengths 0.0,0.2,0.4,0.6,0.8,0.9,1.0

Runs can be split across invocations (e.g. one seed each) and merged at
posthoc time: pls_club/posthoc/analyze_shield_strength_sweep.py accepts
multiple pickles.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

_RICE_JAX_ROOT = Path(__file__).resolve().parents[2]
if str(_RICE_JAX_ROOT) not in sys.path:
    sys.path.insert(0, str(_RICE_JAX_ROOT))
_PLS_ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("JAXNASIUM_MULTI_AGENT_BATCH_SIZE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jaxnasium as jym  # noqa: E402
import numpy as np  # noqa: E402

from _experiment_util import (  # noqa: E402
    get_log_dir,
    get_output_dir,
    run_single_episode,
    with_log_info_fn,
)
from pls_club.config import pls_train_kwargs  # noqa: E402
from pls_club.env import PLSClubTariffAmbition  # noqa: E402
from pls_club.shield import ShieldedCategoricalLayer  # noqa: E402
from rice_jax import BasicClubTariffAmbition  # noqa: E402
from rice_jax.training import (  # noqa: E402
    LoggingPPO,
    make_combined_log_fn,
    make_csv_log_fn,
    make_print_log_fn,
)
from rice_jax.utils import load_region_yamls  # noqa: E402

# Seed offset per arm so no two arms share a training PRNG stream.
_ARM_SEED_STRIDE = 10_000


def ta_log_info_fn(state: dict, actions: dict, rewards=None, **kwargs) -> dict:
    floors = state["minimum_mitigation_rate_all_regions"]
    return {
        "rewards": rewards,
        "min_mitigation_floor": floors,
        "mitigation_rates_all_regions": state["mitigation_rates_all_regions"],
        "global_emissions": state["global_emissions"],
        "global_temperature": state["global_temperature"],
        "import_tariffs": state.get(
            "import_tariffs", jnp.zeros((floors.shape[0], floors.shape[0]))
        ),
    }


def _make_env(strength: float | None, num_regions: int) -> BasicClubTariffAmbition:
    kwargs = dict(
        region_params=load_region_yamls(num_regions),
        num_regions=num_regions,
        num_discrete_action_levels=10,
        diff_reward_mode=True,
        negotiation_on=True,
    )
    if strength is None:  # hard-mask reference arm
        return BasicClubTariffAmbition(**kwargs)
    return PLSClubTariffAmbition(
        **kwargs,
        shield_strength=strength,
        shield_mode="constant",
    )


def _run_arm(
    condition: str,
    strength: float | None,
    base_seed: int,
    arm_idx: int,
    args,
) -> dict:
    train_env = jym.LogWrapper(_make_env(strength, args.num_regions))
    actor_kwargs = (
        {} if strength is None else {"discrete_output_layer": ShieldedCategoricalLayer}
    )
    train_kwargs = pls_train_kwargs(total_timesteps=args.timesteps)
    log_dir = get_log_dir(str(_PLS_ROOT / "training_logs"))
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, f"shield_sweep_{condition}_{base_seed}.csv")
    num_iters = (
        train_kwargs["total_timesteps"]
        // train_kwargs["num_steps"]
        // train_kwargs["num_envs"]
    )
    log_fn = make_combined_log_fn(
        make_print_log_fn(num_iterations=num_iters),
        make_csv_log_fn(csv_path),
    )
    ppo = LoggingPPO(
        **train_kwargs,
        log_function=log_fn,
        actor_kwargs=actor_kwargs,
    )
    train_seed = base_seed + _ARM_SEED_STRIDE * arm_idx
    print(
        f"Training {condition} (seed {base_seed}, train_seed {train_seed}): "
        f"{args.num_regions} regions, {args.timesteps:,} steps"
    )
    agent, _ = ppo.train(jax.random.PRNGKey(train_seed), train_env)

    eval_env = with_log_info_fn(_make_env(strength, args.num_regions), ta_log_info_fn)
    keys = jax.random.split(
        jax.random.fold_in(jax.random.PRNGKey(train_seed), 1), args.eval_episodes
    )
    episodes = [
        jax.tree.map(np.asarray, run_single_episode(k, eval_env, agent)) for k in keys
    ]
    return {
        "condition": condition,
        "shield_strength": strength,
        "base_seed": base_seed,
        "train_seed": train_seed,
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shield-strength dose-response on basic-club-tariff-ambition"
    )
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--num-regions", type=int, default=7)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument(
        "--strengths", type=str, default="0.0,0.2,0.4,0.6,0.8,0.9,1.0"
    )
    parser.add_argument(
        "--no-hard-mask",
        action="store_true",
        help="Skip the hard-mask reference arm (for split invocations)",
    )
    parser.add_argument("--output", type=str, default=None, help="Output pickle path")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    strengths = [float(s) for s in args.strengths.split(",") if s.strip()]

    # arm order fixed so train_seed offsets are reproducible across invocations
    arms: list[tuple[str, float | None]] = []
    if not args.no_hard_mask:
        arms.append(("hard_mask", None))
    arms.extend((f"shield_{s:g}", s) for s in strengths)

    runs = [
        _run_arm(condition, strength, base_seed, arm_idx, args)
        for base_seed in seeds
        for arm_idx, (condition, strength) in enumerate(arms)
    ]

    out_dir = Path(get_output_dir(str(_PLS_ROOT / "plots")))
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_tag = "-".join(str(s) for s in seeds)
    out_path = (
        Path(args.output)
        if args.output
        else out_dir / f"pls_shield_strength_sweep_s{seed_tag}.pkl"
    )
    with out_path.open("wb") as f:
        pickle.dump(
            {
                "experiment": "pls_shield_strength_sweep",
                "args": vars(args),
                "runs": runs,
            },
            f,
        )
    print(f"\nWrote {len(runs)} runs ({len(arms)} arms x {len(seeds)} seeds)")
    print(f"Artifact: {out_path}")
    print(
        "Posthoc: conda run -n rice-jax python "
        f"pls_club/posthoc/analyze_shield_strength_sweep.py {out_path}"
    )


if __name__ == "__main__":
    main()
