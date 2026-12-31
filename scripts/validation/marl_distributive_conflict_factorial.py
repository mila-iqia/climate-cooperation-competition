"""Stage-B MARL factorial: Collective Action vs. Distributive Conflict in Eora2 MRIO.

Compares CA baseline vs. DC (low/high regulatory capture), pivotal-defector shocks
(SCA3 vs. DC2/DC3), CBAM border tariffs, and effort-based abatement recycling on
the 3-region or 9-region Eora2 MRIO setup.

Usage:
    # Fast 3-region smoke test
    uv run python scripts/validation/marl_distributive_conflict_factorial.py \
        --setup 3 --timesteps 100000 --seeds 0 \
        --regimes CA_base,CA_defector,DC_low_cap,DC_low_cap_defector,DC_high_cap,DC_high_cap_cbam

    # 9-region full run
    uv run python scripts/validation/marl_distributive_conflict_factorial.py \
        --setup 9 --timesteps 1000000 --seeds 0,1,2
"""

import matplotlib

matplotlib.use("Agg")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import equinox as eqx
import jax
import jaxnasium as jym
import matplotlib.pyplot as plt
import numpy as np
from jaxnasium.algorithms import PPO
from jaxnasium.algorithms.core import Callback

from rice_n import Rice, components, load_params, wrappers
from rice_n.experiment import play, print_returns
from rice_n.params import load_mrio

REPO_ROOT = Path(__file__).resolve().parents[2]
EU_SCHEDULE = (0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.80, 0.90, 1.0)


@dataclass(frozen=True)
class Regime:
    name: str
    capture: float
    sentiment_weight: float
    cbam_rate: float
    revenue_share: float = 0.0
    transfers_for_abatement: bool = False
    pivotal_defector: bool = False


ALL_REGIMES = {
    "CA_base": Regime("CA_base", 0.0, 0.0, 0.0),
    "CA_defector": Regime("CA_defector", 0.0, 0.0, 0.0, pivotal_defector=True),
    "DC_low_cap": Regime("DC_low_cap", 0.15, 0.12, 0.0),
    "DC_low_cap_defector": Regime(
        "DC_low_cap_defector", 0.15, 0.12, 0.0, pivotal_defector=True
    ),
    "DC_high_cap": Regime("DC_high_cap", 0.75, 0.12, 0.0),
    "DC_high_cap_cbam": Regime("DC_high_cap_cbam", 0.75, 0.12, 0.8),
    "DC_high_cap_cbam_recyc": Regime(
        "DC_high_cap_cbam_recyc",
        0.75,
        0.12,
        0.8,
        revenue_share=1.0,
        transfers_for_abatement=True,
    ),
}

SETUPS = {
    3: {
        "params": 3,
        "bundle": REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_3/mrio_bundle.npz",
        "eu": 1,
        "default_defector": 2,
        "focus_regions": (0, 2),
        "names": {0: "SSA", 1: "EU/ECA", 2: "North America"},
    },
    9: {
        "params": REPO_ROOT / "src/rice_n/params/9_regions_vuln",
        "bundle": REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_9/mrio_bundle.npz",
        "eu": 3,
        "default_defector": 7,  # China
        "focus_regions": (1, 2, 4, 5, 6, 7, 8),
        "names": {
            0: "RoW",
            1: "Russia+Eurasia",
            2: "MENA",
            3: "EU",
            4: "SSA-Mining",
            5: "Americas",
            6: "SE Asia",
            7: "China",
            8: "India",
        },
    },
}


def build_env(params, data, eu_idx: int, defector_idx: int, regime: Regime):
    env = Rice(
        params=params,
        abatement_cost_fn=components.TransitionCostAbatement(coefficient=10.0),
        consumption_fn=components.ArmingtonConsumption(0.9),
        trade=components.MRIOTrade(
            data=data,
            cbam=components.DifferentialCBAM(eu_idx),
            cbam_tariff_rate=regime.cbam_rate,
            persistence=0.55,
            pay_for_trade=True,
            trade_demand_elasticity=2.0,
            diversion_cost_coef=0.5,
            revenue_share=regime.revenue_share,
            allocation_fn=components.by_effort,
            transfers_for_abatement=regime.transfers_for_abatement,
        ),
        num_action_levels=10,
    )
    env = wrappers.MitigationSchedule(env, eu_idx, EU_SCHEDULE)
    if regime.pivotal_defector:
        env = wrappers.FixedActions(
            env, {f"region-{defector_idx:02d}": {"mitigation_rate": 0.0}}
        )
    env = wrappers.DiffReward(env)
    if regime.cbam_rate > 0.0:
        env = wrappers.CBAMPenalty(env, 1.0)
    env = wrappers.DistributiveConflict(
        env,
        capture=regime.capture,
        sentiment_weight=regime.sentiment_weight,
    )
    env = jym.StackActionSpaceWrapper(env)
    env = jym.LogWrapper(env)
    return env


def eval_metrics(
    env,
    agent,
    eval_key,
    eu_idx: int,
    focus_regions: tuple[int, ...],
    defector_idx: int,
    exclude_defector: bool,
    num_episodes: int = 6,
):
    keys = jax.random.split(eval_key, num_episodes)
    eval_regions = (
        tuple(r for r in focus_regions if r != defector_idx)
        if exclude_defector
        else focus_regions
    )
    idx = np.array(eval_regions, dtype=int)
    vals = {
        "mean_mu_focus": [],
        "eu_dirty_share_focus": [],
        "final_temp": [],
        "mean_sentiment_focus": [],
        "mean_net_lobby_focus": [],
        "mean_utility_focus": [],
    }
    reg_mu, reg_dirty_eu, reg_sent, reg_lobby, reg_cbam, reg_transf, reg_util = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for k in keys:
        ep = play(env, agent, k)
        flows = np.asarray(ep["trade_flows"])
        dirty_to_eu = flows[:, :, eu_idx, 0]
        dirty_total = flows[:, :, :, 0].sum(axis=2)
        dirty_share = dirty_to_eu / (dirty_total + 1e-12)
        tail = slice(-5, None)

        mu_tail = np.asarray(ep["mitigation_rates_all_regions"])[tail].mean(axis=0)
        deu_tail = dirty_share[tail].mean(axis=0)
        sent_tail = np.asarray(ep["public_sentiment"])[tail].mean(axis=0)
        lob_tail = np.asarray(ep["net_industry_lobbying"])[tail].mean(axis=0)
        cbam_sum = np.asarray(ep["cbam_cost_all_regions"]).sum(axis=0)
        tr_sum = np.asarray(ep["transfer_received"]).sum(axis=0)
        ut_sum = np.asarray(ep["utility_all_regions"]).sum(axis=0)

        reg_mu.append(mu_tail)
        reg_dirty_eu.append(deu_tail)
        reg_sent.append(sent_tail)
        reg_lobby.append(lob_tail)
        reg_cbam.append(cbam_sum)
        reg_transf.append(tr_sum)
        reg_util.append(ut_sum)

        vals["mean_mu_focus"].append(float(mu_tail[idx].mean()))
        vals["eu_dirty_share_focus"].append(float(deu_tail[idx].mean()))
        vals["final_temp"].append(float(np.asarray(ep["global_temperature"])[-1, 0]))
        vals["mean_sentiment_focus"].append(float(sent_tail[idx].mean()))
        vals["mean_net_lobby_focus"].append(float(lob_tail[idx].mean()))
        vals["mean_utility_focus"].append(float(ut_sum[idx].mean()))

    summary = {k: float(np.mean(v)) for k, v in vals.items()}
    per_region = {
        "mu": np.mean(reg_mu, axis=0),
        "eu_dirty_share": np.mean(reg_dirty_eu, axis=0),
        "sentiment": np.mean(reg_sent, axis=0),
        "net_lobby": np.mean(reg_lobby, axis=0),
        "cbam_cost": np.mean(reg_cbam, axis=0),
        "transfer_received": np.mean(reg_transf, axis=0),
        "utility": np.mean(reg_util, axis=0),
    }
    return summary, per_region


def plot_comparison(
    rows: list[dict],
    regimes: list[Regime],
    setup_n: int,
    base_dirty_share: float,
    out_path: Path,
):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    x = np.arange(len(regimes))
    names = [r.name for r in regimes]
    specs = (
        ("mean_mu_focus", "Non-EU Mitigation (last 5 steps)", "#2b6cb0", None),
        ("eu_dirty_share_focus", "Dirty EU Export Share (last 5 steps)", "#d69e2e", base_dirty_share),
        ("final_temp", "Final Atmospheric Temp (°C)", "#c53030", None),
    )
    for ax, (metric, title, color, hline) in zip(axes, specs):
        means, stds = [], []
        for name in names:
            v = [r[metric] for r in rows if r["regime"] == name]
            means.append(float(np.mean(v)))
            stds.append(float(np.std(v)) if len(v) > 1 else 0.0)
        ax.bar(x, means, yerr=stds, capsize=3, color=color, alpha=0.9)
        if hline is not None:
            ax.axhline(hline, color="gray", linestyle="--", lw=1.0, label="Eora2 baseline")
            ax.legend(fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Level-2A Eora2 MRIO ({setup_n}-region): Collective Action vs. Distributive Conflict",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_by_region(
    region_rows: list[dict],
    focus_regions: tuple[int, ...],
    region_names: dict[int, str],
    out_path: Path,
):
    key_regimes = [
        ("CA_base", "#718096"),
        ("DC_low_cap", "#2b6cb0"),
        ("DC_high_cap", "#c53030"),
        ("DC_high_cap_cbam", "#d69e2e"),
        ("DC_high_cap_cbam_recyc", "#2f855a"),
    ]
    present = [(rn, c) for rn, c in key_regimes if any(r["regime"] == rn for r in region_rows)]
    if not present:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    x = np.arange(len(focus_regions))
    w = 0.8 / max(len(present), 1)
    for ax, (col, title) in zip(
        axes,
        [
            ("mu", "Regional Mitigation Rate μ (last 5 steps)"),
            ("eu_dirty_share", "Dirty EU Export Share (last 5 steps)"),
        ],
    ):
        for i, (rn, color) in enumerate(present):
            means, stds = [], []
            for reg_id in focus_regions:
                vals = [
                    r[col]
                    for r in region_rows
                    if r["regime"] == rn and r["region"] == reg_id
                ]
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
            offset = (i - (len(present) - 1) / 2.0) * w
            ax.bar(x + offset, means, w, yerr=stds, capsize=2, color=color, alpha=0.88, label=rn)
        ax.set_xticks(x)
        ax.set_xticklabels([region_names[r] for r in focus_regions], rotation=20, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, ncol=2)
    fig.suptitle("Level-2A Regional Heterogeneity Across Political-Economy & CBAM Regimes", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _mrio_worker(task: dict):
    t0 = time.time()
    setup_n = task["setup"]
    cfg = SETUPS[setup_n]
    reg: Regime = task["regime"]
    seed: int = task["seed"]
    defector_idx: int = task["defector_idx"]
    params = load_params(cfg["params"])
    data = load_mrio(cfg["bundle"], sectors="dirty", emissions_scope="direct")
    eu_idx = cfg["eu"]
    env = build_env(params, data, eu_idx, defector_idx, reg)
    ppo = PPO(
        total_timesteps=task["timesteps"],
        learning_rate_start=2.5e-4,
        ent_coef_start=0.01,
        gamma=0.99,
        gae_lambda=0.95,
        max_grad_norm=1.0,
        clip_coef=0.2,
        clip_coef_vf=0.5,
        vf_coef=0.5,
        num_steps=100,
        num_minibatches=4,
        num_epochs=4,
        num_envs=task["num_envs"],
        normalize_observations=True,
        normalize_rewards=False,
        callbacks=(),
    )
    key = jax.random.PRNGKey(seed)
    k_train, k_eval = jax.random.split(key)
    agent, _ = ppo.train(k_train, env)
    res, per_reg = eval_metrics(
        env,
        agent,
        k_eval,
        eu_idx,
        cfg["focus_regions"],
        defector_idx,
        exclude_defector=reg.pivotal_defector,
        num_episodes=task["eval_episodes"],
    )
    n_reg = int(data.output_shares.shape[0])
    row = {"regime": reg.name, "seed": seed, **res}
    r_rows = [
        {
            "regime": reg.name,
            "seed": seed,
            "region": r_id,
            "region_name": cfg["names"][r_id],
            "mu": float(per_reg["mu"][r_id]),
            "eu_dirty_share": float(per_reg["eu_dirty_share"][r_id]),
            "sentiment": float(per_reg["sentiment"][r_id]),
            "net_lobby": float(per_reg["net_lobby"][r_id]),
            "cbam_cost": float(per_reg["cbam_cost"][r_id]),
            "transfer_received": float(per_reg["transfer_received"][r_id]),
            "utility": float(per_reg["utility"][r_id]),
        }
        for r_id in range(n_reg)
    ]
    return row, r_rows, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", type=int, choices=(3, 9), default=9)
    parser.add_argument("--timesteps", type=int, default=400000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--defector-region", type=int, default=None)
    parser.add_argument("--regimes", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--shard-tag", type=str, default="")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    cfg = SETUPS[args.setup]
    data = load_mrio(cfg["bundle"], sectors="dirty", emissions_scope="direct")
    eu_idx = cfg["eu"]
    defector_idx = (
        cfg["default_defector"] if args.defector_region is None else args.defector_region
    )
    base_dirty_share = float(
        np.mean([data.destination_shares[r, 0, eu_idx] for r in cfg["focus_regions"]])
    )
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else REPO_ROOT / "outputs" / f"marl_distributive_conflict_{args.setup}r_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        rows, region_rows = [], []
        for p in sorted(out_dir.glob("summary_*.csv")):
            with p.open() as f:
                for r in csv.DictReader(f):
                    rows.append({k: (r[k] if k == "regime" else int(r[k]) if k == "seed" else float(r[k])) for k in r})
        for p in sorted(out_dir.glob("per_region_*.csv")):
            with p.open() as f:
                for r in csv.DictReader(f):
                    region_rows.append({k: (r[k] if k in ("regime", "region_name") else int(r[k]) if k in ("seed", "region") else float(r[k])) for k in r})
        with (out_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with (out_dir / "per_region.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(region_rows[0].keys()))
            w.writeheader()
            w.writerows(region_rows)
        present_regs = [r for r in ALL_REGIMES.values() if any(x["regime"] == r.name for x in rows)]
        plot_comparison(rows, present_regs, args.setup, base_dirty_share, out_dir / "comparison.png")
        plot_by_region(region_rows, cfg["focus_regions"], cfg["names"], out_dir / "by_region.png")
        print(f"Merged & plotted Level-2A ({args.setup}R) results in {out_dir}")
        return

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    regimes = (
        [ALL_REGIMES[name] for name in args.regimes.split(",") if name.strip()]
        if args.regimes
        else list(ALL_REGIMES.values())
    )
    params = load_params(cfg["params"])
    n_reg = int(data.output_shares.shape[0])
    rows, region_rows = [], []
    for reg in regimes:
        env = build_env(params, data, eu_idx, defector_idx, reg)
        ppo = PPO(
            total_timesteps=args.timesteps,
            learning_rate_start=2.5e-4,
            ent_coef_start=0.01,
            gamma=0.99,
            gae_lambda=0.95,
            max_grad_norm=1.0,
            clip_coef=0.2,
            clip_coef_vf=0.5,
            vf_coef=0.5,
            num_steps=100,
            num_minibatches=4,
            num_epochs=4,
            num_envs=args.num_envs,
            normalize_observations=True,
            normalize_rewards=False,
            callbacks=(),
        )
        train_fn = eqx.filter_jit(lambda k: ppo.train(k, env)[0])
        for seed in seeds:
            t0 = time.time()
            key = jax.random.PRNGKey(seed)
            k_train, k_eval = jax.random.split(key)
            agent = train_fn(k_train)
            res, per_reg = eval_metrics(
                env,
                agent,
                k_eval,
                eu_idx,
                cfg["focus_regions"],
                defector_idx,
                exclude_defector=reg.pivotal_defector,
                num_episodes=args.eval_episodes,
            )
            elapsed = time.time() - t0
            row = {"regime": reg.name, "seed": seed, **res}
            r_rows = [
                {
                    "regime": reg.name,
                    "seed": seed,
                    "region": r_id,
                    "region_name": cfg["names"][r_id],
                    "mu": float(per_reg["mu"][r_id]),
                    "eu_dirty_share": float(per_reg["eu_dirty_share"][r_id]),
                    "sentiment": float(per_reg["sentiment"][r_id]),
                    "net_lobby": float(per_reg["net_lobby"][r_id]),
                    "cbam_cost": float(per_reg["cbam_cost"][r_id]),
                    "transfer_received": float(per_reg["transfer_received"][r_id]),
                    "utility": float(per_reg["utility"][r_id]),
                }
                for r_id in range(n_reg)
            ]
            rows.append(row)
            region_rows.extend(r_rows)
            print(
                f"[{row['regime']:<22} seed={row['seed']}] mu={row['mean_mu_focus']:.3f} "
                f"dirtyEU={row['eu_dirty_share_focus']:.3f} T={row['final_temp']:.2f} "
                f"S={row['mean_sentiment_focus']:.2f} ({elapsed:.1f}s)"
            )

    suffix = f"_{args.shard_tag}" if args.shard_tag else ""
    with (out_dir / f"summary{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out_dir / f"per_region{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(region_rows[0].keys()))
        w.writeheader()
        w.writerows(region_rows)
    if not args.shard_tag:
        plot_comparison(rows, regimes, args.setup, base_dirty_share, out_dir / "comparison.png")
        plot_by_region(region_rows, cfg["focus_regions"], cfg["names"], out_dir / "by_region.png")


if __name__ == "__main__":
    main()
