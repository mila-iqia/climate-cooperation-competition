"""Stage-B MARL factorial: CBAM Off vs On across costly export-reallocation regimes.

Trains jaxnasium PPO agents on the 3-region or 9-region Eora2 MRIO setup to test:
  1. Do exporters to the EU learn to reallocate dirty exports under CBAM On vs Off?
  2. Under CBAM Off, do costly-diversion regimes keep agents anchored near Eora2 baseline?
  3. Under CBAM On, does costly diversion attenuate EU-share drops and shift response
     toward domestic mitigation?

Usage:
    # Fast 3-region smoke check
    uv run python scripts/validation/marl_costly_diversion_factorial.py \
        --setup 3 --timesteps 100000 --seeds 0 --regimes R0_free,R2_eps2.0,R3_eps2.0_k0.5

    # Full 3-region factorial (3 seeds)
    uv run python scripts/validation/marl_costly_diversion_factorial.py \
        --setup 3 --timesteps 500000 --seeds 0,1,2

    # 9-region vulnerability factorial
    uv run python scripts/validation/marl_costly_diversion_factorial.py \
        --setup 9 --timesteps 2000000 --seeds 0,1,2
"""

import matplotlib

matplotlib.use("Agg")

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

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
    pay_for_trade: bool
    elasticity: float | None
    diversion_cost_coef: float


ALL_REGIMES = {
    "R0_free": Regime("R0_free", False, None, 0.0),
    "R1_paid_flat": Regime("R1_paid_flat", True, None, 0.0),
    "R2_eps2.0": Regime("R2_eps2.0", True, 2.0, 0.0),
    "R2_eps3.5": Regime("R2_eps3.5", True, 3.5, 0.0),
    "R2_eps5.6": Regime("R2_eps5.6", True, 5.6, 0.0),
    "R3_eps2.0_k0.5": Regime("R3_eps2.0_k0.5", True, 2.0, 0.5),
}

SETUPS = {
    3: {
        "params": 3,
        "bundle": REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_3/mrio_bundle.npz",
        "eu": 1,
        "focus_regions": (0, 2),
        "names": {0: "SSA", 1: "EU/ECA", 2: "North America"},
    },
    9: {
        "params": REPO_ROOT / "src/rice_n/params/9_regions_vuln",
        "bundle": REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_9/mrio_bundle.npz",
        "eu": 3,
        "focus_regions": (1, 2, 4, 5, 6, 7, 8),  # non-EU, non-RoW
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


def build_train_env(
    params,
    data,
    eu_idx: int,
    regime: Regime,
    cbam_rate: float,
    penalty: float,
    diff_reward: bool,
    persistence: float,
    transition_cost: float,
):
    env = Rice(
        params=params,
        abatement_cost_fn=components.TransitionCostAbatement(
            coefficient=transition_cost
        ),
        consumption_fn=components.ArmingtonConsumption(0.9),
        trade=components.MRIOTrade(
            data=data,
            cbam=components.DifferentialCBAM(eu_idx),
            cbam_tariff_rate=cbam_rate,
            persistence=persistence,
            pay_for_trade=regime.pay_for_trade,
            trade_demand_elasticity=regime.elasticity,
            diversion_cost_coef=regime.diversion_cost_coef,
        ),
        num_action_levels=10,
    )
    env = wrappers.MitigationSchedule(env, eu_idx, EU_SCHEDULE)
    if diff_reward:
        env = wrappers.DiffReward(env)
    if penalty > 0.0:
        env = wrappers.CBAMPenalty(env, penalty)
    env = jym.StackActionSpaceWrapper(env)
    env = jym.LogWrapper(env)
    return env


def eval_agent_metrics(env, agent, eval_key, eu_idx: int, num_episodes: int):
    """Evaluate a trained agent and return per-region last-5-step means."""
    keys = jax.random.split(eval_key, num_episodes)
    accum = None
    for k in keys:
        ep = play(env, agent, k)
        flows = ep["trade_flows"]  # [T, from, to, sector]
        dirty_to_eu = flows[:, :, eu_idx, 0]
        dirty_total = flows[:, :, :, 0].sum(axis=2)
        dirty_share = dirty_to_eu / (dirty_total + 1e-12)

        clean_to_eu = flows[:, :, eu_idx, 1]
        clean_total = flows[:, :, :, 1].sum(axis=2)
        clean_share = clean_to_eu / (clean_total + 1e-12)

        tail = slice(-5, None)
        metrics = {
            "dirty_eu_share": dirty_share[tail].mean(axis=0),
            "clean_eu_share": clean_share[tail].mean(axis=0),
            "mitigation_rate": ep["mitigation_rates_all_regions"][tail].mean(axis=0),
            "cbam_cost": ep["cbam_cost_all_regions"].sum(axis=0),
            "cbam_revenue": ep["cbam_revenue"].sum(axis=0),
            "diversion_cost": ep["diversion_cost_all_regions"].sum(axis=0),
            "utility": ep["utility_all_regions"].sum(axis=0),
            "trade_income": ep["trade_income_all_regions"].sum(axis=0),
        }
        if accum is None:
            accum = {m: v.copy() for m, v in metrics.items()}
        else:
            for m, v in metrics.items():
                accum[m] += v
    return {m: v / num_episodes for m, v in accum.items()}


def plot_factorial(
    rows: list[dict],
    regimes: list[Regime],
    cbam_rates: list[float],
    focus_regions: tuple[int, ...],
    baseline_dirty_share: float,
    baseline_clean_share: float,
    setup_n: int,
    out_path: Path,
):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    x = np.arange(len(regimes))
    width = 0.36 if len(cbam_rates) == 2 else 0.75 / max(len(cbam_rates), 1)

    panel_specs = (
        ("dirty_eu_share", "Dirty EU Export Share (last 5 steps)", baseline_dirty_share),
        ("clean_eu_share", "Clean EU Export Share — Placebo", baseline_clean_share),
        ("mitigation_rate", "Non-EU Mitigation Rate (last 5 steps)", None),
    )

    for ax, (metric, title, base_line) in zip(axes, panel_specs):
        for i, rate in enumerate(cbam_rates):
            means, stds = [], []
            for reg in regimes:
                # Average across focus regions per seed, then mean/std across seeds
                seed_vals = {}
                for r in rows:
                    if (
                        r["regime"] == reg.name
                        and abs(r["cbam_rate"] - rate) < 1e-9
                        and r["region"] in focus_regions
                    ):
                        seed_vals.setdefault(r["seed"], []).append(r[metric])
                per_seed = [np.mean(v) for v in seed_vals.values()]
                means.append(float(np.mean(per_seed)) if per_seed else 0.0)
                stds.append(float(np.std(per_seed)) if len(per_seed) > 1 else 0.0)
            offset = (i - (len(cbam_rates) - 1) / 2.0) * width
            label = f"CBAM={'ON' if rate > 0 else 'OFF'} ({rate:.1f})"
            ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=label, alpha=0.9)
        if base_line is not None:
            ax.axhline(base_line, color="gray", linestyle="--", linewidth=1.0, label="Eora2 baseline")
        ax.set_xticks(x)
        ax.set_xticklabels([r.name for r in regimes], rotation=20, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(
        f"Stage-B MARL Factorial: Costly Export Reallocation ({setup_n}-region, focus exporters)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_by_region(
    rows: list[dict],
    regimes: list[Regime],
    cbam_rates: list[float],
    focus_regions: tuple[int, ...],
    region_names: dict[int, str],
    setup_n: int,
    out_path: Path,
):
    n_reg = len(focus_regions)
    ncols = min(4, n_reg)
    nrows = int(np.ceil(n_reg / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.6 * nrows), squeeze=False)
    x = np.arange(len(regimes))
    width = 0.36 if len(cbam_rates) == 2 else 0.75 / max(len(cbam_rates), 1)

    for idx, region in enumerate(focus_regions):
        ax = axes[idx // ncols][idx % ncols]
        base_vals = [r["base_dirty_eu_share"] for r in rows if r["region"] == region]
        base_line = float(base_vals[0]) if base_vals else None
        for i, rate in enumerate(cbam_rates):
            means, stds = [], []
            for reg in regimes:
                vals = [
                    r["dirty_eu_share"]
                    for r in rows
                    if r["regime"] == reg.name
                    and abs(r["cbam_rate"] - rate) < 1e-9
                    and r["region"] == region
                ]
                means.append(float(np.mean(vals)) if vals else np.nan)
                stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
            offset = (i - (len(cbam_rates) - 1) / 2.0) * width
            label = f"CBAM={'ON' if rate > 0 else 'OFF'} ({rate:.1f})"
            ax.bar(x + offset, means, width, yerr=stds, capsize=2.5, label=label, alpha=0.9)
        if base_line is not None:
            ax.axhline(base_line, color="gray", linestyle="--", linewidth=1.0, label="Eora2 base")
        ax.set_xticks(x)
        ax.set_xticklabels([r.name for r in regimes], rotation=25, ha="right", fontsize=7.5)
        ax.set_title(f"{region_names.get(region, f'r{region}')}", fontsize=9.5)
        ax.set_ylabel("Dirty EU share", fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    for idx in range(n_reg, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    axes[0][0].legend(loc="best", fontsize=7.5)
    fig.suptitle(
        f"Per-Region Dirty EU Export Share: CBAM Off vs On ({setup_n}-region)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def load_results_csv(path: Path) -> list[dict]:
    int_cols = {"seed", "region", "is_focus"}
    str_cols = {"regime", "region_name"}
    rows = []
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                if k in str_cols:
                    parsed[k] = v
                elif k in int_cols:
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def summarize_and_plot(
    rows: list[dict],
    regimes: list[Regime],
    cbam_rates: list[float],
    focus_regions: tuple[int, ...],
    region_names: dict[int, str],
    eu_idx: int,
    setup_n: int,
    out_dir: Path,
):
    baseline_dirty_share = float(
        np.mean(
            [
                next(r["base_dirty_eu_share"] for r in rows if r["region"] == reg_id)
                for reg_id in focus_regions
            ]
        )
    )
    baseline_clean_share = float(
        np.mean(
            [
                next(r["base_clean_eu_share"] for r in rows if r["region"] == reg_id)
                for reg_id in focus_regions
            ]
        )
    )

    print("\n=== Focus-Exporter Summary (mean across focus regions & seeds) ===")
    print(
        f"{'Regime':<16} {'DirtyOff':>9} {'DirtyOn':>9} {'dDirty(pp)':>11} "
        f"{'CleanOn-Off':>12} {'MuOff':>7} {'MuOn':>7} {'dMu':>7} {'EU_RevOn':>9}"
    )
    summary_rows = []
    for reg in regimes:
        by_rate = {}
        for rate in cbam_rates:
            sub = [
                r
                for r in rows
                if r["regime"] == reg.name
                and abs(r["cbam_rate"] - rate) < 1e-9
                and r["is_focus"] == 1
            ]
            eu_sub = [
                r
                for r in rows
                if r["regime"] == reg.name
                and abs(r["cbam_rate"] - rate) < 1e-9
                and r["region"] == eu_idx
            ]
            by_rate[rate] = {
                "dirty": float(np.mean([r["dirty_eu_share"] for r in sub])) if sub else np.nan,
                "clean": float(np.mean([r["clean_eu_share"] for r in sub])) if sub else np.nan,
                "mu": float(np.mean([r["mitigation_rate"] for r in sub])) if sub else np.nan,
                "eu_rev": float(np.mean([r["cbam_revenue"] for r in eu_sub])) if eu_sub else np.nan,
            }
        off = by_rate.get(0.0, {"dirty": np.nan, "clean": np.nan, "mu": np.nan, "eu_rev": np.nan})
        on = by_rate.get(1.0, {"dirty": np.nan, "clean": np.nan, "mu": np.nan, "eu_rev": np.nan})
        d_dirty_pp = 100.0 * (on["dirty"] - off["dirty"])
        d_clean_pp = 100.0 * (on["clean"] - off["clean"])
        d_mu = on["mu"] - off["mu"]
        print(
            f"{reg.name:<16} {off['dirty']:9.3f} {on['dirty']:9.3f} {d_dirty_pp:11.2f} "
            f"{d_clean_pp:11.2f}pp {off['mu']:7.3f} {on['mu']:7.3f} {d_mu:7.3f} {on['eu_rev']:9.3f}"
        )
        summary_rows.append(
            {
                "regime": reg.name,
                "dirty_off": off["dirty"],
                "dirty_on": on["dirty"],
                "delta_dirty_pp": d_dirty_pp,
                "delta_clean_pp": d_clean_pp,
                "mu_off": off["mu"],
                "mu_on": on["mu"],
                "delta_mu": d_mu,
                "eu_rev_on": on["eu_rev"],
            }
        )

    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Per-region breakdown
    print("\n=== Per-Region Breakdown (mean across seeds) ===")
    print(
        f"{'Regime':<15} {'Region':<15} {'Base':>6} {'DirtyOff':>8} {'DirtyOn':>8} "
        f"{'dDirty(pp)':>10} {'MuOff':>6} {'MuOn':>6} {'CBAM_On':>8}"
    )
    region_rows = []
    for reg in regimes:
        for region in focus_regions:
            off_sub = [
                r
                for r in rows
                if r["regime"] == reg.name
                and abs(r["cbam_rate"] - 0.0) < 1e-9
                and r["region"] == region
            ]
            on_sub = [
                r
                for r in rows
                if r["regime"] == reg.name
                and abs(r["cbam_rate"] - 1.0) < 1e-9
                and r["region"] == region
            ]
            base_s = float(off_sub[0]["base_dirty_eu_share"]) if off_sub else np.nan
            d_off = float(np.mean([r["dirty_eu_share"] for r in off_sub])) if off_sub else np.nan
            d_on = float(np.mean([r["dirty_eu_share"] for r in on_sub])) if on_sub else np.nan
            mu_off = float(np.mean([r["mitigation_rate"] for r in off_sub])) if off_sub else np.nan
            mu_on = float(np.mean([r["mitigation_rate"] for r in on_sub])) if on_sub else np.nan
            cbam_on = float(np.mean([r["cbam_cost"] for r in on_sub])) if on_sub else np.nan
            d_pp = 100.0 * (d_on - d_off)
            rname = region_names.get(region, f"region-{region}")
            print(
                f"{reg.name:<15} {rname:<15} {base_s:6.3f} {d_off:8.3f} {d_on:8.3f} "
                f"{d_pp:10.2f} {mu_off:6.3f} {mu_on:6.3f} {cbam_on:8.4f}"
            )
            region_rows.append(
                {
                    "regime": reg.name,
                    "region": region,
                    "region_name": rname,
                    "base_dirty_eu_share": base_s,
                    "dirty_off": d_off,
                    "dirty_on": d_on,
                    "delta_dirty_pp": d_pp,
                    "mu_off": mu_off,
                    "mu_on": mu_on,
                    "delta_mu": mu_on - mu_off,
                    "cbam_cost_on": cbam_on,
                }
            )

    region_csv = out_dir / "summary_by_region.csv"
    with region_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(region_rows[0].keys()))
        writer.writeheader()
        writer.writerows(region_rows)

    plot_path = out_dir / "factorial_summary.png"
    plot_factorial(
        rows=rows,
        regimes=regimes,
        cbam_rates=cbam_rates,
        focus_regions=focus_regions,
        baseline_dirty_share=baseline_dirty_share,
        baseline_clean_share=baseline_clean_share,
        setup_n=setup_n,
        out_path=plot_path,
    )
    region_plot = out_dir / "factorial_by_region.png"
    plot_by_region(
        rows=rows,
        regimes=regimes,
        cbam_rates=cbam_rates,
        focus_regions=focus_regions,
        region_names=region_names,
        setup_n=setup_n,
        out_path=region_plot,
    )
    print(
        f"\nSaved: {summary_path}\nSaved: {region_csv}\n"
        f"Saved: {plot_path}\nSaved: {region_plot}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=int, choices=(3, 9), default=3)
    parser.add_argument(
        "--regimes",
        type=str,
        default="R0_free,R2_eps2.0,R2_eps5.6,R3_eps2.0_k0.5",
        help=f"Comma-separated subset of {list(ALL_REGIMES)}.",
    )
    parser.add_argument("--cbam-rates", type=str, default="0.0,1.0")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--penalty", type=float, default=0.0)
    parser.add_argument("--persistence", type=float, default=0.55)
    parser.add_argument("--transition-cost", type=float, default=10.0)
    parser.add_argument("--diff-reward", action="store_true", default=False)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--plot-only",
        type=Path,
        default=None,
        help="Path to an existing results.csv to re-summarize and re-plot without training.",
    )
    args = parser.parse_args()

    cfg = SETUPS[args.setup]
    eu_idx = cfg["eu"]
    focus_regions = cfg["focus_regions"]

    if args.plot_only is not None:
        rows = load_results_csv(args.plot_only)
        seen_regimes = list(dict.fromkeys(r["regime"] for r in rows))
        regimes = [ALL_REGIMES[name] for name in seen_regimes]
        cbam_rates = sorted({r["cbam_rate"] for r in rows})
        out_dir = args.out_dir or args.plot_only.parent
        summarize_and_plot(
            rows=rows,
            regimes=regimes,
            cbam_rates=cbam_rates,
            focus_regions=focus_regions,
            region_names=cfg["names"],
            eu_idx=eu_idx,
            setup_n=args.setup,
            out_dir=out_dir,
        )
        return

    jym.enable_compilation_cache()

    regimes = [ALL_REGIMES[name.strip()] for name in args.regimes.split(",")]
    cbam_rates = [float(x.strip()) for x in args.cbam_rates.split(",")]
    seeds = [int(x.strip()) for x in args.seeds.split(",")]

    out_dir = args.out_dir or (
        REPO_ROOT
        / "outputs"
        / f"marl_costly_diversion_{args.setup}r_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    fieldnames = [
        "regime",
        "cbam_rate",
        "seed",
        "region",
        "region_name",
        "is_focus",
        "base_dirty_eu_share",
        "base_clean_eu_share",
        "dirty_eu_share",
        "clean_eu_share",
        "mitigation_rate",
        "cbam_cost",
        "cbam_revenue",
        "diversion_cost",
        "utility",
        "trade_income",
    ]

    params = load_params(cfg["params"])
    data = load_mrio(cfg["bundle"], sectors="dirty", emissions_scope="direct")
    base_dest = np.asarray(data.destination_shares)
    baseline_dirty_share = float(np.mean([base_dest[r, 0, eu_idx] for r in focus_regions]))
    baseline_clean_share = float(np.mean([base_dest[r, 1, eu_idx] for r in focus_regions]))

    print(
        f"Stage-B MARL Factorial | setup={args.setup}r | EU={eu_idx} | "
        f"timesteps={args.timesteps:,} | seeds={seeds} | penalty={args.penalty} | "
        f"diff_reward={args.diff_reward}"
    )
    print(
        f"Eora2 focus-region baseline EU shares: dirty={baseline_dirty_share:.3f}, "
        f"clean={baseline_clean_share:.3f}\n"
    )

    rows = []
    total_runs = len(regimes) * len(cbam_rates) * len(seeds)
    run_idx = 0

    for regime in regimes:
        for rate in cbam_rates:
            env = build_train_env(
                params=params,
                data=data,
                eu_idx=eu_idx,
                regime=regime,
                cbam_rate=rate,
                penalty=args.penalty,
                diff_reward=args.diff_reward,
                persistence=args.persistence,
                transition_cost=args.transition_cost,
            )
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
                normalize_rewards=not args.diff_reward,
                callbacks=(Callback(print_returns, 0.25),),
            )
            for seed in seeds:
                run_idx += 1
                t0 = time.time()
                train_key, eval_key = jax.random.split(jax.random.PRNGKey(seed))
                agent, _ = jym.precompile(ppo.train, train_key, env)()
                metrics = eval_agent_metrics(
                    env, agent, eval_key, eu_idx, args.eval_episodes
                )
                elapsed = time.time() - t0

                focus_dirty = float(
                    np.mean([metrics["dirty_eu_share"][r] for r in focus_regions])
                )
                focus_mu = float(
                    np.mean([metrics["mitigation_rate"][r] for r in focus_regions])
                )
                focus_div = float(
                    np.sum([metrics["diversion_cost"][r] for r in focus_regions])
                )
                eu_rev = float(metrics["cbam_revenue"][eu_idx])
                print(
                    f"[{run_idx:2d}/{total_runs}] {regime.name:<15} cbam={rate:.1f} "
                    f"seed={seed} | dirty_EU={focus_dirty:.3f} mu={focus_mu:.3f} "
                    f"EU_rev={eu_rev:.3f} div_cost={focus_div:.4f} ({elapsed:.1f}s)",
                    flush=True,
                )

                run_rows = []
                for r in range(params.num_regions):
                    run_rows.append(
                        {
                            "regime": regime.name,
                            "cbam_rate": rate,
                            "seed": seed,
                            "region": r,
                            "region_name": cfg["names"].get(r, f"region-{r}"),
                            "is_focus": int(r in focus_regions),
                            "base_dirty_eu_share": float(base_dest[r, 0, eu_idx]),
                            "base_clean_eu_share": float(base_dest[r, 1, eu_idx]),
                            "dirty_eu_share": float(metrics["dirty_eu_share"][r]),
                            "clean_eu_share": float(metrics["clean_eu_share"][r]),
                            "mitigation_rate": float(metrics["mitigation_rate"][r]),
                            "cbam_cost": float(metrics["cbam_cost"][r]),
                            "cbam_revenue": float(metrics["cbam_revenue"][r]),
                            "diversion_cost": float(metrics["diversion_cost"][r]),
                            "utility": float(metrics["utility"][r]),
                            "trade_income": float(metrics["trade_income"][r]),
                        }
                    )
                rows.extend(run_rows)
                # Flush incrementally after every completed run
                write_header = not csv_path.exists()
                with csv_path.open("a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    if write_header:
                        writer.writeheader()
                    writer.writerows(run_rows)

    print(f"\nSaved: {csv_path}")
    summarize_and_plot(
        rows=rows,
        regimes=regimes,
        cbam_rates=cbam_rates,
        focus_regions=focus_regions,
        region_names=cfg["names"],
        eu_idx=eu_idx,
        setup_n=args.setup,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
