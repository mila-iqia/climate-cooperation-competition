"""Stage-B MARL factorial: Endogenous EU CBAM design (Scope x Depth) vs. costly diversion.

Trains jaxnasium PPO agents on the 9-region Eora2 vulnerability setup with
`sectors="dirty-specific"` (8 sectors) and `load_embodied=True`, letting the EU
agent choose `cbam_scope` (None / Core CBAM / Extended Dirty / All Sectors) and
`cbam_depth` (Direct / Blend / Embodied) every step while exporters choose
savings, mitigation, and bilateral export reallocation.

Usage:
    # Quick 1-seed smoke test
    uv run python scripts/validation/marl_cbam_design_factorial.py \
        --trade-regimes R2_eps2.0 --mrv-regimes Central_RoO --seeds 0 --timesteps 50000

    # Full Phase 3 factorial (3 trade x 3 MRV x 3 seeds = 27 runs)
    uv run python scripts/validation/marl_cbam_design_factorial.py \
        --timesteps 500000 --seeds 0,1,2
"""

import matplotlib

matplotlib.use("Agg")

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxnasium as jym
import matplotlib.pyplot as plt
import numpy as np
from jaxnasium.algorithms import PPO
from jaxnasium.algorithms.core import Callback

from rice_n import Rice, components, load_params, wrappers
from rice_n.experiment import print_returns
from rice_n.params import load_mrio, sector_scope_tiers

REPO_ROOT = Path(__file__).resolve().parents[2]
EU_REGION = 3
EU_SCHEDULE = (0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.80, 0.90, 1.0)
FOCUS_REGIONS = (1, 2, 4, 5, 6, 7, 8)  # non-EU, non-RoW
REGION_NAMES = {
    0: "RoW",
    1: "Russia+Eurasia",
    2: "MENA",
    3: "EU",
    4: "SSA-Mining",
    5: "Americas",
    6: "SE Asia",
    7: "China",
    8: "India",
}
SCOPE_NAMES = ("None", "Core", "ExtDirty", "All")
DEPTH_NAMES = ("Direct", "Blend", "Embodied")
STATIC_BENCHMARKS = (
    ("none_direct", 0, 0),
    ("core_direct", 1, 0),
    ("all_embodied", 3, 2),
)


@dataclass(frozen=True)
class TradeRegime:
    name: str
    pay_for_trade: bool
    elasticity: float | None
    diversion_cost_coef: float


@dataclass(frozen=True)
class MRVRegime:
    name: str
    c0: float
    alpha: float
    beta: float


ALL_TRADE_REGIMES = {
    "R2_eps2.0": TradeRegime("R2_eps2.0", True, 2.0, 0.0),
    "R2_eps5.6": TradeRegime("R2_eps5.6", True, 5.6, 0.0),
    "R3_eps2.0_k0.5": TradeRegime("R3_eps2.0_k0.5", True, 2.0, 0.5),
}

ALL_MRV_REGIMES = {
    "Null": MRVRegime("Null", 0.0, 0.0, 0.0),
    "Low_MRV": MRVRegime("Low_MRV", 0.004, 1.0, 2.0),
    "Central_RoO": MRVRegime("Central_RoO", 0.008, 2.0, 3.0),
    "High_NTB": MRVRegime("High_NTB", 0.015, 2.5, 4.0),
}


class MaskEUNuisanceActions(wrappers.RiceWrapper):
    """Mask EU's export_reallocation to baseline 0.5 and schedule-overridden mitigation_rate.

    Removes 73 nuisance discrete action heads from the EU policy gradient and entropy
    bonus so PPO focuses on savings_rate, cbam_scope, and cbam_depth.
    """

    eu_region: int = eqx.field(static=True)

    def action_masks(self, state):
        masks = dict(self._env.action_masks(state))
        levels = jnp.arange(self.num_action_levels)
        if "export_reallocation" in masks:
            baseline_level = levels == (self.num_action_levels // 2)
            eu_mask = jnp.broadcast_to(
                baseline_level[None, :],
                masks["export_reallocation"].shape[1:],
            )
            masks["export_reallocation"] = masks["export_reallocation"].at[
                self.eu_region
            ].set(eu_mask)
        if "mitigation_rate" in masks:
            masks["mitigation_rate"] = masks["mitigation_rate"].at[
                self.eu_region
            ].set(levels == 0)
        return masks


def build_env(
    params,
    data,
    scope_masks: tuple[tuple[float, ...], ...],
    trade_regime: TradeRegime,
    mrv_regime: MRVRegime,
    climate_weight: float,
    cbam_rate: float,
    persistence: float,
    transition_cost: float,
    diff_reward: bool,
    fix_eu_exports: bool = False,
    fixed_eu_design: tuple[int, int] | None = None,
):
    env = Rice(
        params=params,
        abatement_cost_fn=components.TransitionCostAbatement(
            coefficient=transition_cost
        ),
        consumption_fn=components.ArmingtonConsumption(0.9),
        trade=components.MRIOTrade(
            data=data,
            cbam=components.DifferentialCBAM(EU_REGION),
            cbam_tariff_rate=cbam_rate,
            persistence=persistence,
            pay_for_trade=trade_regime.pay_for_trade,
            trade_demand_elasticity=trade_regime.elasticity,
            diversion_cost_coef=trade_regime.diversion_cost_coef,
            mrv_cost_coef=mrv_regime.c0,
            mrv_scope_multiplier=mrv_regime.alpha,
            mrv_depth_multiplier=mrv_regime.beta,
        ),
        num_action_levels=10,
    )
    env = wrappers.MitigationSchedule(env, EU_REGION, EU_SCHEDULE)
    env = wrappers.EndogenousCBAMDesign(
        env,
        eu_region=EU_REGION,
        scope_masks=scope_masks,
        climate_weight=climate_weight,
    )
    if fix_eu_exports:
        env = MaskEUNuisanceActions(env, eu_region=EU_REGION)
    if fixed_eu_design is not None:
        scope_idx, depth_idx = fixed_eu_design
        env = wrappers.FixedActions(
            env,
            {
                f"region-{EU_REGION:02d}": {
                    "cbam_scope": scope_idx,
                    "cbam_depth": depth_idx,
                }
            },
        )
    if diff_reward:
        env = wrappers.DiffReward(env)
    env = jym.StackActionSpaceWrapper(env)
    env = jym.LogWrapper(env)
    return env


def episode_global_emissions(ep: dict[str, np.ndarray], params) -> np.ndarray:
    """Reconstruct realized per-step global emissions [T] (works for DiceCarbon & FairCarbon)."""
    intensities = np.concatenate(
        [params.xsigma_0[None, :], ep["intensity_all_regions"][:-1]], axis=0
    )
    industrial = np.sum(
        intensities
        * (1.0 - ep["mitigation_rates_all_regions"])
        * ep["production_all_regions"],
        axis=1,
    )
    return industrial + params.num_regions * ep["global_land_emissions"]


def _episode_info(state, decisions, rewards) -> dict:
    return {
        "episode": {
            "trade_flows": state["trade_flows"],
            "gross_imports": state["gross_imports"],
            "mitigation_rates_all_regions": state["mitigation_rates_all_regions"],
            "intensity_all_regions": state["intensity_all_regions"],
            "production_all_regions": state["production_all_regions"],
            "global_land_emissions": state["global_land_emissions"],
            "global_temperature": state["global_temperature"],
            "cbam_cost_all_regions": state["cbam_cost_all_regions"],
            "cbam_revenue": state["cbam_revenue"],
            "mrv_cost_all_regions": state["mrv_cost_all_regions"],
            "diversion_cost_all_regions": state["diversion_cost_all_regions"],
            "utility_all_regions": state["utility_all_regions"],
            "trade_income_all_regions": state["trade_income_all_regions"],
            "cbam_scope_choice": state["cbam_scope_choice"],
            "cbam_depth_choice": state["cbam_depth_choice"],
        }
    }


@eqx.filter_jit
def _play_batch(env, agent, keys):
    def _single(key):
        def step(carry, _):
            key, obs, state = carry
            key, action_key, step_key = jax.random.split(key, 3)
            action = agent.get_action(action_key, obs)
            timestep, state = env.step(step_key, state, action)
            return (key, timestep.observation, state), timestep.info["episode"]

        obs, state = env.reset(key)
        return jax.lax.scan(step, (key, obs, state), length=env.episode_length)[1]

    return jax.vmap(_single)(keys)


def _with_eval_info(env):
    return eqx.tree_at(
        lambda e: e.info_fn,
        env,
        _episode_info,
        is_leaf=lambda leaf: leaf is None,
    )


def eval_agent(
    env,
    benchmark_envs: dict[str, object],
    agent,
    eval_key,
    params,
    dirty_indices: np.ndarray,
    clean_index: int,
    num_episodes: int,
):
    """Evaluate trained agent and compute exploitability against static EU benchmarks."""
    keys = jax.random.split(eval_key, num_episodes)
    eps = jax.tree.map(np.asarray, _play_batch(env, agent, keys))
    accum_region = None
    accum_traj = None

    for i in range(num_episodes):
        ep = jax.tree.map(lambda a: a[i], eps)
        flows = ep["trade_flows"]  # [T, from, to, sector]
        dirty_flows = flows[:, :, :, dirty_indices].sum(axis=3)
        dirty_share = dirty_flows[:, :, EU_REGION] / (
            dirty_flows.sum(axis=2) + 1e-12
        )
        clean_flows = flows[:, :, :, clean_index]
        clean_share = clean_flows[:, :, EU_REGION] / (
            clean_flows.sum(axis=2) + 1e-12
        )
        tail = slice(-5, None)
        g_em = episode_global_emissions(ep, params)

        region_metrics = {
            "dirty_eu_share": dirty_share[tail].mean(axis=0),
            "clean_eu_share": clean_share[tail].mean(axis=0),
            "mitigation_rate": ep["mitigation_rates_all_regions"][tail].mean(axis=0),
            "cbam_cost": ep["cbam_cost_all_regions"].sum(axis=0),
            "cbam_revenue": ep["cbam_revenue"].sum(axis=0),
            "mrv_cost": ep["mrv_cost_all_regions"].sum(axis=0),
            "diversion_cost": ep["diversion_cost_all_regions"].sum(axis=0),
            "utility": ep["utility_all_regions"].sum(axis=0),
            "trade_income": ep["trade_income_all_regions"].sum(axis=0),
            "eu_imports": ep["gross_imports"].sum(axis=2).sum(axis=0),
        }
        traj_metrics = {
            "scope_choice": ep["cbam_scope_choice"].astype(np.float64),
            "depth_choice": ep["cbam_depth_choice"].astype(np.float64),
            "eu_cbam_revenue": ep["cbam_revenue"][:, EU_REGION],
            "eu_mrv_cost": ep["mrv_cost_all_regions"][:, EU_REGION],
            "eu_imports": ep["gross_imports"][:, EU_REGION, :].sum(axis=1),
            "eu_utility": ep["utility_all_regions"][:, EU_REGION],
            "global_emissions": g_em,
            "temp_2115": ep["global_temperature"][:, 0],
        }
        if accum_region is None:
            accum_region = {m: v.copy() for m, v in region_metrics.items()}
            accum_traj = {m: v.copy() for m, v in traj_metrics.items()}
        else:
            for m, v in region_metrics.items():
                accum_region[m] += v
            for m, v in traj_metrics.items():
                accum_traj[m] += v

    bench_mean = {}
    for bname, benv in benchmark_envs.items():
        beps = jax.tree.map(np.asarray, _play_batch(benv, agent, keys))
        bench_mean[bname] = float(
            beps["utility_all_regions"][:, :, EU_REGION].sum(axis=1).mean()
        )

    region_mean = {m: v / num_episodes for m, v in accum_region.items()}
    traj_mean = {m: v / num_episodes for m, v in accum_traj.items()}
    return region_mean, traj_mean, bench_mean


def plot_eu_design_trajectories(
    traj_rows: list[dict],
    trade_regimes: list[TradeRegime],
    mrv_regimes: list[MRVRegime],
    out_path: Path,
):
    nrows = len(trade_regimes)
    ncols = 2  # Left: cbam_scope, Right: cbam_depth
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(11.5, 3.2 * nrows), squeeze=False, sharex=True
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for r_idx, treg in enumerate(trade_regimes):
        ax_s = axes[r_idx][0]
        ax_d = axes[r_idx][1]
        for m_idx, mreg in enumerate(mrv_regimes):
            sub = [
                row
                for row in traj_rows
                if row["trade_regime"] == treg.name
                and row["mrv_regime"] == mreg.name
            ]
            if not sub:
                continue
            steps = sorted({int(row["step"]) for row in sub})
            s_mean, s_std, d_mean, d_std = [], [], [], []
            for st in steps:
                s_vals = [float(row["scope_choice"]) for row in sub if int(row["step"]) == st]
                d_vals = [float(row["depth_choice"]) for row in sub if int(row["step"]) == st]
                s_mean.append(np.mean(s_vals))
                s_std.append(np.std(s_vals) if len(s_vals) > 1 else 0.0)
                d_mean.append(np.mean(d_vals))
                d_std.append(np.std(d_vals) if len(d_vals) > 1 else 0.0)
            steps_arr = np.asarray(steps)
            s_mean, s_std = np.asarray(s_mean), np.asarray(s_std)
            d_mean, d_std = np.asarray(d_mean), np.asarray(d_std)
            c = colors[m_idx % len(colors)]

            ax_s.plot(steps_arr, s_mean, marker="o", markersize=3, color=c, label=mreg.name)
            ax_s.fill_between(steps_arr, s_mean - s_std, s_mean + s_std, color=c, alpha=0.15)

            ax_d.plot(steps_arr, d_mean, marker="s", markersize=3, color=c, label=mreg.name)
            ax_d.fill_between(steps_arr, d_mean - d_std, d_mean + d_std, color=c, alpha=0.15)

        ax_s.set_yticks(range(len(SCOPE_NAMES)))
        ax_s.set_yticklabels(SCOPE_NAMES, fontsize=8)
        ax_s.set_ylim(-0.2, len(SCOPE_NAMES) - 0.8)
        ax_s.set_ylabel(f"{treg.name}\nScope", fontsize=9)
        ax_s.grid(alpha=0.25)

        ax_d.set_yticks(range(len(DEPTH_NAMES)))
        ax_d.set_yticklabels(DEPTH_NAMES, fontsize=8)
        ax_d.set_ylim(-0.2, len(DEPTH_NAMES) - 0.8)
        ax_d.set_ylabel("Depth", fontsize=9)
        ax_d.grid(alpha=0.25)

    axes[0][0].set_title("Learned EU CBAM Sector Scope Over Horizon", fontsize=10)
    axes[0][1].set_title("Learned EU CBAM Emissions Depth Over Horizon", fontsize=10)
    axes[0][1].legend(loc="best", fontsize=8)
    axes[-1][0].set_xlabel("Model Step (5-year intervals)")
    axes[-1][1].set_xlabel("Model Step (5-year intervals)")
    fig.suptitle("Endogenous EU CBAM Design Trajectories (mean ± 1 SD across seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_exporter_response_by_region(
    rows: list[dict],
    trade_regimes: list[TradeRegime],
    mrv_regimes: list[MRVRegime],
    out_path: Path,
):
    n_reg = len(FOCUS_REGIONS)
    ncols = 4
    nrows = int(np.ceil(n_reg / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows), squeeze=False
    )
    x = np.arange(len(trade_regimes))
    width = 0.78 / max(len(mrv_regimes), 1)

    for idx, region in enumerate(FOCUS_REGIONS):
        ax = axes[idx // ncols][idx % ncols]
        base_vals = [float(r["base_dirty_eu_share"]) for r in rows if int(r["region"]) == region]
        base_line = base_vals[0] if base_vals else None
        for m_idx, mreg in enumerate(mrv_regimes):
            means, stds = [], []
            for treg in trade_regimes:
                vals = [
                    float(r["dirty_eu_share"])
                    for r in rows
                    if r["trade_regime"] == treg.name
                    and r["mrv_regime"] == mreg.name
                    and int(r["region"]) == region
                ]
                means.append(float(np.mean(vals)) if vals else np.nan)
                stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
            offset = (m_idx - (len(mrv_regimes) - 1) / 2.0) * width
            ax.bar(x + offset, means, width, yerr=stds, capsize=2.5, label=mreg.name, alpha=0.9)
        if base_line is not None:
            ax.axhline(base_line, color="gray", linestyle="--", linewidth=1.0, label="Eora2 base")
        ax.set_xticks(x)
        ax.set_xticklabels([t.name for t in trade_regimes], rotation=20, ha="right", fontsize=7.5)
        ax.set_title(REGION_NAMES[region], fontsize=9.5)
        ax.set_ylabel("Dirty EU share (last 5)", fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    for idx in range(n_reg, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    axes[0][0].legend(loc="best", fontsize=7.5)
    fig.suptitle(
        "Per-Region Dirty EU Export Share Under Endogenous EU CBAM Design",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize_and_plot(
    rows: list[dict],
    traj_rows: list[dict],
    trade_regimes: list[TradeRegime],
    mrv_regimes: list[MRVRegime],
    out_dir: Path,
):
    print("\n=== Phase 3 Endogenous CBAM Design Summary (mean across seeds) ===")
    print(
        f"{'Trade':<15} {'MRV':<12} {'Scope':>6} {'S_earl':>6} {'S_late':>6} "
        f"{'Depth':>6} {'D_earl':>6} {'D_late':>6} {'EU_U':>8} "
        f"{'dU_None':>8} {'dU_Core':>8} {'dU_AllE':>8} {'EU_Rev':>7} {'MRV$':>7} {'T2115':>6}"
    )
    summary_rows = []
    for treg in trade_regimes:
        for mreg in mrv_regimes:
            eu_rows = [
                r
                for r in rows
                if r["trade_regime"] == treg.name
                and r["mrv_regime"] == mreg.name
                and int(r["region"]) == EU_REGION
            ]
            focus_rows = [
                r
                for r in rows
                if r["trade_regime"] == treg.name
                and r["mrv_regime"] == mreg.name
                and int(r["is_focus"]) == 1
            ]
            t_sub = [
                t
                for t in traj_rows
                if t["trade_regime"] == treg.name
                and t["mrv_regime"] == mreg.name
            ]
            if not eu_rows:
                continue
            early = [t for t in t_sub if int(t["step"]) < 5]
            late = [t for t in t_sub if int(t["step"]) >= 15]

            s_mean = float(np.mean([float(t["scope_choice"]) for t in t_sub]))
            s_early = float(np.mean([float(t["scope_choice"]) for t in early])) if early else np.nan
            s_late = float(np.mean([float(t["scope_choice"]) for t in late])) if late else np.nan
            d_mean = float(np.mean([float(t["depth_choice"]) for t in t_sub]))
            d_early = float(np.mean([float(t["depth_choice"]) for t in early])) if early else np.nan
            d_late = float(np.mean([float(t["depth_choice"]) for t in late])) if late else np.nan

            eu_u = float(np.mean([float(r["utility"]) for r in eu_rows]))
            du_none = float(np.mean([float(r["utility"]) - float(r["bench_none_direct_u"]) for r in eu_rows]))
            du_core = float(np.mean([float(r["utility"]) - float(r["bench_core_direct_u"]) for r in eu_rows]))
            du_alle = float(np.mean([float(r["utility"]) - float(r["bench_all_embodied_u"]) for r in eu_rows]))
            eu_rev = float(np.mean([float(r["cbam_revenue"]) for r in eu_rows]))
            eu_mrv = float(np.mean([float(r["mrv_cost"]) for r in eu_rows]))
            eu_imp = float(np.mean([float(r["eu_imports"]) for r in eu_rows]))
            g_em = float(np.mean([float(r["global_emissions"]) for r in eu_rows]))
            t2115 = float(np.mean([float(r["temp_2115"]) for r in eu_rows]))
            dirty_s = float(np.mean([float(r["dirty_eu_share"]) for r in focus_rows]))
            mu_s = float(np.mean([float(r["mitigation_rate"]) for r in focus_rows]))

            print(
                f"{treg.name:<15} {mreg.name:<12} {s_mean:6.2f} {s_early:6.2f} {s_late:6.2f} "
                f"{d_mean:6.2f} {d_early:6.2f} {d_late:6.2f} {eu_u:8.4f} "
                f"{du_none:+8.4f} {du_core:+8.4f} {du_alle:+8.4f} "
                f"{eu_rev:7.3f} {eu_mrv:7.3f} {t2115:6.2f}"
            )
            summary_rows.append(
                {
                    "trade_regime": treg.name,
                    "mrv_regime": mreg.name,
                    "mean_scope": s_mean,
                    "early_scope": s_early,
                    "late_scope": s_late,
                    "mean_depth": d_mean,
                    "early_depth": d_early,
                    "late_depth": d_late,
                    "eu_utility": eu_u,
                    "delta_u_vs_none_direct": du_none,
                    "delta_u_vs_core_direct": du_core,
                    "delta_u_vs_all_embodied": du_alle,
                    "eu_cbam_revenue": eu_rev,
                    "eu_mrv_cost": eu_mrv,
                    "eu_physical_imports": eu_imp,
                    "global_emissions": g_em,
                    "temp_2115": t2115,
                    "focus_dirty_eu_share": dirty_s,
                    "focus_mitigation_rate": mu_s,
                }
            )

    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    traj_plot = out_dir / "eu_design_trajectories.png"
    plot_eu_design_trajectories(traj_rows, trade_regimes, mrv_regimes, traj_plot)

    region_plot = out_dir / "exporter_response_by_region.png"
    plot_exporter_response_by_region(rows, trade_regimes, mrv_regimes, region_plot)

    print(
        f"\nSaved: {summary_path}\nSaved: {traj_plot}\nSaved: {region_plot}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trade-regimes",
        type=str,
        default="R2_eps2.0,R2_eps5.6,R3_eps2.0_k0.5",
        help=f"Comma-separated subset of {list(ALL_TRADE_REGIMES)}.",
    )
    parser.add_argument(
        "--mrv-regimes",
        type=str,
        default="Null,Central_RoO,High_NTB",
        help=f"Comma-separated subset of {list(ALL_MRV_REGIMES)}.",
    )
    parser.add_argument("--climate-weight", type=float, default=0.0)
    parser.add_argument("--cbam-rate", type=float, default=1.0)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--persistence", type=float, default=0.55)
    parser.add_argument("--transition-cost", type=float, default=10.0)
    parser.add_argument("--diff-reward", action="store_true", default=False)
    parser.add_argument(
        "--fix-eu-exports",
        action="store_true",
        default=False,
        help="Mask EU export_reallocation to baseline 0.5 and mitigation_rate to 0.",
    )
    parser.add_argument("--ent-coef-start", type=float, default=0.01)
    parser.add_argument("--ent-coef-end", type=float, default=0.001)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--plot-only",
        type=Path,
        default=None,
        help="Existing run directory containing results.csv and trajectories.csv.",
    )
    args = parser.parse_args()

    if args.plot_only is not None:
        with (args.plot_only / "results.csv").open("r", newline="") as f:
            rows = list(csv.DictReader(f))
        with (args.plot_only / "trajectories.csv").open("r", newline="") as f:
            traj_rows = list(csv.DictReader(f))
        trade_regimes = [
            ALL_TRADE_REGIMES[name]
            for name in dict.fromkeys(r["trade_regime"] for r in rows)
        ]
        mrv_regimes = [
            ALL_MRV_REGIMES[name]
            for name in dict.fromkeys(r["mrv_regime"] for r in rows)
        ]
        summarize_and_plot(
            rows, traj_rows, trade_regimes, mrv_regimes, args.out_dir or args.plot_only
        )
        return

    jym.enable_compilation_cache()

    trade_regimes = [
        ALL_TRADE_REGIMES[name.strip()] for name in args.trade_regimes.split(",")
    ]
    mrv_regimes = [
        ALL_MRV_REGIMES[name.strip()] for name in args.mrv_regimes.split(",")
    ]
    seeds = [int(x.strip()) for x in args.seeds.split(",")]

    out_dir = args.out_dir or (
        REPO_ROOT
        / "outputs"
        / f"marl_cbam_design_9r_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "results.csv"
    traj_csv = out_dir / "trajectories.csv"

    params = load_params(REPO_ROOT / "src/rice_n/params/9_regions_vuln")
    data = load_mrio(
        REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_9/mrio_bundle.npz",
        sectors="dirty-specific",
        emissions_scope="direct",
        load_embodied=True,
    )
    scope_masks = tuple(
        tuple(float(v) for v in row) for row in sector_scope_tiers(data.sectors)
    )
    dirty_indices = np.array(
        [i for i, s in enumerate(data.sectors) if s != "other"], dtype=int
    )
    clean_index = data.sectors.index("other")

    # Baseline export-weighted dirty and clean EU shares per region
    exp_vol = np.asarray(data.output_shares) * np.asarray(data.export_shares)
    dest = np.asarray(data.destination_shares)
    dirty_weights = exp_vol[:, dirty_indices]
    base_dirty_eu = (
        (dest[:, dirty_indices, EU_REGION] * dirty_weights).sum(axis=1)
        / np.maximum(dirty_weights.sum(axis=1), 1e-12)
    )
    base_clean_eu = dest[:, clean_index, EU_REGION]

    result_fields = [
        "trade_regime",
        "mrv_regime",
        "climate_weight",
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
        "mrv_cost",
        "diversion_cost",
        "utility",
        "trade_income",
        "eu_imports",
        "global_emissions",
        "temp_2115",
        "bench_none_direct_u",
        "bench_core_direct_u",
        "bench_all_embodied_u",
    ]
    traj_fields = [
        "trade_regime",
        "mrv_regime",
        "climate_weight",
        "seed",
        "step",
        "scope_choice",
        "depth_choice",
        "eu_cbam_revenue",
        "eu_mrv_cost",
        "eu_imports",
        "eu_utility",
        "global_emissions",
        "temp_2115",
    ]

    print(
        f"Phase 3 MARL Factorial: Endogenous EU CBAM Design (9-region, 8 sectors)\n"
        f"  trade={args.trade_regimes} | mrv={args.mrv_regimes} | "
        f"climate_weight={args.climate_weight} | timesteps={args.timesteps:,} | seeds={seeds}\n"
        f"  output={out_dir}\n"
    )

    rows, traj_rows = [], []
    total_runs = len(trade_regimes) * len(mrv_regimes) * len(seeds)
    run_idx = 0

    for treg in trade_regimes:
        for mreg in mrv_regimes:
            env = build_env(
                params=params,
                data=data,
                scope_masks=scope_masks,
                trade_regime=treg,
                mrv_regime=mreg,
                climate_weight=args.climate_weight,
                cbam_rate=args.cbam_rate,
                persistence=args.persistence,
                transition_cost=args.transition_cost,
                diff_reward=args.diff_reward,
                fix_eu_exports=args.fix_eu_exports,
            )
            eval_env = _with_eval_info(env)
            benchmark_envs = {
                bname: _with_eval_info(
                    build_env(
                        params=params,
                        data=data,
                        scope_masks=scope_masks,
                        trade_regime=treg,
                        mrv_regime=mreg,
                        climate_weight=args.climate_weight,
                        cbam_rate=args.cbam_rate,
                        persistence=args.persistence,
                        transition_cost=args.transition_cost,
                        diff_reward=args.diff_reward,
                        fix_eu_exports=args.fix_eu_exports,
                        fixed_eu_design=(s_idx, d_idx),
                    )
                )
                for bname, s_idx, d_idx in STATIC_BENCHMARKS
            }
            ppo = PPO(
                total_timesteps=args.timesteps,
                learning_rate_start=2.5e-4,
                ent_coef_start=args.ent_coef_start,
                ent_coef_end=args.ent_coef_end,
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
                callbacks=(Callback(print_returns, 0.5),),
            )
            for seed in seeds:
                run_idx += 1
                t0 = time.time()
                train_key, eval_key = jax.random.split(jax.random.PRNGKey(seed))
                agent, _ = jym.precompile(ppo.train, train_key, env)()
                region_m, traj_m, bench_m = eval_agent(
                    env=eval_env,
                    benchmark_envs=benchmark_envs,
                    agent=agent,
                    eval_key=eval_key,
                    params=params,
                    dirty_indices=dirty_indices,
                    clean_index=clean_index,
                    num_episodes=args.eval_episodes,
                )
                elapsed = time.time() - t0
                g_em_total = float(traj_m["global_emissions"].sum())
                t2115 = float(traj_m["temp_2115"][-1])

                for r in range(params.num_regions):
                    rows.append(
                        {
                            "trade_regime": treg.name,
                            "mrv_regime": mreg.name,
                            "climate_weight": args.climate_weight,
                            "seed": seed,
                            "region": r,
                            "region_name": REGION_NAMES[r],
                            "is_focus": int(r in FOCUS_REGIONS),
                            "base_dirty_eu_share": float(base_dirty_eu[r]),
                            "base_clean_eu_share": float(base_clean_eu[r]),
                            "dirty_eu_share": float(region_m["dirty_eu_share"][r]),
                            "clean_eu_share": float(region_m["clean_eu_share"][r]),
                            "mitigation_rate": float(region_m["mitigation_rate"][r]),
                            "cbam_cost": float(region_m["cbam_cost"][r]),
                            "cbam_revenue": float(region_m["cbam_revenue"][r]),
                            "mrv_cost": float(region_m["mrv_cost"][r]),
                            "diversion_cost": float(region_m["diversion_cost"][r]),
                            "utility": float(region_m["utility"][r]),
                            "trade_income": float(region_m["trade_income"][r]),
                            "eu_imports": float(region_m["eu_imports"][r]),
                            "global_emissions": g_em_total,
                            "temp_2115": t2115,
                            "bench_none_direct_u": bench_m["none_direct"],
                            "bench_core_direct_u": bench_m["core_direct"],
                            "bench_all_embodied_u": bench_m["all_embodied"],
                        }
                    )

                for st in range(len(traj_m["scope_choice"])):
                    traj_rows.append(
                        {
                            "trade_regime": treg.name,
                            "mrv_regime": mreg.name,
                            "climate_weight": args.climate_weight,
                            "seed": seed,
                            "step": st,
                            "scope_choice": float(traj_m["scope_choice"][st]),
                            "depth_choice": float(traj_m["depth_choice"][st]),
                            "eu_cbam_revenue": float(traj_m["eu_cbam_revenue"][st]),
                            "eu_mrv_cost": float(traj_m["eu_mrv_cost"][st]),
                            "eu_imports": float(traj_m["eu_imports"][st]),
                            "eu_utility": float(traj_m["eu_utility"][st]),
                            "global_emissions": float(traj_m["global_emissions"][st]),
                            "temp_2115": float(traj_m["temp_2115"][st]),
                        }
                    )

                # Flush CSVs incrementally so partial progress is always preserved
                with results_csv.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=result_fields)
                    w.writeheader()
                    w.writerows(rows)
                with traj_csv.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=traj_fields)
                    w.writeheader()
                    w.writerows(traj_rows)

                eu_u = float(region_m["utility"][EU_REGION])
                print(
                    f"[{run_idx:2d}/{total_runs}] {treg.name:<14} {mreg.name:<11} seed={seed} "
                    f"| scope={traj_m['scope_choice'].mean():.2f} depth={traj_m['depth_choice'].mean():.2f} "
                    f"| EU_U={eu_u:.4f} (vs None={eu_u - bench_m['none_direct']:+.4f}, "
                    f"Core={eu_u - bench_m['core_direct']:+.4f}, AllE={eu_u - bench_m['all_embodied']:+.4f}) "
                    f"| {elapsed:.1f}s"
                )

    summarize_and_plot(rows, traj_rows, trade_regimes, mrv_regimes, out_dir)


if __name__ == "__main__":
    main()
