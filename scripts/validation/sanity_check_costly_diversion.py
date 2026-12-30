"""Deterministic Stage-A sanity check for costly export reallocation in MRIOTrade.

Sweeps a CBAM-exposed exporter's dirty-sector export reallocation away from the EU
under CBAM Off (rate=0) vs CBAM On (rate=1) across friction regimes, checks
accounting conservation and monotonicity, tests switching-cost hysteresis, and
saves comparison plots to `outputs/`.

Usage:
    uv run python scripts/validation/sanity_check_costly_diversion.py
    uv run python scripts/validation/sanity_check_costly_diversion.py --setup 9 --exporter 1
"""

import matplotlib

matplotlib.use("Agg")

import argparse
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from rice_n import Rice, components, load_params, wrappers
from rice_n.params import load_mrio

REPO_ROOT = Path(__file__).resolve().parents[2]
EU_SCHEDULE = (0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.80, 0.90, 1.0)


@dataclass(frozen=True)
class Regime:
    name: str
    pay_for_trade: bool
    elasticity: float | None
    diversion_cost_coef: float


REGIMES = (
    Regime("R0_free", pay_for_trade=False, elasticity=None, diversion_cost_coef=0.0),
    Regime("R1_paid_flat", pay_for_trade=True, elasticity=None, diversion_cost_coef=0.0),
    Regime("R2_eps1.5", pay_for_trade=True, elasticity=1.5, diversion_cost_coef=0.0),
    Regime("R2_eps2.0", pay_for_trade=True, elasticity=2.0, diversion_cost_coef=0.0),
    Regime("R2_eps5.6", pay_for_trade=True, elasticity=5.6, diversion_cost_coef=0.0),
    Regime("R3_eps2.0_k0.5", pay_for_trade=True, elasticity=2.0, diversion_cost_coef=0.5),
)

SETUPS = {
    3: {
        "params": 3,
        "bundle": REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_3/mrio_bundle.npz",
        "eu": 1,
        "default_exporter": 0,
        "names": {0: "SSA", 1: "EU/ECA", 2: "North America"},
    },
    9: {
        "params": REPO_ROOT / "src/rice_n/params/9_regions_vuln",
        "bundle": REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_9/mrio_bundle.npz",
        "eu": 3,
        "default_exporter": 1,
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


def build_env(params, data, eu_idx: int, regime: Regime, cbam_rate: float):
    env = Rice(
        params=params,
        abatement_cost_fn=components.TransitionCostAbatement(coefficient=10.0),
        consumption_fn=components.ArmingtonConsumption(0.9),
        trade=components.MRIOTrade(
            data=data,
            cbam=components.DifferentialCBAM(eu_idx),
            cbam_tariff_rate=cbam_rate,
            persistence=0.0,
            pay_for_trade=regime.pay_for_trade,
            trade_demand_elasticity=regime.elasticity,
            diversion_cost_coef=regime.diversion_cost_coef,
        ),
        num_action_levels=None,
    )
    return wrappers.MitigationSchedule(env, eu_idx, EU_SCHEDULE)


def rollout_metrics(env, exporter: int, eu_idx: int, eu_action: float, steps: int):
    """Run a deterministic rollout with `exporter` shifting its EU dirty-sector logit."""
    n = env.num_regions
    n_sectors = env.trade.data.num_sectors
    realloc = jnp.full((n, n_sectors, n), 0.5, dtype=jnp.float32)
    realloc = realloc.at[exporter, 0, eu_idx].set(eu_action)
    decisions = {
        "savings_rate": jnp.full(n, 0.25, dtype=jnp.float32),
        "mitigation_rate": jnp.full(n, 0.10, dtype=jnp.float32),
        "export_reallocation": realloc.reshape(n, -1),
    }

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)

    total_utility = 0.0
    total_income = 0.0
    total_cbam = 0.0
    total_div_cost = 0.0
    max_conservation_err = 0.0
    eu_dirty_share = 0.0

    for _ in range(steps):
        state = env.advance(key, state, decisions)
        total_utility += float(state["utility_all_regions"][exporter])
        total_income += float(state["trade_income_all_regions"][exporter])
        total_cbam += float(state["cbam_cost_all_regions"][exporter])
        total_div_cost += float(state["diversion_cost_all_regions"][exporter])
        cons_err = abs(
            float(state["trade_income_all_regions"].sum())
            + float(state["diversion_cost_all_regions"].sum())
        )
        max_conservation_err = max(max_conservation_err, cons_err)
        dirty_flows = state["trade_flows"][exporter, :, 0]
        eu_dirty_share = float(dirty_flows[eu_idx] / (dirty_flows.sum() + 1e-12))

    return {
        "eu_action": eu_action,
        "eu_dirty_share": eu_dirty_share,
        "utility": total_utility,
        "income": total_income,
        "cbam": total_cbam,
        "div_cost": total_div_cost,
        "max_cons_err": max_conservation_err,
    }


def run_hysteresis_check(params, data, eu_idx: int, exporter: int):
    """CBAM On for steps 1-5 (divert), then CBAM Off for steps 6-10 (revert)."""
    n = params.num_regions
    n_sectors = data.num_sectors
    divert_realloc = (
        jnp.full((n, n_sectors, n), 0.5, dtype=jnp.float32)
        .at[exporter, 0, eu_idx]
        .set(0.0)
        .reshape(n, -1)
    )
    base_realloc = jnp.full((n, n_sectors * n), 0.5, dtype=jnp.float32)
    base_dec = {
        "savings_rate": jnp.full(n, 0.25, dtype=jnp.float32),
        "mitigation_rate": jnp.full(n, 0.10, dtype=jnp.float32),
    }

    key = jax.random.PRNGKey(0)
    results = {}
    for regime in (REGIMES[3], REGIMES[5]):  # R2_eps2.0 vs R3_eps2.0_k0.5
        env = build_env(params, data, eu_idx, regime, cbam_rate=1.0)
        _, state = env.reset(key)
        costs = []
        for step in range(1, 11):
            cbam_on = step <= 5
            state = {**state, "cbam_tariff_rate": jnp.asarray(1.0 if cbam_on else 0.0)}
            dec = base_dec | {
                "export_reallocation": divert_realloc if cbam_on else base_realloc
            }
            state = env.advance(key, state, dec)
            costs.append(float(state["diversion_cost_all_regions"][exporter]))
        results[regime.name] = costs
    return results


def run_setup(setup_n: int, exporter: int | None, steps: int, out_dir: Path):
    cfg = SETUPS[setup_n]
    eu_idx = cfg["eu"]
    exporter = cfg["default_exporter"] if exporter is None else exporter
    exp_name = cfg["names"].get(exporter, f"region-{exporter}")

    params = load_params(cfg["params"])
    data = load_mrio(cfg["bundle"], sectors="dirty", emissions_scope="direct")
    grid = np.linspace(0.5, 0.0, 21)  # 0.5 = baseline (delta=0), 0.0 = max diversion

    print(f"\n{'=' * 78}")
    print(
        f"SETUP: {setup_n}-region | Exporter={exporter} ({exp_name}) | "
        f"EU={eu_idx} | Horizon={steps} steps"
    )
    print(f"{'=' * 78}")

    curves = {0.0: {}, 1.0: {}}
    opt_shares = {0.0: {}, 1.0: {}}
    max_err_overall = 0.0

    for cbam_rate, label in ((0.0, "CBAM OFF (rate=0.0)"), (1.0, "CBAM ON  (rate=1.0)")):
        print(f"\n--- {label} ---")
        print(
            f"{'Regime':<16} {'BaseShare':>9} {'OptShare':>9} {'Drop(pp)':>9} "
            f"{'dUtil':>10} {'CBAM':>9} {'DivCost':>9} {'ConsErr':>9}"
        )
        for regime in REGIMES:
            env = build_env(params, data, eu_idx, regime, cbam_rate=cbam_rate)
            rows = [
                rollout_metrics(env, exporter, eu_idx, float(a), steps) for a in grid
            ]
            curves[cbam_rate][regime.name] = rows
            base_row = rows[0]  # eu_action == 0.5
            best_row = max(rows, key=lambda r: r["utility"])
            opt_shares[cbam_rate][regime.name] = best_row["eu_dirty_share"]
            err = max(r["max_cons_err"] for r in rows)
            max_err_overall = max(max_err_overall, err)
            drop_pp = 100.0 * (base_row["eu_dirty_share"] - best_row["eu_dirty_share"])
            d_util = best_row["utility"] - base_row["utility"]
            print(
                f"{regime.name:<16} {base_row['eu_dirty_share']:9.3f} "
                f"{best_row['eu_dirty_share']:9.3f} {drop_pp:9.2f} "
                f"{d_util:10.4f} {best_row['cbam']:9.4f} "
                f"{best_row['div_cost']:9.4f} {err:9.2e}"
            )

    # Assertions / sanity checks
    print("\n--- Sanity Checks ---")
    base_share = curves[0.0]["R0_free"][0]["eu_dirty_share"]
    checks = [
        (
            "Accounting conservation (< 1e-4)",
            max_err_overall < 1e-4,
            f"max_err={max_err_overall:.2e}",
        ),
        (
            "CBAM Off: R2_eps2.0 optimal at baseline",
            abs(opt_shares[0.0]["R2_eps2.0"] - base_share) < 1e-4,
            f"opt={opt_shares[0.0]['R2_eps2.0']:.3f} vs base={base_share:.3f}",
        ),
        (
            "CBAM Off: R3_eps2.0_k0.5 optimal at baseline",
            abs(opt_shares[0.0]["R3_eps2.0_k0.5"] - base_share) < 1e-4,
            f"opt={opt_shares[0.0]['R3_eps2.0_k0.5']:.3f} vs base={base_share:.3f}",
        ),
        (
            "CBAM On: higher elasticity => >= diversion (eps1.5 <= eps2.0 <= eps5.6 <= free)",
            (
                opt_shares[1.0]["R2_eps1.5"]
                >= opt_shares[1.0]["R2_eps2.0"] - 1e-4
                and opt_shares[1.0]["R2_eps2.0"]
                >= opt_shares[1.0]["R2_eps5.6"] - 1e-4
                and opt_shares[1.0]["R2_eps5.6"]
                >= opt_shares[1.0]["R0_free"] - 1e-4
            ),
            (
                f"shares: eps1.5={opt_shares[1.0]['R2_eps1.5']:.3f}, "
                f"eps2.0={opt_shares[1.0]['R2_eps2.0']:.3f}, "
                f"eps5.6={opt_shares[1.0]['R2_eps5.6']:.3f}, "
                f"free={opt_shares[1.0]['R0_free']:.3f}"
            ),
        ),
        (
            "CBAM On: switching cost does not increase diversion (R3 >= R2_eps2.0 share)",
            opt_shares[1.0]["R3_eps2.0_k0.5"] >= opt_shares[1.0]["R2_eps2.0"] - 1e-4,
            f"R3={opt_shares[1.0]['R3_eps2.0_k0.5']:.3f} vs R2={opt_shares[1.0]['R2_eps2.0']:.3f}",
        ),
    ]

    hyst = run_hysteresis_check(params, data, eu_idx, exporter)
    r3_costs = hyst["R3_eps2.0_k0.5"]
    hyst_ok = r3_costs[0] > 0.0 and r3_costs[1] < 1e-6 and r3_costs[5] > 0.0
    checks.append(
        (
            "Hysteresis: R3 pays on divert (t=1), 0 on hold (t=2), pays on revert (t=6)",
            hyst_ok,
            f"t1={r3_costs[0]:.5f}, t2={r3_costs[1]:.5f}, t6={r3_costs[5]:.5f}",
        )
    )

    all_ok = True
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        all_ok = all_ok and ok
        print(f"  [{status}] {name} ({detail})")

    # Plot 2-panel utility-delta curves
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    for ax, (cbam_rate, title) in zip(
        axes, ((0.0, "CBAM Off (rate = 0.0)"), (1.0, "CBAM On (rate = 1.0)"))
    ):
        for regime in REGIMES:
            rows = curves[cbam_rate][regime.name]
            shares = [r["eu_dirty_share"] for r in rows]
            base_u = rows[0]["utility"]
            d_u = [r["utility"] - base_u for r in rows]
            (line,) = ax.plot(shares, d_u, marker="o", markersize=3, label=regime.name)
            best_i = int(np.argmax(d_u))
            ax.scatter(
                [shares[best_i]],
                [d_u[best_i]],
                color=line.get_color(),
                s=55,
                zorder=5,
                edgecolors="black",
                linewidths=0.6,
            )
        ax.axvline(base_share, color="gray", linestyle="--", linewidth=0.9, label="Baseline share")
        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8)
        ax.set_xlabel(f"{exp_name} dirty export share to EU")
        ax.set_ylabel("Cumulative utility delta vs. baseline")
        ax.set_title(title)
        ax.invert_xaxis()  # Left = baseline, Right = stronger diversion
        ax.grid(alpha=0.25)

    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle(
        f"Costly Export Reallocation Sanity Check ({setup_n}-region, {exp_name} -> EU)",
        fontsize=11,
    )
    fig.tight_layout()
    plot_path = out_dir / f"sanity_check_costly_diversion_{setup_n}r_exp{exporter}.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot: {plot_path}")
    return all_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setup",
        choices=("3", "9", "both"),
        default="both",
        help="Which Eora2 region setup to check (default: both).",
    )
    parser.add_argument(
        "--exporter",
        type=int,
        default=None,
        help="Override exporter region index (only when --setup is 3 or 9).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Number of 5-year model steps per rollout (default: 10).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "sanity_checks",
        help="Directory for output plots.",
    )
    args = parser.parse_args()

    setups = (3, 9) if args.setup == "both" else (int(args.setup),)
    ok = True
    for s in setups:
        exp = args.exporter if len(setups) == 1 else None
        ok = run_setup(s, exp, args.steps, args.out_dir) and ok

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
