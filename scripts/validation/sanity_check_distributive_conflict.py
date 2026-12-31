"""Stage-A deterministic sanity checks for Level-2 DistributiveConflict wrapper.

Verifies on both 3-region and 9-region Eora2 MRIO bundles:
  1. Exact CA null equivalence (capture=0.0, sentiment_weight=0.0).
  2. Capture sweep monotonicity on dirty-heavy regions.
  3. Public sentiment bounds and warming-damage responsiveness over 100 years.

Usage:
    uv run python scripts/validation/sanity_check_distributive_conflict.py
"""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from rice_n import Rice, components, load_params, wrappers
from rice_n.params import load_mrio

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY = jax.random.PRNGKey(0)
NAMES_9R = {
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

SETUPS = {
    3: {
        "params": 3,
        "bundle": REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_3/mrio_bundle.npz",
        "eu": 1,
    },
    9: {
        "params": REPO_ROOT / "src/rice_n/params/9_regions_vuln",
        "bundle": REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_9/mrio_bundle.npz",
        "eu": 3,
    },
}


def build_base(
    setup_n: int,
    cbam_rate: float = 0.8,
    revenue_share: float = 0.0,
    transfers_for_abatement: bool = False,
):
    cfg = SETUPS[setup_n]
    params = load_params(cfg["params"])
    data = load_mrio(cfg["bundle"], sectors="dirty", emissions_scope="direct")
    env = Rice(
        params=params,
        abatement_cost_fn=components.TransitionCostAbatement(coefficient=10.0),
        consumption_fn=components.ArmingtonConsumption(0.9),
        trade=components.MRIOTrade(
            data=data,
            cbam=components.DifferentialCBAM(cfg["eu"]),
            cbam_tariff_rate=cbam_rate,
            persistence=0.55,
            pay_for_trade=True,
            trade_demand_elasticity=2.0,
            diversion_cost_coef=0.5,
            revenue_share=revenue_share,
            allocation_fn=components.by_effort,
            transfers_for_abatement=transfers_for_abatement,
        ),
        num_action_levels=10,
    )
    return wrappers.DiffReward(env), data


def fixed_decisions(n: int, num_sectors: int, mu_val: float):
    return {
        "savings_rate": jnp.full(n, 0.25, jnp.float32),
        "mitigation_rate": jnp.full(n, mu_val, jnp.float32),
        "export_reallocation": jnp.full((n, num_sectors * n), 0.5, jnp.float32),
    }


def check_setup(setup_n: int) -> list[tuple[str, bool, str]]:
    results = []
    base, data = build_base(setup_n)
    n, s = int(data.output_shares.shape[0]), data.num_sectors

    # 1. Exact null equivalence
    null_env = wrappers.DistributiveConflict(base, capture=0.0, sentiment_weight=0.0)
    _, sb = base.reset(KEY)
    _, sn = null_env.reset(KEY)
    d = fixed_decisions(n, s, 0.4)
    max_diff = 0.0
    for _ in range(5):
        nsb = base.advance(KEY, sb, d)
        nsn = null_env.advance(KEY, sn, d)
        diff = float(jnp.max(jnp.abs(base.rewards(nsb, sb) - null_env.rewards(nsn, sn))))
        max_diff = max(max_diff, diff)
        sb, sn = nsb, nsn
    results.append((f"{setup_n}r_null_equiv", max_diff < 1e-6, f"max_diff={max_diff:.2e}"))

    # 2. Capture monotonicity on reward advantage (smooth step mu=0.35 vs mu=0.15)
    base_no_cbam, _ = build_base(setup_n, cbam_rate=0.0)
    d_hi = fixed_decisions(n, s, 0.35)
    d_lo = fixed_decisions(n, s, 0.15)
    dirty_shares = np.asarray(data.output_shares[:, 0])
    kappas = (0.0, 0.25, 0.5, 0.75, 1.0)
    advs = []
    for cap in kappas:
        env_c = wrappers.DistributiveConflict(base_no_cbam, capture=cap, sentiment_weight=0.12)
        _, st = env_c.reset(KEY)
        st = env_c.advance(KEY, st, fixed_decisions(n, s, 0.2))
        r_hi = env_c.rewards(env_c.advance(KEY, st, d_hi), st)
        r_lo = env_c.rewards(env_c.advance(KEY, st, d_lo), st)
        advs.append(np.asarray(r_hi - r_lo))
    advs_arr = np.stack(advs, axis=0)  # [K, R]
    dirtiest = int(np.argmax(dirty_shares))
    monotone_ok = bool(np.all(np.diff(advs_arr[:, dirtiest]) < 0.0))
    results.append(
        (
            f"{setup_n}r_capture_monotone",
            monotone_ok,
            f"dirtiest_r={dirtiest} (dirty_share={dirty_shares[dirtiest]:.3f}), "
            f"adv(k=0)={advs_arr[0, dirtiest]:.4f} -> adv(k=1)={advs_arr[-1, dirtiest]:.4f}",
        )
    )

    # 3. Sentiment bounds & warming responsiveness over full episode
    env_s = wrappers.DistributiveConflict(base_no_cbam, capture=0.2, sentiment_weight=0.12)
    _, st_low = env_s.reset(KEY)
    _, st_mid = env_s.reset(KEY)
    _, st_high = env_s.reset(KEY)
    d_zero = fixed_decisions(n, s, 0.0)
    d_mid = fixed_decisions(n, s, 0.4)
    d_full = fixed_decisions(n, s, 0.8)
    s_traj_low, s_traj_mid, s_traj_high = [], [], []
    for _ in range(env_s.episode_length):
        st_low = env_s.advance(KEY, st_low, d_zero)
        st_mid = env_s.advance(KEY, st_mid, d_mid)
        st_high = env_s.advance(KEY, st_high, d_full)
        s_traj_low.append(float(np.asarray(st_low["public_sentiment"]).mean()))
        s_traj_mid.append(float(np.asarray(st_mid["public_sentiment"]).mean()))
        s_traj_high.append(float(np.asarray(st_high["public_sentiment"]).mean()))
    s_low = np.asarray(st_low["public_sentiment"])
    s_high = np.asarray(st_high["public_sentiment"])
    bounds_ok = bool(np.all((s_low >= 0.0) & (s_low <= 1.0)) and np.all((s_high >= 0.0) & (s_high <= 1.0)))
    warming_ok = bool(s_low.mean() > s_high.mean())
    results.append(
        (
            f"{setup_n}r_sentiment_warming",
            bounds_ok and warming_ok,
            f"mean_S(mu=0)={s_low.mean():.3f} > mean_S(mu=0.8)={s_high.mean():.3f}",
        )
    )

    # 4. CBAM + Abatement Recycling shifts net_industry_lobbying toward pro-climate
    base_recyc, _ = build_base(setup_n, cbam_rate=0.8, revenue_share=1.0, transfers_for_abatement=True)
    dc_off = wrappers.DistributiveConflict(base_no_cbam, capture=0.75, sentiment_weight=0.12)
    dc_rec = wrappers.DistributiveConflict(base_recyc, capture=0.75, sentiment_weight=0.12)
    _, s0 = dc_off.reset(KEY)
    _, s1 = dc_rec.reset(KEY)
    d_exp = fixed_decisions(n, s, 0.3)
    d_exp["mitigation_rate"] = d_exp["mitigation_rate"].at[SETUPS[setup_n]["eu"]].set(0.9)
    lob_off = np.asarray(dc_off.advance(KEY, s0, d_exp)["net_industry_lobbying"])
    lob_rec = np.asarray(dc_rec.advance(KEY, s1, d_exp)["net_industry_lobbying"])
    non_eu = [r for r in range(n) if r != SETUPS[setup_n]["eu"]]
    recyc_ok = bool(np.all(lob_rec[non_eu] > lob_off[non_eu]))
    results.append(
        (
            f"{setup_n}r_cbam_recyc_lobby_shift",
            recyc_ok,
            f"mean_nonEU_lobby: off={lob_off[non_eu].mean():.4f} -> recyc={lob_rec[non_eu].mean():.4f}",
        )
    )

    if setup_n == 9:
        out_dir = REPO_ROOT / "outputs" / "sanity_checks"
        out_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
        for r in range(9):
            axes[0].plot(kappas, advs_arr[:, r], marker="o", lw=1.6, label=f"{NAMES_9R[r]} ({dirty_shares[r]*100:.0f}%)")
        axes[0].axhline(0.0, color="black", linestyle="--", lw=0.9)
        axes[0].set_xlabel("Regulatory Capture κ")
        axes[0].set_ylabel("Gov Reward Advantage: R(μ=0.35) − R(μ=0.15)")
        axes[0].set_title("A. Capture Monotonicity by Eora2 EITE Share")
        axes[0].legend(fontsize=7, ncol=2)
        axes[0].grid(alpha=0.25)

        years = 2015 + 5 * np.arange(1, len(s_traj_low) + 1)
        axes[1].plot(years, s_traj_low, lw=2, color="#c53030", label="BAU (μ=0.0)")
        axes[1].plot(years, s_traj_mid, lw=2, color="#d69e2e", label="Moderate (μ=0.4)")
        axes[1].plot(years, s_traj_high, lw=2, color="#2b6cb0", label="Rapid Abatement (μ=0.8)")
        axes[1].set_xlabel("Simulation Year")
        axes[1].set_ylabel("Mean Public Climate Sentiment S")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_title("B. 100-Year Public Sentiment Dynamics")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)

        xr = np.arange(len(non_eu))
        w = 0.36
        axes[2].bar(xr - w / 2, lob_off[non_eu], w, color="#c53030", alpha=0.85, label="CBAM Off")
        axes[2].bar(xr + w / 2, lob_rec[non_eu], w, color="#2f855a", alpha=0.85, label="CBAM + Effort Recycling")
        axes[2].set_xticks(xr)
        axes[2].set_xticklabels([NAMES_9R[r] for r in non_eu], rotation=25, ha="right", fontsize=8)
        axes[2].set_ylabel("Net Industry Lobbying Signal")
        axes[2].set_title("C. Coalition Shift from CBAM + Abatement Recycling")
        axes[2].legend(fontsize=8)
        axes[2].grid(axis="y", alpha=0.25)

        fig.suptitle("Stage-A Deterministic Validation: Level-2 DistributiveConflict Wrapper (9-Region Eora2)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out_dir / "sanity_check_distributive_conflict_9r.png", dpi=180)
        plt.close(fig)

    return results


def main():
    all_results = []
    for n in (3, 9):
        all_results.extend(check_setup(n))

    print("\n=== Stage-A Sanity Check: DistributiveConflict Wrapper ===")
    failed = 0
    for name, ok, detail in all_results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"  [{status}] {name:<24} {detail}")

    if failed:
        print(f"\n{failed} check(s) FAILED.")
        sys.exit(1)
    print("\nAll Stage-A sanity checks PASSED.")


if __name__ == "__main__":
    main()
