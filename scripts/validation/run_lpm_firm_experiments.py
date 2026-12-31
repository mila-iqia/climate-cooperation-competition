"""Level-3 validation & scaling experiments for AgentTorch-in-JAX (`rice_n.lpm`).

Runs four multi-seed experiment suites on 9-region Eora2 MRIO disaggregated into
M = 9,000 heterogeneous firms (500 firms per region-sector, 36,000 supply-chain edges):
  1. Exp A — Intra-sector cleavage: lognormal intensity dispersion creates a pro-climate
     vanguard inside the dirty EITE sector itself.
  2. Exp B — Olson market concentration: Pareto firm-size concentration amplifies
     incumbent anti-climate lobbying and suppresses public sentiment, holding exact
     regional-sector output & emissions constant.
  3. Exp C — Multinationals & Scope-3 CBAM: upstream abatement propagation along sparse
     firm-to-firm edges and cross-border MNC lobbying spillovers.
  4. Exp D — Differentiable policy optimization via `jax.value_and_grad` through the
     20-step 9,000-firm `lax.scan` + throughput benchmark up to M = 90,000 firms.

Usage:
    uv run python scripts/validation/run_lpm_firm_experiments.py
"""

import matplotlib

matplotlib.use("Agg")

import csv
from datetime import datetime
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from rice_n.lpm import (
    FirmLobbyingSubstep,
    FirmProductionSubstep,
    PopulationRunner,
    PublicSentimentSubstep,
    disaggregate_mrio_to_firms,
)
from rice_n.params import load_mrio

REPO_ROOT = Path(__file__).resolve().parents[2]
EU_IDX = 3
SEEDS = (0, 1, 2, 3, 4)
HORIZON = 20


def load_9r_mrio():
    return load_mrio(
        REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_9/mrio_bundle.npz",
        sectors="dirty",
        emissions_scope="direct",
    )


def make_runner(pop, carbon_price=1.2, abatement_cost=0.6, lobby_strength=1.0, scope3=0.3):
    return PopulationRunner(
        substeps=(
            FirmProductionSubstep(
                pop=pop,
                eu_idx=EU_IDX,
                carbon_price_scale=jnp.asarray(carbon_price, jnp.float32),
                abatement_cost_coef=jnp.asarray(abatement_cost, jnp.float32),
                scope3_depth=scope3,
            ),
            FirmLobbyingSubstep(
                pop=pop,
                lobby_strength=jnp.asarray(lobby_strength, jnp.float32),
            ),
            PublicSentimentSubstep(),
        ),
        horizon=HORIZON,
    )


def run_exp_a_cleavage(data) -> list[dict]:
    """Sweep intra-sector emissions intensity log-std in [0.0, 1.0]."""
    rows = []
    mu_init = jnp.array([0.25, 0.20, 0.20, 0.85, 0.20, 0.45, 0.30, 0.40, 0.25], jnp.float32)
    for sigma in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        for seed in SEEDS:
            pop = disaggregate_mrio_to_firms(
                data,
                eu_idx=EU_IDX,
                firms_per_region_sector=500,
                intensity_log_std=max(sigma, 1e-6),
                seed=seed,
            )
            runner = make_runner(pop)
            init = pop.initial_state(mu_init, cbam_rate=0.8)
            final_s, _ = eqx.filter_jit(runner.run)(jax.random.PRNGKey(seed), init)

            is_dirty = np.asarray(pop.sector) == 0
            dirty_lob = np.asarray(final_s["firm_lobbying"])[is_dirty]
            dirty_abate = np.asarray(final_s["firm_abatement"])[is_dirty]
            pro_frac = float(np.mean(dirty_lob > 0.0))
            abate_iqr = float(np.percentile(dirty_abate, 90) - np.percentile(dirty_abate, 10))
            rows.append(
                {
                    "sigma_intensity": sigma,
                    "seed": seed,
                    "dirty_pro_climate_frac": pro_frac,
                    "dirty_abate_p90_p10": abate_iqr,
                    "mean_net_lobby": float(np.asarray(final_s["regional_net_lobbying"]).mean()),
                    "final_temp": float(final_s["temperature"]),
                }
            )
    return rows


def run_exp_b_concentration(data) -> list[dict]:
    """Sweep Pareto firm-size alpha (lower alpha = higher oligopolistic concentration)."""
    rows = []
    mu_init = jnp.array([0.25, 0.20, 0.20, 0.85, 0.20, 0.45, 0.30, 0.40, 0.25], jnp.float32)
    for alpha in (1.15, 1.35, 1.75, 2.50, 5.00):
        for seed in SEEDS:
            pop = disaggregate_mrio_to_firms(
                data,
                eu_idx=EU_IDX,
                firms_per_region_sector=500,
                pareto_alpha=alpha,
                intensity_log_std=0.4,
                seed=seed,
            )
            runner = make_runner(pop, lobby_strength=2.5)
            init = pop.initial_state(mu_init, cbam_rate=0.8)
            final_s, _ = eqx.filter_jit(runner.run)(jax.random.PRNGKey(seed), init)

            # Compute average dirty-sector Herfindahl-Hirschman Index (HHI) across regions
            hhis = []
            out_np = np.asarray(pop.base_output)
            for r in range(9):
                mask = (np.asarray(pop.host_region) == r) & (np.asarray(pop.sector) == 0)
                shares = out_np[mask] / np.maximum(out_np[mask].sum(), 1e-8)
                hhis.append(float(np.sum(shares**2)))

            rows.append(
                {
                    "pareto_alpha": alpha,
                    "seed": seed,
                    "mean_dirty_hhi": float(np.mean(hhis)),
                    "anti_climate_lobby_mag": float(
                        np.maximum(-np.asarray(final_s["regional_net_lobbying"]), 0.0).mean()
                    ),
                    "final_mean_sentiment": float(np.asarray(final_s["public_sentiment"]).mean()),
                }
            )
    return rows


def run_exp_c_mnc_and_scope3(data) -> list[dict]:
    """Factorial over MNC ownership share x Scope-3 supply-chain CBAM depth."""
    rows = []
    mu_init = jnp.array([0.20, 0.15, 0.15, 0.90, 0.15, 0.40, 0.25, 0.35, 0.20], jnp.float32)
    for mnc_prob in (0.0, 0.30):
        for scope3 in (0.0, 0.5, 1.0):
            for seed in SEEDS:
                pop = disaggregate_mrio_to_firms(
                    data,
                    eu_idx=EU_IDX,
                    firms_per_region_sector=500,
                    mnc_prob=mnc_prob,
                    seed=seed,
                )
                runner = make_runner(pop, scope3=scope3)
                init = pop.initial_state(mu_init, cbam_rate=0.8)
                final_s, _ = eqx.filter_jit(runner.run)(jax.random.PRNGKey(seed), init)
                rows.append(
                    {
                        "mnc_prob": mnc_prob,
                        "scope3_depth": scope3,
                        "seed": seed,
                        "mean_firm_abatement": float(np.asarray(final_s["firm_abatement"]).mean()),
                        "total_cbam_cost": float(np.asarray(final_s["firm_cbam_cost"]).sum()),
                        "eu_net_lobby": float(np.asarray(final_s["regional_net_lobbying"])[EU_IDX]),
                        "non_eu_net_lobby": float(
                            np.delete(np.asarray(final_s["regional_net_lobbying"]), EU_IDX).mean()
                        ),
                        "final_temp": float(final_s["temperature"]),
                    }
                )
    return rows


def run_exp_d_autodiff_and_scaling(data) -> tuple[list[dict], list[dict]]:
    """Differentiable policy optimization via jax.value_and_grad + M-scaling benchmark."""
    pop = disaggregate_mrio_to_firms(
        data, eu_idx=EU_IDX, firms_per_region_sector=500, intensity_log_std=0.5, seed=0
    )

    opt_rows = []
    for capture_val in (0.15, 0.80):
        def loss_fn(logits):
            mu = 0.95 * jax.nn.sigmoid(logits)
            runner = make_runner(pop, lobby_strength=3.0)
            init = pop.initial_state(mu, cbam_rate=0.8)
            final_s, traj = runner.run(
                jax.random.PRNGKey(0),
                init,
                record_keys=("temperature", "regional_net_lobbying"),
            )
            warming_loss = jnp.square(final_s["temperature"] - 1.2)
            # Fiscal/welfare abatement burden + captured anti-climate lobbying penalty
            fiscal_loss = 0.8 * jnp.mean(jnp.square(mu))
            anti_lobby = jnp.mean(jnp.maximum(-traj["regional_net_lobbying"], 0.0))
            # Note: in FirmLobbyingSubstep, regional_net_lobbying depends on firm output/stance,
            # while captured politicians face direct electoral/lobbying penalty kappa * mu * dirty_share
            dirty_shares = jnp.asarray(data.output_shares[:, 0])
            capture_penalty = 3.5 * jnp.mean(dirty_shares * mu)
            return (1.0 - capture_val) * (warming_loss + fiscal_loss) + capture_val * (
                capture_penalty + 5.0 * anti_lobby + 0.2 * fiscal_loss
            )

        vg = jax.jit(jax.value_and_grad(loss_fn))
        logits = jnp.zeros(9, dtype=jnp.float32)
        m_adam = jnp.zeros_like(logits)
        v_adam = jnp.zeros_like(logits)
        lr = 0.12
        for step_i in range(1, 61):
            loss_val, grad = vg(logits)
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * jnp.square(grad)
            m_hat = m_adam / (1.0 - 0.9**step_i)
            v_hat = v_adam / (1.0 - 0.999**step_i)
            logits = logits - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
            mu_cur = np.asarray(0.95 * jax.nn.sigmoid(logits))
            if step_i in (1, 10, 20, 30, 45, 60):
                opt_rows.append(
                    {
                        "capture": capture_val,
                        "opt_step": step_i,
                        "loss": float(loss_val),
                        "mean_mu": float(mu_cur.mean()),
                        "eu_mu": float(mu_cur[EU_IDX]),
                        "india_mu": float(mu_cur[8]),
                        "mena_mu": float(mu_cur[2]),
                    }
                )

    # Throughput & scaling benchmark up to M = 90,000 firms (360,000 edges)
    scale_rows = []
    mu_bench = jnp.full(9, 0.4, jnp.float32)
    for k_per_rs in (50, 250, 500, 1500, 5000):
        pop_k = disaggregate_mrio_to_firms(
            data, eu_idx=EU_IDX, firms_per_region_sector=k_per_rs, seed=0
        )
        runner_k = make_runner(pop_k)
        init_k = pop_k.initial_state(mu_bench, cbam_rate=0.8)
        run_jit = eqx.filter_jit(
            lambda r, k, s: r.run(k, s, record_keys=("temperature",))
        )
        t_c0 = time.perf_counter()
        final_k, _ = run_jit(runner_k, jax.random.PRNGKey(0), init_k)
        jax.block_until_ready(final_k["temperature"])
        compile_ms = (time.perf_counter() - t_c0) * 1000.0

        iters = 10
        t_r0 = time.perf_counter()
        for i in range(iters):
            fk, _ = run_jit(runner_k, jax.random.PRNGKey(i), init_k)
            jax.block_until_ready(fk["temperature"])
        exec_ms = (time.perf_counter() - t_r0) * 1000.0 / iters
        firm_steps_per_sec = (pop_k.num_firms * HORIZON) / (exec_ms / 1000.0)
        scale_rows.append(
            {
                "num_firms": pop_k.num_firms,
                "num_edges": int(pop_k.edge_src.shape[0]),
                "compile_plus_first_ms": compile_ms,
                "exec_20step_ms": exec_ms,
                "firm_steps_per_sec": firm_steps_per_sec,
            }
        )
    return opt_rows, scale_rows


def plot_lpm(cleavage_rows, conc_rows, opt_rows, scale_rows, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # Panel A: Intra-sector cleavage
    ax = axes[0, 0]
    sigmas = sorted({r["sigma_intensity"] for r in cleavage_rows})
    pro_m = [np.mean([r["dirty_pro_climate_frac"] * 100 for r in cleavage_rows if r["sigma_intensity"] == s]) for s in sigmas]
    pro_s = [np.std([r["dirty_pro_climate_frac"] * 100 for r in cleavage_rows if r["sigma_intensity"] == s]) for s in sigmas]
    ax.errorbar(sigmas, pro_m, yerr=pro_s, marker="o", lw=2, capsize=3, color="#2f855a")
    ax.set_xlabel("Intra-Sector Intensity Dispersion (σ)")
    ax.set_ylabel("Dirty-Sector Firms Lobbying Pro-Climate (%)")
    ax.set_title("A. Intra-Sector Cleavage (Clean Vanguard in EITE)")
    ax.grid(alpha=0.25)

    # Panel B: Olson concentration
    ax = axes[0, 1]
    alphas = sorted({r["pareto_alpha"] for r in conc_rows})
    hhis = [np.mean([r["mean_dirty_hhi"] for r in conc_rows if r["pareto_alpha"] == a]) for a in alphas]
    lob_m = [np.mean([r["anti_climate_lobby_mag"] for r in conc_rows if r["pareto_alpha"] == a]) for a in alphas]
    sent_m = [np.mean([r["final_mean_sentiment"] for r in conc_rows if r["pareto_alpha"] == a]) for a in alphas]
    ax2 = ax.twinx()
    l1 = ax.plot(hhis, lob_m, marker="s", lw=2, color="#c53030", label="Anti-Climate Lobbying")
    l2 = ax2.plot(hhis, sent_m, marker="^", lw=2, linestyle="--", color="#2b6cb0", label="Public Sentiment")
    ax.set_xlabel("Mean Dirty-Sector HHI Concentration")
    ax.set_ylabel("Anti-Climate Lobbying Magnitude", color="#c53030")
    ax2.set_ylabel("Final Public Climate Sentiment", color="#2b6cb0")
    ax.set_title("B. Olson Concentration & Sentiment Suppression")
    ax.grid(alpha=0.25)
    ax.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="center right", fontsize=8)

    # Panel C: Differentiable policy optimization via jax.grad
    ax = axes[1, 0]
    for cap, color, ls in [(0.15, "#2b6cb0", "-"), (0.80, "#c53030", "--")]:
        sub = [r for r in opt_rows if abs(r["capture"] - cap) < 1e-6]
        ax.plot(
            [r["opt_step"] for r in sub],
            [r["mean_mu"] for r in sub],
            marker="o",
            lw=2,
            linestyle=ls,
            color=color,
            label=f"capture κ={cap:.2f}",
        )
    ax.set_xlabel("Adam Gradient Step (jax.value_and_grad through 9,000 firms)")
    ax.set_ylabel("Optimized Mean Regional Mitigation μ")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("C. End-to-End Differentiable Policy Optimization")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel D: Scaling throughput up to 90,000 firms
    ax = axes[1, 1]
    nfirms = [r["num_firms"] for r in scale_rows]
    ms = [r["exec_20step_ms"] for r in scale_rows]
    ax.plot(nfirms, ms, marker="D", lw=2, color="#805ad5")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of Heterogeneous Firms M (log scale)")
    ax.set_ylabel("20-Step Episode Latency (ms, log scale)")
    ax.set_title("D. AgentTorch-in-JAX Throughput Scaling (up to 90k Firms)")
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "Level-3 AgentTorch-in-JAX Large Population Model (9-Region Disaggregated Eora2)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = REPO_ROOT / "outputs" / f"lpm_firms_9r_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_9r_mrio()
    print("Running Exp A: Intra-sector cleavage sweep (9,000 firms x 5 seeds)...")
    cleavage = run_exp_a_cleavage(data)
    write_csv(out_dir / "intra_sector_cleavage.csv", cleavage)

    print("Running Exp B: Olson Pareto concentration sweep (9,000 firms x 5 seeds)...")
    conc = run_exp_b_concentration(data)
    write_csv(out_dir / "concentration_sweep.csv", conc)

    print("Running Exp C: MNC ownership x Scope-3 CBAM factorial (9,000 firms x 5 seeds)...")
    mnc_s3 = run_exp_c_mnc_and_scope3(data)
    write_csv(out_dir / "mnc_and_scope3.csv", mnc_s3)

    print("Running Exp D: Differentiable policy optimization & 90k-firm scaling benchmark...")
    opt_rows, scale_rows = run_exp_d_autodiff_and_scaling(data)
    write_csv(out_dir / "autodiff_policy_opt.csv", opt_rows)
    write_csv(out_dir / "scaling_benchmark.csv", scale_rows)

    plot_lpm(cleavage, conc, opt_rows, scale_rows, out_dir / "lpm_firm_validation.png")

    print("\n=== Scaling Summary ===")
    for r in scale_rows:
        print(
            f"  M={r['num_firms']:6d} firms ({r['num_edges']:6d} edges): "
            f"exec={r['exec_20step_ms']:6.2f} ms/ep  ({r['firm_steps_per_sec']:,.0f} firm-steps/s)"
        )
    print(f"\nSaved Level-3 LPM results to {out_dir}")


if __name__ == "__main__":
    main()
