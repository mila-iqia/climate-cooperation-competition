"""Level-1 MARL experiment: Collective Action vs. Distributive Conflict toy game.

Compares Strong Collective Action (SCA1-3) vs. Distributive Conflict (DC1-3)
predictions from Aklin & Mildenberger (2020), including:
  - Group-size free-riding (2R vs. 6R under CA — SCA1)
  - Pivotal-defector shock (region 0 forced to mu=0 — SCA3 vs. DC2/DC3)
  - Low vs. high regulatory capture
  - CBAM border tariff vs. domestic green industrial subsidy vs. combined package
  - Full 6-point regulatory capture phase-transition sweep

Usage:
    uv run python scripts/validation/run_toy_dc_experiment.py --timesteps 200000 --seeds 0,1,2,3,4 --workers 8
"""

import matplotlib

matplotlib.use("Agg")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime
import multiprocessing as mp
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxnasium as jym
import matplotlib.pyplot as plt
import numpy as np
from jaxnasium.algorithms import PPO

from rice_n.toy_dc import ToyDistributiveConflictEnv

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Scenario:
    name: str
    kwargs: dict


SCENARIOS = [
    Scenario("S1_CA_2R", dict(num_regions=2, capture=0.0, sentiment_weight=0.0)),
    Scenario("S2_CA_6R", dict(num_regions=6, capture=0.0, sentiment_weight=0.0)),
    Scenario(
        "S3_CA_defector",
        dict(num_regions=2, capture=0.0, sentiment_weight=0.0, fixed_mitigation=(0.0, None)),
    ),
    Scenario("S4_DC_low_cap", dict(num_regions=2, capture=0.15, sentiment_weight=0.45)),
    Scenario(
        "S5_DC_low_cap_def",
        dict(num_regions=2, capture=0.15, sentiment_weight=0.45, fixed_mitigation=(0.0, None)),
    ),
    Scenario(
        "S6_DC_high_cap",
        dict(num_regions=2, capture=(0.15, 0.80), sentiment_weight=0.45),
    ),
    Scenario(
        "S7_DC_high_cap_cbam",
        dict(
            num_regions=2,
            capture=(0.15, 0.80),
            sentiment_weight=0.45,
            cbam_rate=0.9,
            cbam_importer=0,
        ),
    ),
    Scenario(
        "S8_DC_high_cap_sub",
        dict(
            num_regions=2,
            capture=(0.15, 0.80),
            sentiment_weight=0.45,
            allow_subsidy=True,
        ),
    ),
    Scenario(
        "S9_DC_high_cap_combo",
        dict(
            num_regions=2,
            capture=(0.15, 0.80),
            sentiment_weight=0.45,
            cbam_rate=0.9,
            cbam_importer=0,
            allow_subsidy=True,
        ),
    ),
]


@eqx.filter_jit
def _eval_toy_jit(base_env, agent, keys):
    def single_ep(k):
        k_reset, k_scan = jax.random.split(k)
        obs, state = base_env.reset_env(k_reset)

        def step_fn(carry, step_k):
            ob, st = carry
            k_act, k_st = jax.random.split(step_k)
            action = agent.get_action(k_act, ob)
            if base_env.allow_subsidy:
                unstacked = {
                    a: {
                        "mitigation_rate": action[a][1],
                        "green_subsidy": action[a][0],
                    }
                    for a in base_env.agents
                }
            else:
                unstacked = action
            ts, nst = base_env.step_env(k_st, st, unstacked)
            return (ts.observation, nst), (
                nst["mitigation_rate"][0],
                nst["mitigation_rate"][1],
                nst["green_subsidy"][1],
                ts.reward["gov-00"],
                ts.reward["gov-01"],
            )

        (_, final_st), (mu0, mu1, sub1, r0, r1) = jax.lax.scan(
            step_fn, (obs, state), jax.random.split(k_scan, base_env.horizon)
        )
        return (
            mu0[-5:].mean(),
            mu1[-5:].mean(),
            sub1[-5:].mean(),
            final_st["temperature"],
            final_st["clean_share"][1],
            final_st["public_sentiment"][1],
            r0.sum(),
            r1.sum(),
        )

    return jax.vmap(single_ep)(keys)


def _worker_run(task: dict) -> dict:
    t0 = time.time()
    base_env = ToyDistributiveConflictEnv(**task["env_kwargs"])
    env = jym.LogWrapper(jym.StackActionSpaceWrapper(base_env))
    ppo = PPO(
        total_timesteps=task["timesteps"],
        learning_rate_start=3e-4,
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
        normalize_rewards=True,
        callbacks=(),
    )
    key = jax.random.PRNGKey(task["rng_seed"])
    k_train, k_eval = jax.random.split(key)
    agent, _ = ppo.train(k_train, env)
    keys = jax.random.split(k_eval, task["eval_episodes"])
    mu0, mu1, sub1, temps, clean1, sent1, ret0, ret1 = _eval_toy_jit(base_env, agent, keys)
    res = {
        **task["meta"],
        "mean_mu_r0": float(mu0.mean()),
        "mean_mu_r1": float(mu1.mean()),
        "mean_subsidy_r1": float(sub1.mean()),
        "final_temp": float(temps.mean()),
        "final_clean_share_r1": float(clean1.mean()),
        "final_sentiment_r1": float(sent1.mean()),
        "return_r0": float(ret0.mean()),
        "return_r1": float(ret1.mean()),
        "elapsed_s": time.time() - t0,
    }
    return res


def plot_results(
    rows: list[dict],
    sweep_rows: list[dict],
    scenario_names: list[str],
    out_path: Path,
):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))
    x = np.arange(len(scenario_names))

    def _agg(metric):
        means, stds = [], []
        for name in scenario_names:
            vals = [r[metric] for r in rows if r["scenario"] == name]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
        return means, stds

    m_mu1, s_mu1 = _agg("mean_mu_r1")
    axes[0].bar(x, m_mu1, yerr=s_mu1, capsize=3, color="#2b6cb0", alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(scenario_names, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean Mitigation Rate (Region 1, last 5 steps)")
    axes[0].set_title("A. Policy Response: CA vs. DC & Interventions")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(axis="y", alpha=0.25)

    m_temp, s_temp = _agg("final_temp")
    m_clean, s_clean = _agg("final_clean_share_r1")
    w = 0.38
    ax_t = axes[1]
    ax_c = ax_t.twinx()
    b1 = ax_t.bar(
        x - w / 2, m_temp, w, yerr=s_temp, capsize=3, color="#c53030", alpha=0.85, label="Final Temp"
    )
    b2 = ax_c.bar(
        x + w / 2,
        m_clean,
        w,
        yerr=s_clean,
        capsize=3,
        color="#2f855a",
        alpha=0.85,
        label="Final Clean Share (R1)",
    )
    ax_t.set_xticks(x)
    ax_t.set_xticklabels(scenario_names, rotation=28, ha="right", fontsize=8)
    ax_t.set_ylabel("Final Temperature", color="#c53030")
    ax_c.set_ylabel("Final Clean Share (Region 1)", color="#2f855a")
    ax_c.set_ylim(0.0, 1.0)
    ax_t.set_title("B. Climate & Domestic Coalition Outcomes")
    ax_t.grid(axis="y", alpha=0.25)
    ax_t.legend([b1, b2], ["Final Temp", "Final Clean Share (R1)"], loc="upper left", fontsize=8)

    ax_s = axes[2]
    if sweep_rows:
        for mode, color, ls, label in [
            ("none", "#c53030", "--", "No External/Subsidy Policy"),
            ("cbam_sub", "#2f855a", "-", "CBAM + Green Subsidy"),
        ]:
            kappas = sorted({r["kappa_r1"] for r in sweep_rows if r["policy"] == mode})
            ms = [
                np.mean(
                    [
                        r["mean_mu_r1"]
                        for r in sweep_rows
                        if r["policy"] == mode and abs(r["kappa_r1"] - k) < 1e-6
                    ]
                )
                for k in kappas
            ]
            ss = [
                np.std(
                    [
                        r["mean_mu_r1"]
                        for r in sweep_rows
                        if r["policy"] == mode and abs(r["kappa_r1"] - k) < 1e-6
                    ]
                )
                for k in kappas
            ]
            ax_s.errorbar(
                kappas, ms, yerr=ss, marker="o", lw=2, capsize=3, linestyle=ls, color=color, label=label
            )
    ax_s.set_xlabel("Region 1 Regulatory Capture κ₁")
    ax_s.set_ylabel("Mean Mitigation Rate μ₁ (last 5 steps)")
    ax_s.set_ylim(0.0, 1.0)
    ax_s.set_title("C. Capture Phase Transition & Policy Rescue")
    ax_s.legend(fontsize=8)
    ax_s.grid(alpha=0.25)

    fig.suptitle("Level-1 Toy Game: Collective Action vs. Distributive Conflict", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--scenarios", type=str, default="")
    parser.add_argument("--sweep-policy", type=str, default="")
    parser.add_argument("--sweep-k1", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--shard-tag", type=str, default="")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else REPO_ROOT / "outputs" / f"toy_dc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        rows, sweep_rows = [], []
        for p in sorted(out_dir.glob("summary_*.csv")):
            with p.open() as f:
                for r in csv.DictReader(f):
                    rows.append({k: (r[k] if k == "scenario" else int(r[k]) if k == "seed" else float(r[k])) for k in r})
        for p in sorted(out_dir.glob("sweep_*.csv")):
            with p.open() as f:
                for r in csv.DictReader(f):
                    sweep_rows.append({k: (r[k] if k == "policy" else int(r[k]) if k == "seed" else float(r[k])) for k in r})
        with (out_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        if sweep_rows:
            with (out_dir / "capture_sweep.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
                w.writeheader()
                w.writerows(sweep_rows)
        print("\n=== Scenario Summary (mean ± std across seeds) ===")
        for sc in SCENARIOS:
            sub = [r for r in rows if r["scenario"] == sc.name]
            if not sub:
                continue
            print(
                f"  {sc.name:<22} mu0={np.mean([r['mean_mu_r0'] for r in sub]):.3f}  "
                f"mu1={np.mean([r['mean_mu_r1'] for r in sub]):.3f}±{np.std([r['mean_mu_r1'] for r in sub]):.3f}  "
                f"sub1={np.mean([r['mean_subsidy_r1'] for r in sub]):.3f}  "
                f"T={np.mean([r['final_temp'] for r in sub]):.2f}  "
                f"clean1={np.mean([r['final_clean_share_r1'] for r in sub]):.3f}"
            )
        plot_results(rows, sweep_rows, [s.name for s in SCENARIOS if any(r["scenario"] == s.name for r in rows)], out_dir / "toy_dc_comparison.png")
        print(f"Merged & plotted {out_dir}")
        return

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    suffix = f"_{args.shard_tag}" if args.shard_tag else ""

    if args.sweep_policy:
        extra_kw = (
            {"cbam_rate": 0.9, "cbam_importer": 0, "allow_subsidy": True}
            if args.sweep_policy == "cbam_sub"
            else {}
        )
        k1_list = (
            [float(x) for x in args.sweep_k1.split(",") if x.strip()]
            if args.sweep_k1
            else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        )
        sweep_rows = []
        for k1 in k1_list:
            base_env = ToyDistributiveConflictEnv(
                num_regions=2,
                capture=(0.15, k1),
                sentiment_weight=0.45,
                **extra_kw,
            )
            env = jym.LogWrapper(jym.StackActionSpaceWrapper(base_env))
            ppo = PPO(
                total_timesteps=args.timesteps,
                learning_rate_start=3e-4,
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
                normalize_rewards=True,
                callbacks=(),
            )
            train_fn = eqx.filter_jit(lambda k: ppo.train(k, env)[0])
            for seed in seeds:
                t0 = time.time()
                key = jax.random.PRNGKey(100 + seed)
                k_train, k_eval = jax.random.split(key)
                agent = train_fn(k_train)
                keys = jax.random.split(k_eval, args.eval_episodes)
                mu0, mu1, sub1, temps, clean1, sent1, ret0, ret1 = _eval_toy_jit(base_env, agent, keys)
                res = {
                    "policy": args.sweep_policy,
                    "kappa_r1": k1,
                    "seed": seed,
                    "mean_mu_r0": float(mu0.mean()),
                    "mean_mu_r1": float(mu1.mean()),
                    "mean_subsidy_r1": float(sub1.mean()),
                    "final_temp": float(temps.mean()),
                    "final_clean_share_r1": float(clean1.mean()),
                    "final_sentiment_r1": float(sent1.mean()),
                    "return_r0": float(ret0.mean()),
                    "return_r1": float(ret1.mean()),
                }
                sweep_rows.append(res)
                print(f"[sweep {args.sweep_policy} k1={k1:.1f} seed={seed}] mu1={res['mean_mu_r1']:.3f} ({time.time()-t0:.1f}s)")
        with (out_dir / f"sweep{suffix}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)
        return

    selected = (
        [s for s in SCENARIOS if s.name in set(args.scenarios.split(","))]
        if args.scenarios
        else SCENARIOS
    )
    rows = []
    for sc in selected:
        base_env = ToyDistributiveConflictEnv(**sc.kwargs)
        env = jym.LogWrapper(jym.StackActionSpaceWrapper(base_env))
        ppo = PPO(
            total_timesteps=args.timesteps,
            learning_rate_start=3e-4,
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
            normalize_rewards=True,
            callbacks=(),
        )
        train_fn = eqx.filter_jit(lambda k: ppo.train(k, env)[0])
        for seed in seeds:
            t0 = time.time()
            key = jax.random.PRNGKey(seed)
            k_train, k_eval = jax.random.split(key)
            agent = train_fn(k_train)
            keys = jax.random.split(k_eval, args.eval_episodes)
            mu0, mu1, sub1, temps, clean1, sent1, ret0, ret1 = _eval_toy_jit(base_env, agent, keys)
            res = {
                "scenario": sc.name,
                "seed": seed,
                "mean_mu_r0": float(mu0.mean()),
                "mean_mu_r1": float(mu1.mean()),
                "mean_subsidy_r1": float(sub1.mean()),
                "final_temp": float(temps.mean()),
                "final_clean_share_r1": float(clean1.mean()),
                "final_sentiment_r1": float(sent1.mean()),
                "return_r0": float(ret0.mean()),
                "return_r1": float(ret1.mean()),
            }
            rows.append(res)
            print(
                f"[{sc.name:<22} seed={seed}] mu0={res['mean_mu_r0']:.3f} "
                f"mu1={res['mean_mu_r1']:.3f} T={res['final_temp']:.2f} "
                f"clean1={res['final_clean_share_r1']:.3f} ({time.time()-t0:.1f}s)"
            )
    with (out_dir / f"summary{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if not args.shard_tag:
        plot_results(rows, [], [s.name for s in selected], out_dir / "toy_dc_comparison.png")


if __name__ == "__main__":
    from pathlib import Path as _P
    # Overwrite cleanly if needed; main runs once
    main()
