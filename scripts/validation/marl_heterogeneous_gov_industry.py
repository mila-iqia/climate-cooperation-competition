"""Stage-B Level-2B MARL experiment: Heterogeneous RL Governments + RL Dirty Industry.

Tests strategic interaction between `gov-XX` (choosing savings & mitigation) and
`dirty-XX` (choosing bilateral export reallocation & anti-climate lobbying effort)
on the 3-region Eora2 MRIO economy (`sectors="dirty"`):
  - Capture sweep (0.0 -> 0.4 -> 0.8): does rational dirty industry avoid wasting
    money on lobbying when capture=0, and ramp up lobbying when capture=0.8?
  - CBAM evasion portfolio under high capture (0.8): elastic diversion vs. sticky
    diversion + effort-based abatement revenue recycling.

Usage:
    uv run python scripts/validation/marl_heterogeneous_gov_industry.py \
        --timesteps 300000 --seeds 0,1,2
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
import jax.numpy as jnp
import jaxnasium as jym
import matplotlib.pyplot as plt
import numpy as np
from jaxnasium.algorithms import PPO

from rice_n import Rice, components, load_params, wrappers
from rice_n.params import load_mrio
from rice_n.political_rice import HeterogeneousPoliticalRice

REPO_ROOT = Path(__file__).resolve().parents[2]
EU_IDX = 1
FOCUS_EXPORTERS = (0, 2)  # 0=SSA, 2=North America
REGION_NAMES = {0: "SSA", 1: "EU/ECA", 2: "North America"}
EU_SCHEDULE = (0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.80, 0.90, 1.0)


@dataclass(frozen=True)
class HetRegime:
    name: str
    capture: float
    cbam_rate: float
    elasticity: float
    diversion_cost_coef: float
    revenue_share: float = 0.0
    transfers_for_abatement: bool = False


REGIMES = [
    HetRegime("H1_cap0.0_cbamOff", 0.0, 0.0, 2.0, 0.5),
    HetRegime("H2_cap0.4_cbamOff", 0.4, 0.0, 2.0, 0.5),
    HetRegime("H3_cap0.8_cbamOff", 0.8, 0.0, 2.0, 0.5),
    HetRegime("H4_cap0.8_cbamOn_elast", 0.8, 0.8, 5.6, 0.0),
    HetRegime(
        "H5_cap0.8_cbamOn_recyc",
        0.8,
        0.8,
        2.0,
        0.5,
        revenue_share=1.0,
        transfers_for_abatement=True,
    ),
]


def build_het_env(params, data, reg: HetRegime):
    base = Rice(
        params=params,
        abatement_cost_fn=components.TransitionCostAbatement(coefficient=10.0),
        consumption_fn=components.ArmingtonConsumption(0.9),
        trade=components.MRIOTrade(
            data=data,
            cbam=components.DifferentialCBAM(EU_IDX),
            cbam_tariff_rate=reg.cbam_rate,
            persistence=0.55,
            pay_for_trade=True,
            trade_demand_elasticity=reg.elasticity,
            diversion_cost_coef=reg.diversion_cost_coef,
            revenue_share=reg.revenue_share,
            allocation_fn=components.by_effort,
            transfers_for_abatement=reg.transfers_for_abatement,
        ),
        num_action_levels=10,
    )
    base = wrappers.MitigationSchedule(base, EU_IDX, EU_SCHEDULE)
    base = wrappers.DiffReward(base)
    if reg.cbam_rate > 0.0:
        base = wrappers.CBAMPenalty(base, 1.0)

    henv = HeterogeneousPoliticalRice(
        env=base,
        capture=reg.capture,
        sentiment_weight=0.12,
        lobby_cost_coef=0.12,
        lobby_scale=1.5,
    )
    wrapped = jym.LogWrapper(jym.StackActionSpaceWrapper(henv))
    return henv, wrapped


def unstack_het_action(henv: HeterogeneousPoliticalRice, stacked_action: dict):
    """Unpack StackActionSpaceWrapper outputs back into HeterogeneousPoliticalRice dict."""
    # StackActionSpaceWrapper sorts dict keys alphabetically:
    # gov: ['mitigation_rate', 'savings_rate'] -> index 0 is mitigation, 1 is savings
    # dirty: ['export_reallocation' (len 6), 'lobbying_effort' (scalar)] -> [:6] realloc, [6] lobby
    out = {}
    for a in henv.gov_agents:
        arr = stacked_action[a]
        out[a] = {
            "mitigation_rate": arr[0],
            "savings_rate": arr[1],
        }
    for a in henv.industry_agents:
        arr = stacked_action[a]
        out[a] = {
            "export_reallocation": arr[:-1],
            "lobbying_effort": arr[-1],
        }
    return out


@eqx.filter_jit
def _eval_het_jit(henv: HeterogeneousPoliticalRice, agent, keys):
    levels = float(henv.num_action_levels)

    def single_ep(k):
        k_reset, k_scan = jax.random.split(k)
        obs, state = henv.reset_env(k_reset)

        def step_fn(carry, step_k):
            ob, st = carry
            k_act, k_st = jax.random.split(step_k)
            raw_act = agent.get_action(k_act, ob)
            act = unstack_het_action(henv, raw_act)
            lob_rates = jnp.stack(
                [
                    jnp.asarray(act[a]["lobbying_effort"], jnp.float32) / levels
                    for a in henv.industry_agents
                ]
            )
            ts, nst = henv.step_env(k_st, st, act)
            flows = nst["trade_flows"]
            dirty_to_eu = flows[:, EU_IDX, 0]
            dirty_tot = flows[:, :, 0].sum(axis=1)
            deu = dirty_to_eu / (dirty_tot + 1e-12)
            return (ts.observation, nst), (
                nst["mitigation_rates_all_regions"],
                lob_rates,
                deu,
                nst["dirty_profit"],
                nst["public_sentiment"],
            )

        (_, final_st), (mus, lobs, deus, profs, sents) = jax.lax.scan(
            step_fn, (obs, state), jax.random.split(k_scan, henv.env.episode_length)
        )
        return (
            mus[-5:].mean(axis=0),
            lobs[-5:].mean(axis=0),
            deus[-5:].mean(axis=0),
            profs[-5:].mean(axis=0),
            sents[-5:].mean(axis=0),
            final_st["global_temperature"][0],
        )

    return jax.vmap(single_ep)(keys)


def eval_het(henv: HeterogeneousPoliticalRice, agent, eval_key, num_episodes: int = 16):
    keys = jax.random.split(eval_key, num_episodes)
    mu, lob, deu, prof, sent, temp = _eval_het_jit(henv, agent, keys)
    return {
        "mu": np.asarray(mu.mean(axis=0)),
        "lobby_effort": np.asarray(lob.mean(axis=0)),
        "dirty_eu_share": np.asarray(deu.mean(axis=0)),
        "dirty_profit": np.asarray(prof.mean(axis=0)),
        "sentiment": np.asarray(sent.mean(axis=0)),
        "final_temp": float(temp.mean()),
    }


def plot_het(summary_rows: list[dict], regime_names: list[str], base_eu_share: float, out_path: Path):
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.3))
    x = np.arange(len(regime_names))
    specs = [
        ("focus_lobby_effort", "Dirty Industry Lobbying Effort", "#b7791f", (0.0, 1.0), None),
        ("focus_mu", "Non-EU Gov Mitigation Rate", "#2b6cb0", (0.0, 1.0), None),
        ("focus_dirty_eu_share", "Dirty EU Export Share", "#805ad5", (0.0, 0.8), base_eu_share),
        ("final_temp", "Final Atmospheric Temp (°C)", "#c53030", None, None),
    ]
    for ax, (col, title, color, ylim, hline) in zip(axes, specs):
        means, stds = [], []
        for rname in regime_names:
            vals = [r[col] for r in summary_rows if r["regime"] == rname]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
        ax.bar(x, means, yerr=stds, capsize=3, color=color, alpha=0.88)
        if hline is not None:
            ax.axhline(hline, color="gray", linestyle="--", linewidth=1.0, label="Eora2 baseline")
            ax.legend(fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(regime_names, rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9.5)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Level-2B Multi-Role MARL (RL Governments + RL Dirty Industry, 3-Region Eora2)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _het_worker(task: dict):
    t0 = time.time()
    reg: HetRegime = task["regime"]
    seed: int = task["seed"]
    params = load_params(3)
    data = load_mrio(
        REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_3/mrio_bundle.npz",
        sectors="dirty",
        emissions_scope="direct",
    )
    henv, wenv = build_het_env(params, data, reg)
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
        normalize_rewards=True,
        callbacks=(),
    )
    key = jax.random.PRNGKey(seed)
    k_train, k_eval = jax.random.split(key)
    agent, _ = ppo.train(k_train, wenv)
    res = eval_het(henv, agent, k_eval, num_episodes=task["eval_episodes"])
    f_idx = np.array(FOCUS_EXPORTERS, dtype=int)
    s_row = {
        "regime": reg.name,
        "seed": seed,
        "capture": reg.capture,
        "cbam_rate": reg.cbam_rate,
        "focus_mu": float(res["mu"][f_idx].mean()),
        "focus_lobby_effort": float(res["lobby_effort"][f_idx].mean()),
        "focus_dirty_eu_share": float(res["dirty_eu_share"][f_idx].mean()),
        "focus_dirty_profit": float(res["dirty_profit"][f_idx].mean()),
        "focus_sentiment": float(res["sentiment"][f_idx].mean()),
        "final_temp": res["final_temp"],
    }
    r_rows = [
        {
            "regime": reg.name,
            "seed": seed,
            "region": r,
            "region_name": REGION_NAMES[r],
            "mu": float(res["mu"][r]),
            "lobby_effort": float(res["lobby_effort"][r]),
            "dirty_eu_share": float(res["dirty_eu_share"][r]),
            "dirty_profit": float(res["dirty_profit"][r]),
            "sentiment": float(res["sentiment"][r]),
        }
        for r in range(henv.num_regions)
    ]
    return s_row, r_rows, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=300000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--regimes", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--shard-tag", type=str, default="")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    data = load_mrio(
        REPO_ROOT / "csv_asset/mrio/eora2_agg/2015/agg_3/mrio_bundle.npz",
        sectors="dirty",
        emissions_scope="direct",
    )
    base_eu_share = float(
        np.mean([data.destination_shares[r, 0, EU_IDX] for r in FOCUS_EXPORTERS])
    )
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else REPO_ROOT / "outputs" / f"marl_het_gov_industry_3r_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        summary_rows, region_rows = [], []
        for p in sorted(out_dir.glob("summary_*.csv")):
            with p.open() as f:
                for r in csv.DictReader(f):
                    summary_rows.append({k: (r[k] if k == "regime" else int(r[k]) if k == "seed" else float(r[k])) for k in r})
        for p in sorted(out_dir.glob("per_region_*.csv")):
            with p.open() as f:
                for r in csv.DictReader(f):
                    region_rows.append({k: (r[k] if k in ("regime", "region_name") else int(r[k]) if k in ("seed", "region") else float(r[k])) for k in r})
        with (out_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        with (out_dir / "per_region.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(region_rows[0].keys()))
            w.writeheader()
            w.writerows(region_rows)
        plot_het(summary_rows, [r.name for r in REGIMES if any(x["regime"] == r.name for x in summary_rows)], base_eu_share, out_dir / "heterogeneous_marl_comparison.png")
        print(f"Merged & plotted Level-2B results in {out_dir}")
        return

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    selected = (
        [r for r in REGIMES if r.name in set(args.regimes.split(","))]
        if args.regimes
        else REGIMES
    )
    params = load_params(3)
    summary_rows, region_rows = [], []
    f_idx = np.array(FOCUS_EXPORTERS, dtype=int)
    for reg in selected:
        henv, wenv = build_het_env(params, data, reg)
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
        train_fn = eqx.filter_jit(lambda k: ppo.train(k, wenv)[0])
        for seed in seeds:
            t0 = time.time()
            key = jax.random.PRNGKey(seed)
            k_train, k_eval = jax.random.split(key)
            agent = train_fn(k_train)
            res = eval_het(henv, agent, k_eval, num_episodes=args.eval_episodes)
            elapsed = time.time() - t0
            s_row = {
                "regime": reg.name,
                "seed": seed,
                "capture": reg.capture,
                "cbam_rate": reg.cbam_rate,
                "focus_mu": float(res["mu"][f_idx].mean()),
                "focus_lobby_effort": float(res["lobby_effort"][f_idx].mean()),
                "focus_dirty_eu_share": float(res["dirty_eu_share"][f_idx].mean()),
                "focus_dirty_profit": float(res["dirty_profit"][f_idx].mean()),
                "focus_sentiment": float(res["sentiment"][f_idx].mean()),
                "final_temp": res["final_temp"],
            }
            r_rows = [
                {
                    "regime": reg.name,
                    "seed": seed,
                    "region": r,
                    "region_name": REGION_NAMES[r],
                    "mu": float(res["mu"][r]),
                    "lobby_effort": float(res["lobby_effort"][r]),
                    "dirty_eu_share": float(res["dirty_eu_share"][r]),
                    "dirty_profit": float(res["dirty_profit"][r]),
                    "sentiment": float(res["sentiment"][r]),
                }
                for r in range(henv.num_regions)
            ]
            summary_rows.append(s_row)
            region_rows.extend(r_rows)
            print(
                f"[{s_row['regime']:<24} seed={s_row['seed']}] lobby={s_row['focus_lobby_effort']:.3f} "
                f"mu={s_row['focus_mu']:.3f} dirtyEU={s_row['focus_dirty_eu_share']:.3f} "
                f"T={s_row['final_temp']:.2f} ({elapsed:.1f}s)"
            )

    suffix = f"_{args.shard_tag}" if args.shard_tag else ""
    with (out_dir / f"summary{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (out_dir / f"per_region{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(region_rows[0].keys()))
        w.writeheader()
        w.writerows(region_rows)
    if not args.shard_tag:
        plot_het(summary_rows, [r.name for r in selected], base_eu_share, out_dir / "heterogeneous_marl_comparison.png")


if __name__ == "__main__":
    main()
