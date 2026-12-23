"""cbam_experiment_G_finance.py

Phase 2G — finance schemes beyond CBAM revenue (G1 / G2 / G5).

Schemes (``--scheme``):
  g1  Domestic carbon-price revenue pool (club_fiscal_share sweep).
      Sponsors (EU without a club) contribute a share of implied carbon-tax
      revenue MAC(μ)·σ(1−μ)·Y to the transfer pool — an *internally financed*
      pool 1–2 orders larger than CBAM revenue.  IMF ICPF (Parry et al. 2021);
      Cramton et al. (2017).
  g2  Multi-sponsor CBAM pool (MRIOMultiClub core-set sweep).
      Fixed competing-club cores collectively levy CBAM; the pool is recycled
      to non-members.  UK CBAM 2027 / G7 climate club; Hagen & Schneider
      (2021); Farrokhi & Lashkaripour (2024).
  g5  Allocation-rule comparison including the new "damages" rule
      (ex-post loss-and-damage targeting, UNFCCC FRLD 2023).

All arms are scored on mean non-EU mitigation (crowd-out attenuation Δ_crowd
vs the scheme's own zero/control arm), transfer-to-GDP accounting, and EU
dirty-export share.

Usage (from rice_jax/, rice-jax conda env):
    python cbam/drivers/cbam_experiment_G_finance.py --scheme g1 \
        [--sweep 0,0.1,0.3,1.0] [--timesteps 1000000] [--seed 0]
    python cbam/drivers/cbam_experiment_G_finance.py --scheme g5 \
        [--sweep burden,effort,vulnerability,damages]
    python cbam/drivers/cbam_experiment_G_finance.py --scheme g2 \
        [--sweep "3;3,5;3,5,7"]   # semicolon-separated sponsor core sets
"""

import argparse
import os as _os
import sys
import time
from datetime import datetime
from pathlib import Path

import cloudpickle
import jax
import matplotlib
import numpy as np

from _experiment_util import (
    get_log_dir,
    get_output_dir,
    run_single_episode,
    with_log_info_fn,
)
from cbam.config.canonical_config import (
    CANONICAL_YAML_DIR,
    EU_REGION_IDX,
    EVAL_LAST_T,
    NUM_EVAL_EPISODES,
    NUM_REGIONS,
    REGION_NAMES,
    canonical_env_kwargs,
    canonical_train_kwargs,
    make_canonical_env,
)
from rice_jax.training import (
    LoggingPPO,
    episode_return_curve,
    make_combined_log_fn,
    make_csv_log_fn,
    make_print_log_fn,
)
from rice_jax.utils import full_state_info_log_fn, load_region_yamls

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after Agg)

_RICE_JAX_ROOT = Path(__file__).resolve().parents[2]
if str(_RICE_JAX_ROOT) not in sys.path:
    sys.path.insert(0, str(_RICE_JAX_ROOT))

OUTPUT_DIR = get_output_dir("plots")
LOG_DIR = get_log_dir("training_logs")

NON_EU = [r for r in range(NUM_REGIONS) if r != EU_REGION_IDX]

DEFAULT_SWEEPS = {
    "g1": "0,0.1,0.3,1.0",
    "g2": "3;3,5;3,5,7",
    "g5": "burden,effort,vulnerability,damages",
}


# ── Env factories ───────────────────────────────────────────────────────────


def _common_overrides(allocation, transfer_mode):
    return dict(
        revenue_share=1.0,
        transfer_allocation=allocation,
        transfer_mode=transfer_mode,
    )


def _build_g1(share, allocation, transfer_mode):
    """Canonical wrapped env (stacked + LogWrapper) with the G1 channel."""
    overrides = _common_overrides(allocation, transfer_mode)
    train_env = make_canonical_env(
        for_training=True, club_fiscal_share=share, **overrides
    )
    eval_env = make_canonical_env(
        for_training=False, club_fiscal_share=share, **overrides
    )
    return train_env, eval_env, False  # negotiation_cycle=False


def _build_g5(allocation, transfer_mode):
    overrides = _common_overrides(allocation, transfer_mode)
    train_env = make_canonical_env(for_training=True, **overrides)
    eval_env = make_canonical_env(for_training=False, **overrides)
    return train_env, eval_env, False


def _build_g2(cores, allocation, transfer_mode):
    """MRIOMultiClub with fixed sponsor cores (no stacking: mixed spaces)."""
    import jaxnasium as jym

    from rice_jax import MRIOMultiClub

    kwargs = canonical_env_kwargs()
    kwargs.update(_common_overrides(allocation, transfer_mode))
    region_params = load_region_yamls(NUM_REGIONS, yaml_dir=CANONICAL_YAML_DIR)
    raw = MRIOMultiClub(
        region_params=region_params, club_cores=tuple(cores), **kwargs
    )
    return jym.LogWrapper(raw), raw, True


# ── Training ────────────────────────────────────────────────────────────────


def _make_log_fn(label, num_iters):
    _os.makedirs(LOG_DIR, exist_ok=True)
    csv_path = _os.path.join(LOG_DIR, f"finance_{label}.csv")
    _print_fn = make_print_log_fn(num_iterations=num_iters)
    _drop = {"actions", "action_mean", "action_var"}

    def _compact(data, iteration):
        _print_fn({k: v for k, v in data.items() if k not in _drop}, iteration)

    return make_combined_log_fn(_compact, make_csv_log_fn(csv_path)), csv_path


def _train(label, train_env, key, total_timesteps):
    train_kwargs = canonical_train_kwargs(total_timesteps=total_timesteps)
    num_iters = (
        total_timesteps // train_kwargs["num_envs"] // train_kwargs["num_steps"]
    )
    log_fn, csv_path = _make_log_fn(label, num_iters)
    ppo = LoggingPPO(
        log_function=log_fn,
        **{k: v for k, v in train_kwargs.items() if k != "total_timesteps"},
        total_timesteps=total_timesteps,
    )
    print(f"\n{'━' * 55}\n  Training: {label}\n{'━' * 55}")
    t0 = time.perf_counter()
    agent, metrics = ppo.train(key, train_env)
    print(f"  Done in {time.perf_counter() - t0:.0f}s")
    return agent, episode_return_curve(metrics), csv_path


# ── Evaluation ──────────────────────────────────────────────────────────────


def _to_arr(val, num_regions):
    """Per-region series → (T, NR). full_state_info_log_fn emits dicts only for
    ``*_all_regions`` keys (+ aggregate_consumption); other per-region state
    keys arrive as raw (T, NR) arrays."""
    if isinstance(val, dict):
        return np.stack([np.array(val[i]) for i in range(num_regions)], axis=-1)
    return np.array(val)


def _eval(key, eval_env, agent, negotiation_cycle):
    import equinox as eqx

    logged_env = with_log_info_fn(eval_env, full_state_info_log_fn)

    @eqx.filter_jit
    def _episode(ep_key):
        return run_single_episode.__wrapped__(ep_key, logged_env, agent)

    keys_per_region = {
        "mitigation": "mitigation_rates_all_regions",
        "gross_output": "gross_output_all_regions",
        "transfer_received": "transfer_received",
        "cbam_cost": "cbam_cost_all_regions",
        "consumption": "aggregate_consumption",
        "utility": "utility_all_regions",
    }
    out = {k: [] for k in keys_per_region}
    out["temp_atmosphere"] = []
    out["trade_flows"] = []
    out["carbon_revenue_contrib"] = []

    for ep_id in range(NUM_EVAL_EPISODES):
        ep_key = jax.random.fold_in(key, 90_000 + ep_id)
        logs = _episode(ep_key)
        for k, state_key in keys_per_region.items():
            out[k].append(_to_arr(logs[state_key], NUM_REGIONS))
        out["temp_atmosphere"].append(
            np.array(logs["global_temperature"]["atmosphere"])
        )
        out["trade_flows"].append(np.array(logs["trade_flows"]))
        if "carbon_revenue_contrib" in logs:
            out["carbon_revenue_contrib"].append(
                _to_arr(logs["carbon_revenue_contrib"], NUM_REGIONS)
            )

    if not out["carbon_revenue_contrib"]:
        out.pop("carbon_revenue_contrib")
    ev = {k: np.stack(v, 0) for k, v in out.items()}  # (E, T[, ...])
    if negotiation_cycle:
        # keep climate-stage entries only (cycle: propose, evaluate, climate)
        ev = {k: v[:, 2::3] for k, v in ev.items()}
    return ev


def _summarise(ev):
    last = EVAL_LAST_T
    mu = ev["mitigation"][:, -last:]                       # (E, last, NR)
    transfers = ev["transfer_received"][:, -last:]
    gdp = ev["gross_output"][:, -last:]
    tf = ev["trade_flows"][:, -last:]                      # (E, last, NR, NR, NS)

    dirty_to_eu = tf[..., EU_REGION_IDX, 0]                # (E, last, NR)
    total_dirty = tf[..., 0].sum(axis=-1)                  # (E, last, NR)
    eu_dirty_share = dirty_to_eu / (total_dirty + 1e-8)

    summary = {
        "mean_mu_non_eu": float(mu[..., NON_EU].mean()),
        "transfer_over_gdp_non_eu": float(
            (transfers[..., NON_EU] / (gdp[..., NON_EU] + 1e-8)).mean()
        ),
        "pool_per_step": float(transfers.sum(-1).mean()),
        "eu_dirty_share_non_eu": float(eu_dirty_share[..., NON_EU].mean()),
        "final_temperature": float(ev["temp_atmosphere"][:, -1].mean()),
    }
    if "carbon_revenue_contrib" in ev:
        contrib = ev["carbon_revenue_contrib"][:, -last:]
        summary["sponsor_contrib_over_gdp"] = float(
            (contrib.sum(-1) / (gdp[..., EU_REGION_IDX] + 1e-8)).mean()
        )
    return summary


# ── Summary plot ────────────────────────────────────────────────────────────


def _summary_plot(scheme, arm_labels, results, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    xs = np.arange(len(arm_labels))

    panels = [
        ("mean_mu_non_eu", "Mean non-EU μ (last steps)"),
        ("transfer_over_gdp_non_eu", "Transfer / GDP (non-EU)"),
        ("eu_dirty_share_non_eu", "EU dirty-export share (non-EU)"),
    ]
    for ax, (key, title) in zip(axes, panels):
        vals = [results[a]["summary"][key] for a in arm_labels]
        ax.bar(xs, vals, color="#457b9d")
        ax.set_xticks(xs)
        ax.set_xticklabels(arm_labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(title)

    fig.suptitle(f"Phase 2G — finance scheme {scheme}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  summary plot → {out_path}")


# ── Main ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=["g1", "g2", "g5"], required=True)
    parser.add_argument("--sweep", type=str, default=None,
                        help="scheme-specific arm list (see DEFAULT_SWEEPS)")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allocation", type=str, default="effort")
    parser.add_argument("--transfer-mode", type=str, default="abatement")
    parser.add_argument("--save-agents", action="store_true", default=False)
    args = parser.parse_args()

    sweep = args.sweep or DEFAULT_SWEEPS[args.scheme]
    key = jax.random.PRNGKey(args.seed)

    if args.scheme == "g1":
        arms = [(f"share={v}", float(v)) for v in sweep.split(",")]
    elif args.scheme == "g2":
        arms = [
            (f"cores={{{cs}}}", tuple(int(c) for c in cs.split(",")))
            for cs in sweep.split(";")
        ]
    else:  # g5
        arms = [(alloc.strip(), alloc.strip()) for alloc in sweep.split(",")]

    results = {}
    for i, (label, value) in enumerate(arms):
        if args.scheme == "g1":
            train_env, eval_env, cyc = _build_g1(
                value, args.allocation, args.transfer_mode
            )
        elif args.scheme == "g2":
            train_env, eval_env, cyc = _build_g2(
                value, args.allocation, args.transfer_mode
            )
        else:
            train_env, eval_env, cyc = _build_g5(value, args.transfer_mode)

        agent, curve, csv_path = _train(
            f"{args.scheme}_{label}_s{args.seed}".replace("/", "-"),
            train_env,
            jax.random.fold_in(key, i),
            args.timesteps,
        )
        ev = _eval(jax.random.fold_in(key, 10_000 + i), eval_env, agent, cyc)
        summary = _summarise(ev)
        extra = (
            f"  sponsor contrib/GDP={summary['sponsor_contrib_over_gdp']:.4f}"
            if "sponsor_contrib_over_gdp" in summary
            else ""
        )
        print(
            f"  {label}: non-EU μ={summary['mean_mu_non_eu']:.3f}  "
            f"transfer/GDP={summary['transfer_over_gdp_non_eu']:.4f}  "
            f"EU dirty share={summary['eu_dirty_share_non_eu']:.3f}  "
            f"T={summary['final_temperature']:.2f}°C{extra}"
        )
        results[label] = {
            "value": value,
            "eval": ev,
            "summary": summary,
            "return_curve": np.asarray(curve),
            "csv": csv_path,
        }
        if args.save_agents:
            results[label]["agent"] = agent

    # Δ_crowd vs the first arm (control by convention: share=0 / single core /
    # "burden").
    labels = [label for label, _ in arms]
    base_mu = results[labels[0]]["summary"]["mean_mu_non_eu"]
    for label in labels:
        results[label]["summary"]["delta_crowd_vs_control"] = (
            results[label]["summary"]["mean_mu_non_eu"] - base_mu
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"cbam_experiment_G_finance_{args.scheme}_{ts}"
    _os.makedirs(OUTPUT_DIR, exist_ok=True)
    _summary_plot(args.scheme, labels, results, _os.path.join(OUTPUT_DIR, f"{stem}.png"))

    payload = {
        "scheme": args.scheme,
        "arms": labels,
        "seed": args.seed,
        "timesteps": args.timesteps,
        "allocation": args.allocation,
        "transfer_mode": args.transfer_mode,
        "num_regions": NUM_REGIONS,
        "region_names": {i: REGION_NAMES[i] for i in range(NUM_REGIONS)},
        "env_kwargs": canonical_env_kwargs(),
        "train_kwargs": canonical_train_kwargs(total_timesteps=args.timesteps),
        "results": results,
    }
    pkl_path = _os.path.join(OUTPUT_DIR, f"{stem}.pkl")
    with open(pkl_path, "wb") as fh:
        cloudpickle.dump(payload, fh)
    print(f"  results pkl → {pkl_path}")


if __name__ == "__main__":
    main()
