"""cbam_experiment_M_mediator.py

Phase 2M — mediator objective-function comparison (M1/M2).

Trains the MRIOClubMediator (a learning mediator that designs the CBAM club:
mitigation floor ``club_rate`` + recycled fraction ``club_revenue_share``)
under a ladder of mediator objectives, then compares the *designed mechanisms*
and their outcomes:

  - designed terms : offered club rate, revenue share, membership trajectory
  - outcomes       : mean non-EU mitigation, temperature, Gini(C/capita),
                     member vs non-member utility split

Objectives (mediator_reward_mode):
  members | emissions | utilitarian | rawlsian | composite

Literature: Nordhaus (2015, AER) clubs; Zheng et al. (2022, Sci. Adv.)
AI-Economist two-level RL mechanism design; Adler et al. (2017) prioritarianism.

Usage (from rice_jax/, rice-jax conda env):
    python cbam/drivers/cbam_experiment_M_mediator.py \
        [--timesteps 1000000] [--objectives members,emissions,...] [--seed 0] \
        [--allocation effort] [--transfer-mode abatement] [--fixed-club 0.5,0.3]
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
    NUM_EVAL_EPISODES,
    NUM_REGIONS,
    REGION_NAMES,
    canonical_env_kwargs,
    canonical_train_kwargs,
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

ALL_OBJECTIVES = ["members", "emissions", "utilitarian", "rawlsian", "composite"]
NON_EU = [r for r in range(NUM_REGIONS) if r != EU_REGION_IDX]


# ── Env factory ──────────────────────────────────────────────────────────────


def _build_env(objective, allocation, transfer_mode, fixed_club):
    """Raw (unwrapped) MRIOClubMediator on the canonical config.

    No StackActionSpaceWrapper: the action dict mixes Discrete(2) club_join
    with Discrete(L) — same constraint as the club/Themis envs.
    """
    from rice_jax import MRIOClubMediator

    kwargs = canonical_env_kwargs()
    kwargs.update(
        transfer_allocation=allocation,
        transfer_mode=transfer_mode,
        revenue_share=0.0,  # live value comes from state["club_revenue_share"]
    )
    region_params = load_region_yamls(NUM_REGIONS, yaml_dir=CANONICAL_YAML_DIR)
    return MRIOClubMediator(
        region_params=region_params,
        mediator_reward_mode=objective,
        fixed_club_params=fixed_club,
        **kwargs,
    )


def _wrap_for_training(raw_env):
    import jaxnasium as jym

    return jym.LogWrapper(raw_env)


# ── Training ────────────────────────────────────────────────────────────────


def _make_log_fn(label, num_iters):
    _os.makedirs(LOG_DIR, exist_ok=True)
    csv_path = _os.path.join(LOG_DIR, f"mediator_{label}.csv")
    _print_fn = make_print_log_fn(num_iterations=num_iters)
    _drop = {"actions", "action_mean", "action_var"}

    def _compact(data, iteration):
        _print_fn({k: v for k, v in data.items() if k not in _drop}, iteration)

    return make_combined_log_fn(_compact, make_csv_log_fn(csv_path)), csv_path


def _train(label, raw_env, key, total_timesteps):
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
    agent, metrics = ppo.train(key, _wrap_for_training(raw_env))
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


def _climate_steps(arr):
    """Keep climate-stage entries only (cycle: propose, evaluate, climate)."""
    return arr[:, 2::3] if arr.ndim >= 2 else arr[2::3]


def _eval(key, raw_env, agent):
    import equinox as eqx

    eval_env = with_log_info_fn(raw_env, full_state_info_log_fn)

    @eqx.filter_jit
    def _episode(ep_key):
        return run_single_episode.__wrapped__(ep_key, eval_env, agent)

    nr = raw_env.num_regions
    keys_per_region = {
        "mitigation": "mitigation_rates_all_regions",
        "consumption": "aggregate_consumption",
        "labor": "labor_all_regions",
        "utility": "utility_all_regions",
        "membership": "club_membership",
        "transfer_received": "transfer_received",
        "cbam_cost": "cbam_cost_all_regions",
    }
    out = {k: [] for k in keys_per_region}
    out["temp_atmosphere"] = []
    out["club_rate"] = []
    out["club_revenue_share"] = []

    for ep_id in range(NUM_EVAL_EPISODES):
        ep_key = jax.random.fold_in(key, 90_000 + ep_id)
        logs = _episode(ep_key)
        for k, state_key in keys_per_region.items():
            out[k].append(_to_arr(logs[state_key], nr))
        out["temp_atmosphere"].append(
            np.array(logs["global_temperature"]["atmosphere"])
        )
        out["club_rate"].append(np.array(logs["club_mitigation_rate"]))
        out["club_revenue_share"].append(np.array(logs["club_revenue_share"]))

    return {k: np.stack(v, 0) for k, v in out.items()}  # (E, T[, NR])


def _gini_np(x):
    xs = np.sort(np.asarray(x, dtype=np.float64))
    n = xs.shape[0]
    idx = np.arange(1, n + 1)
    return float(((2 * idx - n - 1) * xs).sum() / (n * xs.sum() + 1e-8))


def _summarise(ev):
    """Scalar readouts per arm (climate steps, last-third window)."""
    mem = _climate_steps(ev["membership"])          # (E, Tc, NR)
    mu = _climate_steps(ev["mitigation"])
    rate = _climate_steps(ev["club_rate"])          # (E, Tc)
    rs = _climate_steps(ev["club_revenue_share"])
    cons = _climate_steps(ev["consumption"])
    labor = _climate_steps(ev["labor"])
    util = _climate_steps(ev["utility"])
    last = max(mem.shape[1] // 3, 1)

    pc = cons[:, -last:] / (labor[:, -last:] + 1e-8)
    member_mask = mem[:, -last:] > 0.5
    util_last = util[:, -last:]
    return {
        "membership_rate": float(mem[:, -last:].mean()),
        "offered_club_rate": float(rate[:, -last:].mean()),
        "revenue_share": float(rs[:, -last:].mean()),
        "mean_mu_non_eu": float(mu[:, -last:, NON_EU].mean()),
        "final_temperature": float(ev["temp_atmosphere"][:, -1].mean()),
        "gini_consumption_pc": _gini_np(pc.mean(axis=(0, 1))),
        "member_utility": (
            float(util_last[member_mask].mean()) if member_mask.any() else float("nan")
        ),
        "nonmember_utility": (
            float(util_last[~member_mask].mean())
            if (~member_mask).any()
            else float("nan")
        ),
    }


# ── Summary plot ────────────────────────────────────────────────────────────


def _summary_plot(objectives, results, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cmap = plt.get_cmap("tab10")
    colors = {o: cmap(i % 10) for i, o in enumerate(objectives)}

    panels = [
        ("membership", "Club membership rate", lambda ev: _climate_steps(ev["membership"]).mean(0).mean(-1)),
        ("club_rate", "Offered club rate μ*", lambda ev: _climate_steps(ev["club_rate"]).mean(0)),
        ("club_revenue_share", "Designed revenue share", lambda ev: _climate_steps(ev["club_revenue_share"]).mean(0)),
        ("mitigation", "Mean non-EU mitigation μ", lambda ev: _climate_steps(ev["mitigation"]).mean(0)[:, NON_EU].mean(-1)),
    ]
    for ax, (key, title, fn) in zip(axes.flat, panels):
        for o in objectives:
            ax.plot(fn(results[o]["eval"]), color=colors[o], label=o)
        ax.set_title(title)
        ax.set_xlabel("climate step")
        ax.legend(fontsize=8)

    fig.suptitle("Phase 2M — mediator objective comparison (MRIOClubMediator)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  summary plot → {out_path}")


# ── Main ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--objectives", type=str, default=",".join(ALL_OBJECTIVES),
        help="comma-separated mediator_reward_mode arms",
    )
    parser.add_argument("--allocation", type=str, default="effort")
    parser.add_argument("--transfer-mode", type=str, default="abatement")
    parser.add_argument(
        "--fixed-club", type=str, default=None,
        help="'rate,revenue_share' — bypass the mediator policy (sanity arm)",
    )
    parser.add_argument("--save-agents", action="store_true", default=False)
    args = parser.parse_args()

    objectives = [o.strip() for o in args.objectives.split(",") if o.strip()]
    fixed_club = (
        tuple(float(v) for v in args.fixed_club.split(",")) if args.fixed_club else None
    )
    key = jax.random.PRNGKey(args.seed)

    results = {}
    for i, obj in enumerate(objectives):
        label = f"{obj}_s{args.seed}"
        raw_env = _build_env(obj, args.allocation, args.transfer_mode, fixed_club)
        agent, curve, csv_path = _train(
            label, raw_env, jax.random.fold_in(key, i), args.timesteps
        )
        ev = _eval(jax.random.fold_in(key, 10_000 + i), raw_env, agent)
        summary = _summarise(ev)
        print(
            f"  {obj}: membership={summary['membership_rate']:.2f}  "
            f"μ*={summary['offered_club_rate']:.2f}  "
            f"rs={summary['revenue_share']:.2f}  "
            f"non-EU μ={summary['mean_mu_non_eu']:.3f}  "
            f"T={summary['final_temperature']:.2f}°C  "
            f"Gini={summary['gini_consumption_pc']:.3f}"
        )
        results[obj] = {
            "eval": ev,
            "summary": summary,
            "return_curve": np.asarray(curve),
            "csv": csv_path,
        }
        if args.save_agents:
            results[obj]["agent"] = agent

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"cbam_experiment_M_mediator_{ts}"
    _os.makedirs(OUTPUT_DIR, exist_ok=True)
    _summary_plot(objectives, results, _os.path.join(OUTPUT_DIR, f"{stem}.png"))

    payload = {
        "objectives": objectives,
        "seed": args.seed,
        "timesteps": args.timesteps,
        "allocation": args.allocation,
        "transfer_mode": args.transfer_mode,
        "fixed_club": fixed_club,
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
