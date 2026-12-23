"""Posthoc dose-response analysis for the shield-strength sweep.

Usage (from rice_jax/):

    conda run -n rice-jax python pls_club/posthoc/analyze_shield_strength_sweep.py \
        pls_club/plots/pls_shield_strength_sweep_s0-1-2.pkl [more.pkl ...]

Multiple pickles (e.g. split-seed invocations) are merged. Writes
``summary.csv``, ``scorecard.md``, and ``dose_response.png`` to a sibling
``<first_pkl_stem>_posthoc/`` directory unless ``--output-dir`` is supplied.
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

METRICS: list[tuple[str, str]] = [
    ("defection_frequency", "Defection freq."),
    ("mean_shortfall", "Floor shortfall"),
    ("mean_mitigation", "Mitigation"),
    ("mean_floor", "Accepted floor"),
    ("mean_global_emissions", "Emissions/step"),
    ("cumulative_emissions", "Cumulative emissions"),
    ("mean_import_tariff", "Import tariff"),
    ("mean_reward", "Reward"),
]


def _episode_row(run: dict, ep_idx: int, episode: dict) -> dict:
    # climate steps: current_timestep = i + 1, climate when (i + 1) % 3 == 0
    steps = np.arange(len(episode["global_emissions"]))
    idx = steps[(steps + 1) % 3 == 0]
    tail = idx[-(len(idx) // 3):]
    mit = np.asarray(episode["mitigation_rates_all_regions"], dtype=float)
    floors = np.asarray(episode["min_mitigation_floor"], dtype=float)
    shortfall = np.maximum(0.0, floors - mit)
    rewards = np.stack(
        [np.asarray(v, dtype=float) for k, v in sorted(episode["rewards"].items())],
        axis=-1,
    )
    emissions = np.asarray(episode["global_emissions"], dtype=float)
    tariffs = np.asarray(episode["import_tariffs"], dtype=float)
    return {
        "condition": run["condition"],
        "shield_strength": run["shield_strength"],
        "base_seed": run["base_seed"],
        "episode": ep_idx,
        "mean_mitigation": float(mit[tail].mean()),
        "mean_floor": float(floors[tail].mean()),
        "mean_shortfall": float(shortfall[tail].mean()),
        "defection_frequency": float((shortfall[tail] > 1e-6).mean()),
        "mean_global_emissions": float(emissions[tail].mean()),
        "cumulative_emissions": float(emissions[idx].sum()),
        "mean_import_tariff": float(tariffs[tail].mean()),
        "mean_reward": float(rewards[tail].mean()),
    }


def _mean_std(rows: list[dict], key: str) -> tuple[float, float]:
    vals = np.asarray([r[key] for r in rows], dtype=float)
    return float(vals.mean()), float(vals.std())


def plot_dose_response(rows: list[dict], out_path: Path) -> None:
    shield_rows = [r for r in rows if r["shield_strength"] is not None]
    hard_rows = [r for r in rows if r["shield_strength"] is None]
    strengths = sorted({r["shield_strength"] for r in shield_rows})

    fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    for ax, (key, label) in zip(axes.flat, METRICS):
        means, stds = zip(
            *[
                _mean_std([r for r in shield_rows if r["shield_strength"] == s], key)
                for s in strengths
            ]
        )
        ax.errorbar(
            strengths, means, yerr=stds, marker="o", capsize=3,
            color="#d1495b", label="PLS shield",
        )
        if hard_rows:
            h_mean, h_std = _mean_std(hard_rows, key)
            ax.axhline(h_mean, ls="--", color="#657786", label="hard mask")
            ax.axhspan(h_mean - h_std, h_mean + h_std, color="#657786", alpha=0.15)
        ax.set_title(label)
        ax.set_xlabel("shield strength")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(
        "Tariff-ambition club: shield-strength dose-response "
        "(last-third climate steps; strength 0 = tariff-only)"
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_scorecard(rows: list[dict], out_path: Path) -> None:
    conditions: list[tuple[str, float | None]] = []
    for r in rows:
        key = (r["condition"], r["shield_strength"])
        if key not in conditions:
            conditions.append(key)
    # hard mask first, then shields by ascending strength
    conditions.sort(key=lambda c: (-1.0 if c[1] is None else c[1]))

    lines = [
        "# Shield-strength sweep scorecard",
        "",
        "Last-third climate-step means (std over seeds x episodes).",
        "Strength 0.0 = tariff-only (no mask, no shield); hard_mask = binding floor.",
        "",
        "| condition | n | " + " | ".join(label for _, label in METRICS) + " |",
        "|" + "---|" * (len(METRICS) + 2),
    ]
    for cond, strength in conditions:
        sub = [
            r
            for r in rows
            if r["condition"] == cond and r["shield_strength"] == strength
        ]
        cells = [
            "{:.4f} ± {:.4f}".format(*_mean_std(sub, key)) for key, _ in METRICS
        ]
        lines.append(f"| {cond} | {len(sub)} | " + " | ".join(cells) + " |")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze shield-strength sweep")
    parser.add_argument("pickles", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    runs: list[dict] = []
    for pkl_path in args.pickles:
        with pkl_path.open("rb") as f:
            artifact = pickle.load(f)
        if artifact.get("experiment") != "pls_shield_strength_sweep":
            raise ValueError(f"{pkl_path} is not a shield-strength sweep artifact")
        runs.extend(artifact["runs"])

    rows = [
        _episode_row(run, i, ep)
        for run in runs
        for i, ep in enumerate(run["episodes"])
    ]

    out_dir = args.output_dir or args.pickles[0].with_name(
        args.pickles[0].stem + "_posthoc"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plot_dose_response(rows, out_dir / "dose_response.png")
    write_scorecard(rows, out_dir / "scorecard.md")

    print(f"{len(runs)} runs, {len(rows)} episode rows")
    for cond, strength in sorted(
        {(r["condition"], r["shield_strength"]) for r in rows},
        key=lambda c: (-1.0 if c[1] is None else c[1]),
    ):
        sub = [
            r
            for r in rows
            if r["condition"] == cond and r["shield_strength"] == strength
        ]
        print(
            f"  {cond}: defect_freq={_mean_std(sub, 'defection_frequency')[0]:.3f} "
            f"shortfall={_mean_std(sub, 'mean_shortfall')[0]:.4f} "
            f"mitigation={_mean_std(sub, 'mean_mitigation')[0]:.3f} "
            f"emissions={_mean_std(sub, 'mean_global_emissions')[0]:.3f}"
        )
    print(f"Artifacts: {out_dir}/{{summary.csv,scorecard.md,dose_response.png}}")


if __name__ == "__main__":
    main()
