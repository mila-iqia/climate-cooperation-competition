"""cbam_replot_C_litmus_seed.py — Recreate Experiment-C plots for ONE seed.

Points at a per-seed sweep folder (or its pkl) and redraws the same figure
suite the merge job produces — without pooling other seeds::

    uv run python cbam/posthoc/cbam_replot_C_litmus_seed.py \\
        cbam/experiment_results/C_litmus_sweep_YYYYMMDD_HHMMSS/seed_000

    uv run python cbam/posthoc/cbam_replot_C_litmus_seed.py \\
        path/to/cbam_C_litmus_1seeds_*.pkl

Outputs land in ``<seed_dir>/replot/`` by default (override with ``--out-dir``):
  - summary figure (same layout as the merged robustness plot, N=1)
  - learning curves from ``train_metrics``
  - full per-region post-hoc panel set
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

_RICE_JAX_ROOT = Path(__file__).resolve().parents[2]
if str(_RICE_JAX_ROOT) not in sys.path:
    sys.path.insert(0, str(_RICE_JAX_ROOT))

from cbam.drivers.cbam_experiment_C_litmus import (  # noqa: E402
    compute_summary,
    overall_verdict,
)
from cbam.posthoc.cbam_merge_C_litmus import (  # noqa: E402
    collect_train_curves,
    plot_learning_curves,
    plot_merged,
)
from cbam.posthoc.cbam_posthoc_C_litmus import (  # noqa: E402
    TEST_INFO,
    _extract_regional_data,
    _extract_utility_jacobian,
    build_diagnostic_table,
    plot_c2_detail,
    plot_diagnostic,
    plot_per_test_per_region_absolute,
    plot_per_test_per_region_errorbars,
    plot_regional_response,
    plot_response_scatter,
    print_diagnostic,
)


def discover_seed_pkl(path: str) -> tuple[str, str]:
    """Resolve *path* to ``(pkl_path, seed_dir)``.

    *path* may be a seed folder, an experiment run folder, or a pkl file.
    When several pkls exist under a folder, the newest by mtime is kept
    (duplicate run dirs from collided timestamps).
    """
    path = os.path.abspath(path)
    if os.path.isfile(path):
        if not path.endswith(".pkl"):
            raise SystemExit(f"Not a pkl file: {path}")
        seed_dir = path
        # Walk up to the seed_XXX directory when possible.
        for parent in Path(path).parents:
            if parent.name.startswith("seed_"):
                seed_dir = str(parent)
                break
            if parent.name.startswith("C_litmus_sweep_"):
                break
        return path, seed_dir

    if not os.path.isdir(path):
        raise SystemExit(f"Path not found: {path}")

    candidates = sorted(
        glob.glob(os.path.join(path, "**", "cbam_C_litmus_*.pkl"), recursive=True),
        key=os.path.getmtime,
    )
    candidates = [p for p in candidates if "_merged_" not in os.path.basename(p)]
    if not candidates:
        raise SystemExit(f"No cbam_C_litmus_*.pkl under {path}")
    pkl_path = candidates[-1]
    if len(candidates) > 1:
        print(f"  [info] {len(candidates)} pkls under {path}; using newest:")
        print(f"         {pkl_path}")
    return pkl_path, path


def _steps_per_iter(all_results: dict, tests: list, timesteps: int | None) -> int | None:
    if not timesteps:
        return None
    curves = collect_train_curves(all_results, tests)
    for by_label in curves.values():
        for seed_curves in by_label.values():
            if seed_curves:
                n_iter = min(len(c) for c in seed_curves)
                if n_iter > 0:
                    return max(1, int(round(timesteps / n_iter)))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recreate Experiment-C plots for a single seed (no aggregation)"
    )
    parser.add_argument(
        "path",
        help="Seed directory (…/seed_XXX) or a cbam_C_litmus_*.pkl inside it",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: <seed_dir>/replot)",
    )
    parser.add_argument(
        "--tests",
        default=None,
        help="Comma-separated test subset (default: tests stored in the pkl)",
    )
    parser.add_argument(
        "--no-posthoc",
        action="store_true",
        help="Skip the per-region post-hoc figure suite",
    )
    args = parser.parse_args()

    pkl_path, seed_dir = discover_seed_pkl(args.path)
    with open(pkl_path, "rb") as fh:
        bundle = pickle.load(fh)

    if not isinstance(bundle, dict) or "all_results" not in bundle:
        raise SystemExit(f"Not an Experiment-C bundle: {pkl_path}")

    all_results = bundle["all_results"]
    seeds = sorted(int(s) for s in all_results.keys())
    if len(seeds) != 1:
        print(
            f"  [WARN] pkl contains {len(seeds)} seeds {seeds}; "
            f"plotting all of them (still no cross-sweep merge)."
        )

    tests = (
        [t.strip().lower() for t in args.tests.split(",")]
        if args.tests
        else list(bundle.get("tests") or sorted({k for s in seeds for k in all_results[s]}))
    )
    # Recompute so the figure matches current pass logic even if the pkl is old.
    summary = compute_summary(all_results, tests)
    verdict = overall_verdict(summary)
    timesteps = bundle.get("timesteps")

    out_dir = args.out_dir or os.path.join(seed_dir, "replot")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_tag = f"seed{seeds[0]}" if len(seeds) == 1 else f"{len(seeds)}seeds"
    tag = f"{seed_tag}_{stamp}"

    print(f"  Source pkl : {pkl_path}")
    print(f"  Seeds      : {seeds}")
    print(f"  Tests      : {tests}")
    print(f"  Timesteps  : {timesteps}")
    print(f"  Verdict    : {'PASS' if verdict else 'FAIL'}")
    print(f"  Out dir    : {out_dir}")

    summary_png = plot_merged(
        all_results,
        summary,
        tests,
        os.path.join(out_dir, f"cbam_C_litmus_{tag}.png"),
    )
    print(f"  Summary    → {summary_png}")

    curves_png = plot_learning_curves(
        all_results,
        tests,
        os.path.join(out_dir, f"cbam_C_litmus_{tag}_learning_curves.png"),
        steps_per_iter=_steps_per_iter(all_results, tests, timesteps),
    )
    if curves_png:
        print(f"  Curves     → {curves_png}")
    else:
        print("  Curves     → skipped (no train_metrics in pkl)")

    if not args.no_posthoc:
        df = build_diagnostic_table(all_results, tests)
        regional = _extract_regional_data(all_results)
        jacobians = _extract_utility_jacobian(all_results)
        print_diagnostic(df, summary, regional, jacobians)
        plot_diagnostic(df, summary, out_dir, stamp)
        if "c2" in tests:
            plot_c2_detail(df, out_dir, stamp)
        plot_regional_response(regional, jacobians, out_dir, stamp)
        plot_response_scatter(regional, out_dir, stamp)
        plot_per_test_per_region_errorbars(regional, out_dir, stamp)
        plot_per_test_per_region_absolute(regional, out_dir, stamp)
        print(f"  Post-hoc   → {out_dir}/posthoc_C_*.png")

    # One-line pass table for the terminal.
    print()
    for test_id in sorted(summary):
        s = summary[test_id]
        name = TEST_INFO.get(test_id, {}).get("name", test_id.upper())
        mark = "PASS" if s["majority_pass"] else "FAIL"
        print(f"  {test_id.upper():4s}  {name}  {mark}")
    print()


if __name__ == "__main__":
    main()
