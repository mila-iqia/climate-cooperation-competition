"""Evaluate deterministic EU CBAM scope-depth payoffs before training agents.

Usage:
    uv run python scripts/validation/sanity_check_cbam_design.py
"""

import matplotlib

matplotlib.use("Agg")

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from rice_n import Rice, components, load_params
from rice_n.params import load_mrio, sector_scope_tiers

REPO_ROOT = Path(__file__).resolve().parents[2]
EU_REGION = 3
EXPORTERS = (1, 2, 4, 8)
EXPORTER_NAMES = {
    1: "Russia+Eurasia",
    2: "MENA",
    4: "SSA-Mining",
    8: "India",
}
SCOPES = ("None", "Core CBAM", "Extended Dirty", "All Sectors")
DEPTHS = (("Direct", 0.0), ("Blend", 0.5), ("Embodied", 1.0))
# Calibrated MRV / border-compliance regimes (c0, alpha, beta):
# - Null:    (0.0,   0.0, 0.0) — no MRV friction
# - Low:     (0.004, 1.0, 2.0) — pure MRV (SWD(2025) 87 §2.3.1)
# - Central: (0.008, 2.0, 3.0) — MRV + RoO/customs friction (Cadot & de Melo 2007)
# - High:    (0.015, 2.5, 4.0) — total NTB friction (World Bank AFTA)
MRV_REGIMES = (
    ("Null", 0.0, 0.0, 0.0),
    ("Low_MRV", 0.004, 1.0, 2.0),
    ("Central_RoO", 0.008, 2.0, 3.0),
    ("High_NTB", 0.015, 2.5, 4.0),
)
ELASTICITIES = (2.0, 5.6)
EU_MITIGATION_SCHEDULE = (0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.80, 0.90, 1.0)
GRID = jnp.linspace(0.0, 1.0, 21, dtype=jnp.float32)
HORIZON = 10


def build_rollout(
    params,
    data,
    elasticity,
    mrv_cost_coef,
    mrv_scope_multiplier,
    mrv_depth_multiplier,
    dirty_indices,
    cbam_rate,
):
    env = Rice(
        params=params,
        abatement_cost_fn=components.TransitionCostAbatement(coefficient=10.0),
        consumption_fn=components.ArmingtonConsumption(0.9),
        trade=components.MRIOTrade(
            data=data,
            cbam=components.DifferentialCBAM(EU_REGION),
            cbam_tariff_rate=cbam_rate,
            persistence=0.0,
            pay_for_trade=True,
            trade_demand_elasticity=elasticity,
            mrv_cost_coef=mrv_cost_coef,
            mrv_scope_multiplier=mrv_scope_multiplier,
            mrv_depth_multiplier=mrv_depth_multiplier,
        ),
        num_action_levels=None,
    )
    initial_key = jax.random.PRNGKey(0)
    sectors = data.num_sectors
    dirty_indices = jnp.asarray(dirty_indices, dtype=jnp.int32)
    schedule = jnp.asarray(EU_MITIGATION_SCHEDULE, dtype=jnp.float32)

    def rollout(scope, depth, diversion_values):
        state = {
            **env.initial_state(initial_key),
            "sector_coverage": jnp.zeros(sectors, dtype=jnp.float32),
            "cbam_emissions_depth": jnp.asarray(0.0, dtype=jnp.float32),
        }
        initial_utilities = jnp.zeros(params.num_regions, dtype=jnp.float32)
        initial_summary = jnp.zeros(3, dtype=jnp.float32)

        def step(carry, _):
            current_state, cum_utilities, summary = carry
            reallocation = jnp.full(
                (params.num_regions, sectors, params.num_regions),
                0.5,
                dtype=jnp.float32,
            )
            region_values = jnp.broadcast_to(
                diversion_values[:, None],
                (params.num_regions, dirty_indices.shape[0]),
            )
            reallocation = reallocation.at[:, dirty_indices, EU_REGION].set(
                region_values
            )
            mitigation = jnp.full(
                params.num_regions, 0.10, dtype=jnp.float32
            ).at[EU_REGION].set(
                schedule[
                    jnp.minimum(
                        current_state["activity_timestep"], len(EU_MITIGATION_SCHEDULE) - 1
                    )
                ]
            )
            decisions = {
                "savings_rate": jnp.full(
                    params.num_regions, 0.25, dtype=jnp.float32
                ),
                "mitigation_rate": mitigation,
                "export_reallocation": reallocation.reshape(params.num_regions, -1),
            }
            current_state = {
                **current_state,
                "sector_coverage": scope,
                "cbam_emissions_depth": depth,
            }
            previous_state = current_state
            current_state = env.advance(initial_key, current_state, decisions)
            global_emissions = (
                jnp.sum(
                    previous_state["intensity_all_regions"]
                    * (1.0 - current_state["mitigation_rates_all_regions"])
                    * current_state["production_all_regions"]
                )
                + params.num_regions * current_state["global_land_emissions"]
            )
            step_summary = jnp.stack(
                (
                    current_state["cbam_revenue"][EU_REGION],
                    current_state["gross_imports"][EU_REGION].sum(),
                    global_emissions,
                )
            )
            return (
                current_state,
                cum_utilities + current_state["utility_all_regions"],
                summary + step_summary,
            ), None

        (_, cum_utilities, summary), _ = jax.lax.scan(
            step, (state, initial_utilities, initial_summary), xs=None, length=HORIZON
        )
        return cum_utilities, summary

    rollout_jit = jax.jit(rollout)

    @jax.jit
    def grid_utilities(scope, depth, exporter_idx, candidates):
        return jax.vmap(
            lambda values: rollout(scope, depth, values)[0][exporter_idx]
        )(candidates)

    return rollout_jit, grid_utilities


def evaluate_scenario(rollout, grid_utilities, scope, depth, best_responding):
    n = 9
    values = jnp.full(n, 0.5, dtype=jnp.float32)
    if best_responding:
        for exporter in EXPORTERS:
            candidates = jnp.broadcast_to(values, (GRID.shape[0], n))
            candidates = candidates.at[:, exporter].set(GRID)
            utilities = grid_utilities(scope, depth, exporter, candidates)
            values = values.at[exporter].set(GRID[jnp.argmax(utilities)])
    cum_utilities, summary = rollout(scope, depth, values)
    metrics = jnp.concatenate((cum_utilities[EU_REGION : EU_REGION + 1], summary))
    return metrics, values


def print_matrix(label, matrix):
    print(f"\n{label}")
    print("               " + "  ".join(f"{scope:>14}" for scope in SCOPES))
    for (depth_name, _), row in zip(DEPTHS, matrix, strict=True):
        print(
            f"{depth_name:>10}   "
            + "  ".join(f"{value:14.6f}" for value in row)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "sanity_checks",
    )
    parser.add_argument(
        "--cbam-rate",
        type=float,
        default=1.0,
        help="DifferentialCBAM tariff scaling factor (default: 1.0 = full MAC gap).",
    )
    args = parser.parse_args()

    params = load_params(REPO_ROOT / "src" / "rice_n" / "params" / "9_regions_vuln")
    data = load_mrio(
        REPO_ROOT
        / "csv_asset"
        / "mrio"
        / "eora2_agg"
        / "2015"
        / "agg_9"
        / "mrio_bundle.npz",
        sectors="dirty-specific",
        load_embodied=True,
    )
    masks = sector_scope_tiers(data.sectors)
    if masks.shape != (4, data.num_sectors):
        raise ValueError(f"Unexpected sector scope matrix shape: {masks.shape}")
    if len({tuple(row) for row in masks}) != 4:
        raise ValueError("dirty-specific scope tiers must all be distinct")
    dirty_indices = tuple(i for i, sector in enumerate(data.sectors) if sector != "other")
    rows = []
    figure, axes = plt.subplots(4, 4, figsize=(19, 13), constrained_layout=True)

    for elasticity_idx, elasticity in enumerate(ELASTICITIES):
        for mrv_idx, (mrv_name, c0, alpha, beta) in enumerate(MRV_REGIMES):
            rollout, grid_utilities = build_rollout(
                params,
                data,
                elasticity,
                c0,
                alpha,
                beta,
                dirty_indices,
                args.cbam_rate,
            )
            for response_idx, best_responding in enumerate((False, True)):
                matrices = {
                    "eu_utility": np.zeros((len(DEPTHS), len(SCOPES))),
                    "eu_cbam_revenue": np.zeros((len(DEPTHS), len(SCOPES))),
                    "eu_physical_imports": np.zeros((len(DEPTHS), len(SCOPES))),
                    "global_emissions": np.zeros((len(DEPTHS), len(SCOPES))),
                }
                for depth_idx, (depth_name, depth) in enumerate(DEPTHS):
                    for scope_idx, scope in enumerate(masks):
                        metrics, exporter_values = evaluate_scenario(
                            rollout,
                            grid_utilities,
                            jnp.asarray(scope, dtype=jnp.float32),
                            jnp.asarray(depth, dtype=jnp.float32),
                            best_responding,
                        )
                        values = np.asarray(metrics)
                        for key, value in zip(matrices, values, strict=True):
                            matrices[key][depth_idx, scope_idx] = value
                        rows.append(
                            {
                                "elasticity": elasticity,
                                "mrv_regime": mrv_name,
                                "mrv_cost_coef": c0,
                                "mrv_scope_multiplier": alpha,
                                "mrv_depth_multiplier": beta,
                                "exporter_response": (
                                    "best_response"
                                    if best_responding
                                    else "naive"
                                ),
                                "scope": SCOPES[scope_idx],
                                "depth": depth_name,
                                "eu_cumulative_utility": values[0],
                                "eu_cbam_revenue": values[1],
                                "eu_physical_imports": values[2],
                                "global_emissions": values[3],
                                **{
                                    f"reallocation_{EXPORTER_NAMES[i]}": float(
                                        exporter_values[i]
                                    )
                                    for i in EXPORTERS
                                },
                            }
                        )

                response_name = "best-response" if best_responding else "naive"
                label = (
                    f"eps={elasticity:g}, {mrv_name}, {response_name}"
                )
                print_matrix(f"{label}: EU cumulative utility", matrices["eu_utility"])
                print_matrix(f"{label}: EU cumulative CBAM revenue", matrices["eu_cbam_revenue"])
                print_matrix(f"{label}: EU physical imports", matrices["eu_physical_imports"])
                print_matrix(f"{label}: global emissions", matrices["global_emissions"])

                row_idx = elasticity_idx * 2 + response_idx
                ax = axes[row_idx, mrv_idx]
                image = ax.imshow(matrices["eu_utility"], cmap="viridis", aspect="auto")
                ax.set_xticks(range(len(SCOPES)), labels=SCOPES, rotation=35, ha="right")
                ax.set_yticks(range(len(DEPTHS)), labels=[name for name, _ in DEPTHS])
                ax.set_title(label, fontsize=9)
                for i in range(len(DEPTHS)):
                    for j in range(len(SCOPES)):
                        ax.text(
                            j,
                            i,
                            f"{matrices['eu_utility'][i, j]:.3f}",
                            ha="center",
                            va="center",
                            color="white",
                            fontsize=7,
                        )
                figure.colorbar(image, ax=ax, shrink=0.75)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = args.output_dir / "cbam_design_payoff_matrix_9r.png"
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)
    csv_path = args.output_dir / "cbam_design_payoff_matrix_9r.csv"
    with csv_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved payoff heatmap: {plot_path}")
    print(f"Saved scenario metrics: {csv_path}")


if __name__ == "__main__":
    main()
