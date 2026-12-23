"""Deterministic analytical screens for CBAM and climate-club finance.

This module separates pure accounting and crowd-out contrasts from any
environment-backed scenario evaluation. Results are conditional diagnostics,
not learned policies or coalition equilibria.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def crowdout_gap(mu_pinned: Any, mu_open: Any) -> np.ndarray:
    """Return the mitigation gap between pinned and open trade choices."""
    return np.asarray(mu_pinned, dtype=float) - np.asarray(mu_open, dtype=float)


def crowdout_contrasts(
    *,
    mu_pinned_cbam_only: Any,
    mu_open_cbam_only: Any,
    mu_pinned_cbam_club: Any,
    mu_open_cbam_club: Any,
    mu_pinned_no_cbam_only: Any,
    mu_open_no_cbam_only: Any,
    mu_pinned_no_cbam_club: Any,
    mu_open_no_cbam_club: Any,
) -> dict[str, np.ndarray]:
    """Decompose CBAM-induced crowd-out and its change under club finance.

    Positive ``attenuation`` means club finance reduces the additional
    pinned/open mitigation gap associated with CBAM. Values are not clipped.
    """
    gap_cbam_only = crowdout_gap(mu_pinned_cbam_only, mu_open_cbam_only)
    gap_cbam_club = crowdout_gap(mu_pinned_cbam_club, mu_open_cbam_club)
    gap_no_cbam_only = crowdout_gap(mu_pinned_no_cbam_only, mu_open_no_cbam_only)
    gap_no_cbam_club = crowdout_gap(mu_pinned_no_cbam_club, mu_open_no_cbam_club)

    induced_cbam_only = gap_cbam_only - gap_no_cbam_only
    induced_cbam_club = gap_cbam_club - gap_no_cbam_club
    return {
        "gap_cbam_only": gap_cbam_only,
        "gap_cbam_club": gap_cbam_club,
        "gap_no_cbam_only": gap_no_cbam_only,
        "gap_no_cbam_club": gap_no_cbam_club,
        "cbam_induced_crowdout_only": induced_cbam_only,
        "cbam_induced_crowdout_club": induced_cbam_club,
        "attenuation": induced_cbam_only - induced_cbam_club,
        "cbam_on_mitigation_change_open": (
            np.asarray(mu_open_cbam_club, dtype=float)
            - np.asarray(mu_open_cbam_only, dtype=float)
        ),
        "cbam_on_mitigation_change_pinned": (
            np.asarray(mu_pinned_cbam_club, dtype=float)
            - np.asarray(mu_pinned_cbam_only, dtype=float)
        ),
    }


def themis_net_payments(
    price: float, emissions: Any, labor: Any, membership: Any
) -> np.ndarray:
    """Themis settlement in $T/step; positive values are net receipts."""
    emissions = np.asarray(emissions, dtype=float)
    labor = np.asarray(labor, dtype=float)
    members = np.asarray(membership, dtype=bool)
    if emissions.shape != labor.shape or emissions.shape != members.shape:
        raise ValueError("emissions, labor, and membership must have matching shapes")
    member_labor = np.where(members, labor, 0.0)
    population = member_labor.sum()
    if population <= 0.0:
        return np.zeros_like(emissions)
    per_capita_mean = np.where(members, emissions, 0.0).sum() / population
    payments = -float(price) * (emissions - per_capita_mean * labor) / 1000.0
    return np.where(members, payments, 0.0)


def themis_marginal_incentive(price: Any, population_share: Any) -> np.ndarray:
    """Marginal Themis benefit of reducing own emissions, in $/tCO2e."""
    return np.asarray(price, dtype=float) * (1.0 - np.asarray(population_share, dtype=float))


def raw_backstop_mac(
    mitigation: Any,
    backstop_price: Any,
    price_decay: Any,
    curvature: Any,
    timestep: Any,
) -> np.ndarray:
    """Raw RICE marginal abatement cost, without the CBAM numerical floor."""
    mitigation = np.asarray(mitigation, dtype=float)
    backstop_price = np.asarray(backstop_price, dtype=float)
    price_decay = np.asarray(price_decay, dtype=float)
    curvature = np.asarray(curvature, dtype=float)
    decay = np.power(np.maximum(1.0 - price_decay, 0.0), np.asarray(timestep) - 1.0)
    return backstop_price * decay * np.power(np.maximum(mitigation, 0.0), curvature - 1.0)


def _region_value(value: Any, region: int) -> float:
    values = np.asarray(value)
    return float(values if values.ndim == 0 else values[region])


def break_even_price(mac: Any, population_share: Any) -> np.ndarray:
    """Themis price matching the raw MAC; infinity for a singleton member."""
    mac = np.asarray(mac, dtype=float)
    share = np.asarray(population_share, dtype=float)
    result = np.full(np.broadcast_shapes(mac.shape, share.shape), np.inf, dtype=float)
    np.divide(mac, 1.0 - share, out=result, where=(1.0 - share) > 0.0)
    return result


def capacity_deltas(choice_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare financed choices with matched CBAM-only costs and mitigation."""
    baseline = {
        (
            row["price"],
            row["cbam_on"],
            row["trade_mode"],
            row["region"],
        ): row
        for row in choice_rows
        if not row["club_finance_on"]
    }
    result = []
    for row in choice_rows:
        key = (row["price"], row["cbam_on"], row["trade_mode"], row["region"])
        control = baseline[key]
        incremental_cost = row["region_abatement_cost"] - control["region_abatement_cost"]
        positive_payment = max(row["themis_payment"], 0.0)
        result.append(
            {
                "price": row["price"],
                "cbam_on": row["cbam_on"],
                "club_finance_on": row["club_finance_on"],
                "finance_price": row["finance_price"],
                "trade_mode": row["trade_mode"],
                "region": row["region"],
                "is_club_member": row["is_club_member"],
                "net_themis_payment": row["themis_payment"],
                "positive_settlement_pool": row["positive_settlement_pool"],
                "coalition_gross_carbon_revenue": row[
                    "coalition_gross_carbon_revenue"
                ],
                "incremental_mitigation_vs_cbam_only": (
                    row["mitigation_rate"] - control["mitigation_rate"]
                ),
                "incremental_abatement_cost_vs_cbam_only": incremental_cost,
                "positive_payment_to_incremental_cost": (
                    positive_payment / incremental_cost
                    if incremental_cost > 1e-12
                    else float("nan")
                ),
            }
        )
    return result


def render_report(
    prices: tuple[float, ...],
    members: tuple[int, ...],
    choice_rows: list[dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    participation_rows: list[dict[str, Any]],
) -> str:
    """Render a concise interpretation report for a completed run."""
    lines = [
        "# Analytical CBAM and Club-Finance Screen",
        "",
        "## Scope",
        "",
        f"- Candidate Themis club region indices: {', '.join(map(str, members))}.",
        f"- Themis prices: {', '.join(f'${price:g}/tCO2e' for price in prices)}.",
        "- Choice screen: one-step conditional maximization of each focal region's model reward over its mitigation grid and, in the open arm, one dirty-sector EU-destination logit.",
        "- Other regions use midpoint actions. CBAM-off controls use a flat zero tariff; CBAM-on uses the canonical differential tariff.",
        "- Participation uses fixed actions, holds CBAM on, and recomputes Themis membership and payments after unilateral exit.",
        "",
        "## Crowd-Out",
        "",
        "Positive attenuation means Themis reduces the CBAM-specific pinned/open mitigation gap; negative attenuation means the measured gap is larger with Themis.",
        "These are regional one-step choice results, not learned or multi-period behavior.",
        "",
        "| Price ($/tCO2e) | Mean CBAM-induced gap, no finance | Mean gap, Themis | Mean attenuation | Regions positive / negative | Mean open-trade mitigation change |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for price in prices:
        rows = [row for row in contrast_rows if row["price"] == price]
        if not rows:
            continue
        only = np.asarray([row["cbam_induced_crowdout_only"] for row in rows])
        club = np.asarray([row["cbam_induced_crowdout_club"] for row in rows])
        attenuation = np.asarray([row["attenuation"] for row in rows])
        open_change = np.asarray(
            [row["cbam_on_mitigation_change_open"] for row in rows]
        )
        lines.append(
            f"| {price:g} | {only.mean():.4f} | {club.mean():.4f} | "
            f"{attenuation.mean():.4f} | {int((attenuation > 1e-8).sum())} / "
            f"{int((attenuation < -1e-8).sum())} | {open_change.mean():.4f} |"
        )

    if contrast_rows:
        mean_attenuation = float(np.mean([row["attenuation"] for row in contrast_rows]))
        mean_open_change = float(
            np.mean([row["cbam_on_mitigation_change_open"] for row in contrast_rows])
        )
        if mean_attenuation > 1e-8:
            crowdout_read = "Across these screened regions and prices, mean attenuation is positive."
        elif mean_attenuation < -1e-8:
            crowdout_read = "Across these screened regions and prices, mean attenuation is negative."
        else:
            crowdout_read = "Across these screened regions and prices, mean attenuation is approximately zero."
        if mean_open_change > 1e-8 and mean_attenuation <= 1e-8:
            crowdout_read += " Mean open-trade mitigation rises, but the CBAM-induced pinned/open gap is not reduced on average."
        lines.extend(["", crowdout_read])

    lines.extend(
        [
            "",
            "## Financing and Participation",
            "",
            "| Price ($/tCO2e) | Mean member receipt / incremental abatement cost* | Positive member margins | Mean utility participation margin |",
            "|---:|---:|---:|---:|",
        ]
    )
    for price in prices:
        choice_at_price = [
            row for row in choice_rows
            if row["price"] == price and row["cbam_on"] and row["club_finance_on"]
            and row["trade_mode"] == "open" and row["is_club_member"]
        ]
        ratios = []
        for row in choice_at_price:
            base = next(
                candidate for candidate in choice_rows
                if candidate["price"] == price and candidate["cbam_on"]
                and not candidate["club_finance_on"]
                and candidate["trade_mode"] == "open"
                and candidate["region"] == row["region"]
            )
            incremental_cost = row["region_abatement_cost"] - base[
                "region_abatement_cost"
            ]
            if incremental_cost > 1e-12 and row["themis_payment"] > 0.0:
                ratios.append(row["themis_payment"] / incremental_cost)
        margins = [
            row["utility_participation_margin"]
            for row in participation_rows if row["price"] == price
        ]
        ratio = f"{np.mean(ratios):.3f}" if ratios else "n/a"
        positive_members = sum(value > 1e-8 for value in margins)
        mean_margin = f"{np.mean(margins):.4f}" if margins else "n/a"
        lines.append(
            f"| {price:g} | {ratio} | {positive_members} / {len(margins)} | "
            f"{mean_margin} |"
        )

    if participation_rows:
        lines.extend(
            [
                "",
                "Fixed-path utility participation margins by member index:",
                "",
                "| Price ($/tCO2e) | Member index | Utility margin |",
                "|---:|---:|---:|",
            ]
        )
        for row in participation_rows:
            lines.append(
                f"| {row['price']:g} | {row['member']} | "
                f"{row['utility_participation_margin']:.4f} |"
            )

    lines.extend(
        [
            "",
            "*Coverage ratio is computed only where the member receives a positive net payment and its selected abatement cost exceeds the matched CBAM-only choice. `n/a` means there is no such positive incremental-cost case; it is not evidence of full coverage.",
            "",
            "## Interpretation Limits",
            "",
            "This screen isolates a conditional, one-step regional choice, not a learned policy, dynamic best response, or coalition equilibrium. Export reallocation is restricted to one dirty-sector destination logit. The fixed-action participation margin is accounting incidence, not voluntary equilibrium participation. These results do not meet the Phase 2G multi-seed RL exit criterion.",
            "",
        ]
    )
    return "\n".join(lines)


def _build_env(cbam_on: bool, price: float, members: tuple[int, ...], delta_max: float):
    from cbam.config.canonical_config import (
        CANONICAL_YAML_DIR,
        NUM_REGIONS,
        canonical_env_kwargs,
    )
    from rice_jax import ThemisRiceMRIO
    from rice_jax.utils import load_region_yamls

    kwargs = canonical_env_kwargs()
    kwargs.update(
        cbam_tariff_mode="differential" if cbam_on else "flat",
        cbam_tariff_rate=1.0 if cbam_on else 0.0,
        delta_max=delta_max,
        revenue_share=0.0,
        club_fiscal_share=0.0,
    )
    return ThemisRiceMRIO(
        region_params=load_region_yamls(NUM_REGIONS, yaml_dir=CANONICAL_YAML_DIR),
        themis_price_schedule=(float(price),),
        themis_membership_mode="fixed",
        themis_fixed_membership=tuple(float(i in members) for i in range(NUM_REGIONS)),
        **kwargs,
    )


def _midpoint_actions(env, key):
    actions = env.sample_action(key)
    midpoint = env.num_discrete_action_levels // 2
    return {
        agent: {name: jnp.full_like(value, midpoint) for name, value in slots.items()}
        for agent, slots in actions.items()
    }


def _evaluate_choice(env, state, key, focal_region: int, trade_mode: str) -> dict[str, Any]:
    from rice_jax.utils import i_to_agent_str

    levels = env.num_discrete_action_levels
    midpoint = levels // 2
    agent_key = i_to_agent_str(focal_region)
    choices = []
    export_levels = [midpoint] if trade_mode == "pinned" else range(levels)

    for mitigation_level in range(levels):
        for eu_export_level in export_levels:
            actions = _midpoint_actions(env, key)
            actions[agent_key]["mitigation_rate"] = jnp.full_like(
                actions[agent_key]["mitigation_rate"], mitigation_level
            )
            export_action = actions[agent_key]["export_reallocation"]
            eu_dirty_index = env.eu_region_idx
            if trade_mode == "open":
                export_action = export_action.at[eu_dirty_index].set(eu_export_level)
            actions[agent_key]["export_reallocation"] = export_action
            step_output, next_state = env.step_env(key, state, actions)
            reward = float(np.asarray(step_output[1][agent_key]))

            flows = np.asarray(next_state["trade_flows"])[focal_region]
            dirty_total = float(flows[:, 0].sum())
            dirty_to_eu = float(flows[env.eu_region_idx, 0])
            membership = np.asarray(next_state["themis_membership_all_regions"], dtype=bool)
            payments = np.asarray(next_state["themis_payments_all_regions"])
            emissions = np.asarray(next_state["themis_emissions_all_regions"])
            labor = np.asarray(next_state["labor_all_regions"])
            member_population = float(labor[membership].sum())
            population_share = (
                float(labor[focal_region] / member_population)
                if membership[focal_region] and member_population > 0.0
                else 0.0
            )
            parameters = env.region_params
            mitigation = float(
                np.asarray(next_state["mitigation_rates_all_regions"])[focal_region]
            )
            time = float(np.asarray(next_state["activity_timestep"]))
            mac = float(
                raw_backstop_mac(
                    mitigation,
                    _region_value(parameters.xp_b, focal_region),
                    _region_value(parameters.xdelta_pb, focal_region),
                    _region_value(parameters.xtheta_2, focal_region),
                    time,
                )
            )
            price = float(np.asarray(next_state["themis_price"]))
            incentive = float(themis_marginal_incentive(price, population_share))
            production = float(
                np.asarray(next_state["production_all_regions"])[focal_region]
            )
            abatement_cost = float(
                np.asarray(next_state["abatement_cost_all_regions"])[focal_region]
                * production
            )
            coalition_revenue = (
                price * float(emissions[membership].sum()) / 1000.0
            )
            positive_transfers = float(np.maximum(payments[membership], 0.0).sum())
            choices.append(
                {
                    "objective": reward,
                    "mitigation_level": mitigation_level,
                    "mitigation_rate": mitigation,
                    "eu_export_level": eu_export_level,
                    "cbam_cost": float(
                        np.asarray(next_state["cbam_cost_all_regions"])[focal_region]
                    ),
                    "themis_payment": float(
                        np.asarray(next_state["themis_payments_all_regions"])[focal_region]
                    ),
                    "themis_emissions": float(
                        np.asarray(next_state["themis_emissions_all_regions"])[focal_region]
                    ),
                    "labor": float(labor[focal_region]),
                    "gross_output": float(
                        np.asarray(next_state["gross_output_all_regions"])[focal_region]
                    ),
                    "membership_share": population_share,
                    "is_club_member": bool(membership[focal_region]),
                    "themis_marginal_incentive_per_tco2": incentive,
                    "raw_mac_per_tco2": mac,
                    "break_even_themis_price": (
                        float(break_even_price(mac, population_share))
                        if membership[focal_region]
                        else float("inf")
                    ),
                    "region_abatement_cost": abatement_cost,
                    "positive_settlement_pool": positive_transfers,
                    "coalition_gross_carbon_revenue": coalition_revenue,
                    "transfer_to_gdp": float(payments[focal_region]) / max(production, 1e-12),
                    "dirty_eu_share": dirty_to_eu / max(dirty_total, 1e-12),
                }
            )

    best_objective = max(choice["objective"] for choice in choices)
    best = [
        choice
        for choice in choices
        if np.isclose(choice["objective"], best_objective, rtol=1e-10, atol=1e-12)
    ]
    best.sort(
        key=lambda choice: (
            abs(choice["mitigation_level"] - midpoint)
            + abs(choice["eu_export_level"] - midpoint),
            choice["mitigation_level"],
            choice["eu_export_level"],
        )
    )
    result = dict(best[0])
    result["choice_ties"] = len(best)
    result["choice_count"] = len(choices)
    return result


def run_choice_screen(
    prices: tuple[float, ...],
    members: tuple[int, ...],
    regions: tuple[int, ...] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate one-step conditional mitigation/diversion choices by policy arm."""
    from cbam.config.canonical_config import EU_REGION_IDX, NUM_REGIONS

    n_regions = NUM_REGIONS
    eu_idx = EU_REGION_IDX
    regions = regions or tuple(i for i in range(n_regions) if i != eu_idx)
    key = jax.random.PRNGKey(0)
    choice_rows = []
    contrast_rows = []

    for price in prices:
        arms = {}
        for cbam_on in (False, True):
            for finance_price in (0.0, float(price)):
                for trade_mode in ("pinned", "open"):
                    delta_max = 0.0 if trade_mode == "pinned" else 3.0
                    env = _build_env(cbam_on, finance_price, members, delta_max)
                    _, state = env.reset_env(key)
                    for region in regions:
                        if region == eu_idx:
                            continue
                        choice = _evaluate_choice(env, state, key, region, trade_mode)
                        arm = (cbam_on, finance_price > 0.0, trade_mode, region)
                        arms[arm] = choice
                        choice_rows.append(
                            {
                                "price": float(price),
                                "cbam_on": cbam_on,
                                "club_finance_on": finance_price > 0.0,
                                "finance_price": finance_price,
                                "trade_mode": trade_mode,
                                "region": region,
                                **choice,
                            }
                        )

        for region in regions:
            if region == eu_idx:
                continue
            def mu(cbam_on, finance_on, trade_mode, choices=arms, target=region):
                return choices[(cbam_on, finance_on, trade_mode, target)][
                    "mitigation_rate"
                ]

            contrasts = crowdout_contrasts(
                mu_pinned_cbam_only=mu(True, False, "pinned"),
                mu_open_cbam_only=mu(True, False, "open"),
                mu_pinned_cbam_club=mu(True, True, "pinned"),
                mu_open_cbam_club=mu(True, True, "open"),
                mu_pinned_no_cbam_only=mu(False, False, "pinned"),
                mu_open_no_cbam_only=mu(False, False, "open"),
                mu_pinned_no_cbam_club=mu(False, True, "pinned"),
                mu_open_no_cbam_club=mu(False, True, "open"),
            )
            contrast_rows.append(
                {
                    "price": float(price),
                    "region": region,
                    **{k: float(v) for k, v in contrasts.items()},
                }
            )

    return choice_rows, contrast_rows


def run_participation_screen(
    prices: tuple[float, ...], members: tuple[int, ...]
) -> list[dict[str, Any]]:
    """Compare fixed-path discounted payoffs when one member exits Themis."""
    from cbam.config.canonical_config import canonical_env_kwargs

    key = jax.random.PRNGKey(0)
    base_kwargs = canonical_env_kwargs()
    horizon = len(base_kwargs["eu_mitigation_schedule"])
    rows = []

    def run_path(price: float, coalition: tuple[int, ...]) -> dict[str, np.ndarray]:
        env = _build_env(True, price, coalition, delta_max=0.0)
        _, state = env.reset_env(key)
        actions = _midpoint_actions(env, key)
        utility_values = []
        policy_values = []
        for _ in range(horizon):
            step_output, state = env.step_env(key, state, actions)
            utilities = np.asarray(state["utility_all_regions"])
            cbam_costs = np.asarray(state["cbam_cost_all_regions"])
            utility_values.append(
                np.asarray(env.calc_social_welfares(state, jnp.asarray(utilities)))
            )
            objective_levels = utilities - np.asarray(state["cbam_lambda"]) * cbam_costs
            policy_values.append(
                np.asarray(env.calc_social_welfares(state, jnp.asarray(objective_levels)))
            )
            del step_output
        return {
            "discounted_utility": np.sum(utility_values, axis=0),
            "discounted_policy_payoff": np.sum(policy_values, axis=0),
        }

    for price in prices:
        inside = run_path(float(price), members)
        for member in members:
            outside_members = tuple(region for region in members if region != member)
            outside = run_path(float(price), outside_members)
            rows.append(
                {
                    "price": float(price),
                    "member": member,
                    "coalition_size_inside": len(members),
                    "coalition_size_after_exit": len(outside_members),
                    "horizon_steps": horizon,
                    "cbam_on": True,
                    "same_actions_inside_outside": True,
                    "inside_discounted_utility": float(inside["discounted_utility"][member]),
                    "outside_discounted_utility": float(outside["discounted_utility"][member]),
                    "utility_participation_margin": float(
                        inside["discounted_utility"][member]
                        - outside["discounted_utility"][member]
                    ),
                    "inside_discounted_policy_payoff": float(
                        inside["discounted_policy_payoff"][member]
                    ),
                    "outside_discounted_policy_payoff": float(
                        outside["discounted_policy_payoff"][member]
                    ),
                    "policy_participation_margin": float(
                        inside["discounted_policy_payoff"][member]
                        - outside["discounted_policy_payoff"][member]
                    ),
                    "interpretation": "fixed-action incidence; not strategic participation equilibrium",
                }
            )
    return rows


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", default="25,50,100,185")
    parser.add_argument("--members", default="0,1,2,3,4,5,6,7,8")
    parser.add_argument("--regions", default="0,1,2,4,5,6,7,8")
    parser.add_argument("--output-dir")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    prices = tuple(float(value) for value in args.prices.split(","))
    members = tuple(int(value) for value in args.members.split(","))
    regions = tuple(int(value) for value in args.regions.split(","))
    from cbam.config.canonical_config import EU_REGION_IDX, NUM_REGIONS

    if not prices or any(price <= 0.0 for price in prices):
        raise ValueError("--prices must contain positive prices; zero-price controls are automatic")
    if not members or len(set(members)) != len(members):
        raise ValueError("--members must contain unique region indices")
    if any(region < 0 or region >= NUM_REGIONS for region in (*members, *regions)):
        raise ValueError(f"region indices must be between 0 and {NUM_REGIONS - 1}")
    if any(region == EU_REGION_IDX for region in regions):
        raise ValueError("--regions are exporter decision-makers; omit the EU anchor")
    choice_rows, contrast_rows = run_choice_screen(prices, members, regions)
    participation_rows = run_participation_screen(prices, members)

    root = Path(__file__).resolve().parents[2]
    output_dir = Path(args.output_dir) if args.output_dir else (
        root / "cbam" / "experiment_results"
        / f"club_finance_analysis_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    capacity_rows = capacity_deltas(choice_rows)
    incentive_fields = (
        "price", "cbam_on", "club_finance_on", "trade_mode", "region",
        "is_club_member", "mitigation_rate", "membership_share",
        "themis_marginal_incentive_per_tco2", "raw_mac_per_tco2",
        "break_even_themis_price",
    )
    incentive_rows = [
        {name: row[name] for name in incentive_fields} for row in choice_rows
    ]
    for name, rows in (
        ("choices.csv", choice_rows),
        ("crowdout.csv", contrast_rows),
        ("capacity.csv", capacity_rows),
        ("incentives.csv", incentive_rows),
        ("participation.csv", participation_rows),
    ):
        with (output_dir / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (output_dir / "config.json").open("w") as handle:
        json.dump(
            {
                "prices_per_tco2": prices,
                "members": members,
                "regions": regions,
                "choice_scope": "one-step conditional regional reward maximization",
                "cbam_off_control": "flat tariff rate zero",
                "club_recycling": "Themis settlement only; CBAM recycling and G1 disabled",
                "participation_scope": "discounted fixed-action unilateral exit comparison with CBAM on",
                "crowdout_scope": "delta_max zero versus focal one-dimension dirty-export logit choice",
                "emissions_scope": "Themis overlay industrial plus land emissions",
                "eu_region_index": EU_REGION_IDX,
                "num_regions": NUM_REGIONS,
            },
            handle,
            indent=2,
        )
    (output_dir / "report.md").write_text(
        render_report(prices, members, choice_rows, contrast_rows, participation_rows)
    )
    print(f"Wrote analytical choice screen to {output_dir}")


if __name__ == "__main__":
    main()
