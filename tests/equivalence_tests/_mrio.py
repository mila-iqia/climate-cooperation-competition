"""Cases for MRIO. They need the data, which is not in git; so neither are their goldens."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
DATA = ROOT / "refactored_out" / "csv_asset"
TABLES = DATA / "mrio" / "aggregated" / "eora_agg_9"
REGIONS = ROOT / "refactored_out" / "cbam_yamls" / "setup_vuln_9"
EU = 3
EU_SCHEDULE = (0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.80, 0.90, 1.0)

# As in cbam/config/canonical_config.py, except for `cbam_tariff_rate`. rice_jax ignores that
# in "differential" mode (but does observe it), rice_n uses it: 1 is the same as ignoring it
CANONICAL = {
    "sector_granularity": "emissions-simple",
    "cbam_tariff_mode": "differential",
    "cbam_tariff_rate": 1.0,
    "eu_mitigation_schedule": EU_SCHEDULE,
    "dest_alloc_persistence": 0.55,
    "cbam_lambda_init": 1.0,
    "transition_cost_coef": 10.0,
    "reward_mode": "additive_cbam",
}
FLAT = {
    "sector_granularity": "simple",
    "cbam_tariff_rate": 0.8,
    "welfare_loss_per_unit_tariff": 5.0,
}
TRANSFERS = CANONICAL | {"revenue_share": 0.5, "transfer_pool_multiplier": 100.0}
CLUB = {k: v for k, v in CANONICAL.items() if k != "transition_cost_coef"}

SPECS = {  # name: (scenario, env_kwargs, seed)
    "canonical": ("RiceMRIO", CANONICAL, 0),
    "flat_welfloss": ("RiceMRIO", FLAT | {"action_window_size": 1}, 0),
    "sectors": ("RiceMRIO", FLAT | {"sector_granularity": "emissions-specific"}, 0),
    "decay": ("RiceMRIO", CANONICAL | {"dest_alloc_baseline_decay": 0.5, "transition_cost_asymmetric": True}, 0),
    "randomize_0": ("RiceMRIO", CANONICAL | {"cbam_randomize": True, "cbam_tariff_rates": (0.0, 1.0)}, 0),
    "randomize_3": ("RiceMRIO", CANONICAL | {"cbam_randomize": True, "cbam_tariff_rates": (0.0, 1.0)}, 3),
    "no_mitigation": ("RiceMRIO", CANONICAL | {"no_mitigation": True, "fixed_savings_rate": True, "eu_mitigation_schedule": None}, 0),
    "transfer_burden": ("RiceMRIO", TRANSFERS, 0),
    "transfer_effort": ("RiceMRIO", TRANSFERS | {"transfer_allocation": "effort"}, 0),
    "transfer_equal": ("RiceMRIO", TRANSFERS | {"transfer_allocation": "equal"}, 0),
    "transfer_vulnerability": ("RiceMRIO", TRANSFERS | {"transfer_allocation": "vulnerability"}, 0),
    "transfer_abatement": ("RiceMRIO", TRANSFERS | {"transfer_allocation": "hybrid", "transfer_mode": "abatement"}, 0),
    "club": ("MRIOClubCBAM", CLUB, 0),
    "club_no_schedule": ("MRIOClubCBAM", CLUB | {"eu_mitigation_schedule": None, "action_window_size": 1}, 1),
    "sectoral_club": ("MRIOSectoralClub", CLUB, 0),
    "competing_clubs": ("MRIOMultiClub", CLUB | {"club_cores": (EU, 7), "eu_mitigation_schedule": None}, 0),
}  # fmt: skip


def build_rice_jax(case):
    from rice_jax import mrio
    from rice_jax.utils import load_region_yamls

    return getattr(mrio, case.scenario)(
        region_params=load_region_yamls(9, yaml_dir=str(REGIONS)),
        num_regions=9,
        mrio_trade=True,
        mrio_data_root=str(DATA),
        eu_region_idx=EU,
        **case.env_kwargs,
    )


def scrambled_data(sectors):
    """The data as rice_jax loads it, with a bug (PENDING_FOR_REFACTOR.md D7).

    Its sector names and output shares are in alphabetical order, but its exports and
    emissions are in the order of the files.
    """
    import pandas as pd
    from rice_n.extensions import mrio
    from rice_n.extensions.mrio.data import _group_sectors

    data = mrio.load_mrio(TABLES, DATA / "CountryClass_9.csv")
    output = pd.read_csv(TABLES / "x.txt", sep="\t", index_col=[0, 1])
    in_file = output.index.get_level_values(1).unique()
    order = [data.sectors.index(name) for name in in_file]
    data = mrio.MRIOData(
        data.output_shares,
        data.export_shares[:, order],
        data.destination_shares[:, order],
        data.emissions_intensity[:, order],
        data.sectors,
    )
    return data if sectors == "full" else _group_sectors(data, sectors)


def build_rice_n(case):
    from rice_n import load_params, wrappers
    from rice_n.extensions import mrio

    kwargs = dict(case.env_kwargs)
    take = kwargs.pop
    club = case.scenario != "RiceMRIO"
    sectors = {
        "full": "full",
        "simple": "cbam",
        "cbam-specific": "cbam-specific",
        "emissions-simple": "dirty",
        "emissions-specific": "dirty-specific",
    }[take("sector_granularity")]
    no_mitigation = take("no_mitigation", False)
    # Without mitigation rice_jax silently uses a flat tariff
    differential = take("cbam_tariff_mode", "flat") == "differential" and not no_mitigation
    cbam = mrio.DifferentialCBAM(EU) if differential else mrio.FlatCBAM(EU)
    rate = take("cbam_tariff_rate")
    rates = take("cbam_tariff_rates", (rate,)) if take("cbam_randomize", False) else (rate,)
    additive = take("reward_mode", "welfloss") == "additive_cbam"
    allocation = {
        "burden": mrio.by_burden,
        "effort": mrio.by_effort,
        "equal": mrio.equally,
        "vulnerability": mrio.by_vulnerability,
        "hybrid": mrio.by_effort_and_vulnerability,
    }[take("transfer_allocation", "burden")]
    env = mrio.RiceMRIO(
        load_params(REGIONS),
        data=scrambled_data(sectors),
        cbam=mrio.ClubCBAM() if club else cbam,
        cbam_tariff_rates=rates,
        welfare_loss_per_unit_tariff=0.0 if additive else take("welfare_loss_per_unit_tariff"),
        persistence=take("dest_alloc_persistence", 0.0),
        baseline_decay=take("dest_alloc_baseline_decay", 0.0),
        transition_cost=take("transition_cost_coef", 0.0),
        transition_cost_of_decreases=not take("transition_cost_asymmetric", False),
        revenue_share=take("revenue_share", 0.0),
        revenue_multiplier=take("transfer_pool_multiplier", 1.0),
        allocation_fn=allocation,
        transfers_for_abatement=take("transfer_mode", "consumption") == "abatement",
    )
    schedule = take("eu_mitigation_schedule", None)
    if schedule:
        env = wrappers.MitigationSchedule(env, EU, schedule)
    fixed = {}
    if take("fixed_savings_rate", False):
        fixed["savings_rate"] = 0.2
    if no_mitigation:
        fixed["mitigation_rate"] = 0.0
    if fixed:
        env = wrappers.FixedActions(env, fixed)
    if club:
        cls = mrio.SectoralCBAMClubs if "Sectoral" in case.scenario else mrio.CBAMClubs
        env = cls(env, anchors=take("club_cores", (EU,)), proposal_schedule=schedule)
    if window := take("action_window_size", 0):
        env = wrappers.ActionWindow(env, window)
    # The weight is always observed in rice_jax, also if it has no effect
    env = mrio.CBAMPenalty(wrappers.DiffReward(env), take("cbam_lambda_init", 0.0) if additive else 0.0)
    assert not kwargs, f"not translated: {kwargs}"
    return env


def rice_jax_state(env, state: dict) -> dict:
    """Adds the entries of rice_jax that rice_n does not have, or calls differently."""
    n, p = env.num_regions, env.params
    started = int(state["activity_timestep"]) > 0
    imports = np.asarray(state["gross_imports"])
    extra = {
        "cbam_lambda": np.float32(env.weight),
        "current_balance_all_regions": np.zeros(n),
        "export_limit_all_regions": np.zeros(n) if started else np.float32(p.xexport),
        "import_bids_all_regions": imports if started else np.float32(p.ximport),
        "normalized_import_bids_all_regions": imports,
        "import_tariffs_all_regions": np.zeros((n, n)),
    }
    if "club_id" in state:
        floor = np.asarray(state["minimum_mitigation_rate_all_regions"])
        extra["club_membership"] = np.asarray(state["club_id"]) >= 0
        extra["club_mitigation_rate"] = floor if len(env.anchors) > 1 else floor[EU]
    return extra


def rice_jax_observation(env, state: dict, observation: np.ndarray) -> np.ndarray:
    """With one club rice_jax observes its rate once instead of per region, and no `club_id`."""
    if "club_id" not in state or len(env.anchors) > 1:
        return observation
    parts, start = [], 0
    features = env.features(state)
    for name in sorted(features):
        part = observation[start : start + features[name].shape[1]]
        start += len(part)
        if name == "club_mitigation_rate":
            part = part[[EU]]
        if name != "club_id":
            parts.append(part)
    return np.concatenate(parts)
