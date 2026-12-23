"""Aggregate downloaded Eora2 common tables into an MRIO bundle for rice_n.

The downloaded 2015 common table has 190 countries with 25 sectors each, plus a
single ``ROW / Total`` account without a sector breakdown. That account is excluded
from sector-level output and emissions; destination flows to it are retained only
when the supplied country classes have a Rest of World region.
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SATELLITE_CATEGORIES = ("co2-fossil", "ghg")
ROW_CODE = "ROW"
ROW_SECTOR = "Total"

# Eora's official FAQ specifies current-year '000 USD for MRIO monetary values and
# says Eora2 follows Eora's logic. The FAQ identifies individual-country tables as an
# exception in USD; the workbook's "Unit: USD" example is that file layout, not this
# Common MRIO. The 2015 Common x sum (1.4808e11) is a corroborating, not primary, check.
RAW_MONEY_TO_USD = 1_000.0
GGT_TO_GG = 1_000_000.0
MIN_YEAR = 1990
MAX_YEAR = 2015


def _clean(value: str) -> str:
    return value.strip().strip('"').strip()


def _read_tsv(path: Path, expected_fields: int) -> list[list[str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = [
                [_clean(value) for value in row]
                for row in csv.reader(file, delimiter="\t")
            ]
    except OSError as error:
        raise ValueError(f"Unable to read index file {path}: {error}") from error
    if not rows or any(len(row) != expected_fields for row in rows):
        raise ValueError(
            f"{path} must contain non-empty rows with {expected_fields} tab-separated fields"
        )
    return rows


def _read_classification(path: Path) -> tuple[list[str], dict[str, int], int | None]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {"Code", "RI", "RIG"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(
                    f"{path} must have Code, RI, and RIG columns; got {reader.fieldnames}"
                )
            rows = list(reader)
    except OSError as error:
        raise ValueError(f"Unable to read country classes {path}: {error}") from error

    def parse_rig(value: str) -> int:
        numeric = float(value)
        if not numeric.is_integer():
            raise ValueError(f"RIG value {value!r} in {path} is not an integer")
        return int(numeric)

    raw_rigs = sorted(
        {parse_rig(row["RIG"]) for row in rows if row["RIG"].strip()}
    )
    if not raw_rigs:
        raise ValueError(f"No region identifiers found in {path}")
    if raw_rigs == list(range(1, len(raw_rigs) + 1)):
        base = 1
    elif raw_rigs == list(range(len(raw_rigs))):
        base = 0
    else:
        raise ValueError(f"RIG values in {path} must be contiguous and start at 0 or 1")

    region_name_parts: list[set[str]] = [set() for _ in raw_rigs]
    code_to_region: dict[str, int] = {}
    blank_codes: list[str] = []
    for row in rows:
        code = row["Code"].strip().upper()
        raw_rig = row["RIG"].strip()
        if not code:
            continue
        if not raw_rig:
            blank_codes.append(code)
            continue
        region_index = parse_rig(raw_rig) - base
        name = row["RI"].strip()
        region_name_parts[region_index].add(name)
        previous = code_to_region.get(code)
        if previous is not None and previous != region_index:
            raise ValueError(f"Country code {code} maps to multiple regions in {path}")
        code_to_region[code] = region_index

    if any(not names or "" in names for names in region_name_parts):
        raise ValueError(f"Every RIG in {path} must have a non-empty RI name")

    def is_row_name(name: str) -> bool:
        normalized = " ".join(name.casefold().replace("-", " ").split())
        return normalized in {"row", "rest of world"}

    region_names = []
    for index, names in enumerate(region_name_parts):
        if len(names) == 1:
            region_names.append(next(iter(names)))
        else:
            labels = ", ".join(sorted(names))
            region_names.append(f"RIG {raw_rigs[index]} (merged: {labels})")
            warnings.warn(
                f"RIG {raw_rigs[index]} combines multiple RI labels in {path}; "
                f"using {region_names[-1]!r} as its display name",
                stacklevel=2,
            )
    row_indices = [
        index
        for index, names in enumerate(region_name_parts)
        if any(is_row_name(name) for name in names)
    ]
    if len(row_indices) > 1:
        raise ValueError(f"Multiple Rest of World regions found in {path}")
    row_region = row_indices[0] if row_indices else None
    if blank_codes and row_region is None:
        raise ValueError(
            f"Countries {', '.join(blank_codes)} have no RIG and {path} has no Rest of World region"
        )
    if blank_codes:
        assert row_region is not None
        for code in blank_codes:
            code_to_region[code] = row_region

    return region_names, code_to_region, row_region


def _parse_matrix_row(line: str, expected_width: int, path: Path, row_number: int):
    values = np.fromstring(line.rstrip("\r\n"), dtype=np.float64, sep="\t")
    if values.size != expected_width:
        raise ValueError(
            f"{path} row {row_number} has {values.size} values; expected {expected_width}"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{path} row {row_number} contains non-finite values")
    return values


def _infer_version(raw_dir: Path) -> str:
    try:
        return raw_dir.resolve().parents[2].name
    except IndexError:
        return "unknown"


def _print_index_summary(index_dir: Path) -> None:
    print("Index files (first five lines):")
    for path in sorted(index_dir.glob("*.txt")):
        print(f"  {path.name}:")
        with path.open(encoding="utf-8-sig") as file:
            for _, line in zip(range(5), file):
                print(f"    {line.rstrip()}")


def aggregate(
    raw_dir: Path,
    country_classes: Path,
    out_dir: Path,
    *,
    year: int = 2015,
    model: str = "common",
    version: str | None = None,
    satellite_categories: tuple[str, ...] = SATELLITE_CATEGORIES,
) -> Path:
    """Aggregate one extracted Eora2 year and return the bundle path."""
    raw_dir = Path(raw_dir)
    country_classes = Path(country_classes)
    out_dir = Path(out_dir)
    if model != "common":
        raise ValueError("Only Eora2 common tables are supported by this aggregator")
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise ValueError(f"year must be between {MIN_YEAR} and {MAX_YEAR}")
    unknown_categories = set(satellite_categories) - set(SATELLITE_CATEGORIES)
    if unknown_categories or not satellite_categories:
        raise ValueError(
            f"satellite_categories must be a non-empty subset of {SATELLITE_CATEGORIES}"
        )

    index_dir = raw_dir / "indices"
    labels_t = _read_tsv(index_dir / "labels_T.txt", 3)
    labels_y = _read_tsv(index_dir / "labels_y.txt", 3)
    labels_q = _read_tsv(index_dir / "labels_Q.txt", 4)
    region_names, code_to_region, row_region = _read_classification(country_classes)
    num_regions = len(region_names)

    sector_names = sorted(
        {row[2] for row in labels_t if row[0].upper() != ROW_CODE and row[2] != ROW_SECTOR}
    )
    if len(sector_names) != 25:
        raise ValueError(f"Expected 25 Eora2 common sectors; found {len(sector_names)}")
    sector_to_index = {name: index for index, name in enumerate(sector_names)}
    row_account_indices = [
        index
        for index, row in enumerate(labels_t)
        if row[0].upper() == ROW_CODE and row[2] == ROW_SECTOR
    ]
    if len(row_account_indices) != 1:
        raise ValueError(
            f"Expected exactly one {ROW_CODE}/{ROW_SECTOR} account; found {len(row_account_indices)}"
        )
    row_account_index = row_account_indices[0]

    counts_by_country: dict[str, int] = {}
    sectors_by_country: dict[str, set[str]] = {}
    raw_country_codes = set()
    for country, _, sector in labels_t:
        country = country.upper()
        raw_country_codes.add(country)
        if country == ROW_CODE:
            continue
        counts_by_country[country] = counts_by_country.get(country, 0) + 1
        sectors_by_country.setdefault(country, set()).add(sector)
    invalid_countries = [
        code
        for code, count in counts_by_country.items()
        if count != 25 or sectors_by_country[code] != set(sector_names)
    ]
    if invalid_countries:
        raise ValueError(
            "Expected 25 unique common sectors for every country; invalid codes: "
            + ", ".join(sorted(invalid_countries))
        )
    unmapped_countries_excluded: list[str] = []
    unmapped_countries_assigned_to_row: list[str] = []
    if set(raw_country_codes) - {ROW_CODE} - set(code_to_region):
        missing = sorted(set(raw_country_codes) - {ROW_CODE} - set(code_to_region))
        if row_region is None:
            unmapped_countries_excluded = missing
            warnings.warn(
                "Unmapped countries are excluded because no Rest of World region exists: "
                + ", ".join(missing),
                stacklevel=2,
            )
        else:
            for code in missing:
                code_to_region[code] = row_region
            unmapped_countries_assigned_to_row = missing
            warnings.warn(
                "Unmapped countries assigned to Rest of World: " + ", ".join(missing),
                stacklevel=2,
            )
    excluded_country_codes = set(unmapped_countries_excluded)

    num_sectors = len(sector_names)
    num_industries = len(labels_t)
    num_final_demand = len(labels_y)
    industry_regions = np.full(num_industries, -1, dtype=np.int64)
    industry_sectors = np.full(num_industries, -1, dtype=np.int64)
    industry_aggregate_ids = np.full(num_industries, -1, dtype=np.int64)
    for index, (country, _, sector) in enumerate(labels_t):
        country = country.upper()
        if country == ROW_CODE:
            continue
        region = code_to_region.get(country)
        sector_index = sector_to_index[sector]
        if region is not None:
            industry_regions[index] = region
            industry_sectors[index] = sector_index
            industry_aggregate_ids[index] = region * num_sectors + sector_index

    destination_regions = np.full(num_industries, -1, dtype=np.int64)
    for index, (country, _, _) in enumerate(labels_t):
        country = country.upper()
        if country == ROW_CODE:
            destination_regions[index] = -1 if row_region is None else row_region
        else:
            destination_regions[index] = code_to_region.get(country, -1)

    final_demand_regions = np.asarray(
        [code_to_region.get(row[0].upper(), -1) for row in labels_y], dtype=np.int64
    )
    unmapped_industry_destinations = np.asarray(
        [row[0].upper() in excluded_country_codes for row in labels_t],
        dtype=bool,
    )
    unmapped_final_demand_destinations = np.asarray(
        [row[0].upper() in excluded_country_codes for row in labels_y],
        dtype=bool,
    )
    excluded_country_industries = np.asarray(
        [row[0].upper() in excluded_country_codes for row in labels_t],
        dtype=bool,
    )
    num_categories = len(labels_q)
    category_indices = {row[1]: index for index, row in enumerate(labels_q)}
    missing_categories = set(satellite_categories) - set(category_indices)
    if missing_categories:
        raise ValueError(
            "Satellite categories absent from labels_Q.txt: "
            + ", ".join(sorted(missing_categories))
        )

    expected_files = {
        "T": raw_dir / f"Eora2_{model}_T_{year}_basic_price.txt",
        "y": raw_dir / f"Eora2_{model}_y_{year}_basic_price.txt",
        "x": raw_dir / f"Eora2_{model}_x_{year}_basic_price.txt",
        "QT": raw_dir / f"Eora2_{model}_QT_{year}.txt",
    }
    for name, path in expected_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing Eora2 {name} matrix: {path}")

    x_values = np.loadtxt(expected_files["x"], dtype=np.float64, ndmin=1)
    if x_values.shape != (num_industries,) or not np.isfinite(x_values).all():
        raise ValueError(
            f"x has shape {x_values.shape}; expected ({num_industries},) with finite values"
        )
    if (x_values < 0).any():
        raise ValueError("x contains negative gross output values")

    aggregate_size = num_regions * num_sectors
    x_aggregate = np.bincount(
        industry_aggregate_ids[industry_aggregate_ids >= 0],
        weights=x_values[industry_aggregate_ids >= 0],
        minlength=aggregate_size,
    )
    intermediate = np.zeros((aggregate_size, aggregate_size), dtype=np.float64)
    final_demand = np.zeros((aggregate_size, num_regions), dtype=np.float64)
    bilateral = np.zeros((num_regions, num_sectors, num_regions), dtype=np.float64)
    row_destination_out = np.zeros(aggregate_size, dtype=np.float64)
    unmapped_destination_use = np.zeros(aggregate_size, dtype=np.float64)
    raw_t_row_sums = np.zeros(num_industries, dtype=np.float64)

    valid_columns = industry_aggregate_ids >= 0
    valid_destinations = destination_regions >= 0
    row_number = 0
    with expected_files["T"].open(encoding="ascii") as file:
        for row_number, line in enumerate(file, 1):
            values = _parse_matrix_row(
                line, num_industries, expected_files["T"], row_number
            )
            source_id = row_number - 1
            raw_t_row_sums[source_id] = values.sum()
            aggregate_source = industry_aggregate_ids[source_id]
            if aggregate_source < 0:
                continue
            np.add.at(
                intermediate[aggregate_source],
                industry_aggregate_ids[valid_columns],
                values[valid_columns],
            )
            row_destination_out[aggregate_source] += values[row_account_index]
            unmapped_destination_use[aggregate_source] += values[
                unmapped_industry_destinations
            ].sum()
            source_region = industry_regions[source_id]
            source_sector = industry_sectors[source_id]
            bilateral[source_region, source_sector] += np.bincount(
                destination_regions[valid_destinations],
                weights=values[valid_destinations],
                minlength=num_regions,
            )
    if row_number != num_industries:
        raise ValueError(
            f"T has {row_number} rows; expected {num_industries} from labels_T.txt"
        )

    raw_y_row_sums = np.zeros(num_industries, dtype=np.float64)
    valid_final_demand = final_demand_regions >= 0
    row_number = 0
    with expected_files["y"].open(encoding="ascii") as file:
        for row_number, line in enumerate(file, 1):
            values = _parse_matrix_row(
                line, num_final_demand, expected_files["y"], row_number
            )
            source_id = row_number - 1
            raw_y_row_sums[source_id] = values.sum()
            aggregate_source = industry_aggregate_ids[source_id]
            if aggregate_source < 0:
                continue
            unmapped_destination_use[aggregate_source] += values[
                unmapped_final_demand_destinations
            ].sum()
            grouped_y = np.bincount(
                final_demand_regions[valid_final_demand],
                weights=values[valid_final_demand],
                minlength=num_regions,
            )
            final_demand[aggregate_source] += grouped_y
            source_region = industry_regions[source_id]
            source_sector = industry_sectors[source_id]
            bilateral[source_region, source_sector] += grouped_y
    if row_number != num_industries:
        raise ValueError(
            f"y has {row_number} rows; expected {num_industries} from labels_T.txt"
        )

    raw_balance = x_values - raw_t_row_sums - raw_y_row_sums
    raw_balance_relative = np.abs(raw_balance) / np.maximum(np.abs(x_values), 1.0)
    raw_balance_max = float(raw_balance_relative.max())
    if raw_balance_max > 1e-8:
        raise ValueError(
            f"Raw x != T row sums + y row sums (max relative discrepancy {raw_balance_max:.3g})"
        )

    quantities: dict[str, np.ndarray] = {
        category: np.zeros(aggregate_size, dtype=np.float64)
        for category in satellite_categories
    }
    row_account_emissions: dict[str, float] = {}
    unmapped_country_emissions: dict[str, float] = {}
    selected_q_indices = {
        category_indices[category]: category for category in satellite_categories
    }
    row_number = 0
    with expected_files["QT"].open(encoding="ascii") as file:
        for row_number, line in enumerate(file, 1):
            category_index = row_number - 1
            values = _parse_matrix_row(
                line, num_industries, expected_files["QT"], row_number
            )
            if category_index not in selected_q_indices:
                continue
            category = selected_q_indices[category_index]
            row_account_emissions[category] = float(values[row_account_index])
            unmapped_country_emissions[category] = float(
                values[excluded_country_industries].sum()
            )
            valid_industries = industry_aggregate_ids >= 0
            np.add.at(
                quantities[category],
                industry_aggregate_ids[valid_industries],
                values[valid_industries],
            )
    if row_number != num_categories:
        raise ValueError(
            f"QT has {row_number} rows; expected {num_categories} from labels_Q.txt"
        )

    if (quantities and any((values < 0).any() for values in quantities.values())):
        raise ValueError("Selected satellite accounts contain negative emissions")
    if (x_aggregate <= 0).any():
        bad = np.flatnonzero(x_aggregate <= 0)
        raise ValueError(
            "Every region-sector must have positive output; zero cells: "
            + ", ".join(f"{region_names[i // num_sectors]}/{sector_names[i % num_sectors]}" for i in bad)
        )

    output_by_sector = x_aggregate.reshape(num_regions, num_sectors)
    output_totals = output_by_sector.sum(axis=1)
    output_shares = output_by_sector / output_totals[:, None]

    # Emissions are reported in Gg; gross output values are interpreted as thousand
    # USD based on the 2015 global output sanity check, so the ratio is multiplied by
    # 1,000 to obtain Gt per trillion USD (numerically equal to kg/USD).
    direct_intensities = {
        category: quantities[category] * RAW_MONEY_TO_USD / x_aggregate
        for category in satellite_categories
    }

    requirements = np.divide(
        intermediate,
        x_aggregate[None, :],
        out=np.zeros_like(intermediate),
        where=x_aggregate[None, :] > 0,
    )
    leontief_system = np.eye(aggregate_size, dtype=np.float64) - requirements
    condition_number = float(np.linalg.cond(leontief_system))
    if not np.isfinite(condition_number) or condition_number > 1e12:
        raise ValueError(
            f"Leontief system is ill-conditioned (condition number {condition_number:.3g})"
        )
    embodied_intensities = {
        category: np.linalg.solve(leontief_system.T, direct)
        for category, direct in direct_intensities.items()
    }

    for region in range(num_regions):
        bilateral[region, :, region] = 0.0
    negative_trade_mass = float(np.abs(bilateral[bilateral < 0]).sum())
    if negative_trade_mass:
        warnings.warn(
            f"Aggregated bilateral flows contain {negative_trade_mass:.6g} negative units; "
            "negative net flows are set to zero for export shares",
            stacklevel=2,
        )
    bilateral = np.maximum(bilateral, 0.0)
    export_values = bilateral.sum(axis=2)
    raw_export_shares = export_values / output_by_sector
    export_shares = np.clip(raw_export_shares, 0.0, 1.0)
    capped_export_count = int((raw_export_shares > 1.0).sum())

    destination_shares = np.divide(
        bilateral,
        export_values[:, :, None],
        out=np.zeros_like(bilateral),
        where=export_values[:, :, None] > 0,
    )
    no_exports = export_values <= 0
    if num_regions < 2:
        raise ValueError("At least two regions are required to construct export destinations")
    for region in range(num_regions):
        destination_shares[region, no_exports[region]] = 1.0 / (num_regions - 1)
        destination_shares[region, no_exports[region], region] = 0.0

    region_output_total = float(output_totals.sum())
    world_output_tusd = region_output_total * RAW_MONEY_TO_USD / 1e12
    all_x_tusd = float(x_values.sum() * RAW_MONEY_TO_USD / 1e12)
    row_output_tusd = float(
        x_values[row_account_index] * RAW_MONEY_TO_USD / 1e12
    )
    aggregate_balance = (
        x_aggregate
        - intermediate.sum(axis=1)
        - final_demand.sum(axis=1)
        - row_destination_out
        - unmapped_destination_use
    )
    aggregate_balance_relative = np.abs(aggregate_balance) / np.maximum(x_aggregate, 1.0)
    max_aggregate_balance = float(aggregate_balance_relative.max())

    metadata = {
        "eora_version": version or _infer_version(raw_dir),
        "year": year,
        "model": model,
        "country_classes": str(country_classes.resolve()),
        "regions": region_names,
        "sectors": sector_names,
        "row_account_policy": (
            "Excluded from sector-level output/emissions because ROW has only one "
            "unclassified Total sector; its exporter flows are retained only when a "
            "Rest of World destination region exists."
        ),
        "unmapped_countries_excluded": unmapped_countries_excluded,
        "unmapped_countries_assigned_to_row": unmapped_countries_assigned_to_row,
        "raw_output_units": "current-year thousand USD",
        "raw_output_unit_source": (
            "Eora official FAQ: Eora MRIO monetary values are current-year '000 USD; "
            "Eora2 follows Eora's logic. Individual-country tables are the USD exception."
        ),
        "intensity_units": {
            "co2-fossil": "GtCO2 per trillion USD (kgCO2/USD)",
            "ghg": "GtCO2-equivalent per trillion USD (kgCO2-equivalent/USD)",
        },
        "units": "category-specific Gt emissions per trillion USD (numerically kg/USD)",
        "global_output_trillion_usd_including_row": all_x_tusd,
        "global_output_trillion_usd_sectorized": world_output_tusd,
        "row_output_trillion_usd": row_output_tusd,
        "row_destination_output_trillion_usd": float(
            row_destination_out.sum() * RAW_MONEY_TO_USD / 1e12
        ),
        "unmapped_destination_use_trillion_usd": float(
            unmapped_destination_use.sum() * RAW_MONEY_TO_USD / 1e12
        ),
        "raw_x_t_plus_tolerance": raw_balance_max,
        "aggregate_x_balance_max_relative": max_aggregate_balance,
        "leontief_condition_number": condition_number,
        "row_emissions_gt": {
            category: value / GGT_TO_GG
            for category, value in row_account_emissions.items()
        },
        "unmapped_country_output_trillion_usd": float(
            x_values[excluded_country_industries].sum() * RAW_MONEY_TO_USD / 1e12
        ),
        "unmapped_country_emissions_gt": {
            category: value / GGT_TO_GG
            for category, value in unmapped_country_emissions.items()
        },
        "global_emissions_gt": {
            category: float(quantities[category].sum() / GGT_TO_GG)
            for category in satellite_categories
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "mrio_bundle.npz"
    arrays = {
        "regions": np.asarray(region_names, dtype=str),
        "sectors": np.asarray(sector_names, dtype=str),
        "output_shares": output_shares.astype(np.float32),
        "export_shares": export_shares.astype(np.float32),
        "destination_shares": destination_shares.astype(np.float32),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    for category in satellite_categories:
        arrays[f"intensity_direct_{category}"] = direct_intensities[category].reshape(
            num_regions, num_sectors
        ).astype(np.float32)
        arrays[f"intensity_embodied_{category}"] = embodied_intensities[
            category
        ].reshape(num_regions, num_sectors).astype(np.float32)
    np.savez_compressed(bundle_path, **arrays)

    _print_index_summary(index_dir)
    print(
        f"Matrix shapes: T=({num_industries},{num_industries}), "
        f"y=({num_industries},{num_final_demand}), x=({num_industries},), "
        f"QT=({num_categories},{num_industries})"
    )
    print("Selected satellite rows:")
    for category in satellite_categories:
        index = category_indices[category]
        label = labels_q[index]
        print(f"  {label[1]}: {label[2]} [{label[3]}]")
    print(
        "Monetary scale: current-year thousand USD (Eora FAQ; "
        "raw x + T + y balances to floating-point tolerance)."
    )
    print(
        f"World output: ${all_x_tusd:.3f}T including ROW; "
        f"${world_output_tusd:.3f}T in sectorized country rows; "
        f"excluded ROW output ${row_output_tusd:.3f}T."
    )
    if unmapped_countries_excluded:
        print(
            f"Excluded unmapped countries {', '.join(unmapped_countries_excluded)}: "
            f"${metadata['unmapped_country_output_trillion_usd']:.3f}T output; "
            f"their emissions are recorded separately in metadata."
        )
    print(
        f"Raw x = T row sums + y row sums: max relative discrepancy "
        f"{raw_balance_max:.3g}."
    )
    print(
        f"Sectorized x - T - y max relative discrepancy {max_aggregate_balance:.3g}; "
        "separately unsectorized ROW and unmapped-country destinations are included."
    )
    for category in satellite_categories:
        global_gt = metadata["global_emissions_gt"][category]
        row_gt = metadata["row_emissions_gt"].get(category, 0.0)
        print(
            f"  {category}: {global_gt:.3f} Gg-derived Gt, "
            f"ROW account {row_gt:.3f} Gt, "
            f"output-weighted intensity {global_gt / world_output_tusd:.4f} Gt/$T."
        )
    fossil_total = metadata["global_emissions_gt"].get("co2-fossil")
    if fossil_total is not None and not 35.0 <= fossil_total <= 38.0:
        warnings.warn(
            f"co2-fossil totals {fossil_total:.3f} Gt, outside the rough "
            "2015 fossil-and-industry reference range of 35–38 Gt; inventory "
            "definitions may differ, and no emissions rescaling was applied.",
            stacklevel=2,
        )
    if not 150.0 <= all_x_tusd <= 200.0:
        warnings.warn(
            f"Global x is ${all_x_tusd:.3f}T, outside the plan's "
            "150–200T sanity range; review data coverage/version or benchmark.",
            stacklevel=2,
        )
    if row_region is None and row_destination_out.sum() != 0:
        warnings.warn(
            f"No Rest of World region exists; ${row_destination_out.sum() * RAW_MONEY_TO_USD / 1e12:.3f}T "
            "of output directed to the unsectorized ROW account is omitted from destination shares.",
            stacklevel=2,
        )
    below_direct = {
        category: int(
            (
                embodied_intensities[category]
                < direct_intensities[category] - 1e-6
            ).sum()
        )
        for category in satellite_categories
    }
    for category, count in below_direct.items():
        if count:
            warnings.warn(
                f"{count} region-sector embodied {category} intensities are below "
                "direct intensities; inspect signed IO adjustments before use.",
                stacklevel=2,
            )
    if capped_export_count:
        warnings.warn(
            f"{capped_export_count} region-sector export shares exceeded 1 before clipping",
            stacklevel=2,
        )

    eu_regions = [
        index
        for index, name in enumerate(region_names)
        if "europe" in name.casefold()
        or name.casefold().startswith("eu ")
        or name.casefold() == "eu"
    ]
    eu_index = eu_regions[0] if len(eu_regions) == 1 else None
    dirty_sectors = [
        sector_to_index[name]
        for name in (
            "Petroleum, Chemical and Non-Metallic Mineral Products",
            "Metal Products",
            "Electricity, Gas and Water",
        )
        if name in sector_to_index
    ]
    metal_index = sector_to_index.get("Metal Products")
    electricity_index = sector_to_index.get("Electricity, Gas and Water")
    print("Region diagnostics (output in trillion USD; intensity in GtCO2/$T):")
    print("  region | output | world share | dirty exports to EU")
    for region, name in enumerate(region_names):
        dirty_total = float(export_values[region, dirty_sectors].sum())
        dirty_to_eu = (
            float(bilateral[region, dirty_sectors, eu_index].sum())
            if eu_index is not None
            else 0.0
        )
        to_eu_share = dirty_to_eu / dirty_total if dirty_total > 0 else 0.0
        print(
            f"  {name} | {output_totals[region] * RAW_MONEY_TO_USD / 1e12:.3f} "
            f"| {output_totals[region] / region_output_total:.3%} "
            f"| {to_eu_share:.3%}"
        )
        if metal_index is not None and electricity_index is not None:
            direct_fossil = direct_intensities.get("co2-fossil")
            embodied_fossil = embodied_intensities.get("co2-fossil")
            if direct_fossil is not None and embodied_fossil is not None:
                print(
                    f"    Metal Products direct/embodied="
                    f"{direct_fossil[region * num_sectors + metal_index]:.4f}/"
                    f"{embodied_fossil[region * num_sectors + metal_index]:.4f}; "
                    f"Electricity, Gas and Water="
                    f"{direct_fossil[region * num_sectors + electricity_index]:.4f}/"
                    f"{embodied_fossil[region * num_sectors + electricity_index]:.4f}"
                )
    print(f"Bundle written to {bundle_path}")
    return bundle_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--country-classes", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--year", type=int, default=2015)
    parser.add_argument("--model", choices=("common",), default="common")
    parser.add_argument("--version")
    parser.add_argument(
        "--satellite-categories",
        nargs="+",
        choices=SATELLITE_CATEGORIES,
        default=list(SATELLITE_CATEGORIES),
    )
    args = parser.parse_args()
    try:
        aggregate(
            args.raw_dir,
            args.country_classes,
            args.out_dir,
            year=args.year,
            model=args.model,
            version=args.version,
            satellite_categories=tuple(args.satellite_categories),
        )
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
