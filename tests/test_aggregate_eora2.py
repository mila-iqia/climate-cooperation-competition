import csv
import importlib.util
import json
from pathlib import Path
import warnings

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "mrio"
    / "aggregate_eora2.py"
)
SPEC = importlib.util.spec_from_file_location("aggregate_eora2", SCRIPT)
aggregate_eora2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(aggregate_eora2)

SECTORS = sorted(
    (
        "Agriculture",
        "Fishing",
        "Mining and Quarrying",
        "Food & Beverages",
        "Textiles and Wearing Apparel",
        "Wood and Paper",
        "Petroleum, Chemical and Non-Metallic Mineral Products",
        "Metal Products",
        "Electrical and Machinery",
        "Transport Equipment",
        "Other Manufacturing",
        "Recycling",
        "Electricity, Gas and Water",
        "Construction",
        "Maintenance and Repair",
        "Wholesale Trade",
        "Retail Trade",
        "Hotels and Restraurants",
        "Transport",
        "Post and Telecommunications",
        "Finacial Intermediation and Business Activities",
        "Public Administration",
        "Education, Health and Other Services",
        "Private Households",
        "Others",
    )
)
FINAL_DEMAND_CATEGORIES = (
    "Household final consumption",
    "Non-profit institutions serving households",
    "Government final consumption",
    "Gross fixed capital formation",
    "Changes in inventories",
    "Acquisitions less disposals of valuables",
)


def _write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file, delimiter="\t", lineterminator="\n").writerows(rows)


def _write_fixture(
    raw_dir,
    country_classes,
    *,
    extra_codes=(),
    include_row_region=True,
):
    index_dir = raw_dir / "indices"
    index_dir.mkdir(parents=True)
    codes = ("AAA", "BBB", *extra_codes)
    labels_t = [(code, "Industries", sector) for code in codes for sector in SECTORS]
    labels_t.append(("ROW", "Industries", "Total"))
    labels_y = [
        (code, "Final Demand", category)
        for code in codes
        for category in FINAL_DEMAND_CATEGORIES
    ]
    labels_q = [
        ("GHGs", "co2-fossil", "Fossil CO2", "Gg"),
        ("GHGs", "ghg", "Greenhouse gases", "Gg CO2-eq"),
    ]
    _write_tsv(index_dir / "labels_T.txt", labels_t)
    _write_tsv(index_dir / "labels_y.txt", labels_y)
    _write_tsv(index_dir / "labels_Q.txt", labels_q)
    _write_tsv(index_dir / "labels_v.txt", [("ALL", "Primary Input", "Value added")])

    industry_count = len(labels_t)
    sector_index = {name: index for index, name in enumerate(SECTORS)}
    row_index = {row: index for index, row in enumerate(labels_t)}
    final_demand_start = {code: index * 6 for index, code in enumerate(codes)}
    T = np.zeros((industry_count, industry_count), dtype=np.float64)
    T[row_index[("AAA", "Industries", "Agriculture")], row_index[("BBB", "Industries", "Agriculture")]] = 10
    if "CCC" in extra_codes:
        T[row_index[("AAA", "Industries", "Agriculture")], row_index[("CCC", "Industries", "Agriculture")]] = 3
    T[row_index[("BBB", "Industries", "Metal Products")], row_index[("ROW", "Industries", "Total")]] = 5
    T[row_index[("ROW", "Industries", "Total")], row_index[("BBB", "Industries", "Agriculture")]] = 4

    y = np.zeros((industry_count, len(labels_y)), dtype=np.float64)
    for industry, (code, _, _) in enumerate(labels_t):
        y[industry, final_demand_start.get(code, 0)] = 100
    x = T.sum(axis=1) + y.sum(axis=1)
    q = np.stack((x * 0.001, x * 0.002))
    q[:, row_index[("ROW", "Industries", "Total")]] = (20, 30)

    np.savetxt(raw_dir / "Eora2_common_T_2015_basic_price.txt", T, delimiter="\t")
    np.savetxt(raw_dir / "Eora2_common_y_2015_basic_price.txt", y, delimiter="\t")
    np.savetxt(raw_dir / "Eora2_common_x_2015_basic_price.txt", x)
    np.savetxt(raw_dir / "Eora2_common_QT_2015.txt", q, delimiter="\t")

    with country_classes.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("No", "Economy", "Code", "RI", "RIG"))
        writer.writerow(
            (
                1,
                "Rest of World" if include_row_region else "Africa",
                "AAA",
                "Rest of World" if include_row_region else "Africa",
                1,
            )
        )
        writer.writerow((2, "Europe", "BBB", "Europe", 2))
    return sector_index, row_index


def test_aggregate_eora2_preserves_scopes_and_excludes_row_total(tmp_path):
    raw_dir = tmp_path / "raw"
    country_classes = tmp_path / "CountryClass.csv"
    out_dir = tmp_path / "bundle"
    sectors, row_indices = _write_fixture(raw_dir, country_classes)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        bundle_path = aggregate_eora2.aggregate(
            raw_dir,
            country_classes,
            out_dir,
            year=2015,
            version="fixture",
        )
    assert any("co2-fossil totals" in str(item.message) for item in caught_warnings)

    with np.load(bundle_path, allow_pickle=False) as bundle:
        assert bundle["regions"].tolist() == ["Rest of World", "Europe"]
        assert bundle["sectors"].tolist() == SECTORS
        np.testing.assert_allclose(bundle["output_shares"].sum(axis=1), 1.0)
        np.testing.assert_allclose(bundle["destination_shares"].sum(axis=2), 1.0)
        np.testing.assert_allclose(bundle["intensity_direct_co2-fossil"], 1.0)
        np.testing.assert_allclose(bundle["intensity_direct_ghg"], 2.0)

        agriculture = sectors["Agriculture"]
        metal = sectors["Metal Products"]
        direct = bundle["intensity_direct_co2-fossil"]
        embodied = bundle["intensity_embodied_co2-fossil"]
        assert embodied[1, agriculture] > direct[1, agriculture]
        assert embodied[0, agriculture] == pytest.approx(direct[0, agriculture])

        # Exports from Europe to the unsectorized ROW destination remain represented.
        assert bundle["export_shares"][1, metal] > 0
        assert bundle["destination_shares"][1, metal, 0] == pytest.approx(1.0)

        metadata = json.loads(bundle["metadata_json"].item())
        assert metadata["row_account_policy"].startswith("Excluded")
        assert metadata["row_output_trillion_usd"] > 0
        assert metadata["raw_output_units"] == "current-year thousand USD"
        assert "Eora official FAQ" in metadata["raw_output_unit_source"]
        assert metadata["row_emissions_gt"]["co2-fossil"] == pytest.approx(20e-6)
        assert row_indices[("ROW", "Industries", "Total")] == 50


def test_classification_names_merged_rigs_explicitly(tmp_path):
    path = tmp_path / "CountryClass.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("Code", "RI", "RIG"))
        writer.writerow(("AAA", "Sub-Saharan Africa", "1.0"))
        writer.writerow(("BBB", "South Asia", "1.0"))
        writer.writerow(("CCC", "Europe & Central Asia", "2.0"))

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        regions, mapping, row_region = aggregate_eora2._read_classification(path)

    assert regions == [
        "RIG 1 (merged: South Asia, Sub-Saharan Africa)",
        "Europe & Central Asia",
    ]
    assert mapping == {"AAA": 0, "BBB": 0, "CCC": 1}
    assert row_region is None
    assert any("combines multiple RI labels" in str(item.message) for item in caught_warnings)


def test_aggregate_reports_uses_to_unmapped_country(tmp_path):
    raw_dir = tmp_path / "raw"
    country_classes = tmp_path / "CountryClass.csv"
    out_dir = tmp_path / "bundle"
    _write_fixture(
        raw_dir,
        country_classes,
        extra_codes=("CCC",),
        include_row_region=False,
    )

    with pytest.warns(UserWarning, match="Unmapped countries are excluded"):
        bundle_path = aggregate_eora2.aggregate(
            raw_dir,
            country_classes,
            out_dir,
            year=2015,
            version="fixture",
        )

    with np.load(bundle_path, allow_pickle=False) as bundle:
        metadata = json.loads(bundle["metadata_json"].item())
        assert metadata["unmapped_countries_excluded"] == ["CCC"]
        assert metadata["unmapped_country_output_trillion_usd"] > 0
        assert metadata["unmapped_country_emissions_gt"]["co2-fossil"] > 0
        assert metadata["unmapped_destination_use_trillion_usd"] > 0
        assert metadata["aggregate_x_balance_max_relative"] < 1e-12
