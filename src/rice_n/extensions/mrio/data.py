"""Loads input-output tables (EORA26, aggregated to the regions). Needs the `mrio` extra."""

from pathlib import Path

import equinox as eqx
import numpy as np
from jaxtyping import Array, Float

CBAM_SECTORS = (
    "Petroleum, Chemical and Non-Metallic Mineral Products",
    "Metal Products",
    "Electricity, Gas and Water",
)
OTHER_DIRTY_SECTORS = (
    "Other Manufacturing",
    "Transport Equipment",
    "Construction",
    "Mining and Quarrying",
)
SECTOR_GROUPS = ("full", "cbam", "cbam-specific", "dirty", "dirty-specific")


class MRIOData(eqx.Module):
    """What the model uses of the tables, all from the base year."""

    output_shares: Float[Array, "regions sectors"]  # sums to 1 per region
    export_shares: Float[Array, "regions sectors"]  # of the output of the sector
    destination_shares: Float[Array, "regions sectors destinations"]  # of the exports
    emissions_intensity: Float[Array, "regions sectors"]  # CO2 per output, rescaled
    sectors: tuple[str, ...] = eqx.field(static=True)

    @property
    def num_sectors(self) -> int:
        return len(self.sectors)


def load_mrio(
    directory: str | Path,
    country_classes: str | Path,
    sectors: str = "full",
    mean_intensity: float = 0.1,
) -> MRIOData:
    """Reads `x.txt`, `Z.parquet`, `Y.parquet` and `Q_S.parquet` from `directory`.

    `country_classes` is the csv with the region number (`RIG`) and name (`RI`) of every
    country. Regions that are not in the tables get those of "Rest of World".

    `sectors` groups the 26 sectors:
    - "full": no grouping
    - "cbam", "dirty": two groups, the sectors under the CBAM (or all dirty ones) and the rest
    - "cbam-specific", "dirty-specific": the same, but with those sectors separately

    Intensities are rescaled to an average of `mean_intensity`, over regions and sectors.
    """
    import pandas as pd

    directory = Path(directory)
    output = pd.read_csv(directory / "x.txt", sep="\t", index_col=[0, 1]).iloc[:, 0]
    output.index.names = ["region", "sector"]
    names = _region_names(pd.read_csv(country_classes), set(output.index.levels[0]))

    # Output
    per_region = output.unstack("sector").fillna(0.0)
    shares = per_region.div(per_region.sum(axis=1), axis=0).fillna(0.0)
    sector_names = shares.columns.tolist()
    output_shares = shares.loc[names].to_numpy(np.float32)

    # Exports, for intermediate use (Z) and final demand (Y)
    intermediate = pd.read_parquet(directory / "Z.parquet")
    final = pd.read_parquet(directory / "Y.parquet")
    trade = intermediate.T.groupby(level="region").sum().T.add(
        final.T.groupby(level=0).sum().T, fill_value=0.0
    )
    trade = trade.div(output.reindex(trade.index).fillna(1e-10), axis=0)
    exports = np.stack(
        [
            trade.xs(name, level="region").reindex(sector_names).fillna(0.0)[names]
            for name in names
        ]
    )  # [region, sector, destination]
    itself = np.arange(len(names))
    exports[itself, :, itself] = 0.0
    export_shares = exports.sum(axis=2).astype(np.float32)
    destinations = exports / np.maximum(export_shares[:, :, None], 1e-10)

    # Emissions
    extensions = pd.read_parquet(directory / "Q_S.parquet")
    is_co2 = extensions.index.get_level_values(0) == "I-GHG-CO2 emissions"
    emissions = extensions.loc[is_co2].sum(axis=0)
    intensity = emissions / output.reindex(emissions.index).fillna(1e-10)
    intensity = intensity.unstack("sector")[sector_names].fillna(0.0)
    intensity = intensity.loc[names].to_numpy(np.float32)
    if (mean := float(intensity.mean())) > 0:
        intensity = intensity / mean * mean_intensity

    data = MRIOData(
        output_shares,
        export_shares,
        destinations.astype(np.float32),
        intensity,
        tuple(sector_names),
    )
    return data if sectors == "full" else _group_sectors(data, sectors)


def _region_names(classes, available: set[str]) -> list[str]:
    """The name in the tables of region 1, 2, ..."""
    classes = classes.dropna(subset=["RIG"])
    names = classes["RI"].str.strip().groupby(classes["RIG"].astype(int)).first()
    return [n if n in available else "Rest of World" for n in names.sort_index()]


def _group_sectors(data: MRIOData, grouping: str) -> MRIOData:
    """Shares are summed; the rest is averaged, weighted by output or export volume."""
    if grouping not in SECTOR_GROUPS:
        raise ValueError(f"sectors={grouping!r} is not one of {SECTOR_GROUPS}")
    chosen = CBAM_SECTORS
    if grouping.startswith("dirty"):
        chosen += OTHER_DIRTY_SECTORS
    inside = [i for i, name in enumerate(data.sectors) if name in chosen]
    outside = [i for i, name in enumerate(data.sectors) if name not in chosen]
    if grouping.endswith("specific"):
        groups = {data.sectors[i]: [i] for i in inside} | {"other": outside}
    else:
        groups = {grouping: inside, "other": outside}

    def average(values, weights):
        total = weights.sum(axis=1)
        return (values * weights).sum(axis=1) / np.where(total > 0, total, 1.0)

    volume = data.output_shares * data.export_shares
    columns = []
    for i in groups.values():
        columns.append(
            (
                data.output_shares[:, i].sum(axis=1),
                average(data.export_shares[:, i], data.output_shares[:, i]),
                average(data.destination_shares[:, i], volume[:, i, None]),
                average(data.emissions_intensity[:, i], volume[:, i]),
            )
        )
    stacked = [np.stack(c, axis=1).astype(np.float32) for c in zip(*columns)]
    return MRIOData(*stacked, tuple(groups))
