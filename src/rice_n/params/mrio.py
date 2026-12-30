"""Load pre-aggregated Eora2 tables used by the sectoral trade model."""

from pathlib import Path
from typing import Literal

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
EMISSIONS_SCOPES = ("direct", "embodied")
SATELLITE_CATEGORIES = ("co2-fossil", "ghg")


class MRIOData(eqx.Module):
    """Region-sector trade shares and physical emissions intensity."""

    output_shares: Float[Array, "regions sectors"]
    export_shares: Float[Array, "regions sectors"]
    destination_shares: Float[Array, "regions sectors destinations"]
    emissions_intensity: Float[Array, "regions sectors"]  # category-specific Gt emissions per trillion USD
    sectors: tuple[str, ...] = eqx.field(static=True)
    emissions_scope: str = eqx.field(static=True, default="direct")
    satellite_category: str = eqx.field(static=True, default="co2-fossil")
    embodied_emissions_intensity: Float[Array, "regions sectors"] | None = None

    @property
    def num_sectors(self) -> int:
        return len(self.sectors)


def load_mrio(
    path: str | Path,
    sectors: str = "full",
    emissions_scope: Literal["direct", "embodied"] = "direct",
    satellite_category: Literal["co2-fossil", "ghg"] = "co2-fossil",
    load_embodied: bool = False,
) -> MRIOData:
    """Load an Eora2 bundle without rescaling its physical emissions intensities.

    ``path`` may name ``mrio_bundle.npz`` or its containing directory. The bundle stores
    both emissions scopes and satellite categories, computed during aggregation.
    """
    if emissions_scope not in EMISSIONS_SCOPES:
        raise ValueError(f"emissions_scope must be one of {EMISSIONS_SCOPES}")
    if satellite_category not in SATELLITE_CATEGORIES:
        raise ValueError(f"satellite_category must be one of {SATELLITE_CATEGORIES}")

    path = Path(path)
    bundle_path = path if path.is_file() else path / "mrio_bundle.npz"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"MRIO bundle not found: {bundle_path}")

    with np.load(bundle_path, allow_pickle=False) as bundle:
        sectors_in_bundle = tuple(str(name) for name in bundle["sectors"].tolist())
        key = f"intensity_{emissions_scope}_{satellite_category}"
        if key not in bundle:
            raise ValueError(f"{bundle_path} does not contain {key!r}")
        embodied_key = f"intensity_embodied_{satellite_category}"
        if load_embodied and embodied_key not in bundle:
            raise ValueError(f"{bundle_path} does not contain {embodied_key!r}")
        data = MRIOData(
            output_shares=np.asarray(bundle["output_shares"], dtype=np.float32),
            export_shares=np.asarray(bundle["export_shares"], dtype=np.float32),
            destination_shares=np.asarray(bundle["destination_shares"], dtype=np.float32),
            emissions_intensity=np.asarray(bundle[key], dtype=np.float32),
            sectors=sectors_in_bundle,
            emissions_scope=emissions_scope,
            satellite_category=satellite_category,
            embodied_emissions_intensity=(
                np.asarray(bundle[embodied_key], dtype=np.float32)
                if load_embodied
                else None
            ),
        )

    _validate_data(data, bundle_path)
    if sectors == "full":
        return data
    return _group_sectors(data, sectors)


def _validate_data(data: MRIOData, path: Path) -> None:
    n, sector_count = data.output_shares.shape
    if data.export_shares.shape != (n, sector_count):
        raise ValueError(f"Invalid export_shares shape in {path}")
    if data.emissions_intensity.shape != (n, sector_count):
        raise ValueError(f"Invalid emissions_intensity shape in {path}")
    if data.embodied_emissions_intensity is not None and (
        data.embodied_emissions_intensity.shape != (n, sector_count)
    ):
        raise ValueError(f"Invalid embodied_emissions_intensity shape in {path}")
    if data.destination_shares.shape != (n, sector_count, n):
        raise ValueError(f"Invalid destination_shares shape in {path}")
    for name in ("output_shares", "export_shares", "destination_shares", "emissions_intensity"):
        values = np.asarray(getattr(data, name))
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values in {path}")
    if data.embodied_emissions_intensity is not None and not np.isfinite(
        np.asarray(data.embodied_emissions_intensity)
    ).all():
        raise ValueError(
            f"embodied_emissions_intensity contains non-finite values in {path}"
        )
    if (np.asarray(data.output_shares) < 0).any():
        raise ValueError(f"output_shares contains negative values in {path}")


def _group_sectors(data: MRIOData, grouping: str) -> MRIOData:
    """Aggregate sectors, preserving output, export destinations, and intensity weights."""
    if grouping not in SECTOR_GROUPS:
        raise ValueError(f"sectors={grouping!r} is not one of {SECTOR_GROUPS}")

    chosen = CBAM_SECTORS
    if grouping.startswith("dirty"):
        chosen += OTHER_DIRTY_SECTORS
    inside = [i for i, name in enumerate(data.sectors) if name in chosen]
    outside = [i for i, name in enumerate(data.sectors) if name not in chosen]
    if grouping.endswith("specific"):
        groups = {data.sectors[i]: [i] for i in inside}
        groups["other"] = outside
    else:
        groups = {grouping: inside, "other": outside}

    output_shares = np.asarray(data.output_shares)
    export_shares = np.asarray(data.export_shares)
    destinations = np.asarray(data.destination_shares)
    intensity = np.asarray(data.emissions_intensity)
    embodied_intensity = (
        None
        if data.embodied_emissions_intensity is None
        else np.asarray(data.embodied_emissions_intensity)
    )
    export_volume = output_shares * export_shares
    output_columns, export_columns, destination_columns, intensity_columns = [], [], [], []
    embodied_intensity_columns = []

    for indices in groups.values():
        idx = np.asarray(indices, dtype=int)
        out = output_shares[:, idx].sum(axis=1)
        volume = export_volume[:, idx]
        exp = (export_shares[:, idx] * output_shares[:, idx]).sum(axis=1) / np.maximum(out, 1e-12)
        destination_weights = volume
        no_exports = destination_weights.sum(axis=1) <= 1e-12
        destination_weights = np.where(
            no_exports[:, None], output_shares[:, idx], destination_weights
        )
        destination = _weighted_average(
            destinations[:, idx], destination_weights[:, :, None]
        )
        intensity_weights = np.where(
            no_exports[:, None], output_shares[:, idx], volume
        )
        grouped_intensity = _weighted_average(intensity[:, idx], intensity_weights)
        if embodied_intensity is not None:
            grouped_embodied_intensity = _weighted_average(
                embodied_intensity[:, idx], intensity_weights
            )
            embodied_intensity_columns.append(grouped_embodied_intensity)
        output_columns.append(out)
        export_columns.append(exp)
        destination_columns.append(destination)
        intensity_columns.append(grouped_intensity)

    return MRIOData(
        output_shares=np.stack(output_columns, axis=1).astype(np.float32),
        export_shares=np.stack(export_columns, axis=1).astype(np.float32),
        destination_shares=np.stack(destination_columns, axis=1).astype(np.float32),
        emissions_intensity=np.stack(intensity_columns, axis=1).astype(np.float32),
        sectors=tuple(groups),
        emissions_scope=data.emissions_scope,
        satellite_category=data.satellite_category,
        embodied_emissions_intensity=(
            None
            if embodied_intensity is None
            else np.stack(embodied_intensity_columns, axis=1).astype(np.float32)
        ),
    )


def sector_scope_tiers(sectors: tuple[str, ...]) -> np.ndarray:
    """Return binary None, Core, Extended Dirty, and All sector-coverage tiers."""
    tiers = np.zeros((4, len(sectors)), dtype=np.float32)
    for index, name in enumerate(sectors):
        is_cbam = name in CBAM_SECTORS or name == "cbam"
        is_dirty = is_cbam or name in OTHER_DIRTY_SECTORS or name == "dirty"
        tiers[1, index] = is_cbam
        tiers[2, index] = is_dirty
    tiers[3] = 1.0
    return tiers


def _weighted_average(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    total = weights.sum(axis=1)
    numerator = (values * weights).sum(axis=1)
    return numerator / np.maximum(total, 1e-12)
