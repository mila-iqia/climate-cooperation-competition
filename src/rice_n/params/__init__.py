"""Model parameters: a pytree of arrays, loaded from yaml."""

import dataclasses
from importlib import resources
from pathlib import Path

import equinox as eqx
import numpy as np
import yaml
from jaxtyping import Array, Float

Scalar = Float[Array, ""]
PerRegion = Float[Array, " regions"]


class RiceParams(eqx.Module):
    """All calibrated numbers of the model, under the names used in the yaml files.

    Leaves are numpy float64 arrays. Used as constants inside a jitted function they keep
    that precision until they meet a jax array; passed through `eqx.filter_jit`,
    `jax.grad` or `jax.vmap` they are traced like any other array.

    `PerRegion` values are set by the region files; every other value is shared, but may
    be given per region as well where it enters the economy.
    """

    # Time
    xt_0: int = eqx.field(static=True)  # start year
    xDelta: int = eqx.field(static=True)  # years per step
    xN: int = eqx.field(static=True)  # number of steps

    # Economy
    xK_0: PerRegion  # initial capital
    xL_0: PerRegion  # initial population (millions)
    xL_a: PerRegion  # asymptotic population (millions)
    xl_g: PerRegion  # population convergence rate
    xA_0: PerRegion  # initial total factor productivity
    xg_A: PerRegion  # productivity growth
    xdelta_A: PerRegion  # decline of productivity growth
    xgamma: PerRegion  # capital elasticity
    xsaving_0: PerRegion
    xdelta_K: Scalar  # yearly capital depreciation
    xalpha: Scalar  # elasticity of marginal utility
    xrho: Scalar  # pure rate of time preference (yearly)

    # Emissions and abatement
    xsigma_0: PerRegion  # initial carbon intensity
    xmitigation_0: PerRegion
    xg_sigma: Scalar  # decline of carbon intensity
    xdelta_sigma: Scalar  # decline of that decline
    xp_b: Scalar  # backstop price
    xdelta_pb: Scalar  # decline of the backstop price per step
    xtheta_2: Scalar  # abatement cost exponent
    xE_L0: Scalar  # initial land use emissions
    xdelta_EL: Scalar  # decline of land use emissions

    # Damages
    xa_1: PerRegion
    xa_2: PerRegion
    xa_3: PerRegion
    xa_updated: Scalar  # `quadratic_damages`: % of output per degree^2

    # Trade in the base year
    ximport: Float[Array, "importer exporter"]
    xexport: PerRegion

    # Carbon cycle, DICE
    xM_AT_1750: Scalar
    xM_AT_0: Scalar
    xM_UP_0: Scalar
    xM_LO_0: Scalar
    xPhi_M: Float[Array, "3 3"]
    xB_M: Float[Array, "3"]

    # Forcing
    xF_2x: Scalar  # forcing at doubled CO2
    xT_2x: Scalar  # equilibrium warming at doubled CO2
    xf_0: Scalar  # non-CO2 forcing, start
    xf_1: Scalar  # non-CO2 forcing, end
    xt_f: Scalar  # steps to get from start to end

    # Temperature, DICE
    xT_AT_0: Scalar
    xT_LO_0: Scalar  # also the lower box of DFaIR
    xPhi_T: Float[Array, "2 2"]
    xB_T: Float[Array, "2"]

    # Carbon cycle, FaIR family: reservoirs, their shares and time scales
    xM_R1_0: Scalar
    xM_R2_0: Scalar
    xM_R3_0: Scalar
    xM_R4_0: Scalar
    xM_a0: Scalar
    xM_a1: Scalar
    xM_a2: Scalar
    xM_a3: Scalar
    xM_t0: Scalar
    xM_t1: Scalar
    xM_t2: Scalar
    xM_t3: Scalar
    xEcum_0: Scalar
    xEcumL_0: Scalar
    xEInd_0: Scalar
    xEL_0: Scalar
    xalpha_0: Scalar
    irf0: Scalar
    irC: Scalar
    irT: Scalar

    # Temperature, FaIR
    xT_AT_0_FaIR: Scalar
    xT_LO_0_FaIR: Scalar
    xT_1: Scalar
    xT_3: Scalar
    xT_4: Scalar

    # Temperature, DFaIR
    xT_UO_0: Scalar
    xT_LO_tq: Scalar
    xT_UO_tq: Scalar
    xT_LO_rt: Scalar
    xT_UO_rt: Scalar

    @property
    def num_regions(self) -> int:
        return self.xK_0.shape[0]

    def replace(self, **changes) -> "RiceParams":
        """Copy with some values changed, e.g. `params.replace(xa_2=0.003467)`."""
        return dataclasses.replace(self, **changes)


_FIELDS = {f.name for f in dataclasses.fields(RiceParams)}
_STATIC = {"xt_0", "xDelta", "xN"}
_PER_REGION = {
    f.name for f in dataclasses.fields(RiceParams) if f.type is PerRegion
} | {"ximport"}
# In the yaml files of rice_jax, but not used by the model
_UNUSED = {
    "xeta", "xe_0", "xq_0", "xmu_0", "xtax", "xscale_1", "xscale_2", "xT_kappa",
}  # fmt: skip


def _read(path: Path, section: str | None = None) -> dict:
    data = yaml.safe_load(path.read_text())
    sections = [section] if section else list(data)
    values = {k: v for s in sections for k, v in data[s].items()}
    unknown = values.keys() - _FIELDS - _UNUSED
    if unknown := {k for k in unknown if not k.startswith("b_")}:
        raise ValueError(f"Unknown parameters in {path}: {sorted(unknown)}")
    return {k: v for k, v in values.items() if k in _FIELDS}


def load_params(regions: int | str | Path = 3) -> RiceParams:
    """Load a preset (3, 7 or 20 regions) or a directory with one `<i>.yml` per region.

    Values in the region files override `default.yml`.
    """
    presets = Path(str(resources.files(__name__)))
    if isinstance(regions, int):
        directory = presets / f"{regions}_regions"
        if not directory.is_dir():
            raise ValueError(f"No preset with {regions} regions; pass a directory")
    else:
        directory = Path(regions)

    files = sorted(directory.glob("*.yml"), key=lambda f: int(f.stem))
    if not files:
        raise FileNotFoundError(f"No region files (1.yml, 2.yml, ...) in {directory}")
    per_file = [_read(f, "_RICE_CONSTANT") for f in files]
    for region in per_file:
        imports = region["ximport"]
        region["ximport"] = [imports[k] for k in sorted(imports, key=int)]

    values = _read(presets / "default.yml")
    for name in per_file[0]:
        column = [region[name] for region in per_file]
        if name in _PER_REGION:
            values[name] = column
        elif all(v == column[0] for v in column):
            values[name] = column[0]
        else:
            raise ValueError(f"{name} is shared, but differs between {directory}/*.yml")

    n = len(files)
    for name in _PER_REGION - {"ximport"}:
        values[name] = np.broadcast_to(values[name], (n,))
    return RiceParams(
        **{
            k: v if k in _STATIC else np.array(v, dtype=np.float64)
            for k, v in values.items()
        }
    )


from .mrio import MRIOData as MRIOData
from .mrio import load_mrio as load_mrio
from .mrio import sector_scope_tiers as sector_scope_tiers
