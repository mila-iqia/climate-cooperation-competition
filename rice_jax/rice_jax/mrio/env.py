"""
RiceMRIO — MRIO-based variant of the JAX RICE environment.

Phase 1B (existing):
    Sectoral production disaggregation.  The standard Cobb-Douglas output is
    split across EORA26 sectors using static 2016 shares, then reaggregated;
    the round-trip is exact and behaviour is bit-identical to base Rice.

Phase 2A (new):
    MRIO-based bilateral trade flows replace the bid/limit mechanism.
    Each agent controls ``export_reallocation`` — a logit-adjustment over the
    MRIO baseline destination shares — while the total export volume per
    (region, sector) remains fixed at the 2016 MRIO level.  A CBAM tariff
    (parameter, not yet an action) penalises EU-destined exports proportional
    to their sectoral emissions intensity, modelled via the existing Rice
    welfare-loss multiplier mechanism.

    New state keys: ``trade_flows`` (NR × NR × NS), ``cbam_revenue`` (NR,).
    Removed actions:  ``import_bid``, ``export_limit``, ``import_tariff``.
    Added action:     ``export_reallocation`` (MultiDiscrete, NS × NR dims).

See CBAM_ROADMAP.md and rice_jax/rice_jax/MRIO_RICE_DESIGN.md for details.
"""
from __future__ import annotations

import os
import warnings
from typing import Any

warnings.filterwarnings(
    "ignore",
    message="A JAX array is being set as static",
    category=UserWarning,
)

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxnasium import Discrete, MultiDiscrete

from ..core.env import Rice
from ..utils import i_to_agent_str
from .loaders import (
    _aggregate_sector_arrays,
    _build_sector_groups,
    load_bilateral_trade_shares,
    load_emissions_intensity,
    load_sector_shares,
)


class RiceMRIO(Rice):
    """
    Phase 1B + 2A: Rice with MRIO-based sectoral disaggregation and trade.

    Phase 1B behaviour (mrio_trade=False, default):
        Bit-identical to base Rice.  ``production_by_sector`` is computed and
        stored but not consumed; all trade uses the parent's import-bid/export-
        limit mechanism unchanged.

    Phase 2A behaviour (mrio_trade=True):
        • ``import_bid``, ``export_limit``, ``import_tariff`` removed from
          action space.
        • ``export_reallocation`` added: logit-adjustments over the MRIO 2016
          baseline destination shares.  Zero action = MRIO baseline flows.
        • CBAM tariff (``cbam_tariff_rate``, a scalar parameter) penalises
          EU-destined exports via the Rice welfare-loss multiplier mechanism.
        • New state keys: ``trade_flows`` (NR×NR×NS), ``cbam_revenue`` (NR,).

    Parameters
    ----------
    mrio_data_root : str
        Path to the ``csv_asset`` directory.  Defaults to ``'csv_asset'``
        (relative to the working directory, i.e. ``rice_jax/``).
    mrio_trade : bool
        Enable Phase 2A MRIO trade.  Requires bilateral MRIO data.
    cbam_tariff_rate : float
        CBAM tariff (fraction, e.g. 0.1 = 10%).  Applied as a welfare-loss
        multiplier to exporters sending goods to ``eu_region_idx``.
    eu_region_idx : int
        0-based RICE region index of the EU region (default 0).
    delta_max : float
        Tanh squashing bound for export_reallocation logit-adjustments.
    """

    # ------------------------------------------------------------------ Phase 1B
    mrio_data_root: str = eqx.field(static=True, default="csv_asset")

    sector_output_shares: np.ndarray = eqx.field(static=True, default=None)
    sector_names: tuple = eqx.field(static=True, default=())
    mrio_region_labels: tuple = eqx.field(static=True, default=())
    num_sectors: int = eqx.field(static=True, default=0)

    # ------------------------------------------------------------------ Phase 2A
    mrio_trade: bool = eqx.field(static=True, default=False)
    cbam_tariff_rate: float = eqx.field(static=True, default=0.0)
    # When True, cbam_tariff_rate is randomized per episode from
    # cbam_tariff_rates (sampled uniformly).  The active rate is stored
    # in state["cbam_tariff_rate"] and appended to each agent's obs,
    # letting a single policy learn a CBAM-conditioned response.
    cbam_randomize: bool = eqx.field(static=True, default=False)
    cbam_tariff_rates: tuple = eqx.field(static=True, default=(0.0,))
    eu_region_idx: int = eqx.field(static=True, default=0)
    delta_max: float = eqx.field(static=True, default=3.0)
    # Target mean for intensity normalisation (rescales real EORA values so
    # the CBAM signal is non-negligible while preserving cross-sector heterogeneity).
    cbam_intensity_target_mean: float = eqx.field(static=True, default=0.1)

    # Trade-flow persistence: AR(1) weight ρ ∈ [0,1] that blends the 2016
    # MRIO baseline with the previous period's realised allocation as the
    # logit anchor.  ρ=0 → always anchor to 2016 (current behaviour).
    # ρ=1 → fully adaptive (previous allocation becomes the new baseline).
    # Literature support: Roberts & Tybout (1997), Eaton & Kortum (2002).
    dest_alloc_persistence: float = eqx.field(static=True, default=0.0)

    # Baseline-weight decay exponent for the AR(1) anchor.  Controls how
    # quickly the 2016 baseline influence diminishes over time.
    #   0.0 (default) = no decay: constant weight (1-ρ) every step (original).
    #   1.0           = standard exponential decay: weight = (1-ρ)^t.
    #   > 1.0         = faster-than-exponential decay.
    #   ∈ (0, 1)      = slower-than-exponential decay.
    # When active (> 0), the anchor formula becomes:
    #   w_t = max(1-ρ, ε)^(decay·t)
    #   anchor = w_t · baseline + (1 - w_t) · prev_alloc
    dest_alloc_baseline_decay: float = eqx.field(static=True, default=0.0)

    # Sectoral welfloss: when True, the welfare-loss multiplier is computed
    # sector-by-sector using actual EU-bound flows per sector weighted by that
    # sector's emissions intensity, then summed to a scalar per region:
    #   welfloss[r] = 1 - Σ_s (X_{r,s}^EU * σ_{r,s} * τ * α) / Y_r
    # This gives export_reallocation a per-sector reward gradient — dirty-
    # sector EU exports are penalised more than clean ones, so agents learn
    # to divert selectively rather than in aggregate.
    # When False (default), the aggregate Approach B formula is used.
    sectoral_welfloss: bool = eqx.field(static=True, default=False)

    # Action-space reduction flags.  When True the corresponding action is
    # removed from the action space and a hardcoded value is injected instead,
    # leaving export_reallocation as the sole driver of differentiated reward.
    # fixed_savings_rate: savings_rate fixed to 0.2 (≈ Nordhaus optimal).
    # no_mitigation:      mitigation_rate fixed to 0.0 (BAU baseline).
    fixed_savings_rate: bool = eqx.field(static=True, default=False)
    no_mitigation: bool = eqx.field(static=True, default=False)

    # Prescribed EU mitigation pathway.  Tuple of floats in [0,1], one per
    # episode timestep (0-indexed by activity_timestep before parent increments).
    # Overrides EU's mitigation action each step; all other agents learn freely.
    # Values beyond the episode horizon are clamped to the last entry.
    # Gives MAC_EU > 0 from step 1 → nonzero τ_eff from the first gradient.
    # [LITERATURE NEEDED: EU ETS trajectory reference]
    eu_mitigation_schedule: tuple | None = eqx.field(static=True, default=None)

    # When True, abatement costs are zeroed out (abatement_cost = 0 for all
    # regions).  Used for the Phase 2B motivating experiment: with free
    # abatement, agents should learn to fully mitigate under CBAM because
    # reducing μ → lower embedded emissions → lower CBAM cost at no expense.
    # This is the canonical null condition that isolates the CBAM-mitigation
    # incentive channel before adding realistic abatement costs in Phase 2B.
    zero_abatement_cost: bool = eqx.field(static=True, default=False)

    # Sector granularity for the export_reallocation action space.
    # Controls how the 26 EORA sectors are aggregated before building the
    # trade arrays, reducing the action-space dimensionality.
    #
    #   "full"              — all 26 EORA sectors unchanged (default).
    #   "cbam-specific"     — 3 CBAM sectors separate + "non-CBAM" (4 total).
    #   "simple"            — 2 sectors: "CBAM" and "non-CBAM".
    #   "emissions-specific" — 7 high-emission sectors separate (3 CBAM +
    #                          Other Mfg, Transport Equip, Construction,
    #                          Mining) + "non-CBAM" bucket (8 total).
    #   "emissions-simple"   — 2 sectors: "CBAM" (all 7 dirty) and "non-CBAM".
    #
    # Only affects the export_reallocation action dimension and the underlying
    # trade arrays.  Production shares etc. are aggregated consistently.
    sector_granularity: str = eqx.field(static=True, default="full")

    # Nordhaus (2015) welfare-loss amplifier α.  Default 0.4 reflects the
    # empirical deadweight-loss estimate.  Increase for mechanism-validation
    # experiments where the realistic penalty is too small for PPO to detect.
    welfare_loss_per_unit_tariff: float = eqx.field(static=True, default=0.4)

    # Reward mode: controls how the CBAM tariff penalty enters the reward.
    #   "welfloss" (default) — multiplicative welfare-loss multiplier on utility:
    #       r_t = Δ(U_t × welfloss_t).  Requires manual α calibration.
    #   "additive_cbam" — additive penalty following RCPO (Tessler et al. 2019):
    #       r_t = ΔU_t − λ · CBAM_cost_t.  λ is a Lagrange multiplier
    #       that auto-tunes on a slower timescale.  CBAM_cost is the raw
    #       export-weighted tariff penalty (not divided by Y_r), making
    #       the signal size-invariant across regions.
    reward_mode: str = eqx.field(static=True, default="welfloss")

    # Initial (and post-reset) value of the Lagrange multiplier λ stored in
    # state["cbam_lambda"].  Default 0.0 preserves existing RCPO behaviour
    # (λ starts at 0 and is grown by RCPOMonitoredPPO).  Set to a positive
    # value when using a *fixed* calibrated penalty instead of auto-tuned RCPO
    # (e.g. cbam_lambda_init=1.0 for 9-region diversion experiments where the
    # EU trade share is too small for RCPO to accumulate λ across episode
    # boundaries).
    cbam_lambda_init: float = eqx.field(static=True, default=0.0)

    # Phase 2B Tier 1: fraction of CBAM revenue pool redistributed to exporters.
    # 0.0 (default) = no transfer (current behaviour); 1.0 = full redistribution.
    # Transfer to each non-EU exporter r is proportional to r's CBAM burden:
    #   transfer[r] = revenue_share * pool * cbam_cost[r] / (pool + ε)
    # Added to exporter consumption before utility is computed, so the subsidy
    # reduces the effective CBAM burden without changing the welfloss multiplier.
    # EU does not self-transfer; it retains (1 - revenue_share) implicitly.
    # Reference: Phase 2B design plan, Tier 1 ablation grid.
    revenue_share: float = eqx.field(static=True, default=0.0)

    # External finance multiplier for the CBAM transfer pool.
    # At 1.0 (default) the pool equals the CBAM revenue collected by the EU;
    # at M > 1 the pool is scaled up to simulate NCQG / GCF top-up finance.
    # This tests Experiment C: "at what multiplier does CBAM-revenue-funded
    # transfers become sufficient to suppress diversion?".
    #
    # Motivation: NCQG $300B/yr climate finance commitment vs EU CBAM ~€2.1B/yr
    # implies a ratio of ~140×.  Fischer & Fox (2012) and Helm & Schmidt (2015)
    # both show that allocation rule is welfare-differentiating only once the
    # pool is large; at pool≈CBAM-revenue the rule is irrelevant (Böhringer,
    # Fischer & Rosendahl 2010 §4 perverse-recycling result).
    # Grounded in: Schrag et al. (2025) Harvard "carbon tax assets" paper;
    # IEEP (2025) CBAM reform brief; NCQG COP29 outcome ($300B/yr by 2035).
    transfer_pool_multiplier: float = eqx.field(static=True, default=1.0)

    # Controls how CBAM revenue transfers are applied to recipient exporters.
    #
    #   "consumption" (default, Mode A): transfer added directly to consumption
    #       as a lump-sum cash payment.  Net effective CBAM cost = (1-rs)·c_r.
    #       At rs=1 both the diversion and mitigation incentives are fully eroded
    #       — the Böhringer, Fischer & Rosendahl (2010 §4) perverse recycling result.
    #
    #   "abatement" (Mode B): transfer is earmarked to offset the abatement-cost
    #       deduction already applied inside calc_gross_outputs.  The subsidy is
    #       capped at the region's actual abatement spending; any excess reverts to
    #       free consumption (same as Mode A).  Gross output and investment are
    #       updated consistently before consumptions are recomputed.
    #
    #       Key asymmetry vs Mode A: diversion incentive is unchanged (full CBAM
    #       cost still penalises EU-bound dirty exports) but mitigation becomes
    #       cheaper (abatement cost partially covered), so Mode B preserves the
    #       mitigation channel even at rs=1 while still penalising diversion.
    #       Grounded in: Fischer & Springborn (2011) "Emissions Targets and the
    #       Real Business Cycle: Intensity Targets Versus Caps or Taxes",
    #       J. Environmental Economics and Management 62(3), §3–4 — earmarked
    #       green R&D/technology transfer lowers marginal abatement cost over
    #       time vs. lump-sum cash which protects households but does not
    #       trigger structural industrial transformation.  Chiroleu-Assouline &
    #       Fodha (2014) confirm conditionality on "intermediate outputs"
    #       (e.g., specific technology installation) outperforms simple
    #       results-based transfers for industrial sectors.
    transfer_mode: str = eqx.field(static=True, default="consumption")

    # Controls how the CBAM revenue pool is split across recipient exporters.
    # All rules zero-out the EU region after allocation.
    #
    #   "burden" (default): proportional to each exporter's raw CBAM cost c_r.
    #       Matches the EU CBAM Regulation intent; rewards staying dirty
    #       (Böhringer, Fischer & Rosendahl 2010 §4 perverse recycling).
    #
    #   "effort": proportional to each exporter's current mitigation rate μ_r.
    #       Directly rewards abatement effort — breaks the dirty-equilibrium
    #       trap for large low-μ exporters (China).
    #       Grounded in: Angelsen et al. (2017) "REDD+ as Result-based Aid:
    #       General Lessons and Bilateral Agreements of Norway" — performance-
    #       conditional payments shift firm optimisation from cost-recovery to
    #       innovation-incentive.  Fischer & Springborn (2011) §4: intensity-
    #       based rebating is preferred over output-based when the emissions
    #       price is below the social cost of carbon.  Nordhaus (2015) climate
    #       clubs AEA P&P — transfer conditionality is the "carrot" to the
    #       trade-sanction "stick" for expanding de facto carbon pricing.
    #       Risk: bilateral moral hazard (Chiroleu-Assouline & Fodha 2014) —
    #       recipient manipulates μ measurement baseline.
    #
    #   "equal": uniform split across all non-EU exporters (1/(NR-1)).
    #       Fully decouples transfer from behaviour; pure income effect.
    #       Useful as a null condition: if "equal" produces the same response
    #       as "burden", the incentive channel doesn't matter — only the amount.
    #
    #   "vulnerability": proportional to CBAM cost normalised by gross output
    #       (c_r / Y_r).  Favours small open economies with high CBAM exposure
    #       relative to their size (SSA, India over China/RoW).
    #       Grounded in: GCF/UNFCCC NCQG (2024) Multidimensional Vulnerability
    #       Index (MVI) — supplements GNI per capita with structural exposure
    #       (geographic isolation, fiscal fragility, natural disaster risk).
    #       CEEW India CBAM report (2024): c_r/Y_r correctly identifies MSMEs
    #       in iron/steel as most exposed relative to economic size.  Limitation:
    #       ADB (2024) CGE modelling shows the rule fails for large emitters
    #       (China) because it diverts transfers away from the "scale effect"
    #       of Chinese industrial abatement — confirmed by our simulation.
    #
    #   "hybrid": effort × vulnerability weight, w_r = μ_r × (c_r / Y_r).
    #       Combines performance conditionality (effort) with equity targeting
    #       (vulnerability).  Proposed by Gemini literature synthesis (2026) as
    #       the mechanism most consistent with both REDD+ RBA literature and
    #       NCQG equity criteria.  Empirically: should give SSA (high c_r/Y_r)
    #       a large pool *conditional* on raising μ, and give China (low c_r/Y_r)
    #       an effort incentive without the full equal-split windfall.
    #       [LITERATURE NEEDED: peer-reviewed hybrid effort×vulnerability rule
    #       for CBAM specifically — emerging as of 2026; closest anchor is
    #       Böhringer et al. (2010) §5 combined OBA+intensity rebate analysis]
    #
    #   "damages" (Phase 2G, scheme G5): proportional to realized climate
    #       damage loss (1 − D_r(T)) · production_r, where D_r is the Nordhaus
    #       (2017) damage multiplier already computed each step.  Ex-post
    #       loss-and-damage targeting, in contrast to "vulnerability" which is
    #       ex-ante exposure targeting.
    #       Grounded in: UNFCCC Fund for Responding to Loss and Damage (FRLD,
    #       operationalised COP28 2023); Nordhaus (2017) DICE-2016R damage fn.
    transfer_allocation: str = eqx.field(static=True, default="burden")

    # ── Phase 2G, scheme G1: domestic carbon-price revenue pool ─────────────
    # Fraction of sponsors' *implied domestic carbon-price revenue* contributed
    # to the transfer pool each step.  0.0 (default) = inert (bit-identical to
    # prior behaviour; the G1 code path is not traced).
    #
    # Mechanism: in RICE, μ is a quantity instrument whose shadow carbon price
    # is the marginal abatement cost MAC_r(μ_r, t) = p_b·(1−δ_pb)^(t−1)·μ^(θ₂−1)
    # (self._mac, Nordhaus 2017 DICE-2016R eq. 9).  A region "running an ETS"
    # at that price collects revenue on residual covered emissions:
    #
    #   carbon_revenue_r [$T] = MAC_r(μ_r) [$ / tCO₂]
    #                           × σ_r·(1−μ_r)·production_r [GtCO₂] / 1000
    #
    # Units: xp_b is the backstop price in $/tCO₂ (550 in the default yamls),
    # so MAC at μ≈0.5, θ₂=2.6 ≈ $180/tCO₂ — inside the plausible SCC band
    # (IMF ICPF floors $25–75, Parry/Black/Roaf 2021; Rennert et al. 2022
    # SCC ≈ $185/tCO₂).  σ·production is in GtCO₂ (matches aux_m in
    # calc_global_carbon_mass), so /1000 converts $bn → $T, the output unit.
    #
    # Sponsors: state["club_membership"] when a club scenario provides it,
    # otherwise the EU alone.  The contribution is a REAL fiscal outlay —
    # it is subtracted from sponsor consumption after transfers are disbursed.
    #
    # Grounded in: Parry, Black & Roaf (2021) IMF Staff Climate Note — carbon
    # price floor with pooled/differentiated revenue; Cramton, MacKay,
    # Ockenfels & Stoft (2017) "Global Carbon Pricing" — price commitment as
    # the negotiable instrument; Chiroleu-Assouline & Fodha (2014) recycling.
    club_fiscal_share: float = eqx.field(static=True, default=0.0)

    # ── CBAM tariff mode ──────────────────────────────────────────────────────
    # Controls how the effective CBAM tariff rate is computed each step.
    #
    #   "flat" (default): scalar cbam_tariff_rate applied uniformly to all
    #       exporters.  Backward-compatible with all existing experiments.
    #       Calibration note: τ=0.80 (original) has no literature anchor.
    #       Literature-grounded range: τ ∈ {0.05, 0.10, 0.15, 0.25}, derived
    #       from Böhringer, Fischer & Rosendahl (2010) Table 2: effective ad-
    #       valorem equivalent of €65-100/tCO₂ EU ETS price on iron/steel
    #       (8-22%), cement (15-25%), and aluminium (10-18%).  Weighted median
    #       across CBAM sectors ≈ 0.15.  Comparable: Martin, de Preux & Wagner
    #       (2014) JIE §4 Table 3: 10-25% effective rate for UK CCL-covered
    #       sectors.  Recommended default for new experiments: 0.15.
    #
    #   "differential": per-region effective tariff τ_eff[r] =
    #       max(0, MAC_EU(μ_EU) − MAC_r(μ_r)) / MAC_EU(μ_EU)
    #       where MAC_r is the RICE marginal abatement cost of region r at its
    #       current mitigation rate.  Implements the actual CBAM mechanism
    #       (EU CBAM Reg. 2023/956 Art. 5–7): tariff is charged only on the
    #       carbon price differential between EU ETS and the exporter's
    #       implicit carbon price.  As exporter μ_r rises toward EU μ_EU,
    #       τ_eff → 0, restoring full EU market access.  This creates the
    #       self-incentivising mitigation channel that the "flat" mode lacks.
    #
    #       RICE MAC formula (Nordhaus 2017, DICE-2016R eq. 9):
    #         MAC_r(μ_r, t) = p_b_r · (1-δ_pb_r)^(t-1) · μ_r^(θ₂_r - 1)
    #       where all parameters are region-specific from xp_b, xdelta_pb,
    #       xtheta_2; and μ is the current mitigation rate from state.
    #       The MAC is dimensionless in RICE (fraction of Y per unit μ change
    #       per unit carbon intensity); normalised to [0,1] by EU's own MAC
    #       so τ_eff is always in [0, 1].
    #
    #       Canonical null test: when all regions have the same mitigation rate
    #       as EU, τ_eff[r] = 0 for all r → cbam_cost = 0.
    #
    #       Singularity guard: MAC is undefined at μ=0 when θ₂>1 (MACs → ∞).
    #       Clamp μ_safe = max(μ, mu_floor_differential) before computing MAC.
    cbam_tariff_mode: str = eqx.field(static=True, default="flat")

    # Floor mitigation rate for differential mode MAC computation.
    # Prevents divide-by-zero singularity when μ_r = 0 (MAC → ∞ for θ₂ > 1).
    # Default 0.01 corresponds to ≈1% abatement — consistent with Nordhaus
    # (2017) BAU scenario minimal mitigation (0-5% range in early periods).
    mu_floor_differential: float = eqx.field(static=True, default=0.01)

    # Transitional abatement cost (Grubb et al. 1995, DIAM model; reviewed in
    # Grubb, Wieners & Yang 2021, WIREs Climate Change 12:e698, Eq. 2).
    # Makes rapid changes in mitigation rate economically costly, so that
    # jumping from μ=0→80% in one RICE step incurs a large GDP penalty while
    # gradual ramp-ups are cheap.  Replaces action_window_size as the
    # smoothness-enforcement mechanism — policy can still express large Δμ in
    # response to CBAM observations, but pays an economic cost for doing so.
    #
    # Formulation (discrete RICE step, Δt = xDelta years):
    #   TC_{t,r} = transition_cost_coef × ((μ_{t,r} − μ_{t-1,r}) / Δt)²
    # TC is subtracted as a fraction of gross output, exactly like the
    # enduring abatement cost already applied inside calc_gross_outputs.
    #
    # Units: dimensionless fraction of GDP per unit (yr⁻¹)² of Δμ.
    # Calibration: Grubb et al. (1995) DIAM pliability p=0.5 implies the
    # transitional term equals the enduring term at the optimal μ path.
    # For RICE with xp_b≈550, xtheta_2≈2.8 at μ≈0.5, the enduring cost is
    # ~10–15% of GDP; matching that for a 5-yr step of 0.1/5=0.02 yr⁻¹ gives
    # transition_cost_coef ≈ 0.10/0.0004 ≈ 250 (very stiff).  A softer choice
    # of ≈10 penalises 0→50% jumps by ~1% GDP while leaving gradual ramps
    # essentially free.  Default 0.0 = disabled (backward-compatible).
    # Set action_window_size=0 when using this mechanism.
    transition_cost_coef: float = eqx.field(static=True, default=0.0)
    # When True, only penalise *increases* in μ (asymmetric TC). Downward
    # reversals are free.  Literature rationale: reversal costs are
    # stock-based (stranded capital), not flow-rate-based — see Ha-Duong
    # et al. (1997), Grubb et al. (2021 WIREs).
    transition_cost_asymmetric: bool = eqx.field(static=True, default=False)

    # Toggle for per-region damage coefficients.  When False (default), the base
    # Rice damage formula uses uniform xa_2 from the region yamls.  When True,
    # regional_damage_coeff (shape (num_regions,)) is used instead of xa_2.
    # Setting this True without supplying regional_damage_coeff raises at init.
    use_regional_damage_coeff: bool = eqx.field(static=True, default=False)

    # Per-region damage coefficient — replaces xa_2 (quadratic temperature sensitivity)
    # in the Nordhaus DICE/RICE damage formula.  Shape (num_regions,), units = °C^{-2}.
    # Only active when use_regional_damage_coeff=True.
    # [LITERATURE NEEDED: regional calibration source — Ricke et al. 2018
    #  "Country-level social cost of carbon" or Hansel et al. 2020]
    regional_damage_coeff: np.ndarray = eqx.field(static=True, default=None)

    # Populated in __post_init__ when mrio_trade=True
    dest_alloc_baseline: np.ndarray = eqx.field(static=True, default=None)
    total_export_frac: np.ndarray = eqx.field(static=True, default=None)
    emissions_intensity: np.ndarray = eqx.field(static=True, default=None)

    # ------------------------------------------------------------------ init

    def __post_init__(self) -> None:
        super().__post_init__()

        mrio_aggregated_dir = os.path.join(
            self.mrio_data_root, "mrio", "aggregated", f"eora_agg_{self.num_regions}"
        )
        country_class_csv = os.path.join(
            self.mrio_data_root, f"CountryClass_{self.num_regions}.csv"
        )

        if not os.path.isdir(mrio_aggregated_dir):
            return  # data not present — allow lightweight construction in tests

        # --- Phase 1B: sector output shares ---
        shares, sector_names, rice_to_mrio = load_sector_shares(
            mrio_aggregated_dir=mrio_aggregated_dir,
            num_regions=self.num_regions,
            country_class_csv=country_class_csv,
        )

        # --- Phase 2A: bilateral trade data (load at full 26-sector granularity) ---
        dest_alloc: np.ndarray | None = None
        total_export_frac: np.ndarray | None = None
        intensity: np.ndarray | None = None
        if self.mrio_trade:
            dest_alloc, total_export_frac = load_bilateral_trade_shares(
                mrio_aggregated_dir=mrio_aggregated_dir,
                rice_to_mrio=list(rice_to_mrio),
            )
            intensity = load_emissions_intensity(
                mrio_aggregated_dir=mrio_aggregated_dir,
                rice_to_mrio=list(rice_to_mrio),
            )
            # Normalise to target mean so CBAM signal is non-negligible while
            # preserving cross-sector heterogeneity (Approach A).
            intensity_mean = float(intensity.mean())
            if intensity_mean > 0:
                intensity = intensity / intensity_mean * self.cbam_intensity_target_mean

        # --- Sector aggregation (if granularity != "full") ---
        if self.sector_granularity != "full":
            groups = _build_sector_groups(list(sector_names), self.sector_granularity)
            new_names, shares, new_tef, new_dab, new_int = _aggregate_sector_arrays(
                groups=groups,
                shares=shares,
                total_export_frac=(
                    total_export_frac
                    if total_export_frac is not None
                    else np.zeros((self.num_regions, len(sector_names)), dtype=np.float32)
                ),
                dest_alloc_baseline=dest_alloc,
                emissions_intensity=intensity,
            )
            sector_names = new_names
            if self.mrio_trade:
                total_export_frac = new_tef
                dest_alloc = new_dab
                intensity = new_int

        object.__setattr__(self, "sector_output_shares", shares)
        object.__setattr__(self, "sector_names", tuple(sector_names))
        object.__setattr__(self, "mrio_region_labels", tuple(rice_to_mrio))
        object.__setattr__(self, "num_sectors", len(sector_names))

        if self.mrio_trade:
            object.__setattr__(self, "dest_alloc_baseline", dest_alloc)
            object.__setattr__(self, "total_export_frac", total_export_frac)
            object.__setattr__(self, "emissions_intensity", intensity)

        # Validate regional damage coefficient configuration
        if self.use_regional_damage_coeff:
            if self.regional_damage_coeff is None:
                raise ValueError(
                    "use_regional_damage_coeff=True but regional_damage_coeff is None. "
                    "Supply a (num_regions,) array of per-region xa_2 coefficients."
                )
            coeff = np.asarray(self.regional_damage_coeff)
            if coeff.shape != (self.num_regions,):
                raise ValueError(
                    f"regional_damage_coeff must have shape ({self.num_regions},), "
                    f"got {coeff.shape}."
                )

    # ------------------------------------------------------------------ state

    def _get_initial_state(self, key: chex.PRNGKey) -> dict:
        state = super()._get_initial_state(key)
        if self.num_sectors > 0:
            state["production_by_sector"] = jnp.zeros(
                (self.num_regions, self.num_sectors), dtype=jnp.float32
            )
        if self.mrio_trade:
            state["trade_flows"] = jnp.zeros(
                (self.num_regions, self.num_regions, self.num_sectors),
                dtype=jnp.float32,
            )
            state["cbam_revenue"] = jnp.zeros(self.num_regions, dtype=jnp.float32)
            state["cbam_cost_all_regions"] = jnp.zeros(
                self.num_regions, dtype=jnp.float32
            )
            # Lagrange multiplier for additive_cbam reward mode (RCPO).
            # Lives in state so the training loop can mutate it without
            # reconstructing the (frozen) equinox environment module.
            # Initialised to cbam_lambda_init (default 0.0); positive values
            # implement a fixed calibrated penalty that persists across episode
            # resets — preventing the λ-zeroing bug in RCPO on small EU-share
            # setups where per-episode resets prevent λ accumulation.
            state["cbam_lambda"] = jnp.float32(self.cbam_lambda_init)
            # Phase 2B: transfer received by each region this step.
            state["transfer_received"] = jnp.zeros(self.num_regions, dtype=jnp.float32)
            # Phase 2G (G1): per-region carbon-revenue contribution this step.
            # Key only exists when the G1 channel is active, so the base state
            # pytree is unchanged at club_fiscal_share=0 (canonical null).
            if self.club_fiscal_share > 0.0:
                state["carbon_revenue_contrib"] = jnp.zeros(
                    self.num_regions, dtype=jnp.float32
                )
            # Current destination-allocation logit anchor (NR, NS, NR).
            # Initialised to the 2016 MRIO baseline; updated each step when
            # dest_alloc_persistence > 0.
            state["dest_alloc_current"] = jnp.array(
                self.dest_alloc_baseline, dtype=jnp.float32
            ) if self.dest_alloc_baseline is not None else jnp.zeros(
                (self.num_regions, self.num_sectors, self.num_regions), dtype=jnp.float32
            )
        # Store per-episode CBAM tariff rate in state.  When cbam_randomize
        # is on, sample uniformly from the configured set; otherwise use the
        # static value so existing behaviour is preserved.
        if self.cbam_randomize:
            rates = jnp.array(self.cbam_tariff_rates)
            idx = jax.random.randint(key, (), 0, len(self.cbam_tariff_rates))
            state["cbam_tariff_rate"] = rates[idx]
        else:
            state["cbam_tariff_rate"] = jnp.float32(self.cbam_tariff_rate)
        return state

    # ------------------------------------------------------------------ observations

    def generate_observation(self, state: dict[str, Any]) -> dict[str, Any]:
        """Trade-focused observation when ``mrio_trade=True``.

        Replaces the parent's climate-heavy obs with a compact set of
        features that are directly relevant to the export-reallocation
        decision:

        Per agent (private):
          - activity_timestep          (1,)
          - gross_output               (1,)   own Y
          - utility                    (1,)   own welfare signal
          - trade_flows[agent]         (NR, NS)  own outgoing flows
          - dest_alloc_current[agent]  (NS, NR)  current allocation anchor

        Shared (public):
          - cbam_revenue               (NR,)  who pays how much CBAM

        Falls back to parent obs when mrio_trade is off.
        """
        if not self.mrio_trade:
            return super().generate_observation(state)

        obs = {}
        for agent_id in range(self.num_regions):
            obs[i_to_agent_str(agent_id)] = {
                "activity_timestep": state["activity_timestep"],
                "gross_output": state["gross_output_all_regions"][agent_id],
                "utility": state["utility_all_regions"][agent_id],
                "trade_flows": state["trade_flows"][agent_id],           # (NR, NS)
                "dest_alloc": state["dest_alloc_current"][agent_id],     # (NS, NR)
                "cbam_revenue": state["cbam_revenue"],                   # (NR,)
                "cbam_tariff_rate": state["cbam_tariff_rate"],            # scalar
                "cbam_cost": state["cbam_cost_all_regions"][agent_id],    # scalar — own CBAM cost
                "cbam_lambda": state["cbam_lambda"],                     # scalar — current Lagrange multiplier
                "revenue_share": jnp.float32(self.revenue_share),         # scalar — fraction redistributed
                "transfer_received": state["transfer_received"][agent_id], # scalar — transfer received this step
            }
        return obs

    # ------------------------------------------------------------------ rewards (RCPO override)

    def generate_rewards(
        self, new_state: dict, old_state: dict
    ) -> dict[str, float]:
        """Reward with optional additive CBAM penalty (RCPO).

        reward_mode="welfloss" (default):
            Delegates to parent: r_t = Δ(U × welfloss).

        reward_mode="additive_cbam":
            r_t = ΔU_t − λ · CBAM_cost_t
            where CBAM_cost is the raw export-weighted tariff penalty
            (not divided by Y_r) and λ is a Lagrange multiplier stored
            in state["cbam_lambda"], updated by the training loop.

        Reference: Tessler et al. (2019), "Reward Constrained Policy
        Optimization", ICLR 2019, §4.2 Eq. 10.
        """
        if self.reward_mode != "additive_cbam":
            return super().generate_rewards(new_state, old_state)

        # ΔU (pure utility change, no welfloss)
        reward = new_state["utility_all_regions"]
        if self.diff_reward_mode:
            reward = reward - old_state["utility_all_regions"]

        # Subtract λ · CBAM_cost
        lam = new_state["cbam_lambda"]
        cbam_cost = new_state["cbam_cost_all_regions"]  # (NR,)
        reward = reward - lam * cbam_cost

        return {i_to_agent_str(i): reward[i] for i in range(self.num_regions)}

    # ------------------------------------------------------------------ action space / masks (Phase 2A only)

    @property
    def action_space(self) -> dict:
        if not self.mrio_trade:
            return super().action_space

        N = self.num_regions
        D = self.num_discrete_action_levels
        NS = self.num_sectors
        # Logit-adjustment vector over (sector × destination) pairs.
        # Action midpoint (D//2) → δ=0 → MRIO baseline flows.
        actions: dict = {"export_reallocation": MultiDiscrete([D] * (NS * N))}
        if not self.fixed_savings_rate:
            actions["savings_rate"] = Discrete(D)
        if not self.no_mitigation:
            actions["mitigation_rate"] = Discrete(D)
        return {i_to_agent_str(i): actions for i in range(N)}

    def generate_action_masks(self, state: dict) -> dict:
        if not self.mrio_trade:
            return super().generate_action_masks(state)

        D = self.num_discrete_action_levels
        NS = self.num_sectors
        N = self.num_regions

        mask = {}
        for agent_id in range(N):
            astr = i_to_agent_str(agent_id)
            agent_mask: dict = {"export_reallocation": np.ones((NS * N, D), dtype=np.float32)}
            if not self.fixed_savings_rate:
                agent_mask["savings_rate"] = np.ones(D, dtype=np.float32)
            if not self.no_mitigation:
                agent_mask["mitigation_rate"] = np.ones(D, dtype=np.float32)
            mask[astr] = agent_mask

        # Apply minimum mitigation rate masking (same logic as Rice)
        if not self.no_mitigation:
            min_mit = state["minimum_mitigation_rate_all_regions"]
            for agent_id in range(N):
                min_rate = min_mit[agent_id] * D
                mask[i_to_agent_str(agent_id)]["mitigation_rate"] = (
                    jnp.arange(D) >= min_rate
                )

        # Apply action windows to savings_rate and mitigation_rate only.
        # Regions must change these actions gradually (±action_window_size levels
        # per timestep); export_reallocation is intentionally excluded.
        if self.action_window_size > 0:

            def create_windowed_mask(prev_action_level):
                return jnp.abs(jnp.arange(D) - prev_action_level) <= self.action_window_size

            if not self.fixed_savings_rate:
                prev_savings_actions = jnp.round(
                    state["savings_all_regions"] * D
                )
            if not self.no_mitigation:
                prev_mitigation_actions = jnp.round(
                    state["mitigation_rates_all_regions"] * D
                )

            for agent_id in range(N):
                astr = i_to_agent_str(agent_id)

                if not self.fixed_savings_rate:
                    _savings_mask = create_windowed_mask(prev_savings_actions[agent_id])
                    mask[astr]["savings_rate"] = mask[astr]["savings_rate"] * _savings_mask

                if not self.no_mitigation:
                    _mitigation_mask = create_windowed_mask(prev_mitigation_actions[agent_id])
                    agent_mitigation_mask = mask[astr]["mitigation_rate"] * _mitigation_mask
                    is_action_available = jnp.any(agent_mitigation_mask)
                    # If the MMR floor is above the reachable window (negotiation
                    # is off so this never fires, but kept for correctness), allow
                    # the agent to step upward toward the floor within the window.
                    move_to_minimum_within_window = (
                        prev_mitigation_actions[agent_id] < jnp.arange(D)
                    ) * _mitigation_mask
                    mask[astr]["mitigation_rate"] = jax.lax.select(
                        is_action_available,
                        agent_mitigation_mask,
                        move_to_minimum_within_window,
                    )

        return mask

    # ------------------------------------------------------------------ Phase 2A core

    def _compute_trade_flows(
        self,
        production_by_sector: chex.Array,
        export_reallocation: chex.Array,
        prev_dest_alloc: chex.Array,
        timestep: chex.Array,
    ) -> tuple[chex.Array, chex.Array]:
        """
        Compute bilateral sector-level trade flows.

        Parameters
        ----------
        production_by_sector : (NR, NS)
        export_reallocation : (NR, NS*NR)  values in [0, 1] after process_actions
        prev_dest_alloc : (NR, NS, NR)  previous period's realised allocation
            (used only when dest_alloc_persistence > 0)
        timestep : scalar  current activity_timestep (1-based after increment)

        Returns
        -------
        trade_flows : (NR, NR, NS)  [from_r, to_r, sector]
        dest_alloc  : (NR, NS, NR)  realised destination shares this period
        """
        # Remap discrete [0,1] actions to logit adjustments [-delta_max, +delta_max].
        delta = (export_reallocation * 2.0 - 1.0) * self.delta_max
        delta = delta.reshape(self.num_regions, self.num_sectors, self.num_regions)

        # AR(1) logit anchor: blend 2016 baseline with previous realised allocation.
        #   anchor = (1-ρ)·baseline + ρ·prev_alloc   (in probability space)
        # then take log for the logit.  This implements trade-flow persistence
        # (Roberts & Tybout 1997; Eaton & Kortum 2002).
        rho = self.dest_alloc_persistence
        dest_baseline = jnp.array(self.dest_alloc_baseline)  # (NR, NS, NR)
        decay = self.dest_alloc_baseline_decay
        if decay > 0.0:
            # Decaying baseline influence: weight = (1-ρ)^(decay·t)
            # At t=1 with decay=1.0 this equals the constant formula;
            # for t>1 the baseline contribution shrinks exponentially.
            w_t = jnp.power(jnp.maximum(1.0 - rho, 1e-10), decay * timestep)
            anchor = w_t * dest_baseline + (1.0 - w_t) * prev_dest_alloc
        else:
            anchor = (1.0 - rho) * dest_baseline + rho * prev_dest_alloc  # (NR, NS, NR)

        # Mask self-destination via very negative logit
        self_mask = jnp.eye(self.num_regions)[:, jnp.newaxis, :]  # (NR, 1, NR)
        log_anchor = jnp.where(
            self_mask > 0,
            -1e9,
            jnp.log(anchor + 1e-10),
        )
        adjusted = log_anchor + delta  # (NR, NS, NR)
        dest_alloc = jax.nn.softmax(adjusted, axis=2)  # (NR, NS, NR)

        # Scale by fixed baseline export fraction
        total_export_frac = jnp.array(self.total_export_frac)  # (NR, NS)
        export_volume = production_by_sector * total_export_frac  # (NR, NS)

        trade_flows_rsd = export_volume[:, :, jnp.newaxis] * dest_alloc  # (NR, NS, NR)
        trade_flows = trade_flows_rsd.transpose(0, 2, 1)  # (NR, NR, NS) [from, to, s]
        return trade_flows, dest_alloc

    def _mac(self, mitigation_rates: chex.Array, t: chex.Array) -> chex.Array:
        """RICE backstop marginal abatement cost (Nordhaus 2017 DICE-2016R eq. 9):

            MAC_r(μ, t) = p_b_r · (1-δ_pb_r)^(t-1) · μ^(θ₂_r - 1)

        All parameters are region-specific; MAC is dimensionless in RICE.  μ is
        clamped at ``mu_floor_differential`` to avoid the singularity at μ→0
        (θ₂ > 1).  Returns a per-region array shaped like ``mitigation_rates``.
        Factored out of ``_compute_cbam`` so coalition scenarios (clubs) can
        reuse the identical MAC curve when computing club-reference tariffs.
        """
        p_b      = jnp.array(self.region_params.xp_b, dtype=jnp.float32)        # (NR,)
        delta_pb = jnp.array(self.region_params.xdelta_pb, dtype=jnp.float32)  # (NR,)
        theta2   = jnp.array(self.region_params.xtheta_2, dtype=jnp.float32)    # (NR,)
        decay    = jnp.power(jnp.maximum(1.0 - delta_pb, 0.0), t - 1.0)        # (NR,)
        mu_safe  = jnp.maximum(mitigation_rates, self.mu_floor_differential)    # (NR,)
        return p_b * decay * jnp.power(mu_safe, theta2 - 1.0)                  # (NR,)

    def _postprocess_cbam(
        self,
        state: dict,
        trade_flows: chex.Array,
        gross_imports_mrio: chex.Array,
        mitigation_rates: chex.Array | None,
        cbam_tariff_matrix: chex.Array,
        cbam_revenue: chex.Array,
        cbam_cost_raw: chex.Array,
    ) -> tuple[chex.Array, chex.Array, chex.Array]:
        """Hook for coalition/club scenarios to recompute CBAM quantities from
        membership information carried in ``state`` (e.g. ``club_membership``).

        Default implementation is the identity: the single-EU CBAM computed by
        :meth:`_compute_cbam` is returned unchanged.  This keeps the base
        ``RiceMRIO`` behaviour bit-identical (canonical null condition) while
        letting subclasses in ``mrio/scenarios.py`` route CBAM collection through a
        negotiated club mask without re-implementing the whole step pipeline.
        """
        return cbam_tariff_matrix, cbam_revenue, cbam_cost_raw

    def _compute_cbam(
        self,
        trade_flows: chex.Array,
        gross_imports_mrio: chex.Array,
        cbam_tariff_rate: chex.Array | None = None,
        mitigation_rates: chex.Array | None = None,
        activity_timestep: chex.Array | None = None,
    ) -> tuple[chex.Array, chex.Array, chex.Array]:
        """
        Compute CBAM-related quantities.

        Parameters
        ----------
        mitigation_rates : (NR,) optional
            Current-step mitigation rates from state["mitigation_rates_all_regions"].
            When provided, the effective embedded carbon intensity is scaled by
            (1 - μ_r), so mitigation reduces CBAM burden proportionally across
            all sectors of a region.  This follows EU CBAM Regulation 2023/956
            Art. 7: tariff is charged on *actual* embedded emissions, not on a
            frozen intensity baseline.
            When None (default), the static 2016 EORA intensity is used —
            backward-compatible with all existing experiments.
        activity_timestep : scalar, optional
            Required for cbam_tariff_mode="differential" to compute time-
            varying MAC via the RICE backstop price decay factor.

        Returns
        -------
        cbam_tariff_matrix : (NR, NR)
            Effective tariff rate per (importer, exporter) pair;
            non-zero only in EU row.
        cbam_revenue : (NR,)
            Revenue collected by EU from each exporter's goods.
        cbam_cost : (NR,)
            Raw CBAM cost borne by each exporting region.
        """
        # What each region r exports to EU, by sector
        eu_exports_by_sector = trade_flows[:, self.eu_region_idx, :]  # (NR, NS)

        # ── Tariff rate (scalar "flat" or per-region (NR,) "differential") ──
        if self.cbam_tariff_mode == "differential" and mitigation_rates is not None:
            # Per-region effective tariff rate: τ_eff[r] = max(0, MAC_EU - MAC_r) / MAC_EU
            # RICE MAC formula (Nordhaus 2017 DICE-2016R eq. 9):
            #   MAC_r(μ, t) = p_b_r · (1-δ_pb_r)^(t-1) · μ^(θ₂_r - 1)
            # All parameters are region-specific; MAC is dimensionless in RICE.
            # Normalised by EU's own MAC so τ_eff is always in [0, 1].
            # MAC curve factored into self._mac (clamps μ at mu_floor_differential).
            t = activity_timestep if activity_timestep is not None else 1.0
            mac     = self._mac(mitigation_rates, t)                              # (NR,)
            mac_eu  = mac[self.eu_region_idx]                                       # scalar
            # τ_eff[r] = (MAC_EU - MAC_r) / MAC_EU, clamped to [0, 1]
            # EU's own rate is 0 by construction (MAC_EU - MAC_EU = 0)
            safe_eu = jnp.maximum(mac_eu, 1e-8)
            rate_per_region = jnp.clip((mac_eu - mac) / safe_eu, 0.0, 1.0)        # (NR,)
            rate_per_region = rate_per_region.at[self.eu_region_idx].set(0.0)
            # When cbam_randomize is active, cbam_tariff_rate from state acts as a
            # binary gate (0.0 = CBAM off, 1.0 = full differential).  Without
            # randomize the gate is always 1 (backward-compatible).
            scale = (
                jnp.clip(cbam_tariff_rate, 0.0, 1.0)
                if (self.cbam_randomize and cbam_tariff_rate is not None)
                else 1.0
            )
            # Broadcast to (NR, NS) for the cost calculation below
            rate = rate_per_region[:, None] * scale                                 # (NR, 1)
        else:
            # "flat" mode: scalar rate (backward-compatible)
            # Use state-based rate when provided, else fall back to static field
            flat = cbam_tariff_rate if cbam_tariff_rate is not None else self.cbam_tariff_rate
            rate = flat  # scalar — broadcasts to (NR, NS) naturally

        # Effective embedded carbon intensity per (region, sector).
        # Base: static 2016 EORA σ_{r,s} captures cross-sector heterogeneity.
        # Dynamic: scale by (1-μ_r) so that mitigation reduces CBAM burden.
        # Uniform μ across sectors is the correct Phase 2A/2B assumption —
        # sector-specific abatement requires sector-specific capital (Phase 2C).
        # Reference: EU CBAM Reg. 2023/956 Art. 7 — tariff on actual emissions.
        effective_intensity = jnp.array(self.emissions_intensity)  # (NR, NS)
        if mitigation_rates is not None and self.cbam_tariff_mode != "differential":
            # In differential mode, μ enters via MAC; don't double-count via intensity
            abatement_factor = jnp.clip(1.0 - mitigation_rates, 0.0, 1.0)  # (NR,)
            effective_intensity = effective_intensity * abatement_factor[:, None]

        # CBAM cost imposed on exporter r
        cbam_cost = (
            eu_exports_by_sector
            * effective_intensity
            * rate
        ).sum(axis=1)  # (NR,)

        # Effective tariff rate per exporter: cbam_cost[r] / gross_imports[EU, r]
        eu_gross = gross_imports_mrio[self.eu_region_idx] + 1e-8  # (NR,)
        effective_rate = jnp.clip(cbam_cost / eu_gross, 0.0, 1.0)  # (NR,)

        cbam_tariff_matrix = jnp.zeros((self.num_regions, self.num_regions))
        cbam_tariff_matrix = cbam_tariff_matrix.at[self.eu_region_idx].set(
            effective_rate
        )

        cbam_revenue = jnp.zeros(self.num_regions).at[self.eu_region_idx].set(
            cbam_cost.sum()
        )

        return cbam_tariff_matrix, cbam_revenue, cbam_cost

    # ------------------------------------------------------------------ damages

    def calc_damages(self, state: dict) -> chex.Array:
        """Per-region damage multiplier.

        When ``regional_damage_coeff`` is None (default), delegates to the base
        Rice implementation which reads all coefficients from ``region_params``
        (yaml values, uniform across regions).

        When ``regional_damage_coeff`` is supplied (shape ``(num_regions,)``),
        it substitutes ``xa_2`` / ``xa_updated`` in the damage formula so that
        each region has its own calibrated temperature sensitivity:

        - "base"    : damages = 1 / (1 + xa_1*T + coeff*T^xa_3)
        - "updated" : damages = 1 - (coeff * T^2) / 100
        """
        if not self.use_regional_damage_coeff:
            return super().calc_damages(state)

        T = state["global_temperature"][0]  # scalar — global mean surface temp
        coeff = jnp.array(self.regional_damage_coeff)  # (num_regions,)

        if self.dmg_function == "base":
            damages = 1.0 / (
                1.0
                + self.region_params.xa_1 * T
                + coeff * jnp.power(T, self.region_params.xa_3)
            )
        elif self.dmg_function == "updated":
            damages = 1.0 - (coeff * (T**2)) / 100.0
        else:
            raise ValueError(f"Unknown damage function: {self.dmg_function}")

        return damages

    # ------------------------------------------------------------------ step

    def step_climate_and_economy(
        self, state: dict[str, Any], actions: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Phase 1B: passes through to parent + stores production_by_sector.
        Phase 2A: replaces trade with MRIO flows; applies CBAM welfare penalty.
        """
        if not self.mrio_trade:
            # ---- Phase 1B (unchanged behaviour) ----
            state = super().step_climate_and_economy(state, actions)
            if self.sector_output_shares is not None:
                Y = state["production_all_regions"]
                shares = jnp.array(self.sector_output_shares)
                state = state.copy()
                state["production_by_sector"] = shares * Y[:, jnp.newaxis]
            return state

        # ---- Phase 2A ----
        # 1. Extract MRIO action; inject zeroed legacy trade for parent compatibility.
        # Capture previous-step mitigation BEFORE super() updates state so we can
        # compute Δμ for the transitional cost term (Grubb et al. 1995, Eq. 2).
        prev_mitigation = state["mitigation_rates_all_regions"]  # (NR,) μ_{t-1}
        export_reallocation = actions["export_reallocation"]  # (NR, NS*NR) in [0,1]
        parent_actions = dict(actions)
        parent_actions["export_limit"] = jnp.zeros(self.num_regions)
        parent_actions["import_bid"] = jnp.zeros(
            (self.num_regions, self.num_regions)
        )
        parent_actions["import_tariff"] = jnp.zeros(
            (self.num_regions, self.num_regions)
        )
        # Inject hardcoded values for actions removed from the action space.
        if self.fixed_savings_rate:
            parent_actions["savings_rate"] = jnp.full(self.num_regions, 0.2)
        if self.no_mitigation:
            parent_actions["mitigation_rate"] = jnp.zeros(self.num_regions)

        # Prescribed EU pathway: fix EU's mitigation to schedule value.
        # activity_timestep is 0-based here (parent increments inside super()).
        if self.eu_mitigation_schedule is not None:
            schedule = jnp.array(self.eu_mitigation_schedule, dtype=jnp.float32)
            t_idx = jnp.clip(
                jnp.int32(state["activity_timestep"]), 0, schedule.shape[0] - 1
            )
            parent_actions["mitigation_rate"] = (
                parent_actions["mitigation_rate"]
                .at[self.eu_region_idx].set(schedule[t_idx])
            )

        # 2. Run parent with zeroed trade → correct climate/production/investment;
        #    consumption/utilities will be re-computed below.
        state = super().step_climate_and_economy(state, parent_actions)

        # Zero out abatement costs if requested (Phase 2B motivating experiment).
        # The parent already deducted abatement_cost from gross_output inside
        # calc_gross_outputs, so we compensate by scaling gross_output back up.
        # Specifically: gross_output = damages * (1 - abatement_cost) * production
        # → with abatement_cost=0: gross_output = damages * production.
        if self.zero_abatement_cost:
            abatement_cost = state["abatement_cost_all_regions"]  # (NR,)
            denom = jnp.maximum(1.0 - abatement_cost, 1e-8)
            # Reverse the (1 - abatement_cost) factor the parent applied to both
            # gross_output and investment (investment = savings_rate * gross_output,
            # so it was also computed from the penalised output).
            state = state.copy()
            state["gross_output_all_regions"]  = state["gross_output_all_regions"] / denom
            state["investment_all_regions"]    = state["investment_all_regions"] / denom
            state["abatement_cost_all_regions"] = jnp.zeros_like(abatement_cost)

        # Transitional abatement cost (Grubb et al. 1995 DIAM model, Eq. 2;
        # reviewed in Grubb, Wieners & Yang 2021, WIREs Climate Change 12:e698).
        # TC_{t,r} = c_B × ((μ_t − μ_{t-1}) / Δt)²  subtracted as GDP fraction.
        # Economically penalises rapid μ changes; replaces mechanical AW block
        # (set action_window_size=0 when using transition_cost_coef > 0).
        if self.transition_cost_coef > 0.0:
            curr_mitigation = state["mitigation_rates_all_regions"]  # (NR,) μ_t
            dt = float(self.region_params.xDelta)                    # step length, yr
            delta_mu = curr_mitigation - prev_mitigation             # (NR,)
            # Asymmetric: only penalise increases (Ha-Duong et al. 1997).
            if self.transition_cost_asymmetric:
                delta_mu = jnp.maximum(delta_mu, 0.0)
            delta_mu_per_yr = delta_mu / dt                          # (NR,) yr⁻¹
            tc_frac = self.transition_cost_coef * delta_mu_per_yr ** 2  # (NR,)
            scale = jnp.clip(1.0 - tc_frac, 0.0, 1.0)               # (NR,)
            state = state.copy()
            state["gross_output_all_regions"] = (
                state["gross_output_all_regions"] * scale
            )
            state["investment_all_regions"] = (
                state["investment_all_regions"] * scale
            )
            # Accumulate into abatement_cost for bookkeeping (enduring + transitional).
            state["abatement_cost_all_regions"] = jnp.clip(
                state["abatement_cost_all_regions"] + tc_frac, 0.0, 1.0
            )

        # 3. Disaggregate production into sectors
        Y = state["production_all_regions"]  # (NR,)
        shares = jnp.array(self.sector_output_shares)
        production_by_sector = shares * Y[:, jnp.newaxis]  # (NR, NS)

        # 4. Compute MRIO-based bilateral trade flows (AR(1) adaptive baseline)
        prev_dest_alloc = state["dest_alloc_current"]  # (NR, NS, NR)
        trade_flows, dest_alloc_new = self._compute_trade_flows(
            production_by_sector, export_reallocation, prev_dest_alloc,
            state["activity_timestep"],
        )
        # gross_imports_mrio[to_r, from_r] = sum_s trade_flows[from_r, to_r, s]
        gross_imports_mrio = trade_flows.sum(axis=2).T  # (NR, NR) [to, from]

        # 5. Compute CBAM: effective tariff matrix + revenue + raw cost.
        # Pass current mitigation rates so that μ > 0 reduces embedded emissions
        # and therefore the CBAM burden (EU CBAM Reg. 2023/956 Art. 7).
        # mitigation_rates_all_regions was updated by the parent step above.
        active_rate = state["cbam_tariff_rate"]
        mit_rates = (
            None if self.no_mitigation
            else state["mitigation_rates_all_regions"]
        )
        cbam_tariff_matrix, cbam_revenue, cbam_cost_raw = self._compute_cbam(
            trade_flows, gross_imports_mrio,
            cbam_tariff_rate=active_rate,
            mitigation_rates=mit_rates,
            activity_timestep=state["activity_timestep"],
        )
        # Coalition hook: club scenarios recompute CBAM from membership in state.
        # Default (base RiceMRIO) returns the single-EU CBAM unchanged.
        cbam_tariff_matrix, cbam_revenue, cbam_cost_raw = self._postprocess_cbam(
            state, trade_flows, gross_imports_mrio, mit_rates,
            cbam_tariff_matrix, cbam_revenue, cbam_cost_raw,
        )

        # 6. Recompute consumptions with MRIO gross imports (no tariff on quantity)
        gross_outputs = state["gross_output_all_regions"]
        investments = state["investment_all_regions"]
        consumptions = self.calc_consumptions(
            gross_outputs, investments, gross_imports_mrio, gross_imports_mrio
        )

        # 6b. Phase 2B: revenue transfer to exporters.
        # Redistribute `revenue_share` fraction of the total CBAM pool back to
        # exporters.  EU is the collector and does not self-transfer.
        # Allocation rule is controlled by self.transfer_allocation.
        pool = cbam_cost_raw.sum()  # scalar — total revenue collected by EU
        # External finance top-up: amplify the transfer pool without changing
        # the CBAM cost accounting.  At default multiplier=1.0 this is a no-op.
        effective_pool = pool * self.transfer_pool_multiplier

        # ── Club awareness (Phase 2M/2G member-exclusion patch) ────────────
        # Club scenarios carry a membership mask in state; base RiceMRIO does
        # not, so these branches are statically absent there (bit-identical).
        club_membership = state.get("club_membership", None)
        nonmember_f = (
            1.0 - club_membership.astype(jnp.float32)
            if club_membership is not None
            else None
        )
        # Phase 2M (M1): a mediator may set the recycled fraction per cycle via
        # state["club_revenue_share"]; otherwise the static field applies.
        revenue_share = state.get(
            "club_revenue_share", jnp.float32(self.revenue_share)
        )

        # ── Phase 2G, scheme G1: domestic carbon-price revenue pool ────────
        # See club_fiscal_share field docstring for mechanism, units, and
        # literature.  Sponsors = club members when a club scenario provides
        # a membership mask, else the EU alone.
        carbon_contrib = None
        if self.club_fiscal_share > 0.0:
            mu_g1 = state["mitigation_rates_all_regions"]                # (NR,)
            mac_g1 = self._mac(mu_g1, state["activity_timestep"])        # $/tCO2
            residual_emissions = (
                state["intensity_all_regions"]
                * (1.0 - mu_g1)
                * state["production_all_regions"]
            )                                                            # GtCO2
            carbon_revenue = mac_g1 * residual_emissions / 1000.0        # $T
            sponsor_f = (
                club_membership.astype(jnp.float32)
                if club_membership is not None
                else jnp.zeros(self.num_regions).at[self.eu_region_idx].set(1.0)
            )
            carbon_contrib = self.club_fiscal_share * carbon_revenue * sponsor_f
            effective_pool = effective_pool + carbon_contrib.sum()

        # ── Allocation rule ────────────────────────────────────────────────
        if self.transfer_allocation == "effort":
            # Proportional to current mitigation rate μ_r.
            # Directly rewards abatement effort; breaks dirty-equilibrium trap
            # for large low-μ exporters.  EU share zeroed after normalisation.
            mu = state["mitigation_rates_all_regions"]                 # (NR,)
            mu_ex = mu.at[self.eu_region_idx].set(0.0)
            burden_share = mu_ex / (mu_ex.sum() + 1e-8)
        elif self.transfer_allocation == "equal":
            # Uniform split across all non-EU exporters.
            # Pure income effect; decouples transfer amount from behaviour.
            mask = jnp.ones(self.num_regions).at[self.eu_region_idx].set(0.0)
            burden_share = mask / (mask.sum() + 1e-8)
        elif self.transfer_allocation == "vulnerability":
            # Proportional to CBAM cost / gross output (c_r / Y_r).
            # Favours small open economies with high CBAM exposure relative
            # to their economic size (SSA, India over China).
            # Grounded in GCF/NCQG MVI criteria (UNFCCC 2024).
            vul = cbam_cost_raw / (gross_outputs + 1e-8)               # (NR,)
            vul = vul.at[self.eu_region_idx].set(0.0)
            burden_share = vul / (vul.sum() + 1e-8)
        elif self.transfer_allocation == "hybrid":
            # w_r = μ_r × (c_r / Y_r) — effort × vulnerability.
            # Performance-conditional (effort) combined with equity targeting
            # (vulnerability/exposure).  Proposed in Gemini literature synthesis
            # (2026); closest anchor is Böhringer et al. (2010) §5 combined
            # OBA+intensity rebate.  EU share zeroed after normalisation.
            mu  = state["mitigation_rates_all_regions"]                # (NR,)
            vul = cbam_cost_raw / (gross_outputs + 1e-8)               # (NR,)
            w   = mu * vul
            w   = w.at[self.eu_region_idx].set(0.0)
            burden_share = w / (w.sum() + 1e-8)
        elif self.transfer_allocation == "damages":
            # Phase 2G (G5): proportional to realized climate damage loss
            # (1 − D_r)·production_r, where D_r is the damage multiplier the
            # parent step already computed (Nordhaus 2017 DICE-2016R damage fn;
            # state["damages_all_regions"] is the retained fraction D).
            # Ex-post loss-and-damage targeting — UNFCCC FRLD (COP28 2023).
            dmg_loss = (
                1.0 - state["damages_all_regions"]
            ) * state["production_all_regions"]                        # (NR,) $T
            dmg_loss = dmg_loss.at[self.eu_region_idx].set(0.0)
            burden_share = dmg_loss / (dmg_loss.sum() + 1e-8)
        else:
            # "burden" (default): proportional to raw CBAM cost c_r.
            # Böhringer, Fischer & Rosendahl (2010) §4: mimics OBA for foreign
            # producers, offsetting trade barrier but risking moral hazard.
            burden_share = cbam_cost_raw / (pool + 1e-8)               # (NR,)

        # Member-exclusion patch (Phase 2M/2G): in club scenarios the whole
        # club collects — all members are sponsors, none are recipients.
        if nonmember_f is not None:
            burden_share = burden_share * nonmember_f
            burden_share = burden_share / (burden_share.sum() + 1e-8)

        transfer_received = revenue_share * effective_pool * burden_share   # (NR,)
        transfer_received = transfer_received.at[self.eu_region_idx].set(0.0)
        if nonmember_f is not None:
            transfer_received = transfer_received * nonmember_f

        if self.transfer_mode == "abatement":
            # Mode B — earmarked abatement subsidy, no consumption spillover.
            # The transfer reduces the effective abatement-cost deduction that
            # the parent's calc_gross_outputs already applied:
            #   gross_output = damage * (1 - abatement_cost) * production
            # We reverse part of that (1-abatement_cost) factor, capped at
            # actual abatement spending.  Any excess is forfeited — it does NOT
            # enter the exporter's consumption.  This ensures the only channel
            # through which the transfer raises welfare is by making mitigation
            # cheaper, not by providing a general income transfer.
            # Key property: diversion incentive (full CBAM cost) is unchanged;
            # mitigation cost is reduced → pure asymmetric incentive structure.
            abatement_cost_frac = state["abatement_cost_all_regions"]  # (NR,)
            denom = jnp.maximum(1.0 - abatement_cost_frac, 1e-8)
            gross_output_pre_abatement = gross_outputs / denom        # (NR,)
            abatement_spending = abatement_cost_frac * gross_output_pre_abatement  # (NR,)
            subsidy = jnp.minimum(transfer_received, abatement_spending)  # (NR,)
            # Implied savings rate (investment / gross_output) keeps capital
            # accumulation consistent with the updated gross_output.
            savings_rate_implied = investments / jnp.maximum(gross_outputs, 1e-8)  # (NR,)
            gross_outputs_new = gross_outputs + subsidy
            investments_new = investments + savings_rate_implied * subsidy
            consumptions = self.calc_consumptions(
                gross_outputs_new, investments_new,
                gross_imports_mrio, gross_imports_mrio,
            )
        else:
            # Mode A — free consumption (default).
            # Full transfer added to consumption as a lump-sum cash payment.
            # Net effective CBAM cost = (1 - revenue_share) * cbam_cost[r].
            consumptions = consumptions + transfer_received

        # Phase 2G (G1): the sponsors' carbon-revenue contribution is a real
        # fiscal outlay — deduct it from sponsor consumption (floored like the
        # Themis settlement to keep U(C) defined).
        if carbon_contrib is not None:
            consumptions = jnp.maximum(consumptions - carbon_contrib, 1e-8)

        # 7. Welfare-loss multiplier.
        #
        # Approach B (sectoral_welfloss=False, default):
        #   welfloss[r] = 1 - (EU_imports_from_r / Y_r) * eff_rate[r] * α
        #   Aggregate formula; export_reallocation has no per-sector gradient
        #   — all sectors in a region face the same blended effective rate.
        #
        # Sectoral welfloss (sectoral_welfloss=True):
        #   welfloss[r] = 1 - Σ_s (X_{r,s}^EU * σ_{r,s} * τ * α) / Y_r
        #   Each EU-bound sector flow is weighted by its own emissions intensity
        #   σ_{r,s}.  Dirty sectors cost more than clean ones, giving
        #   export_reallocation a genuine per-sector reward gradient.
        if self.sectoral_welfloss and self.emissions_intensity is not None:
            # eu_exports_by_sector: (NR, NS) — from_r × sector, destined for EU
            eu_exports_by_sector = trade_flows[:, self.eu_region_idx, :]  # (NR, NS)
            intensity = jnp.array(self.emissions_intensity)               # (NR, NS)
            sectoral_loss = (
                eu_exports_by_sector
                * intensity
                * active_rate
                * self.welfare_loss_per_unit_tariff
            )  # (NR, NS)
            welfloss = jnp.clip(
                1.0 - sectoral_loss.sum(axis=1) / (gross_outputs + 1e-8),
                0.0,
                1.0,
            )  # (NR,)
        else:
            eu_imports_from_r = gross_imports_mrio[self.eu_region_idx]  # (NR,)
            eu_volume_ratio = eu_imports_from_r / (gross_outputs + 1e-8)  # (NR,)
            welfloss = jnp.clip(
                1.0
                - eu_volume_ratio
                * cbam_tariff_matrix.sum(axis=0)  # effective rate per exporter
                * self.welfare_loss_per_unit_tariff,
                0.0,
                1.0,
            )

        # 8. Recompute utilities with MRIO consumptions
        utilities = self.calc_utilities(state, consumptions)

        # 9. Apply CBAM penalty according to reward_mode.
        #    "welfloss":       utility_times_welfloss = U × welfloss  (status quo)
        #    "additive_cbam":  utility_times_welfloss = U  (penalty applied in
        #                      generate_rewards via λ · cbam_cost_raw)
        if self.reward_mode == "additive_cbam":
            utility_times_welfloss = utilities  # no multiplicative penalty
        else:
            utility_times_welfloss = utilities * welfloss

        # 10. Update state
        state = state.copy()
        state.update(
            {
                "production_by_sector": production_by_sector,
                "trade_flows": trade_flows,
                "cbam_revenue": cbam_revenue,
                "cbam_cost_all_regions": cbam_cost_raw,
                "transfer_received": transfer_received,
                # Overwrite consumption / utility with MRIO values
                "aggregate_consumption": consumptions,
                "utility_all_regions": utilities,
                "utility_times_welfloss_all_regions": utility_times_welfloss,
                # Store MRIO imports for logging compatibility
                "imports_minus_tariffs": gross_imports_mrio,
                "import_bids_all_regions": gross_imports_mrio,
                "normalized_import_bids_all_regions": gross_imports_mrio,
                "import_tariffs": cbam_tariff_matrix,
                # Updated logit anchor for next step's AR(1) blend
                "dest_alloc_current": dest_alloc_new,
            }
        )
        if carbon_contrib is not None:
            state["carbon_revenue_contrib"] = carbon_contrib
        return state

    # ------------------------------------------------------------------ validation

    def validate_shares(self) -> dict[str, Any]:
        """
        Validation diagnostics for Phase 1B + 2A static arrays.
        Safe to call outside jit/vmap.
        """
        result: dict[str, Any] = {}

        # Phase 1B
        if self.sector_output_shares is not None:
            shares = self.sector_output_shares
            row_sums = shares.sum(axis=1)
            result.update(
                {
                    "sector_output_row_sums": row_sums,
                    "sector_shares_sum_to_one": np.allclose(row_sums, 1.0, atol=1e-5),
                    "sector_shares_no_nan": not np.isnan(shares).any(),
                    "sector_names": self.sector_names,
                    "mrio_region_labels": self.mrio_region_labels,
                }
            )

        # Phase 2A
        if self.dest_alloc_baseline is not None:
            dab = self.dest_alloc_baseline  # (NR, NS, NR)
            tef = self.total_export_frac  # (NR, NS)
            result.update(
                {
                    "dest_alloc_no_nan": not np.isnan(dab).any(),
                    "total_export_frac_in_0_1": bool(
                        np.all(tef >= 0) and np.all(tef <= 1.0)
                    ),
                    "emissions_intensity_no_nan": not np.isnan(
                        self.emissions_intensity
                    ).any(),
                }
            )

        return result

