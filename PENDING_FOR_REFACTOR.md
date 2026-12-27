# Pending for the refactor

`rice_n` was initially required to reproduce `rice_jax`, bugs included. The implementation status below
reflects work completed since then:

- **Resolved:** A5, A6, A7 and A11 (climate numerics/model descriptions), and A8 (transition-cost
  investment accounting); regression tests cover the climate references and transition-cost null case.
- **MRIO architecture:** trade/production and CBAM accounting now compose through `MRIOTrade`, while
  policy, reward and club behavior are wrappers. `Rice` is not subclassed for MRIO.
- **Eora2 download, aggregation, and scope comparison are implemented and accepted for current use;**
  the 2015 common files downloaded and passed ZIP integrity/extraction checks. The
  aggregator builds region-sector bundles with selectable direct/embodied scope and
  `co2-fossil`/`ghg` categories. Raw x/T/y identities reconcile to 5.9e-15 relative error. Fixed-policy
  9-region rollouts are finite; peak CBAM cost/output is 1.1278% with direct intensity and 2.7294%
  with embodied intensity. Eora's official FAQ specifies current-year thousand USD for MRIO values
  and says Eora2 follows Eora's logic; its USD example is specifically an individual-country table,
  the documented exception. Per user decision, Eora is trusted and used unscaled for current runs.
  The full 9-region `co2-fossil` total is 27.536 Gt, below a rough cross-inventory reference:
  Global Carbon Budget 2016 estimates 2015 fossil-and-industry emissions at 9.9 ± 0.5 GtC/year
  (about 36.3 ± 1.8 GtCO2/year). Definitions may differ; investigate as follow-up, not a run blocker.
  The unsectorized
  `ROW / Total` account is
  excluded from sector-level output and emissions. The 3- and 7-region class files omit PRK and VEN,
  which are excluded and reported; the 9-region classes assign them to Rest of World.
- The legacy equivalence goldens have float32 roundoff and export-mask boundary differences even against
  the pre-refactor `rice_n` tag. The harness now tolerates tight float32 error and a one-level mask
  difference only at a discrete feasibility boundary.

- [A. Clear fixes](#a-clear-fixes): the code does not do what it is meant to do.
- [B. To decide](#b-to-decide): modelling choices and defaults, where someone has to choose.
- [C. Features to add](#c-features-to-add)
- [D. Bugs of `rice_jax` that `rice_n` does not have](#d-bugs-of-rice_jax-that-rice_n-does-not-have):
  matters for results made with `rice_jax`.
- [E. Cleanup](#e-cleanup)

Use focused regression tests for intentional fixes. Do not treat every golden difference as a regression:
verify it against the pre-refactor tag and document any expected behavior change.

Notation: `Y` gross output, `I` investment, `G[i, j]` imports of region `i` from `j` before tariffs, `N`
the same after tariffs, `w` the welfare multiplier of trade, `U` utility.

---

## A. Clear fixes

| # | Problem | Fix | Effect |
|---|---------|-----|--------|
| A5 | **Resolved:** FaIR, DFaIR and AR5 lose precision in float32. The permanent reservoir has a time scale of 1e7 years, so `1 - exp(-x)` cancels. | Use `-expm1(-x)` in the reservoirs, `solve_for_alpha` and DFaIR temperature boxes; FaIR uses the stable geometric-series form. | FaIR now completes finite rollouts; 2115 reference temperatures are regression-tested. |
| A6 | **Resolved:** FaIR and AR5 reservoirs decayed with the wrong formula: `R ** exp(-5 / (alpha * tau))` instead of `R * exp(...)`. | Multiply reservoir stock by its decay factor. | AR5 reference ends near 4.34 °C with the documented setup. |
| A7 | **Resolved:** Land use emissions were partly counted twice in FaIR cumulative emissions. | Subtract `num_regions * global_land_emissions` in `FairCarbon.step`. | The 2115 climate regression tests cover the corrected trajectory. |
| A8 | **Fixed (2026-12-23): MRIO transition cost was applied after investment had already entered capital.** | Compose it into the abatement cost before gross output and investment are computed; capital now uses the reduced investment. | Regression-tested with `transition_cost > 0`; zero-cost null preserved. |
| A11 | **Resolved:** Climate component names did not identify their model family. | Clarify the carbon/temperature component docstrings without renaming public classes. | Public imports remain compatible while model variants are described in `src/rice_n/components/climate.py`. |

The temperatures are those at the end of an episode (2115) with 3 regions, without mitigation or trade and
with 25% savings.

A5, A6 and A7 change the same few lines, so they are best done together. With all three, 3 regions reach
4.40 °C with FaIR (was NaN), 4.34 °C with AR5 (was 3.59) and 3.86 °C with DFaIR (was 3.87).

## B. To decide

### Trade and welfare

**B1. What happens to tariffs, debt and payments.** Four changes that belong together:

| | Now | Proposal |
|---|-----|----------|
| a | The welfare gain of exports is computed after tariffs, while the welfare loss already counts the tariff: the exporter pays twice. | Use exports before tariffs: `G.sum(0) / Y * 0.4` instead of `N.sum(0) / Y * 0.4`. |
| b | Tariff revenue disappears. | The importer keeps it: domestic resources `+= (G - N).sum(1)`. |
| c | Debt is limited relative to *initial* capital. A debt of 10% of it blocks all imports. | Relative to current output: `debt_ratio = clip(balance_after_interest / (max_debt_to_gdp * Y), -1, 0)`, with `max_debt_to_gdp = 1.0`. |
| d | Nobody pays for imports. Exports lower the exporter's consumption, imports are free, and only the balance keeps track. | Pay every step: scale the imports of each region by `min(1, (Y - I) / (G.sum(1) + 1e-8))`, add `G.sum(0) - G.sum(1)` to domestic resources, and keep the balance at what it is after interest. |

- b without d makes tariffs profitable, on imports that were free.
- With d the balance stays 0, so c no longer matters.
- With d and `apply_welfgain=True` exports are rewarded twice: consider `apply_welfgain=False`.
- In the code: a and c go in `BidLimitTrade`. For b and d, `TradeOutcome` needs an `income` per region,
  added to `domestic` in `Rice.transition`.
- Trade in `RiceMRIO` is not paid for either.

**B2. The `+ 1` in utility.** Utility uses consumption per person plus 1, about $1000 extra per person. This
makes poor regions care less about consumption. Without it: `c = max(C / L, 1e-3)` and
`U = L * (c**(1 - alpha) - 1) / (1 - alpha)`. `U` can then be negative, and `w < 1` would *raise* `U * w`.
Either use `U + sign(U) * (U * w - U)`, or better, scale consumption: `U(w * C)`.

**B3. Import preferences are not calibrated.** They are equal for all partners. Without trade, consumption is
only `preference_for_domestic ** 2` of what is available: 25% with the default of 0.5. Options: calibrate
them to the imports in the base year (`ximport`), and let `NoTrade` use all domestic goods.

**B4. Do transfers count as income or as consumption?** `decisions["transfers"]` now only goes to consumption.
MRIO transfers returned through `TradeOutcome.income` now also affect savings and investment. The generic
`decisions["transfers"]` path remains consumption-only; changing that behavior is still open.

### Rewards

**B5. `DiffReward` as the default.** The discounted return is then `gamma**(T-1)` times the welfare in the
last step, plus only `1 - gamma` times (or less) the welfare in every earlier step: 0.83 and 0.01 for 20 steps
and `gamma = 0.99`. So temporary costs and benefits hardly count, which favours savings and mitigation.
The alternative is level rewards with reward normalisation.

**B6. Discounting.** `gamma` is per environment step, so with negotiation it discounts three times per model
step. The time preference `xrho` (1.5% per year) is not used at all; it would give `gamma = 1.015**-5 = 0.93`
per model step.

### Actions and protocols

**B7. The highest rate is 90%** with 10 levels (0, 0.1, ..., 0.9), so full mitigation is impossible. Levels
from 0 to 1 including both ends would solve this, but change what every level means.

**B9. Is a region held to its own proposal?** In `BasicClubTariffAmbition` only if it also accepts
its own proposal. In the MRIO clubs the region that starts the club always is.

### Climate and calibration

**B10. Mitigation never pays off within the model.** Several values differ from other models:

| | Now | Alternative |
|---|-----|-------------|
| Damages `xa_2` | 0.00236 (3.1% at 3.7 °C) | 0.003467 (DICE-2023) |
| Decline of the backstop price `xdelta_pb`, per step | 0.001 | 0.025 (DICE-2016) |
| Decline of carbon intensity `xg_sigma`, per year | 0.0025 | 0.0152 (DICE-2016) |
| Decline of land use emissions `xdelta_EL`, per step | 0.001 | 0.115 (DICE-2016) |

**B11. `irf0` for DFaIR.** All models use 35, but the comment next to it says 32.4 for DFaIR.

**B12. A limit in `solve_for_alpha`.** When the target response comes near 100 years there is no solution, and
it raises an error. FaIR itself caps the target at 97. With A5 no run we tried gets there, so this is
only a safeguard. Without a cap, the solver could also return its bound (`throw=False`).

**B13. Steps in `FairTemperature`.** The upper box takes 4 steps of a year per 5-year step, the deep box 5.
Using 5 for both changes at most 0.04 °C.

### MRIO

**B14. Resolved for current use; source-emissions discrepancy is a follow-up.**
`load_mrio` no longer rescales emissions intensities and selects direct/embodied scope and satellite
category from the bundle. Eora's FAQ confirms current-year thousand-USD MRIO values and says Eora2
uses Eora's logic. Eora2's 2015 global fossil-CO2 total is 27.536 Gt, below a rough comparison
with Global Carbon Budget 2016's 2015 fossil-and-industry estimate (9.9 ± 0.5 GtC/year, or
36.3 ± 1.8 GtCO2/year). Per user direction, retain Eora's data without rescaling; investigate
source and inventory definitions separately.

**B15. The weight of the CBAM penalty** is fixed at 1. The old code meant to tune it during training, but that
did not work (see D). Tuning it would be a new feature.

## C. Features to add

**C1. Other step lengths than 5 years.** The rates in the parameter files are per 5-year step (as in DICE), and
the 5 is hard-coded in several places. With `s = xDelta / 5`:

| Quantity | Change |
|----------|--------|
| Backstop price, land use emissions, exogenous forcing | use `s * (t - 1)` instead of `t - 1` |
| Interest on the trade balance | `(1 + rate) ** s` |
| Population | exponent `xl_g * s` |
| Productivity | growth factor `** s` |
| GtCO2 per year to GtC per step | `1.36388 * s` |
| Reservoirs of FaIR, AR5 and DFaIR, boxes of DFaIR | `xDelta` instead of 5 |

`DiceCarbon`, `DiceTemperature` and `FairTemperature` can't be converted like this and should raise an error. The
rates are converted, not recalibrated: with yearly steps output ends about 8-11% lower by 2065. Recalibrate
productivity growth (`xg_A`) before drawing conclusions about levels.

**C2. Themis**, a climate coalition with a common minimum carbon price and transfers per person. It can be a wrapper
around `Rice`, in `extensions/themis/` because it brings its own data (the preferences per region). It needs:
- a minimum mitigation rate that follows from the carbon price: the rate at which the marginal
  abatement cost, `xp_b * (1 - xdelta_pb)**(t - 1) * rate**(xtheta_2 - 1)`, equals that price;
- transfers between members (see B4);
- fixed trade at the base year (`ximport`, `xexport`), with an optional tariff on non-members;
- a first step in which the `ActionWindow` does not limit mitigation.

**The custom PPO.** `rice_n` needs neither class: use the PPO of jaxnasium with `CBAMPenalty(weight=1.0)`.
- `LoggingPPO` only makes the logged info smaller. The `callbacks` of jaxnasium 0.1.3 solve this.
- `RCPOMonitoredPPO` should tune the weight of the CBAM penalty, after Tessler et al. (2019):
  `weight = max(0, weight + 5e-7 * (mean cost - 0.01))`. Starting at 1.0, a step only survives float32 rounding if the
  cost is more than about 0.12 above its target, and the costs are far below that. The weight is also
  part of the env state, so every episode resets it. These runs are plain PPO with a fixed penalty, and should be
  described like that.

## E. Cleanup

`rice_n` replaces both older versions: `rice_n_original`, the PyTorch/WarpDrive code of the competition, and
`rice_jax`, its first JAX port. They are in `refactored_out/` as a reference, until this is done.

**Archive status (2026-12-23):** the required region inputs and generator have been copied to active paths.
The legacy trees are retained as reproducibility references and are not blockers for the current MRIO
refactor. Do not remove them as part of this work.

**If legacy archive removal is separately approved:**
1. Finish A, or accept that there is no old version left to compare with.
2. Decide what to keep of the MRIO code that was not ported: the experiments and plots of the paper
   (`rice_jax/cbam/`), `rice_jax/validation/`, and `mrio_trade=False` (production per sector that nothing used).
3. Make sure that all data and results worth keeping are stored somewhere else. Git ignores part of
   them, such as the input-output tables and all `*.json`.
4. Tag the last commit with the old code, so that published results can be reproduced.

**Delete:**

| What | Why |
|------|-----|
| `refactored_out/` | replaced, after moving out what is listed below |
| `tests/equivalence_tests/` | compares with `rice_jax` |
| `[tool.uv] constraint-dependencies` in `pyproject.toml` | pins jax to the version of those tests |

**Move or rewrite:**
- `refactored_out/cbam_yamls/`: the required vulnerability YAMLs, country classes, and generator have been copied to
  `src/rice_n/params/9_regions_vuln/`, `src/rice_n/params/region_classes/`, and `scripts/mrio/`. Legacy copies are retained.
- `refactored_out/csv_asset/`: the 3-, 7-, and 20-region country-class inputs have been copied to
  `src/rice_n/params/region_classes/`. The remaining preparation scripts and old input-output tables stay archived;
  users bring their own Eora input-output tables.
- `White_Paper.pdf`, `DISAGGREGATED_RICE_DESIGN.md`, `TODO.md`: move to docs what is still useful.
- `README.md`: extend it for the release.
- `.gitignore`: most of it is about tools that are no longer used.
- `pyproject.toml`: description, license and links.
- Old remote branches: decide which to keep.
