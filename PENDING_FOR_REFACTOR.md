# Pending for the refactor

`rice_n` first had to give exactly the same results as `rice_jax`, bugs included. This file lists what
to change now that it does:

- [A. Clear fixes](#a-clear-fixes): the code does not do what it is meant to do.
- [B. To decide](#b-to-decide): modelling choices and defaults, where someone has to choose.
- [C. Features to add](#c-features-to-add)
- [D. Bugs of `rice_jax` that `rice_n` does not have](#d-bugs-of-rice_jax-that-rice_n-does-not-have):
  matters for results made with `rice_jax`.
- [E. Cleanup](#e-cleanup)

Make every change a step of its own. A fix makes the equivalence tests it touches fail, because their
references come from `rice_jax`: check that only the expected cases fail, and then remove those.

Notation: `Y` gross output, `I` investment, `G[i, j]` imports of region `i` from `j` before tariffs, `N`
the same after tariffs, `w` the welfare multiplier of trade, `U` utility.

---

## A. Clear fixes

| # | Problem | Fix | Effect |
|---|---------|-----|--------|
| A5 | **FaIR, DFaIR and AR5 lose precision in float32.** The permanent reservoir has a time scale of 1e7 years, so `1 - exp(-x)` cancels. | Write it as `-expm1(-x)`, in the reservoirs, in `solve_for_alpha` and in the boxes of `DFairTemperature`. For the yearly steps of FaIR: `exp(-r) * expm1(-5 * r) / expm1(-r)`, with `r = 1 / (alpha * tau)`. | FaIR gives NaN or an error at the end of an episode, and this solves it. AR5 +0.16 °C, DFaIR +0.01 °C |
| A6 | **FaIR and AR5 reservoirs decay with the wrong formula**: `R ** exp(-5 / (alpha * tau))` instead of `R * exp(...)`. A comment in the old code says it is not a mistake, but the geometric series next to it, and DFaIR, only fit the product. | Use the product. | Large: AR5 +0.6 °C and +140 ppm |
| A7 | **Land use emissions are partly counted twice** in the cumulative emissions of FaIR and DFaIR. Only the share of *one* region is subtracted from the total before all of it is added again. | Subtract `num_regions * global_land_emissions`, in `FairCarbon.step`. | Small: at most 0.03 °C |
| A8 | **Fixed (2026-12-23): MRIO transition cost was applied after investment had already entered capital.** | Compose it into the abatement cost before gross output and investment are computed; capital now uses the reduced investment. | Regression-tested with `transition_cost > 0`; zero-cost null preserved. |
| A11 |**Renaming climate components**: Some of the component names are not very expressive and it is not clear where which one comes from. For instance, recent DICE actually uses Fair temperature model. | Rename and add docstrings. | People will understand what they are using. |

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
As part of output, a region would also invest some of it.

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

**B14. The size of the tariffs.** Emission intensities are rescaled to an average of 0.1, so tariffs have no
real unit, and they stay at the level of the base year. The result depends directly on this number.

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

**Before deleting them:**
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
- `refactored_out/cbam_yamls/`: `setup_vuln_9/`, its country classes and the script that made them are needed for
  MRIO with 9 regions. The rest is a copy of what is in `rice_jax`.
- `refactored_out/csv_asset/`: the scripts that prepare the MRIO data and the region parameters. The input-output tables
  can't be distributed with the package; users bring their own.
- `White_Paper.pdf`, `DISAGGREGATED_RICE_DESIGN.md`, `TODO.md`: move to docs what is still useful.
- `README.md`: extend it for the release.
- `.gitignore`: most of it is about tools that are no longer used.
- `pyproject.toml`: description, license and links.
- Old remote branches: decide which to keep.
