"""
tests/test_rice_trade.py

Checks the base Rice trade functions against loop ports of rice_n_original/rice.py.
Intentional deviations from the original:
  - calc_gross_imports: bids are kept when an exporter can meet all demand (issue #46)
  - calc_welfloss_multiplier: uses the current step's tariffs, not the previous step's

Run from rice_jax/ with:
    pytest tests/test_rice_trade.py -v
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax.numpy as jnp
import numpy as np
import pytest

from rice_jax import Rice
from rice_jax.utils import load_region_yamls

N = 3


@pytest.fixture(scope="module")
def env():
    return Rice(
        region_params=load_region_yamls(N),
        num_regions=N,
        preference_for_domestic=0.9,
        apply_welfgain=False,
    )


@pytest.fixture(scope="module")
def trade():
    rng = np.random.default_rng(0)
    gross_outputs = rng.uniform(20, 40, N)
    gross_imports = rng.uniform(0, 3, (N, N))  # [importer, exporter]
    np.fill_diagonal(gross_imports, 0)
    tariffs = rng.integers(0, 10, (N, N)) / 10
    np.fill_diagonal(tariffs, 0)
    return gross_outputs, gross_imports, tariffs


def test_consumptions_match_original(env, trade):
    gross_outputs, gross_imports, tariffs = trade
    investments = 0.25 * gross_outputs
    net_imports = gross_imports * (1 - tariffs)
    pd, rho = env.preference_for_domestic, env.consumption_substitution_rate
    preference_for_imported = np.full(N, (1 - pd) / (N - 1))

    expected = np.zeros(N)
    for r in range(N):  # rice.py calc_consumptions
        domestic = gross_outputs[r] - investments[r] - gross_imports[:, r].sum()
        foreign = np.sum(preference_for_imported * net_imports[r, :] ** rho)
        expected[r] = (pd * domestic**rho + foreign) ** (1 / rho)

    consumptions = env.calc_consumptions(
        jnp.array(gross_outputs),
        jnp.array(investments),
        jnp.array(gross_imports),
        jnp.array(net_imports),
    )
    np.testing.assert_allclose(consumptions, expected, rtol=1e-3)


def test_imports_only_benefit_the_importer(env, trade):
    gross_outputs, _, _ = trade
    investments = 0.25 * gross_outputs
    no_imports = jnp.zeros((N, N))
    only_region_0 = no_imports.at[0, 1].set(2.0)

    base = env.calc_consumptions(gross_outputs, investments, no_imports, no_imports)
    new = env.calc_consumptions(gross_outputs, investments, no_imports, only_region_0)
    assert new[0] > base[0]
    np.testing.assert_allclose(new[1:], base[1:], rtol=1e-6)


def test_debt_limits_the_importer(env, trade):
    gross_outputs, _, _ = trade
    investments = 0.25 * gross_outputs
    rng = np.random.default_rng(1)
    bids = rng.integers(0, 10, (N, N)) / 10
    np.fill_diagonal(bids, 0)
    export_limits = np.full(N, 0.9)
    debt_ratios = np.array([-0.8, 0.0, 0.0])

    potential = np.zeros((N, N))
    for r in range(N):  # rice.py calc_gross_imports
        total = bids[r].sum()
        if total * gross_outputs[r] > gross_outputs[r]:
            potential[r] = bids[r] / total * gross_outputs[r]
        else:
            potential[r] = bids[r] * gross_outputs[r]
        potential[r] *= 1 + debt_ratios[r]
    expected = potential.copy()  # issue #46 fix: keep bids that fit within capacity
    for r in range(N):  # rice.py calc_normalized_import_bids
        max_exports = min(
            export_limits[r] * gross_outputs[r], gross_outputs[r] - investments[r]
        )
        desired = potential[:, r].sum()
        if desired > max_exports:
            expected[:, r] = potential[:, r] / desired * max_exports

    imports = env.calc_gross_imports(
        {},
        {"import_bid": jnp.array(bids), "export_limit": jnp.array(export_limits)},
        jnp.array(gross_outputs),
        jnp.array(investments),
        jnp.array(debt_ratios),
    )
    np.testing.assert_allclose(imports, expected, rtol=1e-4, atol=1e-6)


def test_welfloss_matches_original(env, trade):
    gross_outputs, gross_imports, tariffs = trade

    expected = np.ones(N)
    for r in range(N):  # rice.py calc_welfloss_multiplier
        for d in range(N):
            expected[r] -= gross_imports[d, r] / gross_outputs[r] * tariffs[d, r] * 0.4

    welfloss = env.calc_welfloss_multiplier(
        {},
        jnp.array(gross_outputs),
        jnp.array(gross_imports),
        jnp.array(gross_imports * (1 - tariffs)),
        jnp.array(tariffs),
    )
    np.testing.assert_allclose(welfloss, expected, rtol=1e-5)
