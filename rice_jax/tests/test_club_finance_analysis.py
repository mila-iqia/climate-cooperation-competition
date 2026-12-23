import numpy as np
import pytest

from cbam.posthoc.club_finance_analysis import (
    break_even_price,
    capacity_deltas,
    crowdout_contrasts,
    crowdout_gap,
    raw_backstop_mac,
    render_report,
    themis_marginal_incentive,
    themis_net_payments,
)


def test_themis_settlement_is_zero_sum_and_excludes_nonmembers():
    payments = themis_net_payments(
        50.0,
        emissions=[4.0, 3.0, 2.0],
        labor=[2.0, 2.0, 1.0],
        membership=[True, True, False],
    )

    assert payments.sum() == pytest.approx(0.0)
    assert payments[2] == 0.0
    assert payments[0] < 0.0 < payments[1]


def test_themis_marginal_incentive_matches_finite_difference():
    price = 100.0
    emissions = np.array([4.0, 3.0, 2.0])
    labor = np.array([2.0, 2.0, 1.0])
    membership = np.array([True, True, False])
    member_share = labor[0] / labor[membership].sum()
    delta_emissions = 1e-5

    shifted = emissions.copy()
    shifted[0] -= delta_emissions
    benefit_per_tonne = (
        themis_net_payments(price, shifted, labor, membership)[0]
        - themis_net_payments(price, emissions, labor, membership)[0]
    ) / delta_emissions * 1000.0

    assert benefit_per_tonne == pytest.approx(
        themis_marginal_incentive(price, member_share), rel=1e-8
    )


def test_crowdout_contrast_distinguishes_attenuation_from_level_shift():
    result = crowdout_contrasts(
        mu_pinned_cbam_only=[0.6],
        mu_open_cbam_only=[0.3],
        mu_pinned_cbam_club=[0.7],
        mu_open_cbam_club=[0.5],
        mu_pinned_no_cbam_only=[0.6],
        mu_open_no_cbam_only=[0.5],
        mu_pinned_no_cbam_club=[0.7],
        mu_open_no_cbam_club=[0.6],
    )

    assert result["cbam_induced_crowdout_only"][0] == pytest.approx(0.2)
    assert result["cbam_induced_crowdout_club"][0] == pytest.approx(0.1)
    assert result["attenuation"][0] == pytest.approx(0.1)
    assert result["cbam_on_mitigation_change_open"][0] == pytest.approx(0.2)
    assert crowdout_gap([0.6], [0.3])[0] == pytest.approx(0.3)


def test_crowdout_contrasts_accept_scalar_choices():
    values = crowdout_contrasts(
        mu_pinned_cbam_only=0.6,
        mu_open_cbam_only=0.3,
        mu_pinned_cbam_club=0.7,
        mu_open_cbam_club=0.5,
        mu_pinned_no_cbam_only=0.6,
        mu_open_no_cbam_only=0.5,
        mu_pinned_no_cbam_club=0.7,
        mu_open_no_cbam_club=0.6,
    )

    assert values["attenuation"] == pytest.approx(0.1)


def test_break_even_price_uses_club_internalization_and_handles_singleton():
    result = break_even_price([60.0, 80.0], [0.25, 1.0])

    np.testing.assert_allclose(result[0], 80.0)
    assert np.isinf(result[1])


def test_capacity_uses_incremental_cost_and_positive_member_receipts():
    control = {
        "price": 50.0,
        "cbam_on": True,
        "club_finance_on": False,
        "finance_price": 0.0,
        "trade_mode": "open",
        "region": 7,
        "is_club_member": True,
        "themis_payment": 0.0,
        "positive_settlement_pool": 0.0,
        "coalition_gross_carbon_revenue": 0.0,
        "mitigation_rate": 0.2,
        "region_abatement_cost": 1.0,
    }
    treatment = {
        **control,
        "club_finance_on": True,
        "finance_price": 50.0,
        "themis_payment": 0.4,
        "positive_settlement_pool": 1.0,
        "coalition_gross_carbon_revenue": 3.0,
        "mitigation_rate": 0.3,
        "region_abatement_cost": 1.5,
    }

    result = capacity_deltas([control, treatment])[1]

    assert result["incremental_mitigation_vs_cbam_only"] == pytest.approx(0.1)
    assert result["incremental_abatement_cost_vs_cbam_only"] == pytest.approx(0.5)
    assert result["positive_payment_to_incremental_cost"] == pytest.approx(0.8)


def test_report_interprets_positive_and_negative_attenuation():
    report = render_report(
        (50.0,),
        (3, 7),
        [],
        [
            {
                "price": 50.0,
                "cbam_induced_crowdout_only": 0.2,
                "cbam_induced_crowdout_club": 0.3,
                "attenuation": -0.1,
                "cbam_on_mitigation_change_open": 0.1,
            }
        ],
        [],
    )

    assert "negative attenuation means the measured gap is larger with Themis" in report
    assert "not a learned policy" in report


def test_raw_backstop_mac_has_zero_boundary_for_curvature_above_one():
    result = raw_backstop_mac(
        mitigation=[0.0, 0.5],
        backstop_price=[550.0, 550.0],
        price_decay=[0.0, 0.0],
        curvature=[2.6, 2.6],
        timestep=1,
    )

    assert result[0] == 0.0
    assert result[1] == pytest.approx(550.0 * 0.5**1.6)


def test_themis_rejects_mismatched_accounting_shapes():
    with pytest.raises(ValueError, match="matching shapes"):
        themis_net_payments(50.0, [1.0], [1.0, 2.0], [True])