"""Experiment registry stub — extend as headline experiments are restored."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExperimentEntry:
    experiment_id: str
    question: str
    claim_bucket: str
    primary_metric: str
    pass_criterion: str
    script: str
    seeds: tuple[int, ...]


REGISTRY: dict[str, ExperimentEntry] = {
    "C_litmus_multiseed": ExperimentEntry(
        experiment_id="C_litmus_multiseed",
        question="Which litmus conclusions (M/C tests) are seed-robust?",
        claim_bucket="mechanism",
        primary_metric="majority_pass per test",
        pass_criterion="Each test passes on >= ceil(N_seeds/2) seeds",
        script="cbam/drivers/cbam_experiment_C_litmus.py",
        seeds=(0, 1, 2),
    ),
    "themis_price_sweep": ExperimentEntry(
        experiment_id="themis_price_sweep",
        question="Does a Themis carbon-payment price ladder raise mitigation "
        "and who joins/pays at each price? (Rasmussen 2025 concept note)",
        claim_bucket="mechanism",
        primary_metric="mean non-EU mitigation rate vs price; membership rate",
        pass_criterion="mean mu monotone non-decreasing in p; cost-neutrality "
        "residual |sum payments| < 1e-4 $T at every price",
        script="cbam/drivers/cbam_experiment_themis_sweep.py",
        seeds=(42,),
    ),
    "M_mediator_objectives": ExperimentEntry(
        experiment_id="M_mediator_objectives",
        question="How does the mediator-designed club (floor, rate, revenue "
        "share) change with the designer's objective? (Phase 2M, M1/M2; "
        "Nordhaus 2015; Zheng et al. 2022 AI Economist)",
        claim_bucket="mechanism",
        primary_metric="designed terms + membership + mean non-EU mu per objective",
        pass_criterion="objectives produce distinguishable designs (ordering of "
        "offered floor and revenue share consistent across seeds)",
        script="cbam/drivers/cbam_experiment_M_mediator.py",
        seeds=(0, 1, 2),
    ),
    "G_finance_schemes": ExperimentEntry(
        experiment_id="G_finance_schemes",
        question="Which finance scheme attenuates mitigation crowd-out: "
        "domestic carbon-revenue pool (g1), multi-sponsor CBAM (g2), or "
        "loss-and-damage allocation (g5)? (Phase 2G; IMF ICPF 2021; FRLD 2023)",
        claim_bucket="mechanism",
        primary_metric="delta_crowd_vs_control (mean non-EU mu vs scheme control arm)",
        pass_criterion="delta_crowd > 0 with sign agreement across seeds for "
        "at least one treatment arm, litmus C guard intact",
        script="cbam/drivers/cbam_experiment_G_finance.py",
        seeds=(0, 1, 2),
    ),
}
