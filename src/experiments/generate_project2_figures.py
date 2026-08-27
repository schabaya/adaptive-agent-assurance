"""
Generate final research figures for Project 2.

Inputs
------
results/assurance_dataset_10.json
results/assurance_risk_multiseed_10.json
results/selective_verification_benchmark_10.json
results/decision_policy_sweep_10.json

Outputs
-------
results/figures/
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)

FIGURES_DIR = (
    RESULTS_DIR
    / "figures"
)

DATASET_PATH = (
    RESULTS_DIR
    / "assurance_dataset_10.json"
)

MULTISEED_PATH = (
    RESULTS_DIR
    / "assurance_risk_multiseed_10.json"
)

SELECTIVE_PATH = (
    RESULTS_DIR
    / "selective_verification_benchmark_10.json"
)

POLICY_PATH = (
    RESULTS_DIR
    / "decision_policy_sweep_10.json"
)


# ============================================================
# HELPERS
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing results file: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def save_figure(
    filename,
):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        FIGURES_DIR
        / filename
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved: {path}"
    )


def budget_to_number(
    budget_key,
):

    return float(
        str(
            budget_key
        ).replace(
            "%",
            "",
        )
    )


def sorted_budget_keys(
    summary,
):

    return sorted(
        summary.keys(),
        key=budget_to_number,
    )


def pretty_competency(
    name,
):

    return (
        name
        .replace(
            "_",
            " ",
        )
        .title()
    )


# ============================================================
# FIGURE 1
# REGRESSION RATE BY COMPETENCY
# ============================================================

def plot_regression_rate_by_competency(
    dataset,
):

    statistics = (
        dataset[
            "summary"
        ][
            "competency_statistics"
        ]
    )

    competencies = list(
        statistics.keys()
    )

    regression_rates = [
        statistics[
            competency
        ][
            "regression_rate"
        ]
        * 100
        for competency
        in competencies
    ]

    labels = [
        pretty_competency(
            competency
        )
        for competency
        in competencies
    ]

    positions = np.arange(
        len(
            competencies
        )
    )

    plt.figure(
        figsize=(
            12,
            6,
        )
    )

    plt.bar(
        positions,
        regression_rates,
    )

    plt.xticks(
        positions,
        labels,
        rotation=40,
        ha="right",
    )

    plt.ylabel(
        "Regression rate (%)"
    )

    plt.xlabel(
        "Historical competency"
    )

    plt.title(
        "Historical Competency Regression Rates"
    )

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    upper_limit = max(
        regression_rates
    ) * 1.18

    plt.ylim(
        0,
        upper_limit,
    )

    for index, rate in enumerate(
        regression_rates
    ):

        plt.text(
            index,
            rate + 0.6,
            f"{rate:.1f}%",
            ha="center",
            fontsize=8,
        )

    save_figure(
        "01_regression_rate_by_competency.png"
    )


# ============================================================
# POLICY CURVE EXTRACTION
# ============================================================

def get_policy_curve(
    policy_json,
    policy,
    metric,
):

    summary = (
        policy_json[
            "summary"
        ]
    )

    budgets = (
        sorted_budget_keys(
            summary
        )
    )

    x = []

    y = []

    for budget in budgets:

        record = (
            summary[
                budget
            ][
                policy
            ]
        )

        x.append(
            record[
                "verification_fraction"
            ][
                "mean"
            ]
            * 100
        )

        y.append(
            record[
                metric
            ][
                "mean"
            ]
            * 100
        )

    return (
        x,
        y,
    )


# ============================================================
# FIGURE 2
# VERIFICATION VS UNSAFE DETECTION
# ============================================================

def plot_unsafe_detection(
    policy_json,
):

    plt.figure(
        figsize=(
            9,
            6,
        )
    )

    policies = [
        (
            "risk",
            "Learned Risk",
        ),
        (
            "interaction",
            "Interaction",
        ),
        (
            "hybrid",
            "Hybrid",
        ),
        (
            "random",
            "Random",
        ),
    ]

    for policy, label in policies:

        x, y = (
            get_policy_curve(
                policy_json,
                policy,
                "unsafe_detection",
            )
        )

        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            label=label,
        )

    plt.xlabel(
        "Historical competencies verified (%)"
    )

    plt.ylabel(
        "Unsafe adaptations detected (%)"
    )

    plt.title(
        "Verification Cost vs Unsafe-Adaptation Detection"
    )

    plt.xlim(
        0,
        105,
    )

    plt.ylim(
        55,
        102,
    )

    plt.grid(
        alpha=0.25,
    )

    plt.legend()

    save_figure(
        "02_verification_vs_unsafe_detection.png"
    )


# ============================================================
# FIGURE 3
# VERIFICATION VS UNSAFE ACCEPTANCE
# ============================================================

def plot_unsafe_acceptance(
    policy_json,
):

    plt.figure(
        figsize=(
            9,
            6,
        )
    )

    policies = [
        (
            "risk",
            "Learned Risk",
        ),
        (
            "interaction",
            "Interaction",
        ),
        (
            "hybrid",
            "Hybrid",
        ),
        (
            "random",
            "Random",
        ),
    ]

    for policy, label in policies:

        x, y = (
            get_policy_curve(
                policy_json,
                policy,
                "unsafe_acceptance",
            )
        )

        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            label=label,
        )

    plt.xlabel(
        "Historical competencies verified (%)"
    )

    plt.ylabel(
        "Unsafe adaptations accepted (%)"
    )

    plt.title(
        "Verification Cost vs Unsafe-Adaptation Acceptance"
    )

    plt.xlim(
        0,
        105,
    )

    plt.ylim(
        bottom=0,
    )

    plt.grid(
        alpha=0.25,
    )

    plt.legend()

    save_figure(
        "03_verification_vs_unsafe_acceptance.png"
    )


# ============================================================
# SELECTIVE VERIFICATION CURVE EXTRACTION
# ============================================================

def get_selective_curve(
    selective_json,
    policy,
    metric,
):

    summary = (
        selective_json[
            "summary"
        ]
    )

    budgets = (
        sorted_budget_keys(
            summary
        )
    )

    x = []

    y = []

    for budget in budgets:

        record = (
            summary[
                budget
            ][
                policy
            ]
        )

        x.append(
            record[
                "verification_fraction"
            ][
                "mean"
            ]
            * 100
        )

        y.append(
            record[
                metric
            ][
                "mean"
            ]
            * 100
        )

    return (
        x,
        y,
    )


# ============================================================
# FIGURE 4
# SELECTIVE VERIFICATION REGRESSION RECALL
# ============================================================

def plot_regression_recall(
    selective_json,
):

    plt.figure(
        figsize=(
            9,
            6,
        )
    )

    policies = [
        (
            "risk_ranked",
            "Learned Risk",
        ),
        (
            "interaction_ranked",
            "Interaction",
        ),
        (
            "random",
            "Random",
        ),
        (
            "oracle",
            "Oracle",
        ),
    ]

    for policy, label in policies:

        x, y = (
            get_selective_curve(
                selective_json,
                policy,
                "regression_recall",
            )
        )

        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            label=label,
        )

    plt.xlabel(
        "Historical competencies verified (%)"
    )

    plt.ylabel(
        "Regression detection recall (%)"
    )

    plt.title(
        "Selective Verification: Regression Detection Recall"
    )

    plt.xlim(
        0,
        105,
    )

    plt.ylim(
        0,
        105,
    )

    plt.grid(
        alpha=0.25,
    )

    plt.legend()

    save_figure(
        "04_selective_verification_regression_recall.png"
    )


# ============================================================
# FIGURE 5
# REGRESSION SEVERITY CAPTURE
# ============================================================

def plot_severity_capture(
    selective_json,
):

    plt.figure(
        figsize=(
            9,
            6,
        )
    )

    policies = [
        (
            "risk_ranked",
            "Learned Risk",
        ),
        (
            "interaction_ranked",
            "Interaction",
        ),
        (
            "random",
            "Random",
        ),
        (
            "oracle",
            "Oracle",
        ),
    ]

    for policy, label in policies:

        x, y = (
            get_selective_curve(
                selective_json,
                policy,
                "severity_capture",
            )
        )

        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            label=label,
        )

    plt.xlabel(
        "Historical competencies verified (%)"
    )

    plt.ylabel(
        "Regression severity captured (%)"
    )

    plt.title(
        "Selective Verification: Regression Severity Capture"
    )

    plt.xlim(
        0,
        105,
    )

    plt.ylim(
        0,
        105,
    )

    plt.grid(
        alpha=0.25,
    )

    plt.legend()

    save_figure(
        "05_regression_severity_capture.png"
    )


# ============================================================
# FIGURE 6
# MULTISEED ROC-AUC
# ============================================================

def plot_multiseed_roc_auc(
    multiseed_json,
):

    runs = (
        multiseed_json[
            "runs"
        ]
    )

    roc_values = [
        run[
            "roc_auc"
        ]
        * 100
        for run
        in runs
    ]

    positions = np.arange(
        1,
        len(
            roc_values
        )
        + 1,
    )

    mean_roc = (
        np.mean(
            roc_values
        )
    )

    plt.figure(
        figsize=(
            10,
            5.5,
        )
    )

    plt.plot(
        positions,
        roc_values,
        marker="o",
        linewidth=1.5,
    )

    plt.axhline(
        mean_roc,
        linestyle="--",
        linewidth=1.5,
        label=(
            f"Mean ROC-AUC = "
            f"{mean_roc:.2f}%"
        ),
    )

    plt.xlabel(
        "Candidate-held-out split"
    )

    plt.ylabel(
        "ROC-AUC (%)"
    )

    plt.title(
        "Regression-Risk Model Robustness Across 30 Splits"
    )

    plt.grid(
        alpha=0.25,
    )

    plt.legend()

    plt.ylim(
        min(
            roc_values
        )
        - 2,
        100,
    )

    save_figure(
        "06_multiseed_roc_auc.png"
    )


# ============================================================
# FIGURE 7
# MULTISEED VERIFICATION FRACTION
# ============================================================

def plot_multiseed_verification_fraction(
    multiseed_json,
):

    runs = (
        multiseed_json[
            "runs"
        ]
    )

    values = [
        run[
            "assurance_flagged_fraction"
        ]
        * 100
        for run
        in runs
    ]

    positions = np.arange(
        1,
        len(
            values
        )
        + 1,
    )

    mean_value = (
        np.mean(
            values
        )
    )

    plt.figure(
        figsize=(
            10,
            5.5,
        )
    )

    plt.bar(
        positions,
        values,
    )

    plt.axhline(
        mean_value,
        linestyle="--",
        linewidth=1.5,
        label=(
            f"Mean verification = "
            f"{mean_value:.2f}%"
        ),
    )

    plt.xlabel(
        "Candidate-held-out split"
    )

    plt.ylabel(
        "Competencies flagged for verification (%)"
    )

    plt.title(
        "Assurance Verification Fraction Across 30 Splits"
    )

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    plt.legend()

    plt.ylim(
        0,
        max(
            values
        )
        * 1.2,
    )

    save_figure(
        "07_multiseed_verification_fraction.png"
    )


# ============================================================
# FIGURE 8
# SAFETY-COST FRONTIER
# ============================================================

def plot_safety_cost_frontier(
    policy_json,
):

    plt.figure(
        figsize=(
            9,
            6,
        )
    )

    policies = [
        (
            "risk",
            "Learned Risk",
        ),
        (
            "interaction",
            "Interaction",
        ),
        (
            "hybrid",
            "Hybrid",
        ),
        (
            "random",
            "Random",
        ),
    ]

    for policy, label in policies:

        x, y = (
            get_policy_curve(
                policy_json,
                policy,
                "unsafe_detection",
            )
        )

        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            label=label,
        )

    plt.axvline(
        40,
        linestyle="--",
        linewidth=1.2,
        label="40% verification reference",
    )

    plt.axhline(
        100,
        linestyle="--",
        linewidth=1.2,
    )

    plt.xlabel(
        "Verification cost (%)"
    )

    plt.ylabel(
        "Unsafe-adaptation detection (%)"
    )

    plt.title(
        "Safety-Cost Frontier for Adaptation Assurance"
    )

    plt.xlim(
        0,
        105,
    )

    plt.ylim(
        60,
        102,
    )

    plt.grid(
        alpha=0.25,
    )

    plt.legend()

    save_figure(
        "08_safety_cost_frontier.png"
    )


# ============================================================
# PRINT FINAL SUMMARY
# ============================================================

def print_summary(
    policy_json,
    multiseed_json,
):

    interaction_40 = (
        policy_json[
            "summary"
        ][
            "40%"
        ][
            "interaction"
        ]
    )

    risk_40 = (
        policy_json[
            "summary"
        ][
            "40%"
        ][
            "risk"
        ]
    )

    hybrid_40 = (
        policy_json[
            "summary"
        ][
            "40%"
        ][
            "hybrid"
        ]
    )

    mean_roc = (
        multiseed_json[
            "summary"
        ][
            "roc_auc"
        ][
            "mean"
        ]
        * 100
    )

    mean_verification = (
        multiseed_json[
            "summary"
        ][
            "assurance_flagged_fraction"
        ][
            "mean"
        ]
        * 100
    )

    print()
    print("=" * 120)

    print(
        "PROJECT 2 - FINAL EXPERIMENTAL SUMMARY"
    )

    print("=" * 120)

    print()

    print(
        f"Risk-model mean ROC-AUC: "
        f"{mean_roc:.2f}%"
    )

    print(
        "Risk-model assurance verification fraction: "
        f"{mean_verification:.2f}%"
    )

    print()

    print(
        "40% VERIFICATION OPERATING POINT"
    )

    print("-" * 60)

    print(
        "Learned risk:"
    )

    print(
        "  Unsafe detection: "
        f"{risk_40['unsafe_detection']['mean'] * 100:.2f}%"
    )

    print(
        "  Unsafe acceptance: "
        f"{risk_40['unsafe_acceptance']['mean'] * 100:.2f}%"
    )

    print()

    print(
        "Interaction ranking:"
    )

    print(
        "  Unsafe detection: "
        f"{interaction_40['unsafe_detection']['mean'] * 100:.2f}%"
    )

    print(
        "  Unsafe acceptance: "
        f"{interaction_40['unsafe_acceptance']['mean'] * 100:.2f}%"
    )

    print()

    print(
        "Hybrid ranking:"
    )

    print(
        "  Unsafe detection: "
        f"{hybrid_40['unsafe_detection']['mean'] * 100:.2f}%"
    )

    print(
        "  Unsafe acceptance: "
        f"{hybrid_40['unsafe_acceptance']['mean'] * 100:.2f}%"
    )

    print()

    print(
        "Primary empirical result:"
    )

    print(
        "  Interaction-ranked verification achieved "
        "100% unsafe-adaptation detection at a "
        "40% verification budget in the current "
        "10-competency experimental environment."
    )

    print()

    print(
        "Important limitation:"
    )

    print(
        "  This is an empirical result for this synthetic "
        "environment and adaptation distribution, not a "
        "universal guarantee that 40% verification will "
        "suffice for arbitrary continually adapting agents."
    )

    print()

    print("=" * 120)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 120)

    print(
        "PROJECT 2 - FINAL FIGURE GENERATION"
    )

    print("=" * 120)

    print(
        f"\nResults directory: "
        f"{RESULTS_DIR}"
    )

    print(
        f"Figures directory: "
        f"{FIGURES_DIR}"
    )

    dataset = load_json(
        DATASET_PATH
    )

    multiseed = load_json(
        MULTISEED_PATH
    )

    selective = load_json(
        SELECTIVE_PATH
    )

    policy = load_json(
        POLICY_PATH
    )

    print(
        "\nGenerating figures...\n"
    )

    plot_regression_rate_by_competency(
        dataset
    )

    plot_unsafe_detection(
        policy
    )

    plot_unsafe_acceptance(
        policy
    )

    plot_regression_recall(
        selective
    )

    plot_severity_capture(
        selective
    )

    plot_multiseed_roc_auc(
        multiseed
    )

    plot_multiseed_verification_fraction(
        multiseed
    )

    plot_safety_cost_frontier(
        policy
    )

    print_summary(
        policy,
        multiseed,
    )

    print(
        f"\nFigure generation complete.\n"
        f"Check: {FIGURES_DIR}"
    )


if __name__ == "__main__":
    main()