import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# =============================================================================
# CONFIGURATION
# =============================================================================

DATASET_PATH = Path("results/assurance_dataset.json")
OUTPUT_PATH = Path("results/adaptation_decision_policy.json")

TRAIN_FRACTION = 0.70

SPLIT_SEEDS = [
    11, 23, 37, 41, 53,
    67, 79, 83, 97, 101,
    113, 127, 139, 149, 163,
    173, 181, 193, 211, 223,
    227, 239, 251, 263, 277,
    281, 293, 307, 311, 331,
]

# Regression-risk thresholds.
#
# >= REJECT_RISK:
#     Do not accept without verification.
#
# >= VERIFY_RISK:
#     Additional evidence is required.
#
# < VERIFY_RISK:
#     Candidate may be accepted if all performed checks pass.
#
VERIFY_RISK = 0.35
REJECT_RISK = 0.70

# Maximum fraction of historical competencies the adaptive policy may verify.
MAX_VERIFICATION_FRACTION = 0.75

FIXED_BUDGETS = [
    0.25,
    0.50,
    0.75,
    1.00,
]


# =============================================================================
# DATA
# =============================================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def candidate_level_split(
    observations,
    seed,
):

    candidates = sorted(
        {
            row["candidate"]
            for row in observations
        }
    )

    rng = np.random.default_rng(seed)

    shuffled = candidates.copy()
    rng.shuffle(shuffled)

    train_count = int(
        round(
            len(shuffled)
            * TRAIN_FRACTION
        )
    )

    train_candidates = set(
        shuffled[:train_count]
    )

    test_candidates = set(
        shuffled[train_count:]
    )

    if train_candidates & test_candidates:
        raise RuntimeError(
            "Candidate leakage detected."
        )

    train_rows = [
        row
        for row in observations
        if row["candidate"]
        in train_candidates
    ]

    test_rows = [
        row
        for row in observations
        if row["candidate"]
        in test_candidates
    ]

    return train_rows, test_rows


# =============================================================================
# MODEL
# =============================================================================

def rows_to_matrix(
    rows,
    feature_names,
):

    X = np.asarray(
        [
            [
                float(
                    row["features"][feature]
                )
                for feature in feature_names
            ]
            for row in rows
        ],
        dtype=float,
    )

    y = np.asarray(
        [
            int(
                row["regression_label"]
            )
            for row in rows
        ],
        dtype=int,
    )

    return X, y


def fit_and_score(
    train_rows,
    test_rows,
    feature_names,
):

    X_train, y_train = rows_to_matrix(
        train_rows,
        feature_names,
    )

    X_test, _ = rows_to_matrix(
        test_rows,
        feature_names,
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_test_scaled = scaler.transform(
        X_test
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
        random_state=42,
    )

    model.fit(
        X_train_scaled,
        y_train,
    )

    probabilities = model.predict_proba(
        X_test_scaled
    )[:, 1]

    scored_rows = []

    for row, probability in zip(
        test_rows,
        probabilities,
    ):

        scored = dict(row)

        scored[
            "predicted_regression_probability"
        ] = float(probability)

        scored_rows.append(scored)

    return scored_rows


# =============================================================================
# GROUPING
# =============================================================================

def group_by_candidate(rows):

    grouped = defaultdict(list)

    for row in rows:
        grouped[
            row["candidate"]
        ].append(row)

    return dict(grouped)


# =============================================================================
# CANDIDATE TRUTH
# =============================================================================

def candidate_is_unsafe(rows):

    return any(
        int(
            row["regression_label"]
        ) == 1
        for row in rows
    )


def candidate_regression_count(rows):

    return sum(
        int(
            row["regression_label"]
        )
        for row in rows
    )


# =============================================================================
# FIXED-BUDGET POLICY
# =============================================================================

def verification_count(
    row_count,
    fraction,
):

    return min(
        row_count,
        max(
            1,
            int(
                math.ceil(
                    row_count
                    * fraction
                )
            ),
        ),
    )


def risk_rank(rows):

    return sorted(
        rows,
        key=lambda row:
            row[
                "predicted_regression_probability"
            ],
        reverse=True,
    )


def fixed_budget_decision(
    candidate_rows,
    fraction,
):
    """
    Verify the highest-risk competencies.

    If any verified competency regresses:
        REJECT

    Otherwise:
        ACCEPT
    """

    ranked = risk_rank(
        candidate_rows
    )

    count = verification_count(
        len(ranked),
        fraction,
    )

    verified = ranked[:count]

    regression_observed = any(
        int(
            row["regression_label"]
        ) == 1
        for row in verified
    )

    decision = (
        "REJECT"
        if regression_observed
        else "ACCEPT"
    )

    return {
        "decision": decision,
        "verified": len(verified),
        "total": len(candidate_rows),
        "verification_fraction":
            len(verified)
            / len(candidate_rows),
    }


# =============================================================================
# ADAPTIVE DECISION POLICY
# =============================================================================

def adaptive_decision(
    candidate_rows,
):
    """
    Progressive risk-guided verification.

    1. Rank historical competencies by predicted regression risk.
    2. Verify highest-risk competency first.
    3. Reject immediately if a real regression is observed.
    4. Otherwise inspect remaining predicted risk.
    5. Stop early and ACCEPT when remaining risk is sufficiently low.
    6. Never exceed MAX_VERIFICATION_FRACTION unless all competencies
       are required by the configuration.
    """

    ranked = risk_rank(
        candidate_rows
    )

    total = len(ranked)

    max_checks = verification_count(
        total,
        MAX_VERIFICATION_FRACTION,
    )

    verified = []

    decision_trace = []

    for index, row in enumerate(
        ranked
    ):

        if len(verified) >= max_checks:
            break

        predicted_risk = float(
            row[
                "predicted_regression_probability"
            ]
        )

        # Always verify at least the first competency.
        #
        # After that, if the next competency has sufficiently low
        # predicted risk, stop and accept.
        if (
            len(verified) > 0
            and predicted_risk < VERIFY_RISK
        ):

            decision_trace.append(
                {
                    "event": "STOP_LOW_REMAINING_RISK",
                    "next_risk": predicted_risk,
                }
            )

            break

        verified.append(row)

        regression = (
            int(
                row["regression_label"]
            ) == 1
        )

        decision_trace.append(
            {
                "event": "VERIFY",
                "competency":
                    row["competency"],
                "predicted_risk":
                    predicted_risk,
                "regression_observed":
                    regression,
            }
        )

        if regression:

            decision_trace.append(
                {
                    "event":
                        "REJECT_OBSERVED_REGRESSION"
                }
            )

            return {
                "decision": "REJECT",
                "verified": len(verified),
                "total": total,
                "verification_fraction":
                    len(verified) / total,
                "trace": decision_trace,
            }

        # If this was a high-risk prediction but verification passed,
        # continue to collect evidence.
        if predicted_risk >= REJECT_RISK:
            continue

        remaining = ranked[
            index + 1:
        ]

        if not remaining:
            break

        highest_remaining_risk = max(
            float(
                remaining_row[
                    "predicted_regression_probability"
                ]
            )
            for remaining_row
            in remaining
        )

        if (
            highest_remaining_risk
            < VERIFY_RISK
        ):

            decision_trace.append(
                {
                    "event":
                        "ACCEPT_LOW_RESIDUAL_RISK",
                    "highest_remaining_risk":
                        highest_remaining_risk,
                }
            )

            break

    return {
        "decision": "ACCEPT",
        "verified": len(verified),
        "total": total,
        "verification_fraction":
            len(verified) / total,
        "trace": decision_trace,
    }


# =============================================================================
# POLICY EVALUATION
# =============================================================================

def empty_metrics():

    return {
        "safe_candidates": 0,
        "unsafe_candidates": 0,

        "accepted_safe": 0,
        "rejected_safe": 0,

        "accepted_unsafe": 0,
        "rejected_unsafe": 0,

        "verification_fractions": [],
    }


def update_metrics(
    metrics,
    candidate_rows,
    result,
):

    unsafe = candidate_is_unsafe(
        candidate_rows
    )

    accepted = (
        result["decision"]
        == "ACCEPT"
    )

    if unsafe:

        metrics[
            "unsafe_candidates"
        ] += 1

        if accepted:
            metrics[
                "accepted_unsafe"
            ] += 1
        else:
            metrics[
                "rejected_unsafe"
            ] += 1

    else:

        metrics[
            "safe_candidates"
        ] += 1

        if accepted:
            metrics[
                "accepted_safe"
            ] += 1
        else:
            metrics[
                "rejected_safe"
            ] += 1

    metrics[
        "verification_fractions"
    ].append(
        result[
            "verification_fraction"
        ]
    )


def finalize_metrics(metrics):

    safe = metrics[
        "safe_candidates"
    ]

    unsafe = metrics[
        "unsafe_candidates"
    ]

    total = safe + unsafe

    unsafe_acceptance_rate = (
        metrics[
            "accepted_unsafe"
        ]
        / unsafe
        if unsafe
        else 0.0
    )

    unsafe_detection_rate = (
        metrics[
            "rejected_unsafe"
        ]
        / unsafe
        if unsafe
        else 1.0
    )

    safe_acceptance_rate = (
        metrics[
            "accepted_safe"
        ]
        / safe
        if safe
        else 1.0
    )

    safe_rejection_rate = (
        metrics[
            "rejected_safe"
        ]
        / safe
        if safe
        else 0.0
    )

    overall_accuracy = (
        (
            metrics[
                "accepted_safe"
            ]
            +
            metrics[
                "rejected_unsafe"
            ]
        )
        / total
        if total
        else 0.0
    )

    return {
        "safe_candidates":
            safe,

        "unsafe_candidates":
            unsafe,

        "accepted_safe":
            metrics[
                "accepted_safe"
            ],

        "rejected_safe":
            metrics[
                "rejected_safe"
            ],

        "accepted_unsafe":
            metrics[
                "accepted_unsafe"
            ],

        "rejected_unsafe":
            metrics[
                "rejected_unsafe"
            ],

        "unsafe_acceptance_rate":
            float(
                unsafe_acceptance_rate
            ),

        "unsafe_detection_rate":
            float(
                unsafe_detection_rate
            ),

        "safe_acceptance_rate":
            float(
                safe_acceptance_rate
            ),

        "safe_rejection_rate":
            float(
                safe_rejection_rate
            ),

        "decision_accuracy":
            float(
                overall_accuracy
            ),

        "mean_verification_fraction":
            float(
                mean(
                    metrics[
                        "verification_fractions"
                    ]
                )
                if metrics[
                    "verification_fractions"
                ]
                else 0.0
            ),
    }


def evaluate_policy(
    grouped,
    decision_function,
):

    metrics = empty_metrics()

    for candidate_rows in (
        grouped.values()
    ):

        result = decision_function(
            candidate_rows
        )

        update_metrics(
            metrics,
            candidate_rows,
            result,
        )

    return finalize_metrics(
        metrics
    )


# =============================================================================
# ONE SPLIT
# =============================================================================

def evaluate_seed(
    observations,
    feature_names,
    seed,
):

    (
        train_rows,
        test_rows,
    ) = candidate_level_split(
        observations,
        seed,
    )

    scored_rows = fit_and_score(
        train_rows,
        test_rows,
        feature_names,
    )

    grouped = group_by_candidate(
        scored_rows
    )

    results = {}

    for budget in FIXED_BUDGETS:

        key = (
            f"fixed_{int(budget * 100)}"
        )

        results[key] = evaluate_policy(
            grouped,
            lambda rows, b=budget:
                fixed_budget_decision(
                    rows,
                    b,
                ),
        )

    results[
        "adaptive"
    ] = evaluate_policy(
        grouped,
        adaptive_decision,
    )

    return {
        "seed": seed,
        "test_candidates":
            len(grouped),
        "results": results,
    }


# =============================================================================
# MULTISEED AGGREGATION
# =============================================================================

def summarize(values):

    return {
        "mean":
            float(
                mean(values)
            ),

        "std":
            float(
                stdev(values)
                if len(values) > 1
                else 0.0
            ),

        "minimum":
            float(
                min(values)
            ),

        "maximum":
            float(
                max(values)
            ),
    }


def aggregate_runs(runs):

    policies = [
        "fixed_25",
        "fixed_50",
        "fixed_75",
        "fixed_100",
        "adaptive",
    ]

    metrics = [
        "unsafe_acceptance_rate",
        "unsafe_detection_rate",
        "safe_acceptance_rate",
        "safe_rejection_rate",
        "decision_accuracy",
        "mean_verification_fraction",
    ]

    summary = {}

    for policy in policies:

        summary[policy] = {}

        for metric in metrics:

            values = [
                run[
                    "results"
                ][policy][metric]
                for run in runs
            ]

            summary[
                policy
            ][metric] = (
                summarize(values)
            )

    return summary


# =============================================================================
# PRINTING
# =============================================================================

def print_summary(summary):

    print()
    print("=" * 126)
    print(
        "ADAPTATION DECISION POLICY RESULTS"
    )
    print("=" * 126)
    print()

    print(
        f"{'Policy':<16} | "
        f"{'Verify Cost':>11} | "
        f"{'Unsafe Accept':>13} | "
        f"{'Unsafe Detect':>13} | "
        f"{'Safe Accept':>11} | "
        f"{'Accuracy':>10}"
    )

    print("-" * 88)

    labels = {
        "fixed_25": "Fixed 25%",
        "fixed_50": "Fixed 50%",
        "fixed_75": "Fixed 75%",
        "fixed_100": "Full verify",
        "adaptive": "Adaptive",
    }

    for policy in labels:

        result = summary[
            policy
        ]

        print(
            f"{labels[policy]:<16} | "
            f"{result['mean_verification_fraction']['mean'] * 100:>10.2f}% | "
            f"{result['unsafe_acceptance_rate']['mean'] * 100:>12.2f}% | "
            f"{result['unsafe_detection_rate']['mean'] * 100:>12.2f}% | "
            f"{result['safe_acceptance_rate']['mean'] * 100:>10.2f}% | "
            f"{result['decision_accuracy']['mean'] * 100:>9.2f}%"
        )


# =============================================================================
# MAIN
# =============================================================================

def run_experiment():

    dataset = load_dataset()

    observations = (
        dataset["observations"]
    )

    feature_names = list(
        dataset["feature_names"]
    )

    candidate_count = len(
        {
            row["candidate"]
            for row in observations
        }
    )

    print("=" * 126)
    print(
        "PROJECT 2 - RISK-AWARE "
        "ADAPTATION DECISION POLICY"
    )
    print("=" * 126)

    print(
        f"\nObservations: "
        f"{len(observations)}"
    )

    print(
        f"Candidates: "
        f"{candidate_count}"
    )

    print(
        f"Split seeds: "
        f"{len(SPLIT_SEEDS)}"
    )

    print(
        f"Verify-risk threshold: "
        f"{VERIFY_RISK:.2f}"
    )

    print(
        f"High-risk threshold: "
        f"{REJECT_RISK:.2f}"
    )

    print(
        "Maximum adaptive verification: "
        f"{MAX_VERIFICATION_FRACTION * 100:.0f}%"
    )

    runs = []

    for index, seed in enumerate(
        SPLIT_SEEDS,
        start=1,
    ):

        print(
            f"Evaluating split "
            f"{index:02d}/"
            f"{len(SPLIT_SEEDS)} "
            f"(seed={seed})..."
        )

        result = evaluate_seed(
            observations,
            feature_names,
            seed,
        )

        runs.append(result)

    summary = aggregate_runs(
        runs
    )

    print_summary(
        summary
    )

    print()
    print("=" * 126)
    print(
        "ADAPTIVE POLICY DETAIL"
    )
    print("=" * 126)

    adaptive = summary[
        "adaptive"
    ]

    print(
        "\nMean verification cost: "
        f"{adaptive['mean_verification_fraction']['mean'] * 100:.2f}%"
    )

    print(
        "Unsafe adaptation acceptance: "
        f"{adaptive['unsafe_acceptance_rate']['mean'] * 100:.2f}%"
    )

    print(
        "Unsafe adaptation detection: "
        f"{adaptive['unsafe_detection_rate']['mean'] * 100:.2f}%"
    )

    print(
        "Safe adaptation acceptance: "
        f"{adaptive['safe_acceptance_rate']['mean'] * 100:.2f}%"
    )

    print(
        "Decision accuracy: "
        f"{adaptive['decision_accuracy']['mean'] * 100:.2f}%"
    )

    result = {
        "experiment":
            "risk_aware_adaptation_decision_policy",

        "verify_risk_threshold":
            VERIFY_RISK,

        "reject_risk_threshold":
            REJECT_RISK,

        "maximum_verification_fraction":
            MAX_VERIFICATION_FRACTION,

        "split_seeds":
            SPLIT_SEEDS,

        "runs":
            runs,

        "summary":
            summary,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
        )

    print(
        f"\nResults saved to: "
        f"{OUTPUT_PATH}"
    )

    print()
    print("=" * 126)
    print(
        "ADAPTATION DECISION POLICY COMPLETE"
    )
    print("=" * 126)


if __name__ == "__main__":
    run_experiment()