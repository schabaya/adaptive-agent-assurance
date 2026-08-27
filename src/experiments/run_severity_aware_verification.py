import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# =============================================================================
# CONFIGURATION
# =============================================================================

DATASET_PATH = Path("results/assurance_dataset.json")

OUTPUT_PATH = Path(
    "results/severity_aware_verification.json"
)

TRAIN_FRACTION = 0.70

SPLIT_SEEDS = [
    11, 23, 37, 41, 53,
    67, 79, 83, 97, 101,
    113, 127, 139, 149, 163,
    173, 181, 193, 211, 223,
    227, 239, 251, 263, 277,
    281, 293, 307, 311, 331,
]

VERIFICATION_BUDGETS = [
    0.25,
    0.50,
    0.75,
    1.00,
]

RANDOM_REPEATS = 100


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

    candidates = candidates.copy()
    rng.shuffle(candidates)

    train_count = int(
        round(
            len(candidates)
            * TRAIN_FRACTION
        )
    )

    train_candidates = set(
        candidates[:train_count]
    )

    test_candidates = set(
        candidates[train_count:]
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
# MATRICES
# =============================================================================

def feature_matrix(
    rows,
    feature_names,
):

    return np.asarray(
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


def regression_labels(rows):

    return np.asarray(
        [
            int(
                row["regression_label"]
            )
            for row in rows
        ],
        dtype=int,
    )


def severity_targets(rows):

    return np.asarray(
        [
            max(
                0.0,
                float(
                    row["performance_drop"]
                ),
            )
            for row in rows
        ],
        dtype=float,
    )


# =============================================================================
# RISK + SEVERITY MODELS
# =============================================================================

def score_test_rows(
    train_rows,
    test_rows,
    feature_names,
):
    """
    Model 1:
        Estimate P(regression).

    Model 2:
        Estimate severity conditional on regression.

    Expected harm:
        P(regression) * predicted severity.
    """

    X_train = feature_matrix(
        train_rows,
        feature_names,
    )

    X_test = feature_matrix(
        test_rows,
        feature_names,
    )

    y_train = regression_labels(
        train_rows
    )

    severity_train = severity_targets(
        train_rows
    )

    # -------------------------------------------------------------------------
    # Binary regression-risk model
    # -------------------------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = (
        scaler.fit_transform(
            X_train
        )
    )

    X_test_scaled = (
        scaler.transform(
            X_test
        )
    )

    risk_model = LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
        random_state=42,
    )

    risk_model.fit(
        X_train_scaled,
        y_train,
    )

    risk_probabilities = (
        risk_model.predict_proba(
            X_test_scaled
        )[:, 1]
    )

    # -------------------------------------------------------------------------
    # Conditional severity model
    #
    # Train only on historical rows that actually regressed.
    # This estimates E[drop | regression].
    # -------------------------------------------------------------------------

    positive_mask = (
        y_train == 1
    )

    positive_X = (
        X_train[
            positive_mask
        ]
    )

    positive_severity = (
        severity_train[
            positive_mask
        ]
    )

    if len(positive_X) < 2:
        raise RuntimeError(
            "Insufficient regression examples "
            "to train severity model."
        )

    severity_model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
    )

    severity_model.fit(
        positive_X,
        positive_severity,
    )

    predicted_severity = (
        severity_model.predict(
            X_test
        )
    )

    predicted_severity = np.maximum(
        predicted_severity,
        0.0,
    )

    expected_harm = (
        risk_probabilities
        * predicted_severity
    )

    scored_rows = []

    for (
        row,
        risk_probability,
        severity,
        harm,
    ) in zip(
        test_rows,
        risk_probabilities,
        predicted_severity,
        expected_harm,
    ):

        scored = dict(row)

        scored[
            "predicted_regression_probability"
        ] = float(
            risk_probability
        )

        scored[
            "predicted_regression_severity"
        ] = float(
            severity
        )

        scored[
            "predicted_expected_harm"
        ] = float(
            harm
        )

        scored_rows.append(
            scored
        )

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
# RANKING POLICIES
# =============================================================================

def risk_rank(rows):

    return sorted(
        rows,
        key=lambda row:
            row[
                "predicted_regression_probability"
            ],
        reverse=True,
    )


def severity_aware_rank(rows):

    return sorted(
        rows,
        key=lambda row:
            row[
                "predicted_expected_harm"
            ],
        reverse=True,
    )


def interaction_rank(rows):

    return sorted(
        rows,
        key=lambda row:
            float(
                row["features"][
                    "interaction_score"
                ]
            ),
        reverse=True,
    )


def oracle_rank(rows):

    return sorted(
        rows,
        key=lambda row: (
            float(
                row["performance_drop"]
            ),
            int(
                row["regression_label"]
            ),
        ),
        reverse=True,
    )


# =============================================================================
# SELECTION
# =============================================================================

def verification_count(
    competency_count,
    budget,
):

    return min(
        competency_count,
        max(
            1,
            int(
                math.ceil(
                    competency_count
                    * budget
                )
            ),
        ),
    )


def select_ranked(
    ranked_rows,
    budget,
):

    count = verification_count(
        len(ranked_rows),
        budget,
    )

    return ranked_rows[:count]


# =============================================================================
# METRICS
# =============================================================================

def empty_accumulator():

    return {
        "total_regressions": 0,
        "detected_regressions": 0,

        "total_unsafe_candidates": 0,
        "detected_unsafe_candidates": 0,

        "total_regression_severity": 0.0,
        "captured_regression_severity": 0.0,

        "total_competencies": 0,
        "verified_competencies": 0,
    }


def update_accumulator(
    accumulator,
    candidate_rows,
    selected_rows,
):

    regressions = [
        row
        for row in candidate_rows
        if int(
            row["regression_label"]
        ) == 1
    ]

    selected_regressions = [
        row
        for row in selected_rows
        if int(
            row["regression_label"]
        ) == 1
    ]

    accumulator[
        "total_regressions"
    ] += len(regressions)

    accumulator[
        "detected_regressions"
    ] += len(
        selected_regressions
    )

    if regressions:

        accumulator[
            "total_unsafe_candidates"
        ] += 1

        if selected_regressions:

            accumulator[
                "detected_unsafe_candidates"
            ] += 1

    accumulator[
        "total_regression_severity"
    ] += sum(
        max(
            0.0,
            float(
                row["performance_drop"]
            ),
        )
        for row in regressions
    )

    accumulator[
        "captured_regression_severity"
    ] += sum(
        max(
            0.0,
            float(
                row["performance_drop"]
            ),
        )
        for row in selected_regressions
    )

    accumulator[
        "total_competencies"
    ] += len(
        candidate_rows
    )

    accumulator[
        "verified_competencies"
    ] += len(
        selected_rows
    )


def finalize_accumulator(
    accumulator,
):

    total_regressions = (
        accumulator[
            "total_regressions"
        ]
    )

    unsafe_candidates = (
        accumulator[
            "total_unsafe_candidates"
        ]
    )

    total_severity = (
        accumulator[
            "total_regression_severity"
        ]
    )

    total_competencies = (
        accumulator[
            "total_competencies"
        ]
    )

    return {
        "regression_recall":
            float(
                accumulator[
                    "detected_regressions"
                ]
                / total_regressions
                if total_regressions
                else 1.0
            ),

        "unsafe_candidate_detection":
            float(
                accumulator[
                    "detected_unsafe_candidates"
                ]
                / unsafe_candidates
                if unsafe_candidates
                else 1.0
            ),

        "severity_capture":
            float(
                accumulator[
                    "captured_regression_severity"
                ]
                / total_severity
                if total_severity > 0
                else 1.0
            ),

        "verification_fraction":
            float(
                accumulator[
                    "verified_competencies"
                ]
                / total_competencies
                if total_competencies
                else 0.0
            ),
    }


# =============================================================================
# DETERMINISTIC POLICY EVALUATION
# =============================================================================

def evaluate_ranked_policy(
    grouped,
    budget,
    ranking_function,
):

    accumulator = (
        empty_accumulator()
    )

    for candidate_rows in (
        grouped.values()
    ):

        ranked = ranking_function(
            candidate_rows
        )

        selected = select_ranked(
            ranked,
            budget,
        )

        update_accumulator(
            accumulator,
            candidate_rows,
            selected,
        )

    return finalize_accumulator(
        accumulator
    )


# =============================================================================
# RANDOM POLICY
# =============================================================================

def evaluate_random_once(
    grouped,
    budget,
    rng,
):

    accumulator = (
        empty_accumulator()
    )

    for candidate_rows in (
        grouped.values()
    ):

        count = verification_count(
            len(candidate_rows),
            budget,
        )

        indices = rng.choice(
            len(candidate_rows),
            size=count,
            replace=False,
        )

        selected = [
            candidate_rows[
                int(index)
            ]
            for index in indices
        ]

        update_accumulator(
            accumulator,
            candidate_rows,
            selected,
        )

    return finalize_accumulator(
        accumulator
    )


def evaluate_random(
    grouped,
    budget,
    seed,
):

    results = []

    for repeat in range(
        RANDOM_REPEATS
    ):

        rng = np.random.default_rng(
            seed * 10000
            + repeat
        )

        results.append(
            evaluate_random_once(
                grouped,
                budget,
                rng,
            )
        )

    keys = [
        "regression_recall",
        "unsafe_candidate_detection",
        "severity_capture",
        "verification_fraction",
    ]

    return {
        key: float(
            mean(
                result[key]
                for result in results
            )
        )
        for key in keys
    }


# =============================================================================
# ONE HELD-OUT SPLIT
# =============================================================================

def evaluate_seed(
    observations,
    feature_names,
    seed,
):

    train_rows, test_rows = (
        candidate_level_split(
            observations,
            seed,
        )
    )

    scored_rows = (
        score_test_rows(
            train_rows,
            test_rows,
            feature_names,
        )
    )

    grouped = group_by_candidate(
        scored_rows
    )

    results = {}

    for budget in (
        VERIFICATION_BUDGETS
    ):

        budget_key = (
            f"{int(budget * 100)}%"
        )

        results[budget_key] = {

            "risk_ranked":
                evaluate_ranked_policy(
                    grouped,
                    budget,
                    risk_rank,
                ),

            "severity_aware":
                evaluate_ranked_policy(
                    grouped,
                    budget,
                    severity_aware_rank,
                ),

            "interaction_ranked":
                evaluate_ranked_policy(
                    grouped,
                    budget,
                    interaction_rank,
                ),

            "random":
                evaluate_random(
                    grouped,
                    budget,
                    seed,
                ),

            "oracle":
                evaluate_ranked_policy(
                    grouped,
                    budget,
                    oracle_rank,
                ),
        }

    return {
        "seed": seed,
        "test_candidates": len(grouped),
        "test_rows": len(scored_rows),
        "results": results,
    }


# =============================================================================
# AGGREGATION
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
        "risk_ranked",
        "severity_aware",
        "interaction_ranked",
        "random",
        "oracle",
    ]

    metrics = [
        "regression_recall",
        "unsafe_candidate_detection",
        "severity_capture",
        "verification_fraction",
    ]

    summary = {}

    for budget in (
        VERIFICATION_BUDGETS
    ):

        budget_key = (
            f"{int(budget * 100)}%"
        )

        summary[budget_key] = {}

        for policy in policies:

            summary[
                budget_key
            ][policy] = {}

            for metric in metrics:

                values = [
                    run[
                        "results"
                    ][budget_key][
                        policy
                    ][metric]
                    for run in runs
                ]

                summary[
                    budget_key
                ][policy][metric] = (
                    summarize(values)
                )

    return summary


# =============================================================================
# PRINTING
# =============================================================================

def print_table(
    summary,
    metric,
    title,
):

    print()
    print("=" * 130)
    print(title)
    print("=" * 130)
    print()

    print(
        f"{'Budget':<9} | "
        f"{'Risk':>11} | "
        f"{'Severity-aware':>15} | "
        f"{'Interaction':>13} | "
        f"{'Random':>11} | "
        f"{'Oracle':>11}"
    )

    print("-" * 86)

    for budget in (
        VERIFICATION_BUDGETS
    ):

        key = (
            f"{int(budget * 100)}%"
        )

        def value(policy):

            return (
                summary[key][policy][
                    metric
                ]["mean"]
            )

        print(
            f"{key:<9} | "
            f"{value('risk_ranked') * 100:>10.2f}% | "
            f"{value('severity_aware') * 100:>14.2f}% | "
            f"{value('interaction_ranked') * 100:>12.2f}% | "
            f"{value('random') * 100:>10.2f}% | "
            f"{value('oracle') * 100:>10.2f}%"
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

    print("=" * 130)

    print(
        "PROJECT 2 - SEVERITY-AWARE "
        "SELECTIVE VERIFICATION"
    )

    print("=" * 130)

    print(
        f"\nObservations: "
        f"{len(observations)}"
    )

    print(
        "Candidates: "
        f"{len({
            row['candidate']
            for row in observations
        })}"
    )

    print(
        f"Historical competencies: "
        f"{len(
            dataset[
                'historical_competencies'
            ]
        )}"
    )

    print(
        f"Split seeds: "
        f"{len(SPLIT_SEEDS)}"
    )

    print(
        "\nScoring rule:"
    )

    print(
        "  Expected harm = "
        "P(regression) x "
        "E[performance drop | regression]"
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

    print_table(
        summary,
        "regression_recall",
        "REGRESSION DETECTION RECALL",
    )

    print_table(
        summary,
        "unsafe_candidate_detection",
        "UNSAFE ADAPTATION DETECTION",
    )

    print_table(
        summary,
        "severity_capture",
        "REGRESSION SEVERITY CAPTURE",
    )

    print()

    print("=" * 130)

    print(
        "SEVERITY-AWARE COST / BENEFIT"
    )

    print("=" * 130)

    print()

    print(
        f"{'Budget':<9} | "
        f"{'Reg Recall':>12} | "
        f"{'Unsafe Detect':>13} | "
        f"{'Severity':>11} | "
        f"{'Severity vs Risk':>17} | "
        f"{'Severity vs Random':>19}"
    )

    print("-" * 94)

    for budget in (
        VERIFICATION_BUDGETS
    ):

        key = (
            f"{int(budget * 100)}%"
        )

        severity_policy = (
            summary[key][
                "severity_aware"
            ]
        )

        risk_policy = (
            summary[key][
                "risk_ranked"
            ]
        )

        random_policy = (
            summary[key][
                "random"
            ]
        )

        severity_capture = (
            severity_policy[
                "severity_capture"
            ]["mean"]
        )

        risk_capture = (
            risk_policy[
                "severity_capture"
            ]["mean"]
        )

        random_capture = (
            random_policy[
                "severity_capture"
            ]["mean"]
        )

        print(
            f"{key:<9} | "
            f"{severity_policy['regression_recall']['mean'] * 100:>11.2f}% | "
            f"{severity_policy['unsafe_candidate_detection']['mean'] * 100:>12.2f}% | "
            f"{severity_capture * 100:>10.2f}% | "
            f"{(severity_capture - risk_capture) * 100:>+16.2f}pp | "
            f"{(severity_capture - random_capture) * 100:>+18.2f}pp"
        )

    result = {
        "experiment":
            "severity_aware_selective_verification",

        "scoring_rule":
            (
                "P(regression) * "
                "E[performance_drop | regression]"
            ),

        "train_fraction":
            TRAIN_FRACTION,

        "split_seeds":
            SPLIT_SEEDS,

        "verification_budgets":
            VERIFICATION_BUDGETS,

        "random_repeats":
            RANDOM_REPEATS,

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

    print("=" * 130)

    print(
        "SEVERITY-AWARE VERIFICATION "
        "BENCHMARK COMPLETE"
    )

    print("=" * 130)


if __name__ == "__main__":

    run_experiment()