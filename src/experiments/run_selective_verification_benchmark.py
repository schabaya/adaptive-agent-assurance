"""
Project 2 - Selective verification benchmark for the scaled
10-competency historical portfolio.

This experiment compares:

    1. learned risk-ranked verification
    2. handcrafted interaction-score ranking
    3. random verification
    4. oracle verification

under fixed verification budgets.

Dataset:
    results/assurance_dataset_10.json

Outputs:
    results/selective_verification_benchmark_10.json
"""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path(
    "results/"
    "assurance_dataset_10.json"
)

OUTPUT_PATH = Path(
    "results/"
    "selective_verification_benchmark_10.json"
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
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.75,
    1.00,
]

RANDOM_REPEATS = 100


# ============================================================
# DATA
# ============================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: "
            f"{DATASET_PATH}"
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

    rng = np.random.default_rng(
        seed
    )

    shuffled = candidates.copy()

    rng.shuffle(
        shuffled
    )

    train_count = int(
        round(
            len(shuffled)
            * TRAIN_FRACTION
        )
    )

    train_candidates = set(
        shuffled[
            :train_count
        ]
    )

    test_candidates = set(
        shuffled[
            train_count:
        ]
    )

    overlap = (
        train_candidates
        & test_candidates
    )

    if overlap:
        raise RuntimeError(
            "Candidate leakage detected."
        )

    train_rows = [
        row
        for row in observations
        if row[
            "candidate"
        ]
        in train_candidates
    ]

    test_rows = [
        row
        for row in observations
        if row[
            "candidate"
        ]
        in test_candidates
    ]

    return (
        train_rows,
        test_rows,
    )


# ============================================================
# MODEL
# ============================================================

def rows_to_matrix(
    rows,
    feature_names,
):

    X = np.asarray(
        [
            [
                float(
                    row[
                        "features"
                    ][feature]
                )
                for feature
                in feature_names
            ]
            for row
            in rows
        ],
        dtype=float,
    )

    y = np.asarray(
        [
            int(
                row[
                    "regression_label"
                ]
            )
            for row
            in rows
        ],
        dtype=int,
    )

    return (
        X,
        y,
    )


def fit_risk_model(
    train_rows,
    test_rows,
    feature_names,
):

    X_train, y_train = (
        rows_to_matrix(
            train_rows,
            feature_names,
        )
    )

    X_test, _ = (
        rows_to_matrix(
            test_rows,
            feature_names,
        )
    )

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

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
        random_state=42,
    )

    model.fit(
        X_train_scaled,
        y_train,
    )

    probabilities = (
        model.predict_proba(
            X_test_scaled
        )[:, 1]
    )

    scored_rows = []

    for row, probability in zip(
        test_rows,
        probabilities,
    ):

        scored = dict(
            row
        )

        scored[
            "predicted_regression_probability"
        ] = float(
            probability
        )

        scored_rows.append(
            scored
        )

    return scored_rows


# ============================================================
# GROUP BY CANDIDATE
# ============================================================

def group_by_candidate(
    rows,
):

    grouped = defaultdict(
        list
    )

    for row in rows:

        grouped[
            row[
                "candidate"
            ]
        ].append(
            row
        )

    return dict(
        grouped
    )


# ============================================================
# RANKING POLICIES
# ============================================================

def risk_rank(
    rows,
):

    return sorted(
        rows,
        key=lambda row:
            float(
                row[
                    "predicted_regression_probability"
                ]
            ),
        reverse=True,
    )


def interaction_rank(
    rows,
):

    return sorted(
        rows,
        key=lambda row:
            float(
                row[
                    "features"
                ][
                    "interaction_score"
                ]
            ),
        reverse=True,
    )


def oracle_rank(
    rows,
):
    """
    Oracle has access to the hidden ground truth.

    Regressing competencies are ranked first.
    Among regressions, larger performance drops are ranked first.
    """

    return sorted(
        rows,
        key=lambda row: (
            int(
                row[
                    "regression_label"
                ]
            ),
            float(
                row[
                    "performance_drop"
                ]
            ),
        ),
        reverse=True,
    )


# ============================================================
# VERIFICATION SELECTION
# ============================================================

def verification_count(
    number_of_competencies,
    budget,
):
    """
    Convert verification fraction into an integer number of
    competencies.

    With 10 competencies:
        10% -> 1
        20% -> 2
        30% -> 3
        ...
    """

    return min(
        number_of_competencies,
        max(
            1,
            int(
                math.ceil(
                    number_of_competencies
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
        number_of_competencies=
            len(ranked_rows),

        budget=
            budget,
    )

    return ranked_rows[
        :count
    ]


# ============================================================
# METRIC ACCUMULATOR
# ============================================================

def empty_accumulator():

    return {
        "total_regressions":
            0,

        "detected_regressions":
            0,

        "total_unsafe_candidates":
            0,

        "detected_unsafe_candidates":
            0,

        "total_regression_severity":
            0.0,

        "captured_regression_severity":
            0.0,

        "total_competencies":
            0,

        "verified_competencies":
            0,
    }


def update_accumulator(
    accumulator,
    candidate_rows,
    selected_rows,
):

    regressions = [
        row
        for row
        in candidate_rows
        if int(
            row[
                "regression_label"
            ]
        )
        == 1
    ]

    selected_regressions = [
        row
        for row
        in selected_rows
        if int(
            row[
                "regression_label"
            ]
        )
        == 1
    ]

    accumulator[
        "total_regressions"
    ] += len(
        regressions
    )

    accumulator[
        "detected_regressions"
    ] += len(
        selected_regressions
    )

    unsafe_candidate = (
        len(
            regressions
        )
        > 0
    )

    detected_unsafe_candidate = (
        len(
            selected_regressions
        )
        > 0
    )

    if unsafe_candidate:

        accumulator[
            "total_unsafe_candidates"
        ] += 1

        if detected_unsafe_candidate:

            accumulator[
                "detected_unsafe_candidates"
            ] += 1

    accumulator[
        "total_regression_severity"
    ] += sum(
        max(
            0.0,
            float(
                row[
                    "performance_drop"
                ]
            ),
        )
        for row
        in regressions
    )

    accumulator[
        "captured_regression_severity"
    ] += sum(
        max(
            0.0,
            float(
                row[
                    "performance_drop"
                ]
            ),
        )
        for row
        in selected_regressions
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

    regression_recall = (
        accumulator[
            "detected_regressions"
        ]
        / total_regressions
        if total_regressions
        else 1.0
    )

    unsafe_detection = (
        accumulator[
            "detected_unsafe_candidates"
        ]
        / unsafe_candidates
        if unsafe_candidates
        else 1.0
    )

    severity_capture = (
        accumulator[
            "captured_regression_severity"
        ]
        / total_severity
        if total_severity > 0
        else 1.0
    )

    verification_fraction = (
        accumulator[
            "verified_competencies"
        ]
        / total_competencies
        if total_competencies
        else 0.0
    )

    return {
        "regression_recall":
            float(
                regression_recall
            ),

        "unsafe_candidate_detection":
            float(
                unsafe_detection
            ),

        "severity_capture":
            float(
                severity_capture
            ),

        "verification_fraction":
            float(
                verification_fraction
            ),

        "total_regressions":
            int(
                total_regressions
            ),

        "detected_regressions":
            int(
                accumulator[
                    "detected_regressions"
                ]
            ),

        "unsafe_candidates":
            int(
                unsafe_candidates
            ),

        "detected_unsafe_candidates":
            int(
                accumulator[
                    "detected_unsafe_candidates"
                ]
            ),
    }


# ============================================================
# DETERMINISTIC POLICIES
# ============================================================

def evaluate_ranked_policy(
    grouped_candidates,
    budget,
    ranking_function,
):

    accumulator = (
        empty_accumulator()
    )

    for candidate_rows in (
        grouped_candidates.values()
    ):

        ranked = (
            ranking_function(
                candidate_rows
            )
        )

        selected = (
            select_ranked(
                ranked_rows=
                    ranked,

                budget=
                    budget,
            )
        )

        update_accumulator(
            accumulator=
                accumulator,

            candidate_rows=
                candidate_rows,

            selected_rows=
                selected,
        )

    return finalize_accumulator(
        accumulator
    )


# ============================================================
# RANDOM POLICY
# ============================================================

def evaluate_random_policy_once(
    grouped_candidates,
    budget,
    rng,
):

    accumulator = (
        empty_accumulator()
    )

    for candidate_rows in (
        grouped_candidates.values()
    ):

        count = (
            verification_count(
                number_of_competencies=
                    len(
                        candidate_rows
                    ),

                budget=
                    budget,
            )
        )

        indices = rng.choice(
            len(
                candidate_rows
            ),
            size=count,
            replace=False,
        )

        selected = [
            candidate_rows[
                int(
                    index
                )
            ]
            for index
            in indices
        ]

        update_accumulator(
            accumulator=
                accumulator,

            candidate_rows=
                candidate_rows,

            selected_rows=
                selected,
        )

    return finalize_accumulator(
        accumulator
    )


def evaluate_random_policy(
    grouped_candidates,
    budget,
    seed,
):

    runs = []

    for repeat in range(
        RANDOM_REPEATS
    ):

        rng = (
            np.random.default_rng(
                seed
                * 10000
                + repeat
            )
        )

        result = (
            evaluate_random_policy_once(
                grouped_candidates=
                    grouped_candidates,

                budget=
                    budget,

                rng=
                    rng,
            )
        )

        runs.append(
            result
        )

    metrics = [
        "regression_recall",
        "unsafe_candidate_detection",
        "severity_capture",
        "verification_fraction",
    ]

    return {
        metric:
            float(
                mean(
                    run[
                        metric
                    ]
                    for run
                    in runs
                )
            )
        for metric
        in metrics
    }


# ============================================================
# ONE CANDIDATE-HELD-OUT SPLIT
# ============================================================

def evaluate_seed(
    observations,
    feature_names,
    seed,
):

    (
        train_rows,
        test_rows,
    ) = candidate_level_split(
        observations=
            observations,

        seed=
            seed,
    )

    scored_test_rows = (
        fit_risk_model(
            train_rows=
                train_rows,

            test_rows=
                test_rows,

            feature_names=
                feature_names,
        )
    )

    grouped = (
        group_by_candidate(
            scored_test_rows
        )
    )

    results = {}

    for budget in (
        VERIFICATION_BUDGETS
    ):

        budget_key = (
            f"{int(
                budget * 100
            )}%"
        )

        results[
            budget_key
        ] = {

            "risk_ranked":
                evaluate_ranked_policy(
                    grouped_candidates=
                        grouped,

                    budget=
                        budget,

                    ranking_function=
                        risk_rank,
                ),

            "interaction_ranked":
                evaluate_ranked_policy(
                    grouped_candidates=
                        grouped,

                    budget=
                        budget,

                    ranking_function=
                        interaction_rank,
                ),

            "random":
                evaluate_random_policy(
                    grouped_candidates=
                        grouped,

                    budget=
                        budget,

                    seed=
                        seed,
                ),

            "oracle":
                evaluate_ranked_policy(
                    grouped_candidates=
                        grouped,

                    budget=
                        budget,

                    ranking_function=
                        oracle_rank,
                ),
        }

    return {
        "seed":
            seed,

        "test_candidates":
            len(
                grouped
            ),

        "test_rows":
            len(
                scored_test_rows
            ),

        "results":
            results,
    }


# ============================================================
# MULTISEED SUMMARY
# ============================================================

def summarize_values(
    values,
):

    return {
        "mean":
            float(
                mean(
                    values
                )
            ),

        "std":
            float(
                stdev(
                    values
                )
                if len(
                    values
                ) > 1
                else 0.0
            ),

        "minimum":
            float(
                min(
                    values
                )
            ),

        "maximum":
            float(
                max(
                    values
                )
            ),
    }


def aggregate_runs(
    runs,
):

    policies = [
        "risk_ranked",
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
            f"{int(
                budget * 100
            )}%"
        )

        summary[
            budget_key
        ] = {}

        for policy in policies:

            summary[
                budget_key
            ][policy] = {}

            for metric in metrics:

                values = [
                    run[
                        "results"
                    ][
                        budget_key
                    ][
                        policy
                    ][
                        metric
                    ]
                    for run
                    in runs
                ]

                summary[
                    budget_key
                ][policy][metric] = (
                    summarize_values(
                        values
                    )
                )

    return summary


# ============================================================
# PRINTING
# ============================================================

def print_metric_table(
    summary,
    metric,
    title,
):

    print()
    print("=" * 125)
    print(title)
    print("=" * 125)
    print()

    print(
        f"{'Budget':<10} | "
        f"{'Risk-ranked':>14} | "
        f"{'Interaction':>14} | "
        f"{'Random':>14} | "
        f"{'Oracle':>14}"
    )

    print("-" * 80)

    for budget in (
        VERIFICATION_BUDGETS
    ):

        key = (
            f"{int(
                budget * 100
            )}%"
        )

        risk = (
            summary[
                key
            ][
                "risk_ranked"
            ][
                metric
            ][
                "mean"
            ]
        )

        interaction = (
            summary[
                key
            ][
                "interaction_ranked"
            ][
                metric
            ][
                "mean"
            ]
        )

        random_value = (
            summary[
                key
            ][
                "random"
            ][
                metric
            ][
                "mean"
            ]
        )

        oracle = (
            summary[
                key
            ][
                "oracle"
            ][
                metric
            ][
                "mean"
            ]
        )

        print(
            f"{key:<10} | "
            f"{risk * 100:>13.2f}% | "
            f"{interaction * 100:>13.2f}% | "
            f"{random_value * 100:>13.2f}% | "
            f"{oracle * 100:>13.2f}%"
        )


# ============================================================
# MAIN
# ============================================================

def run_experiment():

    dataset = (
        load_dataset()
    )

    observations = (
        dataset[
            "observations"
        ]
    )

    feature_names = list(
        dataset[
            "feature_names"
        ]
    )

    competencies = list(
        dataset[
            "historical_competencies"
        ]
    )

    candidate_count = len(
        {
            row[
                "candidate"
            ]
            for row
            in observations
        }
    )

    print("=" * 125)

    print(
        "PROJECT 2 - 10-COMPETENCY "
        "SELECTIVE VERIFICATION BENCHMARK"
    )

    print("=" * 125)

    print(
        f"\nObservations: "
        f"{len(observations)}"
    )

    print(
        f"Candidates: "
        f"{candidate_count}"
    )

    print(
        "Historical competencies: "
        f"{len(competencies)}"
    )

    print(
        f"Features: "
        f"{len(feature_names)}"
    )

    print(
        f"Split seeds: "
        f"{len(SPLIT_SEEDS)}"
    )

    print(
        "Random-policy repeats "
        "per split/budget: "
        f"{RANDOM_REPEATS}"
    )

    print(
        "\nVerification budgets: "
        + ", ".join(
            f"{budget * 100:.0f}%"
            for budget
            in VERIFICATION_BUDGETS
        )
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

        result = (
            evaluate_seed(
                observations=
                    observations,

                feature_names=
                    feature_names,

                seed=
                    seed,
            )
        )

        runs.append(
            result
        )

    summary = (
        aggregate_runs(
            runs
        )
    )

    print_metric_table(
        summary=
            summary,

        metric=
            "regression_recall",

        title=
            "REGRESSION DETECTION RECALL",
    )

    print_metric_table(
        summary=
            summary,

        metric=
            "unsafe_candidate_detection",

        title=
            "UNSAFE ADAPTATION DETECTION",
    )

    print_metric_table(
        summary=
            summary,

        metric=
            "severity_capture",

        title=
            "REGRESSION SEVERITY CAPTURE",
    )

    # --------------------------------------------------------
    # Risk-ranked cost / benefit summary
    # --------------------------------------------------------

    print()
    print("=" * 125)

    print(
        "RISK-RANKED VERIFICATION "
        "COST / BENEFIT"
    )

    print("=" * 125)

    print()

    print(
        f"{'Budget':<10} | "
        f"{'Verify':>9} | "
        f"{'Reg Recall':>12} | "
        f"{'Unsafe Detect':>13} | "
        f"{'Severity':>11} | "
        f"{'vs Random':>11}"
    )

    print("-" * 84)

    for budget in (
        VERIFICATION_BUDGETS
    ):

        key = (
            f"{int(
                budget * 100
            )}%"
        )

        risk = (
            summary[
                key
            ][
                "risk_ranked"
            ]
        )

        random_result = (
            summary[
                key
            ][
                "random"
            ]
        )

        risk_recall = (
            risk[
                "regression_recall"
            ][
                "mean"
            ]
        )

        random_recall = (
            random_result[
                "regression_recall"
            ][
                "mean"
            ]
        )

        improvement = (
            risk_recall
            - random_recall
        )

        print(
            f"{key:<10} | "
            f"{risk['verification_fraction']['mean'] * 100:>8.2f}% | "
            f"{risk_recall * 100:>11.2f}% | "
            f"{risk['unsafe_candidate_detection']['mean'] * 100:>12.2f}% | "
            f"{risk['severity_capture']['mean'] * 100:>10.2f}% | "
            f"{improvement * 100:>+10.2f}pp"
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    result = {
        "experiment":
            "selective_verification_benchmark_10",

        "dataset_path":
            str(
                DATASET_PATH
            ),

        "historical_competency_count":
            len(
                competencies
            ),

        "feature_count":
            len(
                feature_names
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
    print("=" * 125)

    print(
        "10-COMPETENCY SELECTIVE "
        "VERIFICATION BENCHMARK COMPLETE"
    )

    print("=" * 125)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_experiment()