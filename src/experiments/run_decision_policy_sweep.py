"""
Project 2 - 10-Competency Adaptation Decision Policy Sweep

Purpose
-------
Evaluate how much selective historical verification is required
to safely accept or reject a proposed adaptation.

Policies compared:
    1. Learned regression-risk ranking
    2. Handcrafted interaction-score ranking
    3. Hybrid risk + interaction ranking
    4. Random verification
    5. Full verification

The key candidate-level question is:

    Can we detect unsafe adaptations without exhaustively
    re-testing all historical competencies?

Dataset:
    results/assurance_dataset_10.json

Output:
    results/decision_policy_sweep_10.json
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
    "results/assurance_dataset_10.json"
)

OUTPUT_PATH = Path(
    "results/decision_policy_sweep_10.json"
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

# Exact budgets for a 10-competency portfolio.
# Each increment corresponds to one additional competency.
VERIFICATION_BUDGETS = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    1.00,
]

RANDOM_REPEATS = 100

# Weight given to learned risk in the hybrid score.
# Remaining weight goes to the interaction score.
HYBRID_RISK_WEIGHT = 0.70


# ============================================================
# LOAD DATASET
# ============================================================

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


# ============================================================
# CANDIDATE-LEVEL SPLIT
# ============================================================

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
        if row["candidate"]
        in train_candidates
    ]

    test_rows = [
        row
        for row in observations
        if row["candidate"]
        in test_candidates
    ]

    return (
        train_rows,
        test_rows,
    )


# ============================================================
# FEATURE MATRICES
# ============================================================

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


# ============================================================
# LEARNED RISK MODEL
# ============================================================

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

        scored = dict(row)

        scored[
            "predicted_regression_probability"
        ] = float(probability)

        scored_rows.append(scored)

    return scored_rows


# ============================================================
# GROUP BY ADAPTATION
# ============================================================

def group_by_candidate(rows):

    grouped = defaultdict(list)

    for row in rows:

        grouped[
            row["candidate"]
        ].append(row)

    return dict(grouped)


# ============================================================
# SCORE NORMALIZATION
# ============================================================

def normalize_candidate_scores(
    rows,
    field_getter,
):

    values = np.asarray(
        [
            float(
                field_getter(row)
            )
            for row in rows
        ],
        dtype=float,
    )

    minimum = float(
        np.min(values)
    )

    maximum = float(
        np.max(values)
    )

    if math.isclose(
        minimum,
        maximum,
    ):

        return [
            0.0
            for _ in rows
        ]

    return [
        float(
            (value - minimum)
            / (maximum - minimum)
        )
        for value in values
    ]


# ============================================================
# RANKING POLICIES
# ============================================================

def risk_rank(rows):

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


def hybrid_rank(rows):

    risk_scores = (
        normalize_candidate_scores(
            rows,
            lambda row:
                row[
                    "predicted_regression_probability"
                ],
        )
    )

    interaction_scores = (
        normalize_candidate_scores(
            rows,
            lambda row:
                row["features"][
                    "interaction_score"
                ],
        )
    )

    scored = []

    for (
        row,
        risk_score,
        interaction_score,
    ) in zip(
        rows,
        risk_scores,
        interaction_scores,
    ):

        hybrid_score = (
            HYBRID_RISK_WEIGHT
            * risk_score
            +
            (
                1.0
                - HYBRID_RISK_WEIGHT
            )
            * interaction_score
        )

        copied = dict(row)

        copied[
            "hybrid_score"
        ] = float(
            hybrid_score
        )

        scored.append(copied)

    return sorted(
        scored,
        key=lambda row:
            row["hybrid_score"],
        reverse=True,
    )


# ============================================================
# VERIFICATION COUNT
# ============================================================

def verification_count(
    competency_count,
    budget,
):

    return min(
        competency_count,
        max(
            1,
            int(
                round(
                    competency_count
                    * budget
                )
            ),
        ),
    )


# ============================================================
# CANDIDATE DECISION
# ============================================================

def candidate_is_unsafe(
    candidate_rows,
):

    return any(
        int(
            row["regression_label"]
        )
        == 1
        for row in candidate_rows
    )


def verification_detects_regression(
    selected_rows,
):

    return any(
        int(
            row["regression_label"]
        )
        == 1
        for row in selected_rows
    )


def evaluate_candidate_decision(
    candidate_rows,
    selected_rows,
):

    truly_unsafe = (
        candidate_is_unsafe(
            candidate_rows
        )
    )

    regression_detected = (
        verification_detects_regression(
            selected_rows
        )
    )

    # Decision rule:
    #
    # If verification reveals any regression:
    #     reject / rollback adaptation.
    #
    # Otherwise:
    #     accept adaptation.

    predicted_unsafe = (
        regression_detected
    )

    if truly_unsafe and predicted_unsafe:
        outcome = "unsafe_rejected"

    elif truly_unsafe and not predicted_unsafe:
        outcome = "unsafe_accepted"

    elif (
        not truly_unsafe
        and predicted_unsafe
    ):
        outcome = "safe_rejected"

    else:
        outcome = "safe_accepted"

    return outcome


# ============================================================
# POLICY ACCUMULATOR
# ============================================================

def empty_accumulator():

    return {
        "total_candidates": 0,
        "unsafe_candidates": 0,
        "safe_candidates": 0,

        "unsafe_rejected": 0,
        "unsafe_accepted": 0,

        "safe_accepted": 0,
        "safe_rejected": 0,

        "verified_competencies": 0,
        "total_competencies": 0,
    }


def update_accumulator(
    accumulator,
    candidate_rows,
    selected_rows,
):

    outcome = (
        evaluate_candidate_decision(
            candidate_rows,
            selected_rows,
        )
    )

    unsafe = (
        candidate_is_unsafe(
            candidate_rows
        )
    )

    accumulator[
        "total_candidates"
    ] += 1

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

    if unsafe:

        accumulator[
            "unsafe_candidates"
        ] += 1

    else:

        accumulator[
            "safe_candidates"
        ] += 1

    accumulator[
        outcome
    ] += 1


def finalize_accumulator(
    accumulator,
):

    unsafe = (
        accumulator[
            "unsafe_candidates"
        ]
    )

    safe = (
        accumulator[
            "safe_candidates"
        ]
    )

    total = (
        accumulator[
            "total_candidates"
        ]
    )

    total_competencies = (
        accumulator[
            "total_competencies"
        ]
    )

    unsafe_detection = (
        accumulator[
            "unsafe_rejected"
        ]
        / unsafe
        if unsafe
        else 1.0
    )

    unsafe_acceptance = (
        accumulator[
            "unsafe_accepted"
        ]
        / unsafe
        if unsafe
        else 0.0
    )

    safe_acceptance = (
        accumulator[
            "safe_accepted"
        ]
        / safe
        if safe
        else 1.0
    )

    safe_rejection = (
        accumulator[
            "safe_rejected"
        ]
        / safe
        if safe
        else 0.0
    )

    accuracy = (
        (
            accumulator[
                "unsafe_rejected"
            ]
            +
            accumulator[
                "safe_accepted"
            ]
        )
        / total
        if total
        else 0.0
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
        "verification_fraction":
            float(
                verification_fraction
            ),

        "unsafe_detection":
            float(
                unsafe_detection
            ),

        "unsafe_acceptance":
            float(
                unsafe_acceptance
            ),

        "safe_acceptance":
            float(
                safe_acceptance
            ),

        "safe_rejection":
            float(
                safe_rejection
            ),

        "decision_accuracy":
            float(
                accuracy
            ),

        "total_candidates":
            int(
                total
            ),

        "unsafe_candidates":
            int(
                unsafe
            ),

        "safe_candidates":
            int(
                safe
            ),
    }


# ============================================================
# DETERMINISTIC POLICY
# ============================================================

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

        ranked = (
            ranking_function(
                candidate_rows
            )
        )

        count = (
            verification_count(
                len(ranked),
                budget,
            )
        )

        selected = (
            ranked[:count]
        )

        update_accumulator(
            accumulator,
            candidate_rows,
            selected,
        )

    return finalize_accumulator(
        accumulator
    )


# ============================================================
# RANDOM POLICY
# ============================================================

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

        count = (
            verification_count(
                len(candidate_rows),
                budget,
            )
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


def evaluate_random_policy(
    grouped,
    budget,
    seed,
):

    runs = []

    for repeat in range(
        RANDOM_REPEATS
    ):

        rng = np.random.default_rng(
            seed * 10000
            + repeat
        )

        result = (
            evaluate_random_once(
                grouped,
                budget,
                rng,
            )
        )

        runs.append(result)

    metrics = [
        "verification_fraction",
        "unsafe_detection",
        "unsafe_acceptance",
        "safe_acceptance",
        "safe_rejection",
        "decision_accuracy",
    ]

    return {
        metric: float(
            mean(
                run[metric]
                for run in runs
            )
        )
        for metric in metrics
    }


# ============================================================
# SINGLE SPLIT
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
        observations,
        seed,
    )

    scored_rows = (
        fit_risk_model(
            train_rows,
            test_rows,
            feature_names,
        )
    )

    grouped = (
        group_by_candidate(
            scored_rows
        )
    )

    results = {}

    for budget in (
        VERIFICATION_BUDGETS
    ):

        key = (
            f"{int(budget * 100)}%"
        )

        results[key] = {

            "risk":
                evaluate_ranked_policy(
                    grouped,
                    budget,
                    risk_rank,
                ),

            "interaction":
                evaluate_ranked_policy(
                    grouped,
                    budget,
                    interaction_rank,
                ),

            "hybrid":
                evaluate_ranked_policy(
                    grouped,
                    budget,
                    hybrid_rank,
                ),

            "random":
                evaluate_random_policy(
                    grouped,
                    budget,
                    seed,
                ),
        }

    return {
        "seed": seed,
        "test_candidates":
            len(grouped),
        "results":
            results,
    }


# ============================================================
# AGGREGATION
# ============================================================

def summarize_values(values):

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
        "risk",
        "interaction",
        "hybrid",
        "random",
    ]

    metrics = [
        "verification_fraction",
        "unsafe_detection",
        "unsafe_acceptance",
        "safe_acceptance",
        "safe_rejection",
        "decision_accuracy",
    ]

    summary = {}

    for budget in (
        VERIFICATION_BUDGETS
    ):

        key = (
            f"{int(budget * 100)}%"
        )

        summary[key] = {}

        for policy in policies:

            summary[
                key
            ][policy] = {}

            for metric in metrics:

                values = [
                    run[
                        "results"
                    ][key][policy][metric]
                    for run in runs
                ]

                summary[
                    key
                ][policy][metric] = (
                    summarize_values(
                        values
                    )
                )

    return summary


# ============================================================
# PRINT TABLE
# ============================================================

def print_policy_table(
    summary,
    policy,
    title,
):

    print()
    print("=" * 130)
    print(title)
    print("=" * 130)
    print()

    print(
        f"{'Budget':<9} | "
        f"{'Verify':>9} | "
        f"{'Unsafe Detect':>13} | "
        f"{'Unsafe Accept':>13} | "
        f"{'Safe Accept':>11} | "
        f"{'Accuracy':>10}"
    )

    print("-" * 82)

    for budget in (
        VERIFICATION_BUDGETS
    ):

        key = (
            f"{int(budget * 100)}%"
        )

        result = (
            summary[key][policy]
        )

        print(
            f"{key:<9} | "
            f"{result['verification_fraction']['mean'] * 100:>8.2f}% | "
            f"{result['unsafe_detection']['mean'] * 100:>12.2f}% | "
            f"{result['unsafe_acceptance']['mean'] * 100:>12.2f}% | "
            f"{result['safe_acceptance']['mean'] * 100:>10.2f}% | "
            f"{result['decision_accuracy']['mean'] * 100:>9.2f}%"
        )


# ============================================================
# SAFETY TARGET ANALYSIS
# ============================================================

def find_minimum_budget(
    summary,
    policy,
    max_unsafe_acceptance,
):

    for budget in (
        VERIFICATION_BUDGETS
    ):

        key = (
            f"{int(budget * 100)}%"
        )

        unsafe_acceptance = (
            summary[
                key
            ][policy][
                "unsafe_acceptance"
            ][
                "mean"
            ]
        )

        if (
            unsafe_acceptance
            <= max_unsafe_acceptance
        ):

            return {
                "budget":
                    budget,

                "verification_fraction":
                    summary[
                        key
                    ][policy][
                        "verification_fraction"
                    ][
                        "mean"
                    ],

                "unsafe_acceptance":
                    unsafe_acceptance,

                "unsafe_detection":
                    summary[
                        key
                    ][policy][
                        "unsafe_detection"
                    ][
                        "mean"
                    ],

                "decision_accuracy":
                    summary[
                        key
                    ][policy][
                        "decision_accuracy"
                    ][
                        "mean"
                    ],
            }

    return None


# ============================================================
# MAIN
# ============================================================

def run_experiment():

    dataset = load_dataset()

    observations = (
        dataset["observations"]
    )

    feature_names = list(
        dataset["feature_names"]
    )

    competencies = list(
        dataset[
            "historical_competencies"
        ]
    )

    candidate_count = len(
        {
            row["candidate"]
            for row in observations
        }
    )

    print("=" * 130)

    print(
        "PROJECT 2 - 10-COMPETENCY "
        "ADAPTATION DECISION POLICY SWEEP"
    )

    print("=" * 130)

    print(
        f"\nObservations: "
        f"{len(observations)}"
    )

    print(
        f"Candidates: "
        f"{candidate_count}"
    )

    print(
        f"Historical competencies: "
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
        f"Hybrid risk weight: "
        f"{HYBRID_RISK_WEIGHT:.2f}"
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

        run = evaluate_seed(
            observations,
            feature_names,
            seed,
        )

        runs.append(run)

    summary = aggregate_runs(
        runs
    )

    print_policy_table(
        summary,
        "risk",
        "LEARNED RISK-RANKED POLICY",
    )

    print_policy_table(
        summary,
        "interaction",
        "INTERACTION-RANKED POLICY",
    )

    print_policy_table(
        summary,
        "hybrid",
        "HYBRID RISK + INTERACTION POLICY",
    )

    print_policy_table(
        summary,
        "random",
        "RANDOM VERIFICATION POLICY",
    )

    # ========================================================
    # SAFETY TARGETS
    # ========================================================

    print()
    print("=" * 130)
    print("MINIMUM VERIFICATION FOR SAFETY TARGET")
    print("=" * 130)
    print()

    targets = [
        0.10,
        0.05,
        0.02,
        0.01,
        0.00,
    ]

    policies = [
        "risk",
        "interaction",
        "hybrid",
        "random",
    ]

    safety_results = {}

    print(
        f"{'Policy':<14} | "
        f"{'Target':>10} | "
        f"{'Min Verify':>11} | "
        f"{'Unsafe Accept':>13} | "
        f"{'Accuracy':>10}"
    )

    print("-" * 70)

    for policy in policies:

        safety_results[
            policy
        ] = {}

        for target in targets:

            result = (
                find_minimum_budget(
                    summary,
                    policy,
                    target,
                )
            )

            safety_results[
                policy
            ][
                str(target)
            ] = result

            if result is None:

                print(
                    f"{policy:<14} | "
                    f"{target * 100:>9.1f}% | "
                    f"{'N/A':>11} | "
                    f"{'N/A':>13} | "
                    f"{'N/A':>10}"
                )

            else:

                print(
                    f"{policy:<14} | "
                    f"{target * 100:>9.1f}% | "
                    f"{result['verification_fraction'] * 100:>10.2f}% | "
                    f"{result['unsafe_acceptance'] * 100:>12.2f}% | "
                    f"{result['decision_accuracy'] * 100:>9.2f}%"
                )

    # ========================================================
    # SAVE
    # ========================================================

    output = {
        "experiment":
            "decision_policy_sweep_10",

        "dataset":
            str(DATASET_PATH),

        "candidate_count":
            candidate_count,

        "historical_competency_count":
            len(competencies),

        "feature_count":
            len(feature_names),

        "train_fraction":
            TRAIN_FRACTION,

        "split_seeds":
            SPLIT_SEEDS,

        "verification_budgets":
            VERIFICATION_BUDGETS,

        "random_repeats":
            RANDOM_REPEATS,

        "hybrid_risk_weight":
            HYBRID_RISK_WEIGHT,

        "runs":
            runs,

        "summary":
            summary,

        "safety_targets":
            safety_results,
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
            output,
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
        "10-COMPETENCY ADAPTATION "
        "DECISION POLICY SWEEP COMPLETE"
    )

    print("=" * 130)


if __name__ == "__main__":

    run_experiment()