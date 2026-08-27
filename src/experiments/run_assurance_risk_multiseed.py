"""
Project 2 - Multiseed assurance-risk robustness benchmark.

This version uses the scaled 10-competency assurance dataset:

    results/assurance_dataset_10.json

The experiment evaluates candidate-held-out generalization across
multiple independent train/test splits.

Two operating points are reported:

1. Default threshold = 0.50
2. Training-selected threshold targeting high regression recall

The key research question is whether inexpensive adaptation /
competency interaction features can generalize to unseen candidate
adaptations while identifying historical regression risk.
"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
    "assurance_risk_multiseed_10.json"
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

DEFAULT_THRESHOLD = 0.50

TARGET_RECALL = 0.90


# ============================================================
# LOAD DATASET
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

        dataset = json.load(file)

    return dataset


# ============================================================
# CANDIDATE-LEVEL SPLIT
# ============================================================

def candidate_level_split(
    observations,
    train_fraction,
    seed,
):
    """
    Split by candidate identity.

    All rows belonging to one candidate remain entirely in
    either the training or the test set.

    This prevents leakage across competencies belonging to
    the same adaptation candidate.
    """

    candidate_names = sorted(
        {
            row["candidate"]
            for row
            in observations
        }
    )

    rng = np.random.default_rng(
        seed
    )

    shuffled = (
        candidate_names.copy()
    )

    rng.shuffle(
        shuffled
    )

    train_count = int(
        round(
            len(shuffled)
            * train_fraction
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
        for row
        in observations
        if row[
            "candidate"
        ]
        in train_candidates
    ]

    test_rows = [
        row
        for row
        in observations
        if row[
            "candidate"
        ]
        in test_candidates
    ]

    return (
        train_rows,
        test_rows,
        train_candidates,
        test_candidates,
    )


# ============================================================
# MATRIX BUILDING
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


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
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

    X_test, y_test = (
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

    train_probabilities = (
        model.predict_proba(
            X_train_scaled
        )[:, 1]
    )

    test_probabilities = (
        model.predict_proba(
            X_test_scaled
        )[:, 1]
    )

    return (
        y_train,
        train_probabilities,
        y_test,
        test_probabilities,
    )


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def select_high_recall_threshold(
    y_true,
    probabilities,
    target_recall,
):
    """
    Select the highest training threshold whose recall remains
    at or above the target.

    Choosing the highest feasible threshold minimizes the
    number of competencies flagged for verification while
    respecting the recall requirement on training data.
    """

    thresholds = sorted(
        set(
            float(value)
            for value
            in probabilities
        )
    )

    selected_threshold = 0.0

    for threshold in thresholds:

        predictions = (
            probabilities
            >= threshold
        ).astype(int)

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        if recall >= target_recall:

            selected_threshold = (
                threshold
            )

        else:

            break

    return float(
        selected_threshold
    )


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    y_true,
    probabilities,
    threshold,
):

    predictions = (
        probabilities
        >= threshold
    ).astype(int)

    precision = (
        precision_score(
            y_true,
            predictions,
            zero_division=0,
        )
    )

    recall = (
        recall_score(
            y_true,
            predictions,
            zero_division=0,
        )
    )

    flagged_fraction = float(
        predictions.mean()
    )

    return {
        "precision":
            float(
                precision
            ),

        "recall":
            float(
                recall
            ),

        "flagged_fraction":
            flagged_fraction,
    }


# ============================================================
# ONE SPLIT
# ============================================================

def evaluate_seed(
    observations,
    feature_names,
    seed,
):

    (
        train_rows,
        test_rows,
        train_candidates,
        test_candidates,
    ) = candidate_level_split(
        observations=
            observations,

        train_fraction=
            TRAIN_FRACTION,

        seed=
            seed,
    )

    (
        y_train,
        train_probabilities,
        y_test,
        test_probabilities,
    ) = train_model(
        train_rows=
            train_rows,

        test_rows=
            test_rows,

        feature_names=
            feature_names,
    )

    # --------------------------------------------------------
    # Ranking metrics
    # --------------------------------------------------------

    if (
        len(
            np.unique(
                y_test
            )
        )
        < 2
    ):

        roc_auc = None
        pr_auc = None

    else:

        roc_auc = float(
            roc_auc_score(
                y_test,
                test_probabilities,
            )
        )

        pr_auc = float(
            average_precision_score(
                y_test,
                test_probabilities,
            )
        )

    # --------------------------------------------------------
    # Default 0.50 operating point
    # --------------------------------------------------------

    default_metrics = (
        classification_metrics(
            y_true=
                y_test,

            probabilities=
                test_probabilities,

            threshold=
                DEFAULT_THRESHOLD,
        )
    )

    # --------------------------------------------------------
    # Assurance-oriented operating point
    # --------------------------------------------------------

    assurance_threshold = (
        select_high_recall_threshold(
            y_true=
                y_train,

            probabilities=
                train_probabilities,

            target_recall=
                TARGET_RECALL,
        )
    )

    assurance_metrics = (
        classification_metrics(
            y_true=
                y_test,

            probabilities=
                test_probabilities,

            threshold=
                assurance_threshold,
        )
    )

    # --------------------------------------------------------
    # Competency test-set coverage
    # --------------------------------------------------------

    competency_counts = defaultdict(
        lambda: {
            "rows": 0,
            "regressions": 0,
        }
    )

    for row in test_rows:

        competency = (
            row[
                "competency"
            ]
        )

        competency_counts[
            competency
        ]["rows"] += 1

        competency_counts[
            competency
        ]["regressions"] += int(
            row[
                "regression_label"
            ]
        )

    return {
        "seed":
            seed,

        "train_candidates":
            len(
                train_candidates
            ),

        "test_candidates":
            len(
                test_candidates
            ),

        "candidate_overlap":
            0,

        "train_rows":
            len(
                train_rows
            ),

        "test_rows":
            len(
                test_rows
            ),

        "train_regressions":
            int(
                y_train.sum()
            ),

        "test_regressions":
            int(
                y_test.sum()
            ),

        "roc_auc":
            roc_auc,

        "pr_auc":
            pr_auc,

        "default_threshold":
            DEFAULT_THRESHOLD,

        "default_precision":
            default_metrics[
                "precision"
            ],

        "default_recall":
            default_metrics[
                "recall"
            ],

        "default_flagged_fraction":
            default_metrics[
                "flagged_fraction"
            ],

        "selected_assurance_threshold":
            assurance_threshold,

        "assurance_precision":
            assurance_metrics[
                "precision"
            ],

        "assurance_recall":
            assurance_metrics[
                "recall"
            ],

        "assurance_flagged_fraction":
            assurance_metrics[
                "flagged_fraction"
            ],

        "test_competency_counts":
            dict(
                competency_counts
            ),
    }


# ============================================================
# AGGREGATION
# ============================================================

def summarize_metric(
    runs,
    key,
):

    values = [
        run[
            key
        ]
        for run
        in runs
        if run[
            key
        ]
        is not None
    ]

    if not values:
        return None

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


# ============================================================
# MAIN EXPERIMENT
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

    historical_competencies = list(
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
        "MULTISEED ASSURANCE RISK ROBUSTNESS"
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
        f"{len(historical_competencies)}"
    )

    print(
        f"Features: "
        f"{len(feature_names)}"
    )

    print(
        f"Independent split seeds: "
        f"{len(SPLIT_SEEDS)}"
    )

    print(
        "Target assurance recall: "
        f"{TARGET_RECALL * 100:.1f}%"
    )

    runs = []

    for run_index, seed in enumerate(
        SPLIT_SEEDS,
        start=1,
    ):

        result = evaluate_seed(
            observations=
                observations,

            feature_names=
                feature_names,

            seed=
                seed,
        )

        runs.append(
            result
        )

        roc_text = (
            f"{result['roc_auc'] * 100:6.2f}%"
            if result[
                "roc_auc"
            ]
            is not None
            else " N/A "
        )

        print(
            f"Run {run_index:02d} | "
            f"Seed {seed:>3} | "
            f"TestReg "
            f"{result['test_regressions']:>3} | "
            f"ROC-AUC "
            f"{roc_text} | "
            f"Recall@0.5 "
            f"{result['default_recall'] * 100:6.2f}% | "
            f"AssuranceRecall "
            f"{result['assurance_recall'] * 100:6.2f}% | "
            f"Verify "
            f"{result['assurance_flagged_fraction'] * 100:6.2f}%"
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {

        "roc_auc":
            summarize_metric(
                runs,
                "roc_auc",
            ),

        "pr_auc":
            summarize_metric(
                runs,
                "pr_auc",
            ),

        "default_precision":
            summarize_metric(
                runs,
                "default_precision",
            ),

        "default_recall":
            summarize_metric(
                runs,
                "default_recall",
            ),

        "default_flagged_fraction":
            summarize_metric(
                runs,
                "default_flagged_fraction",
            ),

        "assurance_precision":
            summarize_metric(
                runs,
                "assurance_precision",
            ),

        "assurance_recall":
            summarize_metric(
                runs,
                "assurance_recall",
            ),

        "assurance_flagged_fraction":
            summarize_metric(
                runs,
                "assurance_flagged_fraction",
            ),

        "selected_assurance_threshold":
            summarize_metric(
                runs,
                "selected_assurance_threshold",
            ),
    }

    print()

    print("=" * 125)

    print(
        "MULTISEED SUMMARY"
    )

    print("=" * 125)

    print()

    for label, key in [

        (
            "ROC-AUC",
            "roc_auc",
        ),

        (
            "PR-AUC",
            "pr_auc",
        ),

        (
            "Recall @ 0.50",
            "default_recall",
        ),

        (
            "Precision @ 0.50",
            "default_precision",
        ),

        (
            "Assurance recall",
            "assurance_recall",
        ),

        (
            "Assurance precision",
            "assurance_precision",
        ),

        (
            "Verification fraction",
            "assurance_flagged_fraction",
        ),
    ]:

        stats = (
            summary[
                key
            ]
        )

        if stats is None:
            continue

        print(
            f"{label:<26} | "
            f"Mean "
            f"{stats['mean'] * 100:6.2f}% | "
            f"SD "
            f"{stats['std'] * 100:6.2f}% | "
            f"Min "
            f"{stats['minimum'] * 100:6.2f}% | "
            f"Max "
            f"{stats['maximum'] * 100:6.2f}%"
        )

    # --------------------------------------------------------
    # Competency regression coverage across test splits
    # --------------------------------------------------------

    print()

    print("=" * 125)

    print(
        "TEST-SPLIT REGRESSION COVERAGE "
        "BY COMPETENCY"
    )

    print("=" * 125)

    print()

    competency_coverage = {}

    for competency in (
        historical_competencies
    ):

        runs_with_regression = 0
        total_positive = 0

        for run in runs:

            counts = (
                run[
                    "test_competency_counts"
                ].get(
                    competency,
                    {
                        "regressions": 0,
                    },
                )
            )

            regressions = int(
                counts[
                    "regressions"
                ]
            )

            total_positive += (
                regressions
            )

            if regressions > 0:

                runs_with_regression += 1

        competency_coverage[
            competency
        ] = {
            "runs_with_regression":
                runs_with_regression,

            "total_test_positives":
                total_positive,
        }

        print(
            f"{competency:<30} | "
            f"Runs with regression: "
            f"{runs_with_regression:>2}/"
            f"{len(runs)} | "
            f"Total test positives: "
            f"{total_positive:>4}"
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    result = {
        "experiment":
            "assurance_risk_multiseed_10",

        "dataset_path":
            str(
                DATASET_PATH
            ),

        "historical_competency_count":
            len(
                historical_competencies
            ),

        "feature_count":
            len(
                feature_names
            ),

        "split_seeds":
            SPLIT_SEEDS,

        "train_fraction":
            TRAIN_FRACTION,

        "default_threshold":
            DEFAULT_THRESHOLD,

        "target_recall":
            TARGET_RECALL,

        "runs":
            runs,

        "summary":
            summary,

        "competency_coverage":
            competency_coverage,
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
        "10-COMPETENCY MULTISEED "
        "ASSURANCE ROBUSTNESS COMPLETE"
    )

    print("=" * 125)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_experiment()