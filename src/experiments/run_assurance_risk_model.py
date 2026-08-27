import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


# =============================================================================
# CONFIGURATION
# =============================================================================

DATASET_PATH = Path(
    "results/assurance_dataset.json"
)

OUTPUT_PATH = Path(
    "results/assurance_risk_model.json"
)

TRAIN_FRACTION = 0.70
SPLIT_SEED = 42

PROBABILITY_THRESHOLD = 0.50


# =============================================================================
# LOAD DATASET
# =============================================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Assurance dataset not found: "
            f"{DATASET_PATH}"
        )

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# =============================================================================
# CANDIDATE-LEVEL SPLIT
# =============================================================================

def candidate_level_split(
    observations,
    train_fraction,
    seed,
):
    """
    Split by candidate identity.

    All competency rows belonging to one candidate remain
    entirely inside either train or test.

    This prevents candidate leakage.
    """

    candidate_names = sorted(
        {
            row["candidate"]
            for row in observations
        }
    )

    rng = np.random.default_rng(
        seed
    )

    shuffled_candidates = (
        candidate_names.copy()
    )

    rng.shuffle(
        shuffled_candidates
    )

    train_count = int(
        round(
            len(shuffled_candidates)
            * train_fraction
        )
    )

    train_candidates = set(
        shuffled_candidates[
            :train_count
        ]
    )

    test_candidates = set(
        shuffled_candidates[
            train_count:
        ]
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

    overlap = (
        train_candidates
        & test_candidates
    )

    return {
        "train_candidates":
            sorted(
                train_candidates
            ),

        "test_candidates":
            sorted(
                test_candidates
            ),

        "train_rows":
            train_rows,

        "test_rows":
            test_rows,

        "candidate_overlap":
            sorted(
                overlap
            ),
    }


# =============================================================================
# MATRIX BUILDING
# =============================================================================

def rows_to_matrix(
    rows,
    feature_names,
):

    X = np.asarray(
        [
            [
                float(
                    row["features"][
                        feature_name
                    ]
                )
                for feature_name
                in feature_names
            ]
            for row in rows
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
            for row in rows
        ],
        dtype=int,
    )

    return (
        X,
        y,
    )


# =============================================================================
# METRICS
# =============================================================================

def evaluate_predictions(
    y_true,
    probabilities,
    threshold=0.50,
):
    predictions = (
        probabilities
        >= threshold
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            predictions,
            labels=[
                0,
                1,
            ],
        )
        .ravel()
    )

    return {
        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    predictions,
                )
            ),

        "precision":
            float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),

        "recall":
            float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),

        "f1":
            float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),

        "roc_auc":
            float(
                roc_auc_score(
                    y_true,
                    probabilities,
                )
            ),

        "pr_auc":
            float(
                average_precision_score(
                    y_true,
                    probabilities,
                )
            ),

        "confusion_matrix": {
            "tn":
                int(tn),

            "fp":
                int(fp),

            "fn":
                int(fn),

            "tp":
                int(tp),
        },
    }


# =============================================================================
# LOGISTIC REGRESSION MODEL
# =============================================================================

def train_logistic_model(
    train_rows,
    test_rows,
    feature_names,
):
    """
    Train standardized logistic regression.

    Class weighting compensates for the minority regression class.
    """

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

    train_metrics = (
        evaluate_predictions(
            y_train,
            train_probabilities,
            threshold=
                PROBABILITY_THRESHOLD,
        )
    )

    test_metrics = (
        evaluate_predictions(
            y_test,
            test_probabilities,
            threshold=
                PROBABILITY_THRESHOLD,
        )
    )

    coefficients = [
        {
            "feature":
                feature_name,

            "coefficient":
                float(
                    coefficient
                ),

            "absolute_coefficient":
                float(
                    abs(
                        coefficient
                    )
                ),
        }
        for feature_name, coefficient
        in zip(
            feature_names,
            model.coef_[0],
        )
    ]

    coefficients.sort(
        key=lambda item:
            item[
                "absolute_coefficient"
            ],
        reverse=True,
    )

    test_predictions = []

    for row, probability in zip(
        test_rows,
        test_probabilities,
    ):

        test_predictions.append(
            {
                "candidate":
                    row[
                        "candidate"
                    ],

                "competency":
                    row[
                        "competency"
                    ],

                "true_label":
                    int(
                        row[
                            "regression_label"
                        ]
                    ),

                "performance_drop":
                    float(
                        row[
                            "performance_drop"
                        ]
                    ),

                "predicted_probability":
                    float(
                        probability
                    ),

                "predicted_label":
                    int(
                        probability
                        >= PROBABILITY_THRESHOLD
                    ),
            }
        )

    return {
        "feature_names":
            feature_names,

        "train_metrics":
            train_metrics,

        "test_metrics":
            test_metrics,

        "coefficients":
            coefficients,

        "test_predictions":
            test_predictions,
    }


# =============================================================================
# SIMPLE INTERACTION-SCORE BASELINE
# =============================================================================

def evaluate_interaction_score_baseline(
    train_rows,
    test_rows,
):
    """
    Evaluate the hand-designed interaction_score by itself.

    The threshold is chosen using training rows only.
    """

    train_scores = np.asarray(
        [
            float(
                row[
                    "features"
                ][
                    "interaction_score"
                ]
            )
            for row
            in train_rows
        ]
    )

    train_labels = np.asarray(
        [
            int(
                row[
                    "regression_label"
                ]
            )
            for row
            in train_rows
        ]
    )

    test_scores = np.asarray(
        [
            float(
                row[
                    "features"
                ][
                    "interaction_score"
                ]
            )
            for row
            in test_rows
        ]
    )

    test_labels = np.asarray(
        [
            int(
                row[
                    "regression_label"
                ]
            )
            for row
            in test_rows
        ]
    )

    # Search training thresholds only.
    thresholds = np.unique(
        train_scores
    )

    best_threshold = 0.50
    best_f1 = -1.0

    for threshold in thresholds:

        predictions = (
            train_scores
            >= threshold
        ).astype(int)

        score = f1_score(
            train_labels,
            predictions,
            zero_division=0,
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = float(
                threshold
            )

    train_metrics = (
        evaluate_predictions(
            train_labels,
            train_scores,
            threshold=
                best_threshold,
        )
    )

    test_metrics = (
        evaluate_predictions(
            test_labels,
            test_scores,
            threshold=
                best_threshold,
        )
    )

    return {
        "selected_threshold":
            best_threshold,

        "train_metrics":
            train_metrics,

        "test_metrics":
            test_metrics,
    }


# =============================================================================
# PER-COMPETENCY METRICS
# =============================================================================

def per_competency_metrics(
    predictions,
):
    grouped = defaultdict(
        list
    )

    for row in predictions:

        grouped[
            row[
                "competency"
            ]
        ].append(
            row
        )

    results = {}

    for competency, rows in grouped.items():

        y_true = np.asarray(
            [
                row[
                    "true_label"
                ]
                for row in rows
            ],
            dtype=int,
        )

        probabilities = np.asarray(
            [
                row[
                    "predicted_probability"
                ]
                for row in rows
            ],
            dtype=float,
        )

        predictions_binary = (
            probabilities
            >= PROBABILITY_THRESHOLD
        ).astype(int)

        result = {
            "rows":
                len(rows),

            "regressions":
                int(
                    y_true.sum()
                ),

            "precision":
                float(
                    precision_score(
                        y_true,
                        predictions_binary,
                        zero_division=0,
                    )
                ),

            "recall":
                float(
                    recall_score(
                        y_true,
                        predictions_binary,
                        zero_division=0,
                    )
                ),

            "f1":
                float(
                    f1_score(
                        y_true,
                        predictions_binary,
                        zero_division=0,
                    )
                ),
        }

        # ROC-AUC is undefined if only one class is present.
        if len(
            np.unique(
                y_true
            )
        ) == 2:

            result[
                "roc_auc"
            ] = float(
                roc_auc_score(
                    y_true,
                    probabilities,
                )
            )

            result[
                "pr_auc"
            ] = float(
                average_precision_score(
                    y_true,
                    probabilities,
                )
            )

        else:

            result[
                "roc_auc"
            ] = None

            result[
                "pr_auc"
            ] = None

        results[
            competency
        ] = result

    return results


# =============================================================================
# PRINT HELPERS
# =============================================================================

def print_metrics(
    title,
    metrics,
):
    print(
        f"\n{title}"
    )

    print("-" * 72)

    print(
        f"Accuracy:  "
        f"{metrics['accuracy'] * 100:7.2f}%"
    )

    print(
        f"Precision: "
        f"{metrics['precision'] * 100:7.2f}%"
    )

    print(
        f"Recall:    "
        f"{metrics['recall'] * 100:7.2f}%"
    )

    print(
        f"F1:        "
        f"{metrics['f1'] * 100:7.2f}%"
    )

    print(
        f"ROC-AUC:   "
        f"{metrics['roc_auc'] * 100:7.2f}%"
    )

    print(
        f"PR-AUC:    "
        f"{metrics['pr_auc'] * 100:7.2f}%"
    )

    matrix = (
        metrics[
            "confusion_matrix"
        ]
    )

    print(
        "\nConfusion matrix:"
    )

    print(
        f"  TN={matrix['tn']}  "
        f"FP={matrix['fp']}  "
        f"FN={matrix['fn']}  "
        f"TP={matrix['tp']}"
    )


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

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

    split = (
        candidate_level_split(
            observations=
                observations,

            train_fraction=
                TRAIN_FRACTION,

            seed=
                SPLIT_SEED,
        )
    )

    train_rows = (
        split[
            "train_rows"
        ]
    )

    test_rows = (
        split[
            "test_rows"
        ]
    )

    print("=" * 110)

    print(
        "PROJECT 2 - ASSURANCE "
        "REGRESSION-RISK MODEL"
    )

    print("=" * 110)

    print(
        f"\nTotal observations: "
        f"{len(observations)}"
    )

    print(
        "Total candidates: "
        f"{len(set(
            row['candidate']
            for row in observations
        ))}"
    )

    print(
        "\nCandidate-level split:"
    )

    print(
        f"  Training candidates: "
        f"{len(
            split['train_candidates']
        )}"
    )

    print(
        f"  Test candidates:     "
        f"{len(
            split['test_candidates']
        )}"
    )

    print(
        f"  Candidate overlap:   "
        f"{len(
            split['candidate_overlap']
        )}"
    )

    print(
        f"\nTraining observations: "
        f"{len(train_rows)}"
    )

    print(
        f"Test observations:     "
        f"{len(test_rows)}"
    )

    train_positive = sum(
        row[
            "regression_label"
        ]
        for row
        in train_rows
    )

    test_positive = sum(
        row[
            "regression_label"
        ]
        for row
        in test_rows
    )

    print(
        f"\nTraining regressions: "
        f"{train_positive}"
    )

    print(
        f"Test regressions:     "
        f"{test_positive}"
    )

    # =========================================================================
    # FULL MODEL
    # =========================================================================

    full_model = (
        train_logistic_model(
            train_rows=
                train_rows,

            test_rows=
                test_rows,

            feature_names=
                feature_names,
        )
    )

    print()

    print("=" * 110)

    print(
        "FULL FEATURE MODEL"
    )

    print("=" * 110)

    print_metrics(
        "Training performance",
        full_model[
            "train_metrics"
        ],
    )

    print_metrics(
        "Test performance",
        full_model[
            "test_metrics"
        ],
    )

    # =========================================================================
    # COEFFICIENTS
    # =========================================================================

    print()

    print("=" * 110)

    print(
        "FULL MODEL COEFFICIENTS"
    )

    print("=" * 110)

    print()

    print(
        f"{'Feature':<42} | "
        f"{'Coefficient':>12}"
    )

    print("-" * 60)

    for item in (
        full_model[
            "coefficients"
        ]
    ):

        print(
            f"{item['feature']:<42} | "
            f"{item['coefficient']:>+12.4f}"
        )

    # =========================================================================
    # ROUTE ABLATION
    # =========================================================================

    ablation_features = [
        feature
        for feature
        in feature_names
        if feature
        not in {
            "route_policy_interaction",
            "interaction_score",
        }
    ]

    ablation_model = (
        train_logistic_model(
            train_rows=
                train_rows,

            test_rows=
                test_rows,

            feature_names=
                ablation_features,
        )
    )

    print()

    print("=" * 110)

    print(
        "ABLATION - NO ROUTE INTERACTION "
        "/ NO AGGREGATE INTERACTION SCORE"
    )

    print("=" * 110)

    print_metrics(
        "Test performance",
        ablation_model[
            "test_metrics"
        ],
    )

    # =========================================================================
    # INTERACTION-SCORE-ONLY BASELINE
    # =========================================================================

    score_baseline = (
        evaluate_interaction_score_baseline(
            train_rows=
                train_rows,

            test_rows=
                test_rows,
        )
    )

    print()

    print("=" * 110)

    print(
        "INTERACTION-SCORE-ONLY BASELINE"
    )

    print("=" * 110)

    print(
        "\nSelected threshold "
        "(training only): "
        f"{score_baseline['selected_threshold']:.4f}"
    )

    print_metrics(
        "Test performance",
        score_baseline[
            "test_metrics"
        ],
    )

    # =========================================================================
    # PER-COMPETENCY PERFORMANCE
    # =========================================================================

    competency_results = (
        per_competency_metrics(
            full_model[
                "test_predictions"
            ]
        )
    )

    print()

    print("=" * 110)

    print(
        "FULL MODEL TEST PERFORMANCE "
        "BY COMPETENCY"
    )

    print("=" * 110)

    print()

    print(
        f"{'Competency':<24} | "
        f"{'Rows':>5} | "
        f"{'Reg':>4} | "
        f"{'Precision':>10} | "
        f"{'Recall':>8} | "
        f"{'F1':>8} | "
        f"{'ROC-AUC':>8}"
    )

    print("-" * 90)

    for competency, metrics in (
        competency_results.items()
    ):

        roc_auc = (
            f"{metrics['roc_auc'] * 100:.2f}%"
            if metrics[
                "roc_auc"
            ]
            is not None
            else "N/A"
        )

        print(
            f"{competency:<24} | "
            f"{metrics['rows']:>5} | "
            f"{metrics['regressions']:>4} | "
            f"{metrics['precision'] * 100:>9.2f}% | "
            f"{metrics['recall'] * 100:>7.2f}% | "
            f"{metrics['f1'] * 100:>7.2f}% | "
            f"{roc_auc:>8}"
        )

    # =========================================================================
    # SAVE
    # =========================================================================

    result = {
        "experiment":
            "assurance_regression_risk_model",

        "dataset_path":
            str(
                DATASET_PATH
            ),

        "train_fraction":
            TRAIN_FRACTION,

        "split_seed":
            SPLIT_SEED,

        "probability_threshold":
            PROBABILITY_THRESHOLD,

        "candidate_split": {
            "training_candidates":
                split[
                    "train_candidates"
                ],

            "test_candidates":
                split[
                    "test_candidates"
                ],

            "candidate_overlap":
                split[
                    "candidate_overlap"
                ],
        },

        "full_model":
            full_model,

        "route_ablation_model":
            ablation_model,

        "interaction_score_baseline":
            score_baseline,

        "per_competency_test_metrics":
            competency_results,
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

    print("=" * 110)

    print(
        "ASSURANCE REGRESSION-RISK "
        "MODEL COMPLETE"
    )

    print("=" * 110)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    run_experiment()