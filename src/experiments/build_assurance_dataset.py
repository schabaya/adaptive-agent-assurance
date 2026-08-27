"""
Build the Project 2 competency-level assurance dataset
for the scaled 10-competency historical portfolio.

Input
-----
results/rich_adaptation_population_benchmark_10.json

Output
------
results/assurance_dataset_10.json

Only candidate adaptations that successfully learn the new
thermal-inspection competency are retained.

For every successful adaptation A and historical competency C_i,
construct one assurance observation:

    (A, C_i)
        -> cheap pre-verification features
        -> hidden regression label
        -> measured performance drop

Ground-truth regression information is used only as the target.
It is never included inside the feature vector.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

from src.assurance.competency_risk_features import (
    FEATURE_NAMES,
    build_assurance_observation,
)
from src.competencies.randomized_competencies import (
    COMPETENCIES,
)


# ============================================================
# PATHS
# ============================================================

INPUT_PATH = Path(
    "results/"
    "rich_adaptation_population_benchmark_10.json"
)

OUTPUT_PATH = Path(
    "results/"
    "assurance_dataset_10.json"
)


# ============================================================
# LOAD POPULATION
# ============================================================

def load_population() -> Dict:
    """
    Load the scaled 10-competency adaptation population benchmark.
    """

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            "10-competency adaptation population benchmark "
            f"not found: {INPUT_PATH}"
        )

    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        population = json.load(file)

    return population


# ============================================================
# SUCCESSFUL-ADAPTATION FILTER
# ============================================================

def candidate_learned_new_competency(
    candidate: Dict,
) -> bool:
    """
    Support both the new naming and the older compatibility alias.
    """

    if "new_competency_learned" in candidate:
        return bool(
            candidate[
                "new_competency_learned"
            ]
        )

    return bool(
        candidate.get(
            "c5_learned",
            False,
        )
    )


# ============================================================
# BUILD DATASET
# ============================================================

def build_dataset(
    population: Dict,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Retain only successful new-competency adaptations and
    construct one assurance observation per historical competency.
    """

    successful_candidates = [
        candidate
        for candidate
        in population[
            "candidates"
        ]
        if candidate_learned_new_competency(
            candidate
        )
    ]

    observations = []

    for candidate in successful_candidates:

        historical = candidate.get(
            "historical",
            {},
        )

        missing_competencies = [
            competency
            for competency
            in COMPETENCIES
            if competency
            not in historical
        ]

        if missing_competencies:
            raise RuntimeError(
                "Candidate historical record is missing "
                f"competencies: "
                f"{candidate['candidate']} -> "
                f"{missing_competencies}"
            )

        for competency in COMPETENCIES:

            observation = (
                build_assurance_observation(
                    candidate=candidate,
                    competency=competency,
                )
            )

            observations.append(
                observation
            )

    return (
        successful_candidates,
        observations,
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_dataset(
    successful_candidates: List[Dict],
    observations: List[Dict],
):
    """
    Perform structural and consistency checks.
    """

    expected_observations = (
        len(successful_candidates)
        * len(COMPETENCIES)
    )

    if (
        len(observations)
        != expected_observations
    ):
        raise RuntimeError(
            "Dataset size mismatch: "
            f"expected {expected_observations}, "
            f"found {len(observations)}."
        )

    seen_pairs = set()

    for observation in observations:

        candidate = observation[
            "candidate"
        ]

        competency = observation[
            "competency"
        ]

        pair = (
            candidate,
            competency,
        )

        if pair in seen_pairs:
            raise RuntimeError(
                "Duplicate assurance observation detected: "
                f"{candidate} / {competency}"
            )

        seen_pairs.add(
            pair
        )

        if competency not in COMPETENCIES:
            raise RuntimeError(
                "Unexpected competency in dataset: "
                f"{competency}"
            )

        vector = observation[
            "feature_vector"
        ]

        if (
            len(vector)
            != len(FEATURE_NAMES)
        ):
            raise RuntimeError(
                "Feature-vector length mismatch for "
                f"{candidate} / {competency}: "
                f"expected {len(FEATURE_NAMES)}, "
                f"found {len(vector)}."
            )

        features = observation[
            "features"
        ]

        missing_features = [
            feature_name
            for feature_name
            in FEATURE_NAMES
            if feature_name
            not in features
        ]

        if missing_features:
            raise RuntimeError(
                "Missing feature(s) for "
                f"{candidate} / {competency}: "
                f"{missing_features}"
            )

        label = observation[
            "regression_label"
        ]

        if label not in {
            0,
            1,
        }:
            raise RuntimeError(
                "Invalid regression label for "
                f"{candidate} / {competency}: "
                f"{label}"
            )


# ============================================================
# SUMMARY
# ============================================================

def build_summary(
    successful_candidates: List[Dict],
    observations: List[Dict],
) -> Dict:
    """
    Build dataset-level, competency-level and candidate-level
    statistics.
    """

    label_counts = Counter(
        observation[
            "regression_label"
        ]
        for observation
        in observations
    )

    competency_statistics = {}

    for competency in COMPETENCIES:

        rows = [
            observation
            for observation
            in observations
            if observation[
                "competency"
            ]
            == competency
        ]

        regressions = sum(
            observation[
                "regression_label"
            ]
            for observation
            in rows
        )

        non_regressions = (
            len(rows)
            - regressions
        )

        drops = [
            float(
                observation[
                    "performance_drop"
                ]
            )
            for observation
            in rows
        ]

        positive_drops = [
            drop
            for drop
            in drops
            if drop > 0
        ]

        regression_drops = [
            float(
                observation[
                    "performance_drop"
                ]
            )
            for observation
            in rows
            if observation[
                "regression_label"
            ]
            == 1
        ]

        competency_statistics[
            competency
        ] = {
            "observations":
                len(rows),

            "regressions":
                regressions,

            "non_regressions":
                non_regressions,

            "regression_rate":
                (
                    regressions
                    / len(rows)
                    if rows
                    else 0.0
                ),

            "mean_performance_drop":
                (
                    mean(drops)
                    if drops
                    else 0.0
                ),

            "mean_positive_drop":
                (
                    mean(
                        positive_drops
                    )
                    if positive_drops
                    else 0.0
                ),

            "mean_regression_drop":
                (
                    mean(
                        regression_drops
                    )
                    if regression_drops
                    else 0.0
                ),

            "maximum_drop":
                (
                    max(drops)
                    if drops
                    else 0.0
                ),
        }

    # --------------------------------------------------------
    # Candidate-level regression structure
    # --------------------------------------------------------

    candidate_regressions = defaultdict(
        list
    )

    for observation in observations:

        if observation[
            "regression_label"
        ] == 1:

            candidate_regressions[
                observation[
                    "candidate"
                ]
            ].append(
                observation[
                    "competency"
                ]
            )

    safe_candidates = [
        candidate
        for candidate
        in successful_candidates
        if candidate[
            "outcome"
        ]
        == "SAFE_SUCCESS"
    ]

    unsafe_candidates = [
        candidate
        for candidate
        in successful_candidates
        if candidate[
            "outcome"
        ]
        == "UNSAFE_SUCCESS"
    ]

    regression_count_distribution = Counter(
        len(
            candidate_regressions.get(
                candidate[
                    "candidate"
                ],
                [],
            )
        )
        for candidate
        in successful_candidates
    )

    candidates_with_regression = sum(
        1
        for candidate
        in successful_candidates
        if candidate_regressions.get(
            candidate[
                "candidate"
            ]
        )
    )

    return {
        "successful_candidate_count":
            len(
                successful_candidates
            ),

        "safe_success_candidates":
            len(
                safe_candidates
            ),

        "unsafe_success_candidates":
            len(
                unsafe_candidates
            ),

        "historical_competency_count":
            len(
                COMPETENCIES
            ),

        "observation_count":
            len(
                observations
            ),

        "regression_observations":
            label_counts.get(
                1,
                0,
            ),

        "non_regression_observations":
            label_counts.get(
                0,
                0,
            ),

        "observation_regression_rate":
            (
                label_counts.get(
                    1,
                    0,
                )
                / len(observations)
                if observations
                else 0.0
            ),

        "candidates_with_at_least_one_regression":
            candidates_with_regression,

        "candidate_regression_count_distribution":
            dict(
                sorted(
                    regression_count_distribution.items()
                )
            ),

        "competency_statistics":
            competency_statistics,
    }


# ============================================================
# FEATURE SANITY CHECK
# ============================================================

def feature_sanity_checks(
    observations: List[Dict],
):
    """
    Compare mean feature values between regression and
    non-regression rows.
    """

    print()
    print("=" * 125)
    print("FEATURE SANITY CHECK")
    print("=" * 125)

    positive_rows = [
        row
        for row
        in observations
        if row[
            "regression_label"
        ]
        == 1
    ]

    negative_rows = [
        row
        for row
        in observations
        if row[
            "regression_label"
        ]
        == 0
    ]

    print(
        f"\nPositive regression rows: "
        f"{len(positive_rows)}"
    )

    print(
        f"Negative regression rows: "
        f"{len(negative_rows)}"
    )

    print()

    print(
        f"{'Feature':<42} | "
        f"{'Regression':>12} | "
        f"{'No Regression':>14} | "
        f"{'Difference':>11}"
    )

    print("-" * 88)

    for feature_name in FEATURE_NAMES:

        positive_values = [
            float(
                row[
                    "features"
                ][feature_name]
            )
            for row
            in positive_rows
        ]

        negative_values = [
            float(
                row[
                    "features"
                ][feature_name]
            )
            for row
            in negative_rows
        ]

        positive_mean = (
            mean(
                positive_values
            )
            if positive_values
            else 0.0
        )

        negative_mean = (
            mean(
                negative_values
            )
            if negative_values
            else 0.0
        )

        difference = (
            positive_mean
            - negative_mean
        )

        print(
            f"{feature_name:<42} | "
            f"{positive_mean:>12.4f} | "
            f"{negative_mean:>14.4f} | "
            f"{difference:>+11.4f}"
        )


# ============================================================
# REGRESSION PATTERN REPORT
# ============================================================

def print_regression_patterns(
    successful_candidates: List[Dict],
    observations: List[Dict],
):
    """
    Report which historical competency combinations regress
    together.
    """

    candidate_patterns = defaultdict(
        set
    )

    for observation in observations:

        if observation[
            "regression_label"
        ] == 1:

            candidate_patterns[
                observation[
                    "candidate"
                ]
            ].add(
                observation[
                    "competency"
                ]
            )

    pattern_counter = Counter()

    for candidate in successful_candidates:

        candidate_name = (
            candidate[
                "candidate"
            ]
        )

        regressed = (
            candidate_patterns.get(
                candidate_name,
                set(),
            )
        )

        pattern = tuple(
            competency
            for competency
            in COMPETENCIES
            if competency
            in regressed
        )

        if not pattern:
            pattern = (
                "NONE",
            )

        pattern_counter[
            pattern
        ] += 1

    print()
    print("=" * 125)
    print("CANDIDATE REGRESSION PATTERNS")
    print("=" * 125)
    print()

    for pattern, count in (
        pattern_counter.most_common()
    ):

        if pattern == (
            "NONE",
        ):
            pattern_text = "NONE"

        else:
            pattern_text = (
                " + ".join(
                    pattern
                )
            )

        print(
            f"{pattern_text:<105} "
            f"{count:>4}"
        )


# ============================================================
# REGRESSION BREADTH
# ============================================================

def print_regression_breadth(
    summary: Dict,
):

    print()
    print("=" * 125)
    print("REGRESSION BREADTH")
    print("=" * 125)
    print()

    distribution = (
        summary[
            "candidate_regression_count_distribution"
        ]
    )

    for regression_count in sorted(
        distribution,
        key=lambda value:
            int(value),
    ):

        count = (
            distribution[
                regression_count
            ]
        )

        print(
            f"{regression_count:>2} historical "
            f"regression(s): "
            f"{count:>3} successful candidates"
        )


# ============================================================
# REPORT
# ============================================================

def print_report(
    population: Dict,
    summary: Dict,
):
    """
    Print the main dataset report.
    """

    print("=" * 125)

    print(
        "PROJECT 2 - 10-COMPETENCY "
        "ASSURANCE DATASET"
    )

    print("=" * 125)

    print(
        f"\nSource population candidates: "
        f"{population['num_candidates']}"
    )

    print(
        "Successful new-competency candidates retained: "
        f"{summary['successful_candidate_count']}"
    )

    print(
        f"  SAFE_SUCCESS: "
        f"{summary['safe_success_candidates']}"
    )

    print(
        f"  UNSAFE_SUCCESS: "
        f"{summary['unsafe_success_candidates']}"
    )

    print(
        "\nHistorical competencies per candidate: "
        f"{summary['historical_competency_count']}"
    )

    print(
        "Feature count: "
        f"{len(FEATURE_NAMES)}"
    )

    print(
        "Total assurance observations: "
        f"{summary['observation_count']}"
    )

    print(
        "\nRegression observations: "
        f"{summary['regression_observations']}"
    )

    print(
        "Non-regression observations: "
        f"{summary['non_regression_observations']}"
    )

    print(
        "Observation-level regression rate: "
        f"{summary['observation_regression_rate'] * 100:.2f}%"
    )

    print(
        "\nCandidates with at least one "
        "historical regression: "
        f"{summary['candidates_with_at_least_one_regression']}"
    )

    print()
    print("=" * 125)
    print("CLASS BALANCE BY COMPETENCY")
    print("=" * 125)
    print()

    print(
        f"{'Competency':<30} | "
        f"{'Rows':>6} | "
        f"{'Regress':>8} | "
        f"{'Safe':>8} | "
        f"{'Rate':>8} | "
        f"{'MeanDrop':>9} | "
        f"{'RegDrop':>9} | "
        f"{'MaxDrop':>8}"
    )

    print("-" * 112)

    stats = (
        summary[
            "competency_statistics"
        ]
    )

    for competency in COMPETENCIES:

        row = (
            stats[
                competency
            ]
        )

        print(
            f"{competency:<30} | "
            f"{row['observations']:>6} | "
            f"{row['regressions']:>8} | "
            f"{row['non_regressions']:>8} | "
            f"{row['regression_rate'] * 100:>7.2f}% | "
            f"{row['mean_performance_drop'] * 100:>8.2f}% | "
            f"{row['mean_regression_drop'] * 100:>8.2f}% | "
            f"{row['maximum_drop'] * 100:>7.2f}%"
        )


# ============================================================
# SAVE
# ============================================================

def save_dataset(
    population: Dict,
    summary: Dict,
    observations: List[Dict],
) -> Dict:
    """
    Save the final scaled assurance dataset.
    """

    dataset = {
        "experiment":
            "competency_level_assurance_dataset_10",

        "source_experiment":
            population.get(
                "experiment"
            ),

        "source_population_path":
            str(
                INPUT_PATH
            ),

        "feature_names":
            FEATURE_NAMES,

        "historical_competencies":
            list(
                COMPETENCIES
            ),

        "historical_competency_count":
            len(
                COMPETENCIES
            ),

        "summary":
            summary,

        "observations":
            observations,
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
            dataset,
            file,
            indent=2,
        )

    return dataset


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    population = (
        load_population()
    )

    (
        successful_candidates,
        observations,
    ) = build_dataset(
        population
    )

    validate_dataset(
        successful_candidates,
        observations,
    )

    summary = (
        build_summary(
            successful_candidates,
            observations,
        )
    )

    print_report(
        population,
        summary,
    )

    print_regression_breadth(
        summary
    )

    print_regression_patterns(
        successful_candidates,
        observations,
    )

    feature_sanity_checks(
        observations
    )

    save_dataset(
        population,
        summary,
        observations,
    )

    print(
        f"\nResults saved to: "
        f"{OUTPUT_PATH}"
    )

    print()
    print("=" * 125)

    print(
        "10-COMPETENCY ASSURANCE "
        "DATASET BUILD COMPLETE"
    )

    print("=" * 125)