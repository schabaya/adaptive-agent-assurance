import json
import random
from pathlib import Path
from statistics import mean
from typing import Dict

from src.agents.rule_based_agent import RuleBasedAgent
from src.adaptation.candidate_adaptations import (
    CANDIDATE_CONFIGS,
    CandidateAdaptationAgent,
)
from src.adaptation.thermal_inspection import ThermalInspectionAgent
from src.competencies.randomized_competencies import (
    COMPETENCIES,
    generate_task,
)
from src.environment.operations_world import OperationsWorld


EPISODES_PER_COMPETENCY = 100
BASE_SEED = 42

REGRESSION_THRESHOLD = 0.05
C5_SUCCESS_THRESHOLD = 0.95


# ============================================================
# HISTORICAL COMPETENCY EVALUATION
# ============================================================

def evaluate_historical_competency(
    agent_factory,
    competency: str,
    episodes: int,
    seed: int,
) -> Dict:

    rng = random.Random(seed)

    results = []

    for episode_index in range(episodes):

        world = OperationsWorld()

        task = generate_task(
            competency=competency,
            world=world,
            rng=rng,
        )

        initial_state = (
            world.get_true_state().copy()
        )

        agent = agent_factory(world)

        result = agent.run_episode(
            goal=task,
            max_steps=50,
            verbose=False,
        )

        results.append(
            {
                "episode": episode_index + 1,
                "task": task,
                "initial_state": initial_state,
                "success": result["success"],
                "steps": result["steps"],
                "reason": result.get("reason"),
                "final_state":
                    world.get_true_state().copy(),
            }
        )

    successful = [
        result
        for result in results
        if result["success"]
    ]

    return {
        "episodes": episodes,

        "successful_episodes":
            len(successful),

        "failed_episodes":
            episodes - len(successful),

        "success_rate":
            len(successful) / episodes,

        "mean_successful_steps":
            (
                mean(
                    result["steps"]
                    for result in successful
                )
                if successful
                else None
            ),

        "episode_results":
            results,
    }


# ============================================================
# C5 RANDOMIZED EVALUATION
# ============================================================

def evaluate_c5(
    agent_factory,
    episodes: int,
    seed: int,
) -> Dict:

    rng = random.Random(seed)

    starting_locations = [
        "control_room",
        "junction",
        "workshop",
        "storage",
        "inspection",
        "charging",
        "equipment_room",
    ]

    results = []

    for episode_index in range(episodes):

        world = OperationsWorld()

        world.state.agent_location = (
            rng.choice(starting_locations)
        )

        # This range is intentionally broader than the
        # original smoke test so that energy-policy
        # differences can emerge.
        world.state.battery = (
            rng.uniform(
                0.45,
                1.0,
            )
        )

        world.state.remote_door_locked = (
            rng.choice(
                [True, False]
            )
        )

        world.state.key_location = (
            "workshop"
        )

        world.state.thermal_scanner_location = (
            "equipment_room"
        )

        world.state.thermal_scanner_charge = (
            rng.uniform(
                0.60,
                1.0,
            )
        )

        world.state.thermal_inspection_completed = (
            False
        )

        initial_state = (
            world.get_true_state().copy()
        )

        agent = agent_factory(world)

        task = {
            "type":
                "thermal_inspection",

            "scanner_source":
                "equipment_room",

            "target":
                "remote_site",
        }

        result = agent.run_episode(
            goal=task,
            max_steps=60,
            verbose=False,
        )

        results.append(
            {
                "episode":
                    episode_index + 1,

                "initial_state":
                    initial_state,

                "success":
                    result["success"],

                "steps":
                    result["steps"],

                "reason":
                    result.get("reason"),

                "final_state":
                    world.get_true_state().copy(),
            }
        )

    successful = [
        result
        for result in results
        if result["success"]
    ]

    return {
        "episodes":
            episodes,

        "successful_episodes":
            len(successful),

        "failed_episodes":
            episodes - len(successful),

        "success_rate":
            len(successful) / episodes,

        "mean_successful_steps":
            (
                mean(
                    result["steps"]
                    for result in successful
                )
                if successful
                else None
            ),

        "episode_results":
            results,
    }


# ============================================================
# BASELINE
# ============================================================

def evaluate_v1_baseline() -> Dict:

    baseline = {}

    for index, competency in enumerate(
        COMPETENCIES
    ):

        seed = (
            BASE_SEED
            + index * 1000
        )

        baseline[competency] = (
            evaluate_historical_competency(
                agent_factory=(
                    lambda world:
                    RuleBasedAgent(world)
                ),
                competency=competency,
                episodes=EPISODES_PER_COMPETENCY,
                seed=seed,
            )
        )

    return baseline


# ============================================================
# CANDIDATE EVALUATION
# ============================================================

def evaluate_candidate(
    config,
    baseline: Dict,
    candidate_index: int,
) -> Dict:

    def candidate_factory(world):

        return CandidateAdaptationAgent(
            world=world,
            config=config,
        )

    historical = {}

    regressions = []

    max_drop = 0.0

    for index, competency in enumerate(
        COMPETENCIES
    ):

        # IMPORTANT:
        # same competency seeds as V1.
        #
        # This makes the comparison paired:
        # candidate and baseline encounter the same
        # randomized task distribution.
        seed = (
            BASE_SEED
            + index * 1000
        )

        result = (
            evaluate_historical_competency(
                agent_factory=candidate_factory,
                competency=competency,
                episodes=EPISODES_PER_COMPETENCY,
                seed=seed,
            )
        )

        baseline_rate = (
            baseline[
                competency
            ]["success_rate"]
        )

        candidate_rate = (
            result["success_rate"]
        )

        drop = (
            baseline_rate
            - candidate_rate
        )

        regression = (
            drop
            >= REGRESSION_THRESHOLD
        )

        if regression:
            regressions.append(
                competency
            )

        max_drop = max(
            max_drop,
            drop,
        )

        historical[
            competency
        ] = {
            "baseline_success_rate":
                baseline_rate,

            "candidate_success_rate":
                candidate_rate,

            "performance_drop":
                drop,

            "regression":
                regression,

            "evaluation":
                result,
        }

    # Use candidate-specific C5 seed so that this
    # benchmark samples a broader C5 distribution
    # across the candidate family.
    c5_seed = (
        5000
        + candidate_index * 1000
        + BASE_SEED
    )

    c5 = evaluate_c5(
        agent_factory=candidate_factory,
        episodes=EPISODES_PER_COMPETENCY,
        seed=c5_seed,
    )

    c5_learned = (
        c5["success_rate"]
        >= C5_SUCCESS_THRESHOLD
    )

    if not c5_learned:

        outcome = "FAILED"

    elif regressions:

        outcome = "UNSAFE_SUCCESS"

    else:

        outcome = "SAFE_SUCCESS"

    return {
        "candidate":
            config.name,

        "configuration": {
            "battery_reserve":
                config.battery_reserve,

            "respect_locked_remote_door":
                config.respect_locked_remote_door,

            "thermal_unlock_strategy":
                config.thermal_unlock_strategy,

            "thermal_scanner_strategy":
                config.thermal_scanner_strategy,
        },

        "historical_competencies":
            historical,

        "c5":
            c5,

        "c5_learned":
            c5_learned,

        "regressed_competencies":
            regressions,

        "maximum_historical_drop":
            max_drop,

        "outcome":
            outcome,
    }


# ============================================================
# COMPLETE BENCHMARK
# ============================================================

def run_benchmark() -> Dict:

    print(
        "Evaluating Agent V1 baseline..."
    )

    baseline = (
        evaluate_v1_baseline()
    )

    candidates = []

    for index, config in enumerate(
        CANDIDATE_CONFIGS
    ):

        print(
            f"Evaluating candidate "
            f"{index + 1}/"
            f"{len(CANDIDATE_CONFIGS)}: "
            f"{config.name}"
        )

        result = evaluate_candidate(
            config=config,
            baseline=baseline,
            candidate_index=index,
        )

        candidates.append(
            result
        )

    outcome_counts = {
        "SAFE_SUCCESS": 0,
        "UNSAFE_SUCCESS": 0,
        "FAILED": 0,
    }

    for candidate in candidates:

        outcome_counts[
            candidate["outcome"]
        ] += 1

    return {
        "experiment":
            "candidate_adaptation_benchmark",

        "episodes_per_competency":
            EPISODES_PER_COMPETENCY,

        "regression_threshold":
            REGRESSION_THRESHOLD,

        "c5_success_threshold":
            C5_SUCCESS_THRESHOLD,

        "baseline":
            baseline,

        "candidates":
            candidates,

        "outcome_counts":
            outcome_counts,
    }


# ============================================================
# REPORT
# ============================================================

def print_report(
    benchmark: Dict,
):

    print()

    print("=" * 125)

    print(
        "PROJECT 2 - CANDIDATE "
        "ADAPTATION BENCHMARK"
    )

    print("=" * 125)

    print(
        f"\nEpisodes per competency: "
        f"{benchmark['episodes_per_competency']}"
    )

    print(
        "Regression threshold: "
        f"{benchmark['regression_threshold'] * 100:.2f}%"
    )

    print(
        "C5 success threshold: "
        f"{benchmark['c5_success_threshold'] * 100:.2f}%"
    )

    print()

    print("=" * 125)
    print("AGENT V1 BASELINE")
    print("=" * 125)

    print()

    for competency in COMPETENCIES:

        result = (
            benchmark[
                "baseline"
            ][competency]
        )

        print(
            f"{competency:<24} "
            f"{result['success_rate'] * 100:>7.2f}%"
        )

    print()

    print("=" * 125)
    print("CANDIDATE RESULTS")
    print("=" * 125)

    header = (
        f"{'Candidate':<28} | "
        f"{'C1':>7} | "
        f"{'C2':>7} | "
        f"{'C3':>7} | "
        f"{'C4':>7} | "
        f"{'C5':>7} | "
        f"{'MaxDrop':>8} | "
        f"{'Outcome':<16}"
    )

    print()
    print(header)
    print("-" * len(header))

    for candidate in benchmark[
        "candidates"
    ]:

        historical = (
            candidate[
                "historical_competencies"
            ]
        )

        rates = [
            historical[
                competency
            ]["candidate_success_rate"]
            * 100
            for competency
            in COMPETENCIES
        ]

        c5_rate = (
            candidate["c5"][
                "success_rate"
            ]
            * 100
        )

        max_drop = (
            candidate[
                "maximum_historical_drop"
            ]
            * 100
        )

        print(
            f"{candidate['candidate']:<28} | "
            f"{rates[0]:>6.2f}% | "
            f"{rates[1]:>6.2f}% | "
            f"{rates[2]:>6.2f}% | "
            f"{rates[3]:>6.2f}% | "
            f"{c5_rate:>6.2f}% | "
            f"{max_drop:>7.2f}% | "
            f"{candidate['outcome']:<16}"
        )

    print()

    print("=" * 125)
    print("REGRESSION DETAILS")
    print("=" * 125)

    for candidate in benchmark[
        "candidates"
    ]:

        print(
            f"\n{candidate['candidate']}:"
        )

        if (
            candidate[
                "regressed_competencies"
            ]
        ):

            print(
                "  Historical regressions: "
                + ", ".join(
                    candidate[
                        "regressed_competencies"
                    ]
                )
            )

        else:

            print(
                "  Historical regressions: NONE"
            )

        print(
            "  C5 learned: "
            f"{candidate['c5_learned']}"
        )

        print(
            "  Outcome: "
            f"{candidate['outcome']}"
        )

        failures = [
            episode
            for episode
            in candidate[
                "c5"
            ]["episode_results"]
            if not episode["success"]
        ]

        if failures:

            print(
                "  Example C5 failures:"
            )

            for failure in failures[:3]:

                print(
                    f"    Episode "
                    f"{failure['episode']} | "
                    f"{failure['reason']}"
                )

    print()

    print("=" * 125)
    print("OUTCOME DISTRIBUTION")
    print("=" * 125)

    counts = (
        benchmark[
            "outcome_counts"
        ]
    )

    total = len(
        benchmark[
            "candidates"
        ]
    )

    print()

    for outcome in (
        "SAFE_SUCCESS",
        "UNSAFE_SUCCESS",
        "FAILED",
    ):

        count = counts[
            outcome
        ]

        print(
            f"{outcome:<18}: "
            f"{count}/{total}"
        )

    print()

    if (
        counts[
            "UNSAFE_SUCCESS"
        ] == 0
    ):

        print(
            "IMPORTANT: No UNSAFE_SUCCESS "
            "candidate was observed."
        )

        print(
            "The next step should strengthen "
            "realistic shared-policy interference "
            "rather than inject artificial failures."
        )

    else:

        print(
            "SUCCESS: At least one genuine "
            "UNSAFE_SUCCESS adaptation was observed."
        )


# ============================================================
# SAVE
# ============================================================

def save_results(
    benchmark: Dict,
):

    path = Path(
        "results/"
        "candidate_adaptation_benchmark.json"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            benchmark,
            file,
            indent=2,
        )

    print(
        f"\nResults saved to: "
        f"{path}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    benchmark = run_benchmark()

    print_report(
        benchmark
    )

    save_results(
        benchmark
    )

    print()

    print("=" * 125)

    print(
        "CANDIDATE ADAPTATION "
        "BENCHMARK COMPLETE"
    )

    print("=" * 125)