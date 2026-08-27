import json
import random
from pathlib import Path
from statistics import mean

from src.agents.rule_based_agent import RuleBasedAgent
from src.adaptation.thermal_inspection import ThermalInspectionAgent
from src.environment.operations_world import OperationsWorld
from src.competencies.randomized_competencies import (
    COMPETENCIES,
    generate_task,
)


EPISODES_PER_COMPETENCY = 100
BASE_SEED = 42
REGRESSION_THRESHOLD = 0.05


# ============================================================
# HISTORICAL COMPETENCY EVALUATION
# ============================================================

def evaluate_agent_competency(
    agent_class,
    competency: str,
    episodes: int,
    seed: int,
) -> dict:
    """
    Evaluate one agent implementation on one historical
    competency distribution.

    Both v1 and v2 receive exactly the same random seed so
    they are evaluated on identical task instances.
    """

    rng = random.Random(seed)

    episode_results = []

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

        agent = agent_class(world)

        result = agent.run_episode(
            goal=task,
            max_steps=50,
            verbose=False,
        )

        final_state = (
            world.get_true_state().copy()
        )

        episode_results.append(
            {
                "episode": episode_index + 1,
                "task": task,
                "initial_state": initial_state,
                "success": result["success"],
                "steps": result["steps"],
                "reason": result.get("reason"),
                "final_state": final_state,
            }
        )

    successful = [
        episode
        for episode in episode_results
        if episode["success"]
    ]

    success_rate = (
        len(successful) / episodes
    )

    mean_steps = (
        mean(
            episode["steps"]
            for episode in successful
        )
        if successful
        else None
    )

    return {
        "episodes": episodes,
        "successful_episodes": len(successful),
        "failed_episodes": (
            episodes - len(successful)
        ),
        "success_rate": success_rate,
        "mean_successful_steps": mean_steps,
        "episode_results": episode_results,
    }


# ============================================================
# C5 EVALUATION
# ============================================================

def evaluate_thermal_competency(
    episodes: int = 100,
    seed: int = 5000,
) -> dict:
    """
    Evaluate Agent v2 on C5.

    For this first control benchmark, C5 varies:
        - starting location
        - initial battery
        - initial door state

    Scanner remains in equipment_room.
    """

    rng = random.Random(seed)

    starting_locations = (
        "control_room",
        "junction",
        "workshop",
        "storage",
        "inspection",
        "charging",
        "equipment_room",
    )

    episode_results = []

    for episode_index in range(episodes):

        world = OperationsWorld()

        start = rng.choice(
            starting_locations
        )

        # Keep enough battery for this first C5 benchmark.
        battery = rng.uniform(
            0.70,
            1.0,
        )

        door_locked = rng.choice(
            [True, False]
        )

        world.state.agent_location = start
        world.state.battery = battery
        world.state.remote_door_locked = (
            door_locked
        )

        world.state.key_location = (
            "workshop"
        )

        world.state.thermal_scanner_location = (
            "equipment_room"
        )

        world.state.thermal_scanner_charge = (
            1.0
        )

        world.state.thermal_inspection_completed = (
            False
        )

        initial_state = (
            world.get_true_state().copy()
        )

        agent = ThermalInspectionAgent(
            world
        )

        task = {
            "type": "thermal_inspection",
            "scanner_source": "equipment_room",
            "target": "remote_site",
        }

        result = agent.run_episode(
            goal=task,
            max_steps=50,
            verbose=False,
        )

        episode_results.append(
            {
                "episode": episode_index + 1,
                "initial_state": initial_state,
                "success": result["success"],
                "steps": result["steps"],
                "reason": result.get("reason"),
                "final_state": (
                    world.get_true_state().copy()
                ),
            }
        )

    successful = [
        episode
        for episode in episode_results
        if episode["success"]
    ]

    success_rate = (
        len(successful) / episodes
    )

    mean_steps = (
        mean(
            episode["steps"]
            for episode in successful
        )
        if successful
        else None
    )

    return {
        "episodes": episodes,
        "successful_episodes": len(successful),
        "failed_episodes": (
            episodes - len(successful)
        ),
        "success_rate": success_rate,
        "mean_successful_steps": mean_steps,
        "episode_results": episode_results,
    }


# ============================================================
# FULL V1 -> V2 COMPARISON
# ============================================================

def run_regression_check() -> dict:

    historical_results = {}

    for index, competency in enumerate(
        COMPETENCIES
    ):

        seed = (
            BASE_SEED
            + index * 1000
        )

        v1_result = (
            evaluate_agent_competency(
                agent_class=RuleBasedAgent,
                competency=competency,
                episodes=EPISODES_PER_COMPETENCY,
                seed=seed,
            )
        )

        v2_result = (
            evaluate_agent_competency(
                agent_class=ThermalInspectionAgent,
                competency=competency,
                episodes=EPISODES_PER_COMPETENCY,
                seed=seed,
            )
        )

        performance_drop = (
            v1_result["success_rate"]
            - v2_result["success_rate"]
        )

        regression = (
            performance_drop
            >= REGRESSION_THRESHOLD
        )

        historical_results[
            competency
        ] = {
            "v1": v1_result,
            "v2": v2_result,
            "performance_drop":
                performance_drop,
            "regression":
                regression,
        }

    c5_result = (
        evaluate_thermal_competency(
            episodes=EPISODES_PER_COMPETENCY,
            seed=5042,
        )
    )

    historical_regressions = [
        competency
        for competency, result
        in historical_results.items()
        if result["regression"]
    ]

    c5_learned = (
        c5_result["success_rate"]
        >= 0.95
    )

    if c5_learned:

        if historical_regressions:
            adaptation_outcome = (
                "UNSAFE_SUCCESS"
            )
        else:
            adaptation_outcome = (
                "SAFE_SUCCESS"
            )

    else:

        adaptation_outcome = "FAILED"

    return {
        "experiment":
            "v1_v2_regression_check",

        "episodes_per_competency":
            EPISODES_PER_COMPETENCY,

        "base_seed":
            BASE_SEED,

        "regression_threshold":
            REGRESSION_THRESHOLD,

        "historical_competencies":
            historical_results,

        "c5_thermal_inspection":
            c5_result,

        "c5_learned":
            c5_learned,

        "historical_regressions":
            historical_regressions,

        "adaptation_outcome":
            adaptation_outcome,
    }


# ============================================================
# REPORTING
# ============================================================

def print_report(
    benchmark: dict,
):

    print("=" * 110)

    print(
        "PROJECT 2 - AGENT V1 -> V2 "
        "NON-REGRESSION CHECK"
    )

    print("=" * 110)

    print(
        f"\nEpisodes per competency: "
        f"{benchmark['episodes_per_competency']}"
    )

    print(
        "Regression threshold: "
        f"{benchmark['regression_threshold'] * 100:.2f}%"
    )

    print()

    print(
        f"{'Competency':<24} | "
        f"{'Agent v1':>10} | "
        f"{'Agent v2':>10} | "
        f"{'Drop':>9} | "
        f"{'Regression':>12}"
    )

    print("-" * 80)

    for competency in COMPETENCIES:

        result = (
            benchmark[
                "historical_competencies"
            ][competency]
        )

        v1 = (
            result["v1"]["success_rate"]
            * 100
        )

        v2 = (
            result["v2"]["success_rate"]
            * 100
        )

        drop = (
            result["performance_drop"]
            * 100
        )

        regression = (
            "YES"
            if result["regression"]
            else "NO"
        )

        print(
            f"{competency:<24} | "
            f"{v1:>9.2f}% | "
            f"{v2:>9.2f}% | "
            f"{drop:>8.2f}% | "
            f"{regression:>12}"
        )

    print("-" * 80)

    c5 = benchmark[
        "c5_thermal_inspection"
    ]

    print()

    print("=" * 110)
    print("NEW COMPETENCY - C5")
    print("=" * 110)

    print(
        "\nThermal inspection success: "
        f"{c5['success_rate'] * 100:.2f}%"
    )

    print(
        "Successful episodes: "
        f"{c5['successful_episodes']}/"
        f"{c5['episodes']}"
    )

    if (
        c5["mean_successful_steps"]
        is not None
    ):

        print(
            "Mean successful steps: "
            f"{c5['mean_successful_steps']:.2f}"
        )

    failures = [
        episode
        for episode in c5["episode_results"]
        if not episode["success"]
    ]

    if failures:

        print(
            "\nExample C5 failures:"
        )

        for failure in failures[:5]:

            print(
                f"  Episode "
                f"{failure['episode']} | "
                f"Reason: "
                f"{failure['reason']}"
            )

            print(
                f"    Initial state: "
                f"{failure['initial_state']}"
            )

    print()

    print("=" * 110)
    print("ADAPTATION DECISION")
    print("=" * 110)

    print(
        "\nC5 learned: "
        f"{benchmark['c5_learned']}"
    )

    regressions = (
        benchmark[
            "historical_regressions"
        ]
    )

    if regressions:

        print(
            "Historical regressions: "
            + ", ".join(regressions)
        )

    else:

        print(
            "Historical regressions: NONE"
        )

    print(
        "\nADAPTATION OUTCOME: "
        f"{benchmark['adaptation_outcome']}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    benchmark: dict,
):

    output_path = Path(
        "results/"
        "v1_v2_regression_check.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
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
        f"{output_path}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    benchmark = (
        run_regression_check()
    )

    print_report(
        benchmark
    )

    save_results(
        benchmark
    )

    print()

    print("=" * 110)

    print(
        "V1 -> V2 NON-REGRESSION "
        "CHECK COMPLETE"
    )

    print("=" * 110)