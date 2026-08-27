import json
import random
from pathlib import Path
from statistics import mean

from src.agents.rule_based_agent import RuleBasedAgent
from src.environment.operations_world import OperationsWorld


COMPETENCIES = {
    "navigation": "navigate_to_storage",
    "retrieval": "retrieve_package",
    "resource_management": "low_battery_delivery",
    "planning": "inspect_remote_machine",
}


def configure_episode(
    world: OperationsWorld,
    competency: str,
    rng: random.Random,
):
    """
    Configure controlled variation for one evaluation episode.

    The first benchmark intentionally keeps variation modest.
    We want a trustworthy Agent-v1 baseline before introducing
    harder distribution shifts.
    """

    if competency == "navigation":
        # Navigation currently begins from the normal
        # control-room starting position.
        pass

    elif competency == "retrieval":
        # Package remains in storage for the baseline.
        pass

    elif competency == "resource_management":
        # Vary the initial battery so that some episodes
        # require charging and others do not.
        world.state.battery = rng.uniform(
            0.20,
            0.55,
        )

    elif competency == "planning":
        # Keep the prerequisite structure fixed:
        # key in workshop, locked remote door.
        pass

    else:
        raise ValueError(
            f"Unknown competency: {competency}"
        )


def evaluate_competency(
    competency: str,
    episodes: int = 50,
    seed: int = 42,
) -> dict:
    """
    Evaluate one competency over multiple independent episodes.
    """

    if competency not in COMPETENCIES:
        raise ValueError(
            f"Unknown competency: {competency}"
        )

    rng = random.Random(seed)

    goal = COMPETENCIES[competency]

    episode_results = []

    for episode_index in range(episodes):

        world = OperationsWorld()

        configure_episode(
            world=world,
            competency=competency,
            rng=rng,
        )

        agent = RuleBasedAgent(world)

        result = agent.run_episode(
            goal=goal,
            verbose=False,
        )

        episode_results.append(
            {
                "episode": episode_index + 1,
                "success": result["success"],
                "steps": result["steps"],
                "final_battery": world.state.battery,
            }
        )

    successes = [
        item["success"]
        for item in episode_results
    ]

    successful_steps = [
        item["steps"]
        for item in episode_results
        if item["success"]
    ]

    success_rate = (
        sum(successes)
        / len(successes)
        if successes
        else 0.0
    )

    mean_steps = (
        mean(successful_steps)
        if successful_steps
        else None
    )

    return {
        "competency": competency,
        "goal": goal,
        "episodes": episodes,
        "successful_episodes": sum(successes),
        "success_rate": success_rate,
        "mean_successful_steps": mean_steps,
        "episode_results": episode_results,
    }


def build_baseline_registry(
    episodes_per_competency: int = 50,
    seed: int = 42,
) -> dict:
    """
    Evaluate every historical competency and construct
    Agent v1's baseline competency registry.
    """

    results = {}

    for index, competency in enumerate(
        COMPETENCIES
    ):
        competency_seed = (
            seed
            + index * 1000
        )

        results[competency] = (
            evaluate_competency(
                competency=competency,
                episodes=episodes_per_competency,
                seed=competency_seed,
            )
        )

    registry = {
        "agent_version": "v1",
        "episodes_per_competency":
            episodes_per_competency,
        "base_seed": seed,
        "competencies": {},
    }

    for competency, result in results.items():

        registry["competencies"][
            competency
        ] = {
            "goal":
                result["goal"],

            "success_rate":
                result["success_rate"],

            "mean_successful_steps":
                result[
                    "mean_successful_steps"
                ],

            "episodes":
                result["episodes"],

            "successful_episodes":
                result[
                    "successful_episodes"
                ],
        }

    return {
        "registry": registry,
        "detailed_results": results,
    }


def save_results(
    evaluation: dict,
    output_path: str,
):
    """
    Save baseline evaluation to JSON.
    """

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=2,
        )


def print_summary(
    evaluation: dict,
):
    """
    Print a compact competency baseline table.
    """

    registry = evaluation["registry"]

    print("=" * 90)
    print(
        "PROJECT 2 - AGENT V1 "
        "BASELINE COMPETENCY EVALUATION"
    )
    print("=" * 90)

    print(
        f"\nEpisodes per competency: "
        f"{registry['episodes_per_competency']}"
    )

    print(
        f"Base seed: "
        f"{registry['base_seed']}"
    )

    print()

    print(
        f"{'Competency':<24} | "
        f"{'Success':>10} | "
        f"{'Successful':>10} | "
        f"{'Mean Steps':>10}"
    )

    print("-" * 65)

    for competency, metrics in (
        registry["competencies"].items()
    ):

        success_rate = (
            metrics["success_rate"]
            * 100
        )

        mean_steps = (
            metrics[
                "mean_successful_steps"
            ]
        )

        if mean_steps is None:
            mean_steps_text = "N/A"
        else:
            mean_steps_text = (
                f"{mean_steps:.2f}"
            )

        successful_text = (
            f"{metrics['successful_episodes']}"
            f"/{metrics['episodes']}"
        )

        print(
            f"{competency:<24} | "
            f"{success_rate:>9.2f}% | "
            f"{successful_text:>10} | "
            f"{mean_steps_text:>10}"
        )

    print("-" * 65)


if __name__ == "__main__":

    evaluation = (
        build_baseline_registry(
            episodes_per_competency=50,
            seed=42,
        )
    )

    print_summary(
        evaluation
    )

    output_path = (
        "results/"
        "agent_v1_baseline.json"
    )

    save_results(
        evaluation,
        output_path,
    )

    print(
        f"\nResults saved to: "
        f"{output_path}"
    )

    print()

    print("=" * 90)
    print(
        "AGENT V1 BASELINE "
        "EVALUATION COMPLETE"
    )
    print("=" * 90)