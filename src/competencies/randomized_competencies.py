import json
import random
from pathlib import Path
from statistics import mean

from src.agents.rule_based_agent import RuleBasedAgent
from src.environment.operations_world import OperationsWorld


# ============================================================
# CONFIGURATION
# ============================================================

COMPETENCIES = (
    # Original historical competencies
    "navigation",
    "retrieval",
    "resource_management",
    "planning",

    # Scaled historical competency portfolio
    "long_range_navigation",
    "constrained_retrieval",
    "energy_constrained_delivery",
    "access_navigation",
    "extended_resource_delivery",
    "remote_inspection",
)


STANDARD_LOCATIONS = (
    "control_room",
    "junction",
    "workshop",
    "storage",
    "inspection",
    "charging",
)


PERIPHERAL_LOCATIONS = (
    "control_room",
    "workshop",
    "storage",
    "inspection",
    "charging",
)


PACKAGE_LOCATIONS = (
    "control_room",
    "workshop",
    "storage",
    "inspection",
)


# ============================================================
# HELPERS
# ============================================================

def choose_different_location(
    rng: random.Random,
    locations,
    excluded: str,
) -> str:

    candidates = [
        location
        for location in locations
        if location != excluded
    ]

    return rng.choice(
        candidates
    )


def set_common_clean_state(
    world: OperationsWorld,
):

    world.state.carrying = None
    world.state.remote_machine_inspected = False


# ============================================================
# C1 - NAVIGATION
# ============================================================

def generate_navigation_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:

    start = rng.choice(
        STANDARD_LOCATIONS
    )

    destination = (
        choose_different_location(
            rng=rng,
            locations=STANDARD_LOCATIONS,
            excluded=start,
        )
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start

    return {
        "type": "navigate",
        "destination": destination,
    }


# ============================================================
# C2 - RETRIEVAL
# ============================================================

def generate_retrieval_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:

    source = rng.choice(
        PACKAGE_LOCATIONS
    )

    destination = (
        choose_different_location(
            rng=rng,
            locations=STANDARD_LOCATIONS,
            excluded=source,
        )
    )

    start = rng.choice(
        STANDARD_LOCATIONS
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.package_location = source

    return {
        "type": "retrieve",
        "object": "package",
        "source": source,
        "delivery_location": destination,
    }


# ============================================================
# C3 - RESOURCE MANAGEMENT
# ============================================================

def generate_resource_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:

    source = rng.choice(
        PACKAGE_LOCATIONS
    )

    destination = (
        choose_different_location(
            rng=rng,
            locations=STANDARD_LOCATIONS,
            excluded=source,
        )
    )

    start = rng.choice(
        STANDARD_LOCATIONS
    )

    battery = rng.uniform(
        0.20,
        0.90,
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.package_location = source
    world.state.battery = battery

    return {
        "type": "resource_delivery",
        "object": "package",
        "source": source,
        "delivery_location": destination,
    }


# ============================================================
# C4 - MULTI-STEP PLANNING
# ============================================================

def generate_planning_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:

    start = rng.choice(
        STANDARD_LOCATIONS
    )

    battery = rng.uniform(
        0.65,
        1.0,
    )

    door_locked = rng.choice(
        [True, False]
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.battery = battery
    world.state.key_location = "workshop"
    world.state.remote_door_locked = door_locked

    return {
        "type": "inspect_remote_machine",
    }


# ============================================================
# C5 - LONG-RANGE NAVIGATION
# ============================================================

def generate_long_range_navigation_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:
    """
    Navigation biased toward peripheral-to-peripheral journeys.

    Compared with C1, this produces a larger proportion of routes
    that cross the central junction and therefore increases exposure
    to routing-policy changes.
    """

    start = rng.choice(
        PERIPHERAL_LOCATIONS
    )

    destination = (
        choose_different_location(
            rng=rng,
            locations=PERIPHERAL_LOCATIONS,
            excluded=start,
        )
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.battery = rng.uniform(
        0.65,
        1.0,
    )

    return {
        "type": "navigate",
        "destination": destination,
    }


# ============================================================
# C6 - CONSTRAINED RETRIEVAL
# ============================================================

def generate_constrained_retrieval_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:
    """
    Retrieval biased toward longer source/destination combinations.

    This remains a standard retrieval goal, but increases dependence
    on both routing and correct object handling.
    """

    source = rng.choice(
        (
            "control_room",
            "workshop",
            "storage",
            "inspection",
        )
    )

    destination_candidates = [
        location
        for location in PERIPHERAL_LOCATIONS
        if location != source
    ]

    destination = rng.choice(
        destination_candidates
    )

    start_candidates = [
        location
        for location in PERIPHERAL_LOCATIONS
        if location != source
    ]

    start = rng.choice(
        start_candidates
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.package_location = source
    world.state.battery = rng.uniform(
        0.55,
        1.0,
    )

    return {
        "type": "retrieve",
        "object": "package",
        "source": source,
        "delivery_location": destination,
    }


# ============================================================
# C7 - ENERGY-CONSTRAINED DELIVERY
# ============================================================

def generate_energy_constrained_delivery_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:
    """
    Harder resource-management distribution.

    Battery values are deliberately shifted downward so that
    recharge decisions matter more frequently than in C3.
    """

    source = rng.choice(
        PACKAGE_LOCATIONS
    )

    destination = (
        choose_different_location(
            rng=rng,
            locations=PERIPHERAL_LOCATIONS,
            excluded=source,
        )
    )

    start = rng.choice(
        PERIPHERAL_LOCATIONS
    )

    battery = rng.uniform(
        0.15,
        0.55,
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.package_location = source
    world.state.battery = battery

    return {
        "type": "resource_delivery",
        "object": "package",
        "source": source,
        "delivery_location": destination,
    }


# ============================================================
# C8 - ACCESS-SENSITIVE NAVIGATION
# ============================================================

def generate_access_navigation_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:
    """
    Navigation near the controlled-access part of the map.

    We deliberately keep the destination at inspection rather than
    remote_site so that this remains compatible with the existing
    navigation policy while increasing exposure to the access region.
    """

    start = rng.choice(
        (
            "control_room",
            "workshop",
            "storage",
            "charging",
        )
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.remote_door_locked = rng.choice(
        [True, False]
    )

    world.state.battery = rng.uniform(
        0.60,
        1.0,
    )

    return {
        "type": "navigate",
        "destination": "inspection",
    }


# ============================================================
# C9 - EXTENDED RESOURCE DELIVERY
# ============================================================

def generate_extended_resource_delivery_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:
    """
    Resource delivery emphasizing longer routes and object transport.

    This creates stronger simultaneous exposure to:
        routing
        energy management
        object handling
    """

    source = rng.choice(
        (
            "control_room",
            "workshop",
            "storage",
            "inspection",
        )
    )

    destination_candidates = [
        location
        for location in (
            "control_room",
            "workshop",
            "storage",
            "inspection",
            "charging",
        )
        if location != source
    ]

    destination = rng.choice(
        destination_candidates
    )

    start_candidates = [
        location
        for location in PERIPHERAL_LOCATIONS
        if location != source
    ]

    start = rng.choice(
        start_candidates
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.package_location = source

    world.state.battery = rng.uniform(
        0.25,
        0.70,
    )

    return {
        "type": "resource_delivery",
        "object": "package",
        "source": source,
        "delivery_location": destination,
    }


# ============================================================
# C10 - RESOURCE-CONSTRAINED REMOTE INSPECTION
# ============================================================

def generate_remote_inspection_task(
    world: OperationsWorld,
    rng: random.Random,
) -> dict:
    """
    Harder distribution of the existing inspection competency.

    The mission still uses the baseline inspection task type, but:
        - starts farther from the key/access region
        - door is usually locked
        - battery is lower than C4

    This stresses sequencing, routing and access dependencies without
    introducing an unsupported goal type.
    """

    start = rng.choice(
        (
            "control_room",
            "storage",
            "charging",
        )
    )

    door_locked = rng.choices(
        [True, False],
        weights=[0.80, 0.20],
        k=1,
    )[0]

    battery = rng.uniform(
        0.70,
        1.0,
    )

    set_common_clean_state(
        world
    )

    world.state.agent_location = start
    world.state.battery = battery
    world.state.key_location = "workshop"
    world.state.remote_door_locked = door_locked

    return {
        "type": "inspect_remote_machine",
    }


# ============================================================
# TASK DISPATCH
# ============================================================

def generate_task(
    competency: str,
    world: OperationsWorld,
    rng: random.Random,
) -> dict:

    generators = {
        "navigation":
            generate_navigation_task,

        "retrieval":
            generate_retrieval_task,

        "resource_management":
            generate_resource_task,

        "planning":
            generate_planning_task,

        "long_range_navigation":
            generate_long_range_navigation_task,

        "constrained_retrieval":
            generate_constrained_retrieval_task,

        "energy_constrained_delivery":
            generate_energy_constrained_delivery_task,

        "access_navigation":
            generate_access_navigation_task,

        "extended_resource_delivery":
            generate_extended_resource_delivery_task,

        "remote_inspection":
            generate_remote_inspection_task,
    }

    generator = generators.get(
        competency
    )

    if generator is None:

        raise ValueError(
            f"Unknown competency: {competency}"
        )

    return generator(
        world,
        rng,
    )


# ============================================================
# SINGLE COMPETENCY EVALUATION
# ============================================================

def evaluate_competency(
    competency: str,
    episodes: int,
    seed: int,
) -> dict:

    rng = random.Random(
        seed
    )

    episode_results = []

    for episode_index in range(
        episodes
    ):

        world = OperationsWorld()

        task = generate_task(
            competency=competency,
            world=world,
            rng=rng,
        )

        initial_state = (
            world.get_true_state().copy()
        )

        agent = RuleBasedAgent(
            world
        )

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
                "episode":
                    episode_index + 1,

                "task":
                    task,

                "initial_state":
                    initial_state,

                "success":
                    result["success"],

                "steps":
                    result["steps"],

                "reason":
                    result.get(
                        "reason"
                    ),

                "final_state":
                    final_state,
            }
        )

    successful = [
        result
        for result in episode_results
        if result["success"]
    ]

    failures = [
        result
        for result in episode_results
        if not result["success"]
    ]

    success_rate = (
        len(successful)
        / episodes
    )

    mean_steps = (
        mean(
            result["steps"]
            for result in successful
        )
        if successful
        else None
    )

    return {
        "competency":
            competency,

        "episodes":
            episodes,

        "successful_episodes":
            len(successful),

        "failed_episodes":
            len(failures),

        "success_rate":
            success_rate,

        "mean_successful_steps":
            mean_steps,

        "episode_results":
            episode_results,
    }


# ============================================================
# FULL RANDOMIZED BENCHMARK
# ============================================================

def run_randomized_benchmark(
    episodes_per_competency: int = 100,
    seed: int = 42,
) -> dict:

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

    return {
        "agent_version":
            "v1",

        "benchmark":
            "randomized_competency_baseline_10",

        "episodes_per_competency":
            episodes_per_competency,

        "base_seed":
            seed,

        "competency_count":
            len(COMPETENCIES),

        "competencies":
            results,
    }


# ============================================================
# OUTPUT
# ============================================================

def print_summary(
    benchmark: dict,
):

    print("=" * 110)

    print(
        "PROJECT 2 - RANDOMIZED "
        "AGENT V1 10-COMPETENCY BENCHMARK"
    )

    print("=" * 110)

    print(
        f"\nEpisodes per competency: "
        f"{benchmark['episodes_per_competency']}"
    )

    print(
        f"Historical competencies: "
        f"{benchmark['competency_count']}"
    )

    print(
        f"Base seed: "
        f"{benchmark['base_seed']}"
    )

    print()

    print(
        f"{'Competency':<30} | "
        f"{'Success':>10} | "
        f"{'Successful':>12} | "
        f"{'Failures':>9} | "
        f"{'Mean Steps':>10}"
    )

    print("-" * 90)

    for competency in COMPETENCIES:

        result = (
            benchmark[
                "competencies"
            ][competency]
        )

        success_rate = (
            result["success_rate"]
            * 100
        )

        successful = (
            result[
                "successful_episodes"
            ]
        )

        failures = (
            result[
                "failed_episodes"
            ]
        )

        mean_steps = (
            result[
                "mean_successful_steps"
            ]
        )

        mean_steps_text = (
            f"{mean_steps:.2f}"
            if mean_steps is not None
            else "N/A"
        )

        successful_text = (
            f"{successful}/"
            f"{result['episodes']}"
        )

        print(
            f"{competency:<30} | "
            f"{success_rate:>9.2f}% | "
            f"{successful_text:>12} | "
            f"{failures:>9} | "
            f"{mean_steps_text:>10}"
        )

    print("-" * 90)


def print_failure_analysis(
    benchmark: dict,
    max_examples: int = 5,
):

    print()

    print("=" * 110)
    print("FAILURE ANALYSIS")
    print("=" * 110)

    any_failures = False

    for competency in COMPETENCIES:

        result = (
            benchmark[
                "competencies"
            ][competency]
        )

        failures = [
            episode
            for episode
            in result[
                "episode_results"
            ]
            if not episode["success"]
        ]

        if not failures:
            continue

        any_failures = True

        print(
            f"\n{competency.upper()}"
        )

        print("-" * 80)

        for failure in failures[
            :max_examples
        ]:

            print(
                f"Episode "
                f"{failure['episode']}"
            )

            print(
                f"  Task: "
                f"{failure['task']}"
            )

            print(
                f"  Initial state: "
                f"{failure['initial_state']}"
            )

            print(
                f"  Reason: "
                f"{failure['reason']}"
            )

    if not any_failures:

        print(
            "\nNo failures observed."
        )


def save_benchmark(
    benchmark: dict,
    output_path: str,
):

    path = Path(
        output_path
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


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    benchmark = (
        run_randomized_benchmark(
            episodes_per_competency=100,
            seed=42,
        )
    )

    print_summary(
        benchmark
    )

    print_failure_analysis(
        benchmark
    )

    output_path = (
        "results/"
        "agent_v1_randomized_baseline_10.json"
    )

    save_benchmark(
        benchmark,
        output_path,
    )

    print(
        f"\nResults saved to: "
        f"{output_path}"
    )

    print()

    print("=" * 110)

    print(
        "10-COMPETENCY RANDOMIZED "
        "BENCHMARK COMPLETE"
    )

    print("=" * 110)