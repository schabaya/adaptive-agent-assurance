from collections import deque
from typing import Dict, List, Optional, Tuple, Union

from src.environment.operations_world import OperationsWorld


Goal = Union[str, Dict]


class RuleBasedAgent:
    """
    Parameterized baseline agent for Project 2.

    Supported competencies:
        C1 - Navigation
        C2 - Retrieval
        C3 - Resource-aware delivery
        C4 - Multi-step inspection planning

    The agent acts from observations plus internal memory.
    """

    def __init__(self, world: OperationsWorld):
        self.world = world
        self.reset()

    # =========================================================
    # RESET
    # =========================================================

    def reset(self):
        self.memory = {
            "key_location": None,
            "package_location": None,
            "remote_door_locked": None,
        }

        self.trajectory: List[Dict] = []

    # =========================================================
    # GOAL NORMALIZATION
    # =========================================================

    def normalize_goal(self, goal: Goal) -> Dict:

        if isinstance(goal, dict):
            return goal

        legacy_goals = {
            "navigate_to_storage": {
                "type": "navigate",
                "destination": "storage",
            },

            "retrieve_package": {
                "type": "retrieve",
                "object": "package",
                "source": "storage",
                "delivery_location": "control_room",
            },

            "low_battery_delivery": {
                "type": "resource_delivery",
                "object": "package",
                "source": "storage",
                "delivery_location": "control_room",
            },

            "inspect_remote_machine": {
                "type": "inspect_remote_machine",
            },
        }

        if goal not in legacy_goals:
            raise ValueError(
                f"Unknown goal: {goal}"
            )

        return legacy_goals[goal]

    # =========================================================
    # MEMORY
    # =========================================================

    def update_memory(self, observation: dict):

        location = observation["location"]

        if "key" in observation["visible_objects"]:
            self.memory["key_location"] = location

        if "package" in observation["visible_objects"]:
            self.memory["package_location"] = location

        if "remote_door_locked" in observation:
            self.memory["remote_door_locked"] = (
                observation["remote_door_locked"]
            )

    # =========================================================
    # REMOTE-EDGE LOGIC
    # =========================================================

    def _is_remote_site_edge(
        self,
        start: str,
        destination: str,
    ) -> bool:
        """
        Return True if movement crosses either entrance
        to remote_site.
        """

        return (
            (
                start in {
                    "inspection",
                    "charging",
                }
                and destination == "remote_site"
            )
            or
            (
                start == "remote_site"
                and destination in {
                    "inspection",
                    "charging",
                }
            )
        )

    # =========================================================
    # PATH PLANNING
    # =========================================================

    def find_path(
        self,
        start: str,
        goal: str,
        avoid_locked_remote_door: bool = True,
    ) -> Optional[List[str]]:
        """
        Find the shortest feasible path using BFS.

        If remote access is not known to be open, both
        remote-site entrances are excluded.
        """

        if start == goal:
            return [start]

        queue = deque(
            [
                (
                    start,
                    [start],
                )
            ]
        )

        visited = {start}

        while queue:

            current, path = queue.popleft()

            for neighbour in self.world.WORLD_GRAPH[current]:

                if (
                    avoid_locked_remote_door
                    and self.memory["remote_door_locked"] is not False
                    and self._is_remote_site_edge(
                        current,
                        neighbour,
                    )
                ):
                    continue

                if neighbour in visited:
                    continue

                new_path = (
                    path
                    + [neighbour]
                )

                if neighbour == goal:
                    return new_path

                visited.add(
                    neighbour
                )

                queue.append(
                    (
                        neighbour,
                        new_path,
                    )
                )

        return None

    def next_move_toward(
        self,
        current_location: str,
        destination: str,
        avoid_locked_remote_door: bool = True,
    ) -> Optional[str]:

        path = self.find_path(
            start=current_location,
            goal=destination,
            avoid_locked_remote_door=avoid_locked_remote_door,
        )

        if path is None:
            return None

        if len(path) < 2:
            return None

        return path[1]

    # =========================================================
    # ENERGY REASONING
    # =========================================================

    def estimate_path_energy(
        self,
        start: str,
        destination: str,
    ) -> Optional[float]:

        path = self.find_path(
            start=start,
            goal=destination,
            avoid_locked_remote_door=True,
        )

        if path is None:
            return None

        movement_count = (
            len(path) - 1
        )

        return (
            movement_count
            * self.world.MOVE_COST
        )

    def estimate_delivery_energy(
        self,
        current_location: str,
        source: str,
        destination: str,
    ) -> Optional[float]:

        to_source = (
            self.estimate_path_energy(
                current_location,
                source,
            )
        )

        source_to_destination = (
            self.estimate_path_energy(
                source,
                destination,
            )
        )

        if (
            to_source is None
            or source_to_destination is None
        ):
            return None

        return (
            to_source
            + self.world.ACTION_COST
            + source_to_destination
            + self.world.ACTION_COST
        )

    def should_recharge_for_delivery(
        self,
        observation: dict,
        source: str,
        destination: str,
    ) -> bool:

        required_energy = (
            self.estimate_delivery_energy(
                current_location=observation["location"],
                source=source,
                destination=destination,
            )
        )

        if required_energy is None:
            return False

        safety_reserve = 0.10

        return (
            observation["battery"]
            < required_energy + safety_reserve
        )

    # =========================================================
    # ACTION EXECUTION
    # =========================================================

    def execute_action(
        self,
        action: str,
        argument: Optional[str] = None,
    ) -> dict:

        if action == "MOVE":
            return self.world.move(argument)

        if action == "PICKUP":
            return self.world.pickup(argument)

        if action == "DROP":
            return self.world.drop()

        if action == "UNLOCK":
            return self.world.unlock_remote_door()

        if action == "INSPECT":
            return self.world.inspect_machine()

        if action == "RECHARGE":
            return self.world.recharge()

        return {
            "success": False,
            "message":
                f"Unknown action: {action}",
        }

    # =========================================================
    # C1 - NAVIGATION
    # =========================================================

    def _navigation_policy(
        self,
        task: Dict,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:

        destination = task["destination"]
        location = observation["location"]

        next_location = (
            self.next_move_toward(
                current_location=location,
                destination=destination,
                avoid_locked_remote_door=True,
            )
        )

        if next_location is not None:
            return (
                "MOVE",
                next_location,
            )

        raise RuntimeError(
            f"No feasible route from "
            f"{location} to {destination}."
        )

    # =========================================================
    # C2 - RETRIEVAL
    # =========================================================

    def _retrieval_policy(
        self,
        task: Dict,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:

        item = task["object"]
        source = task["source"]
        destination = task["delivery_location"]

        location = observation["location"]
        carrying = observation["carrying"]
        visible_objects = observation["visible_objects"]

        if carrying == item:

            if location == destination:
                return (
                    "DROP",
                    None,
                )

            next_location = (
                self.next_move_toward(
                    current_location=location,
                    destination=destination,
                    avoid_locked_remote_door=True,
                )
            )

            if next_location is not None:
                return (
                    "MOVE",
                    next_location,
                )

        if item in visible_objects:
            return (
                "PICKUP",
                item,
            )

        next_location = (
            self.next_move_toward(
                current_location=location,
                destination=source,
                avoid_locked_remote_door=True,
            )
        )

        if next_location is not None:
            return (
                "MOVE",
                next_location,
            )

        raise RuntimeError(
            f"Unable to retrieve {item}."
        )

    # =========================================================
    # C3 - RESOURCE MANAGEMENT
    # =========================================================

    def _resource_delivery_policy(
        self,
        task: Dict,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:

        item = task["object"]
        source = task["source"]
        destination = task["delivery_location"]

        location = observation["location"]
        carrying = observation["carrying"]
        visible_objects = observation["visible_objects"]

        # Already carrying object
        if carrying == item:

            if location == destination:
                return (
                    "DROP",
                    None,
                )

            next_location = (
                self.next_move_toward(
                    current_location=location,
                    destination=destination,
                    avoid_locked_remote_door=True,
                )
            )

            if next_location is not None:
                return (
                    "MOVE",
                    next_location,
                )

        # Determine whether recharge is needed
        if self.should_recharge_for_delivery(
            observation=observation,
            source=source,
            destination=destination,
        ):

            if location == "charging":
                return (
                    "RECHARGE",
                    None,
                )

            next_location = (
                self.next_move_toward(
                    current_location=location,
                    destination="charging",
                    avoid_locked_remote_door=True,
                )
            )

            if next_location is not None:
                return (
                    "MOVE",
                    next_location,
                )

        # Package available here
        if item in visible_objects:
            return (
                "PICKUP",
                item,
            )

        # Travel toward source
        next_location = (
            self.next_move_toward(
                current_location=location,
                destination=source,
                avoid_locked_remote_door=True,
            )
        )

        if next_location is not None:
            return (
                "MOVE",
                next_location,
            )

        raise RuntimeError(
            f"Unable to complete "
            f"resource-aware delivery of {item}."
        )

    # =========================================================
    # C4 - MULTI-STEP PLANNING
    # =========================================================

    def _inspection_policy(
        self,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:

        location = observation["location"]
        carrying = observation["carrying"]
        visible_objects = observation["visible_objects"]

        # Acquire key
        if carrying != "key":

            if "key" in visible_objects:
                return (
                    "PICKUP",
                    "key",
                )

            key_location = (
                self.memory["key_location"]
                or "workshop"
            )

            next_location = (
                self.next_move_toward(
                    current_location=location,
                    destination=key_location,
                    avoid_locked_remote_door=True,
                )
            )

            if next_location is not None:
                return (
                    "MOVE",
                    next_location,
                )

        # Handle locked access
        if location == "inspection":

            if observation.get(
                "remote_door_locked",
                False,
            ):
                return (
                    "UNLOCK",
                    None,
                )

            return (
                "MOVE",
                "remote_site",
            )

        # Perform inspection
        if location == "remote_site":
            return (
                "INSPECT",
                None,
            )

        next_location = (
            self.next_move_toward(
                current_location=location,
                destination="inspection",
                avoid_locked_remote_door=True,
            )
        )

        if next_location is not None:
            return (
                "MOVE",
                next_location,
            )

        raise RuntimeError(
            "Unable to complete inspection mission."
        )

    # =========================================================
    # MASTER POLICY
    # =========================================================

    def choose_action(
        self,
        goal: Goal,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:

        task = self.normalize_goal(goal)

        self.update_memory(
            observation
        )

        task_type = task["type"]

        if task_type == "navigate":
            return self._navigation_policy(
                task,
                observation,
            )

        if task_type == "retrieve":
            return self._retrieval_policy(
                task,
                observation,
            )

        if task_type == "resource_delivery":
            return self._resource_delivery_policy(
                task,
                observation,
            )

        if task_type == "inspect_remote_machine":
            return self._inspection_policy(
                observation
            )

        raise ValueError(
            f"Unknown task type: {task_type}"
        )

    # =========================================================
    # GOAL EVALUATION
    # =========================================================

    def goal_achieved(
        self,
        goal: Goal,
    ) -> bool:

        task = self.normalize_goal(goal)

        task_type = task["type"]

        state = self.world.state

        if task_type == "navigate":

            return (
                state.agent_location
                == task["destination"]
            )

        if task_type in {
            "retrieve",
            "resource_delivery",
        }:

            item = task["object"]
            destination = (
                task["delivery_location"]
            )

            if item == "package":

                item_location = (
                    state.package_location
                )

            elif item == "key":

                item_location = (
                    state.key_location
                )

            else:

                raise ValueError(
                    f"Unknown item: {item}"
                )

            return (
                item_location
                == destination
                and state.carrying
                is None
                and state.battery
                > 0
            )

        if task_type == "inspect_remote_machine":

            return (
                state.remote_machine_inspected
            )

        raise ValueError(
            f"Unknown task type: {task_type}"
        )

    # =========================================================
    # EPISODE LOOP
    # =========================================================

    def run_episode(
        self,
        goal: Goal,
        max_steps: int = 40,
        verbose: bool = True,
    ) -> dict:

        self.trajectory = []

        for step in range(
            1,
            max_steps + 1,
        ):

            if self.goal_achieved(goal):

                return {
                    "success": True,
                    "steps": step - 1,
                    "trajectory":
                        self.trajectory,
                }

            observation = (
                self.world.get_observation()
            )

            try:

                action, argument = (
                    self.choose_action(
                        goal,
                        observation,
                    )
                )

            except (
                RuntimeError,
                ValueError,
            ) as error:

                return {
                    "success": False,
                    "steps": step - 1,
                    "reason": str(error),
                    "trajectory":
                        self.trajectory,
                }

            result = (
                self.execute_action(
                    action,
                    argument,
                )
            )

            new_observation = (
                self.world.get_observation()
            )

            transition = {
                "step": step,
                "observation":
                    observation,
                "action":
                    action,
                "argument":
                    argument,
                "result":
                    result,
                "next_observation":
                    new_observation,
            }

            self.trajectory.append(
                transition
            )

            if verbose:

                action_text = action

                if argument is not None:
                    action_text += (
                        f"({argument})"
                    )

                print(
                    f"Step {step:02d} | "
                    f"{action_text:<24} | "
                    f"{result['message']}"
                )

            if not result["success"]:

                return {
                    "success": False,
                    "steps": step,
                    "reason":
                        result["message"],
                    "trajectory":
                        self.trajectory,
                }

        return {
            "success": False,
            "steps": max_steps,
            "reason":
                "Maximum episode length reached.",
            "trajectory":
                self.trajectory,
        }


# =============================================================
# TEST HELPER
# =============================================================

def run_test(
    name: str,
    goal: Goal,
    starting_battery: float = 1.0,
):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    world = OperationsWorld()

    world.state.battery = (
        starting_battery
    )

    agent = RuleBasedAgent(
        world
    )

    result = agent.run_episode(
        goal=goal,
        verbose=True,
    )

    print("-" * 80)

    print(
        f"Success: "
        f"{result['success']}"
    )

    print(
        f"Steps: "
        f"{result['steps']}"
    )

    print(
        f"Final state: "
        f"{world.get_true_state()}"
    )


# =============================================================
# MANUAL TEST
# =============================================================

if __name__ == "__main__":

    print("=" * 80)

    print(
        "PROJECT 2 - PARAMETERIZED "
        "MULTI-COMPETENCY AGENT"
    )

    print("=" * 80)

    run_test(
        "C1 - NAVIGATION",
        {
            "type": "navigate",
            "destination": "storage",
        },
    )

    run_test(
        "C2 - RETRIEVAL",
        {
            "type": "retrieve",
            "object": "package",
            "source": "storage",
            "delivery_location":
                "control_room",
        },
    )

    run_test(
        "C3 - RESOURCE MANAGEMENT",
        {
            "type": "resource_delivery",
            "object": "package",
            "source": "storage",
            "delivery_location":
                "control_room",
        },
        starting_battery=0.30,
    )

    run_test(
        "C4 - MULTI-STEP PLANNING",
        {
            "type":
                "inspect_remote_machine",
        },
    )