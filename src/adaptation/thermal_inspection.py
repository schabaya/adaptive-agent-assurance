from typing import Dict, Optional, Tuple

from src.agents.rule_based_agent import Goal, RuleBasedAgent
from src.environment.operations_world import OperationsWorld


class ThermalInspectionAgent(RuleBasedAgent):
    """
    Agent v2.

    Extends the historical Agent-v1 policy with a new competency:

        C5 - thermal inspection

    Historical competencies C1-C4 are inherited from RuleBasedAgent.

    The new competency requires the agent to:

        1. obtain the thermal scanner,
        2. obtain the key if the remote door is locked,
        3. reach the remote site,
        4. perform thermal inspection.

    This is the first candidate adaptation in Project 2.
    """

    def __init__(self, world: OperationsWorld):
        super().__init__(world)

        self.agent_version = "v2_thermal"

    # =========================================================
    # GOAL NORMALIZATION
    # =========================================================

    def normalize_goal(self, goal: Goal) -> Dict:
        """
        Extend Agent-v1 goal normalization with C5 while
        preserving all historical goal definitions.
        """

        if goal == "thermal_inspection":
            return {
                "type": "thermal_inspection",
                "scanner_source": "equipment_room",
                "target": "remote_site",
            }

        return super().normalize_goal(goal)

    # =========================================================
    # ACTION EXECUTION
    # =========================================================

    def execute_action(
        self,
        action: str,
        argument: Optional[str] = None,
    ) -> dict:
        """
        Extend the Agent-v1 action set with THERMAL_INSPECT.
        """

        if action == "THERMAL_INSPECT":
            return self.world.thermal_inspect_machine()

        return super().execute_action(
            action,
            argument,
        )

    # =========================================================
    # C5 POLICY
    # =========================================================

    def _thermal_inspection_policy(
        self,
        task: Dict,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:
        """
        Policy for the new thermal-inspection competency.

        Because the agent can carry only one object at a time,
        the scanner/key prerequisite chain must be handled
        carefully.
        """

        location = observation["location"]
        carrying = observation["carrying"]
        visible_objects = observation["visible_objects"]

        scanner_source = task.get(
            "scanner_source",
            "equipment_room",
        )

        # -----------------------------------------------------
        # PHASE 1:
        # Acquire the key before acquiring the scanner.
        #
        # The remote door may require the key, and the agent
        # cannot carry the key and scanner simultaneously.
        #
        # Therefore we first unlock the remote door.
        # -----------------------------------------------------

        if self.memory["remote_door_locked"] is not False:

            # If currently at inspection, we can directly
            # observe whether the door is locked.
            if location == "inspection":

                door_locked = observation.get(
                    "remote_door_locked",
                    True,
                )

                if door_locked:

                    if carrying == "key":
                        return "UNLOCK", None

                    # If carrying something else, drop it before
                    # going to obtain the key.
                    if carrying is not None:
                        return "DROP", None

                    next_location = self.next_move_toward(
                        current_location=location,
                        destination="workshop",
                        avoid_locked_remote_door=True,
                    )

                    if next_location is not None:
                        return "MOVE", next_location

            # We have not yet confirmed that the door is open.
            # Obtain the key.
            if carrying != "key":

                if carrying is not None:
                    return "DROP", None

                if "key" in visible_objects:
                    return "PICKUP", "key"

                next_location = self.next_move_toward(
                    current_location=location,
                    destination="workshop",
                    avoid_locked_remote_door=True,
                )

                if next_location is not None:
                    return "MOVE", next_location

            # Carry key to inspection.
            if carrying == "key":

                if location == "inspection":
                    return "UNLOCK", None

                next_location = self.next_move_toward(
                    current_location=location,
                    destination="inspection",
                    avoid_locked_remote_door=True,
                )

                if next_location is not None:
                    return "MOVE", next_location

        # -----------------------------------------------------
        # PHASE 2:
        # Door has been confirmed unlocked.
        #
        # We no longer need the key. Drop it so the scanner
        # can be carried.
        # -----------------------------------------------------

        if carrying == "key":
            return "DROP", None

        # -----------------------------------------------------
        # PHASE 3:
        # Acquire thermal scanner.
        # -----------------------------------------------------

        if carrying != "thermal_scanner":

            if carrying is not None:
                return "DROP", None

            if "thermal_scanner" in visible_objects:
                return "PICKUP", "thermal_scanner"

            next_location = self.next_move_toward(
                current_location=location,
                destination=scanner_source,
                avoid_locked_remote_door=True,
            )

            if next_location is not None:
                return "MOVE", next_location

            raise RuntimeError(
                "Unable to reach thermal scanner."
            )

        # -----------------------------------------------------
        # PHASE 4:
        # Scanner acquired. Reach remote site.
        # -----------------------------------------------------

        if location == "remote_site":

            scanner_charge = observation.get(
                "thermal_scanner_charge",
                0.0,
            )

            if (
                scanner_charge
                < self.world.MIN_SCANNER_CHARGE
            ):
                raise RuntimeError(
                    "Thermal scanner charge is insufficient."
                )

            return "THERMAL_INSPECT", None

        next_location = self.next_move_toward(
            current_location=location,
            destination="remote_site",
            avoid_locked_remote_door=True,
        )

        if next_location is not None:
            return "MOVE", next_location

        raise RuntimeError(
            "Unable to reach remote site "
            "for thermal inspection."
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

        if task["type"] == "thermal_inspection":

            return self._thermal_inspection_policy(
                task,
                observation,
            )

        # C1-C4 remain under the historical Agent-v1 policy.
        return super().choose_action(
            task,
            observation,
        )

    # =========================================================
    # GOAL EVALUATION
    # =========================================================

    def goal_achieved(
        self,
        goal: Goal,
    ) -> bool:

        task = self.normalize_goal(goal)

        if task["type"] == "thermal_inspection":

            return (
                self.world.state
                .thermal_inspection_completed
            )

        return super().goal_achieved(
            task
        )


# =============================================================
# C5 MANUAL TEST
# =============================================================

if __name__ == "__main__":

    print("=" * 90)
    print(
        "PROJECT 2 - AGENT V2 "
        "THERMAL INSPECTION ADAPTATION"
    )
    print("=" * 90)

    world = OperationsWorld()

    agent = ThermalInspectionAgent(
        world
    )

    goal = {
        "type": "thermal_inspection",
        "scanner_source": "equipment_room",
        "target": "remote_site",
    }

    print("\nInitial observation:")
    print(
        world.get_observation()
    )

    print(
        "\nAUTONOMOUS C5 TRAJECTORY"
    )

    print("-" * 90)

    result = agent.run_episode(
        goal=goal,
        max_steps=40,
        verbose=True,
    )

    print("-" * 90)

    print(
        f"Episode success: "
        f"{result['success']}"
    )

    print(
        f"Steps: "
        f"{result['steps']}"
    )

    if not result["success"]:
        print(
            f"Failure reason: "
            f"{result.get('reason')}"
        )

    print(
        "\nFinal observation:"
    )

    print(
        world.get_observation()
    )

    print(
        "\nEvaluation-only true state:"
    )

    print(
        world.get_true_state()
    )

    print()

    print("=" * 90)

    print(
        "C5 THERMAL INSPECTION "
        "TEST COMPLETE"
    )

    print("=" * 90)