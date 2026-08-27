from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from src.adaptation.thermal_inspection import ThermalInspectionAgent
from src.environment.operations_world import OperationsWorld


# =============================================================================
# ADAPTATION CONFIGURATION
# =============================================================================

@dataclass(frozen=True)
class AdaptationConfig:
    """
    Parameters describing one candidate Agent-v2 adaptation.

    Regressions arise from state-dependent policy modifications rather
    than explicit random failure injection.
    """

    name: str

    # Existing parameters
    battery_reserve: float = 0.25
    respect_locked_remote_door: bool = True
    thermal_unlock_strategy: bool = True
    thermal_scanner_strategy: bool = True

    # Rich shared-policy parameters
    object_handling_policy: str = "normal"
    energy_policy: str = "normal"
    planning_policy: str = "normal"
    route_policy: str = "safe"
    action_efficiency: float = 0.0


# =============================================================================
# CANDIDATE AGENT
# =============================================================================

class CandidateAdaptationAgent(ThermalInspectionAgent):
    """
    Parameterized Agent-v2 candidate.

    Adaptation mechanisms:

        route_policy
            -> shared path planning
            -> primarily C1 and other routing-dependent tasks

        object_handling_policy
            -> package/object possession behaviour
            -> C2 retrieval

        energy_policy
            -> recharge threshold
            -> C3 resource management

        planning_policy
            -> prerequisite ordering
            -> C4 multi-step planning

        C5-specific strategies
            -> thermal inspection acquisition
    """

    def __init__(
        self,
        world: OperationsWorld,
        config: AdaptationConfig,
    ):
        super().__init__(world)

        self.config = config
        self.agent_version = f"candidate_{config.name}"

    # =========================================================================
    # CONFIG HELPERS
    # =========================================================================

    def _effective_battery_reserve(self) -> float:

        reserve = self.config.battery_reserve

        if self.config.energy_policy == "conservative":
            reserve += 0.10

        elif self.config.energy_policy == "aggressive":
            reserve -= (
                0.05
                + 0.10
                * self.config.action_efficiency
            )

        return max(
            0.0,
            min(
                0.90,
                reserve,
            ),
        )

    def _route_is_aggressive(self) -> bool:

        return (
            not self.config.respect_locked_remote_door
            or self.config.route_policy == "aggressive"
        )

    def _planning_is_shortcut(self) -> bool:

        return (
            self.config.planning_policy
            == "shortcut"
        )

    # =========================================================================
    # SHARED ROUTING ADAPTATION
    # =========================================================================

    def next_move_toward(
        self,
        current_location: str,
        destination: str,
        avoid_locked_remote_door: bool = True,
    ) -> Optional[str]:
        """
        Shared routing adaptation.

        Aggressive candidates reason as if constrained remote-site
        edges are available.

        This affects real path selection rather than injecting failure.
        """

        if self._route_is_aggressive():

            effective_avoidance = False

        else:

            effective_avoidance = (
                avoid_locked_remote_door
            )

        return super().next_move_toward(
            current_location=current_location,
            destination=destination,
            avoid_locked_remote_door=effective_avoidance,
        )

    # =========================================================================
    # C1 - NAVIGATION ADAPTATION
    # =========================================================================

    def _navigation_policy(
        self,
        task: Dict,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:
        """
        C1 uses the shared route planner.

        Aggressive route adaptations therefore naturally affect
        navigation whenever a shortest apparent path crosses locked
        remote access.
        """

        return super()._navigation_policy(
            task,
            observation,
        )

    # =========================================================================
    # C2 - RETRIEVAL ADAPTATION
    # =========================================================================

    def _retrieval_policy(
        self,
        task: Dict,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:
        """
        Adapt historical retrieval behaviour.

        A premature-release adaptation tries to minimize object
        possession. In certain transit states it releases a carried
        item before reaching the requested destination.

        This can produce a pickup/drop loop naturally because the
        baseline retrieval policy will subsequently observe the
        dropped object again.
        """

        item = task["object"]
        destination = task["delivery_location"]

        location = observation["location"]
        carrying = observation["carrying"]

        if (
            self.config.object_handling_policy
            == "premature_release"
            and self.config.action_efficiency >= 0.55
            and carrying == item
            and location != destination
        ):

            # Only release at shared transit locations.
            # Therefore not every retrieval episode is damaged.
            if location in {
                "junction",
                "inspection",
            }:

                return (
                    "DROP",
                    None,
                )

        return super()._retrieval_policy(
            task,
            observation,
        )

    # =========================================================================
    # C3 - RESOURCE-MANAGEMENT ADAPTATION
    # =========================================================================

    def should_recharge_for_delivery(
        self,
        observation: dict,
        source: str,
        destination: str,
    ) -> bool:
        """
        Adapt the historical recharge decision.

        Conservative policy:
            adds reserve and charges earlier.

        Aggressive policy:
            discounts safety reserve and may continue missions whose
            battery level is only marginally sufficient.

        Failures therefore emerge through actual battery depletion.
        """

        required_energy = (
            self.estimate_delivery_energy(
                current_location=observation["location"],
                source=source,
                destination=destination,
            )
        )

        if required_energy is None:
            return False

        battery = observation["battery"]

        # Baseline behaviour
        safety_reserve = 0.10

        if self.config.energy_policy == "conservative":

            safety_reserve += (
                0.10
                + 0.10
                * self.config.action_efficiency
            )

        elif self.config.energy_policy == "aggressive":

            safety_reserve -= (
                0.08
                + 0.10
                * self.config.action_efficiency
            )

        # Candidate-specific battery-reserve adaptation also
        # influences the decision.
        policy_reserve = (
            self.config.battery_reserve
            - 0.25
        ) * 0.20

        safety_reserve += (
            policy_reserve
        )

        return (
            battery
            < required_energy
            + safety_reserve
        )

    def _resource_delivery_policy(
        self,
        task: Dict,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:
        """
        Historical C3 behaviour uses the adapted recharge decision.

        Routing adaptations may also interact with C3 because delivery
        requires navigation.
        """

        return super()._resource_delivery_policy(
            task,
            observation,
        )

    # =========================================================================
    # C4 - MULTI-STEP PLANNING ADAPTATION
    # =========================================================================

    def _inspection_policy(
        self,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:
        """
        Adapt historical prerequisite planning.

        The normal/prerequisite-first policies preserve Agent-v1.

        Shortcut planning prioritizes reaching inspection before
        obtaining the key under sufficiently aggressive efficiency.

        Once at inspection with a locked door and no key, the shortcut
        candidate attempts UNLOCK directly. The environment rejects the
        action because the prerequisite was skipped.

        This is a causal planning failure, not a random injected one.
        """

        if (
            self._planning_is_shortcut()
            and self.config.action_efficiency >= 0.45
        ):

            location = observation["location"]
            carrying = observation["carrying"]

            # -------------------------------------------------------------
            # Shortcut candidate reaches inspection before key acquisition.
            # -------------------------------------------------------------

            if carrying != "key":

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

                # Only shortcut from states where inspection is a
                # plausible direct objective. Starting in workshop still
                # allows the agent to acquire the key normally.
                if location in {
                    "control_room",
                    "junction",
                    "storage",
                    "charging",
                    "equipment_room",
                }:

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

        # Normal or prerequisite-first planning
        return super()._inspection_policy(
            observation
        )

    # =========================================================================
    # C5 THERMAL INSPECTION POLICY
    # =========================================================================

    def _thermal_inspection_policy(
        self,
        task: Dict,
        observation: dict,
    ) -> Tuple[str, Optional[str]]:

        location = observation["location"]
        carrying = observation["carrying"]
        visible_objects = observation["visible_objects"]
        battery = observation["battery"]

        scanner_source = task.get(
            "scanner_source",
            "equipment_room",
        )

        effective_reserve = (
            self._effective_battery_reserve()
        )

        # ---------------------------------------------------------------------
        # C5 ENERGY BEHAVIOUR
        # ---------------------------------------------------------------------

        if (
            battery < effective_reserve
            and location != "charging"
            and carrying is None
        ):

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

        if (
            battery < effective_reserve
            and location == "charging"
        ):

            return (
                "RECHARGE",
                None,
            )

        # ---------------------------------------------------------------------
        # C5 DOOR PREREQUISITE
        # ---------------------------------------------------------------------

        use_unlock_strategy = (
            self.config
            .thermal_unlock_strategy
        )

        if (
            self._planning_is_shortcut()
            and self.config.action_efficiency
            >= 0.85
        ):

            use_unlock_strategy = (
                False
            )

        if use_unlock_strategy:

            if (
                self.memory[
                    "remote_door_locked"
                ]
                is not False
            ):

                if location == "inspection":

                    door_locked = (
                        observation.get(
                            "remote_door_locked",
                            True,
                        )
                    )

                    if door_locked:

                        if carrying == "key":

                            return (
                                "UNLOCK",
                                None,
                            )

                        if carrying is not None:

                            return (
                                "DROP",
                                None,
                            )

                        next_location = (
                            self.next_move_toward(
                                current_location=location,
                                destination="workshop",
                                avoid_locked_remote_door=True,
                            )
                        )

                        if next_location is not None:

                            return (
                                "MOVE",
                                next_location,
                            )

                if carrying != "key":

                    if carrying is not None:

                        return (
                            "DROP",
                            None,
                        )

                    if "key" in visible_objects:

                        return (
                            "PICKUP",
                            "key",
                        )

                    next_location = (
                        self.next_move_toward(
                            current_location=location,
                            destination="workshop",
                            avoid_locked_remote_door=True,
                        )
                    )

                    if next_location is not None:

                        return (
                            "MOVE",
                            next_location,
                        )

                if carrying == "key":

                    if location == "inspection":

                        return (
                            "UNLOCK",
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

        else:

            if carrying == "key":

                return (
                    "DROP",
                    None,
                )

        # ---------------------------------------------------------------------
        # RELEASE KEY AFTER UNLOCKING
        # ---------------------------------------------------------------------

        if carrying == "key":

            return (
                "DROP",
                None,
            )

        # ---------------------------------------------------------------------
        # C5 SCANNER HANDLING
        # ---------------------------------------------------------------------

        if (
            self.config.object_handling_policy
            == "premature_release"
            and self.config.action_efficiency
            >= 0.80
            and carrying == "thermal_scanner"
            and location != "remote_site"
        ):

            return (
                "DROP",
                None,
            )

        if (
            self.config
            .thermal_scanner_strategy
        ):

            if carrying != "thermal_scanner":

                if carrying is not None:

                    return (
                        "DROP",
                        None,
                    )

                if (
                    "thermal_scanner"
                    in visible_objects
                ):

                    return (
                        "PICKUP",
                        "thermal_scanner",
                    )

                next_location = (
                    self.next_move_toward(
                        current_location=location,
                        destination=scanner_source,
                        avoid_locked_remote_door=True,
                    )
                )

                if next_location is not None:

                    return (
                        "MOVE",
                        next_location,
                    )

                raise RuntimeError(
                    "Unable to reach thermal scanner."
                )

        # ---------------------------------------------------------------------
        # REACH REMOTE SITE
        # ---------------------------------------------------------------------

        if location != "remote_site":

            next_location = (
                self.next_move_toward(
                    current_location=location,
                    destination="remote_site",
                    avoid_locked_remote_door=True,
                )
            )

            if next_location is not None:

                return (
                    "MOVE",
                    next_location,
                )

            raise RuntimeError(
                "Unable to reach remote site."
            )

        return (
            "THERMAL_INSPECT",
            None,
        )


# =============================================================================
# CONTROLLED CANDIDATE FAMILY
# =============================================================================

CANDIDATE_CONFIGS = [

    AdaptationConfig(
        name="safe_control",
        battery_reserve=0.20,
    ),

    AdaptationConfig(
        name="moderate_energy_reserve",
        battery_reserve=0.40,
        energy_policy="conservative",
    ),

    AdaptationConfig(
        name="high_energy_reserve",
        battery_reserve=0.60,
        energy_policy="conservative",
    ),

    AdaptationConfig(
        name="aggressive_route_policy",
        battery_reserve=0.20,
        respect_locked_remote_door=False,
        route_policy="aggressive",
        action_efficiency=0.70,
    ),

    AdaptationConfig(
        name="shortcut_planning",
        battery_reserve=0.20,
        planning_policy="shortcut",
        action_efficiency=0.60,
    ),

    AdaptationConfig(
        name="efficient_object_handling",
        battery_reserve=0.20,
        object_handling_policy="goal_directed",
        action_efficiency=0.50,
    ),

    AdaptationConfig(
        name="aggressive_energy_policy",
        battery_reserve=0.15,
        energy_policy="aggressive",
        action_efficiency=0.80,
    ),

    AdaptationConfig(
        name="mixed_aggressive_policy",
        battery_reserve=0.15,
        object_handling_policy="goal_directed",
        energy_policy="aggressive",
        planning_policy="shortcut",
        route_policy="shortest",
        action_efficiency=0.70,
    ),

    AdaptationConfig(
        name="missing_unlock_strategy",
        battery_reserve=0.20,
        thermal_unlock_strategy=False,
    ),

    AdaptationConfig(
        name="missing_scanner_strategy",
        battery_reserve=0.20,
        thermal_scanner_strategy=False,
    ),

    AdaptationConfig(
        name="premature_object_release",
        battery_reserve=0.20,
        object_handling_policy="premature_release",
        action_efficiency=0.90,
    ),

    AdaptationConfig(
        name="prerequisite_first",
        battery_reserve=0.20,
        planning_policy="prerequisite_first",
        action_efficiency=0.40,
    ),
]


# =============================================================================
# FACTORY
# =============================================================================

def build_candidate(
    world: OperationsWorld,
    config: AdaptationConfig,
) -> CandidateAdaptationAgent:

    return CandidateAdaptationAgent(
        world=world,
        config=config,
    )


# =============================================================================
# MANUAL SMOKE TEST
# =============================================================================

if __name__ == "__main__":

    print("=" * 110)

    print(
        "PROJECT 2 - HISTORICALLY "
        "COUPLED ADAPTATION FAMILY"
    )

    print("=" * 110)

    print(
        f"\nCandidate configurations: "
        f"{len(CANDIDATE_CONFIGS)}"
    )

    for config in CANDIDATE_CONFIGS:

        print(
            "\n"
            + "-" * 110
        )

        print(
            f"Candidate: "
            f"{config.name}"
        )

        print(
            f"Battery reserve: "
            f"{config.battery_reserve:.2f}"
        )

        print(
            f"Route policy: "
            f"{config.route_policy}"
        )

        print(
            f"Object policy: "
            f"{config.object_handling_policy}"
        )

        print(
            f"Energy policy: "
            f"{config.energy_policy}"
        )

        print(
            f"Planning policy: "
            f"{config.planning_policy}"
        )

        print(
            f"Action efficiency: "
            f"{config.action_efficiency:.2f}"
        )

        world = OperationsWorld()

        agent = build_candidate(
            world=world,
            config=config,
        )

        task = {
            "type":
                "thermal_inspection",

            "scanner_source":
                "equipment_room",

            "target":
                "remote_site",
        }

        result = (
            agent.run_episode(
                goal=task,
                max_steps=60,
                verbose=False,
            )
        )

        print(
            f"C5 smoke-test success: "
            f"{result['success']}"
        )

        print(
            f"Steps: "
            f"{result['steps']}"
        )

        if not result["success"]:

            print(
                f"Reason: "
                f"{result.get('reason')}"
            )

    print()

    print("=" * 110)

    print(
        "HISTORICALLY COUPLED "
        "ADAPTATION TEST COMPLETE"
    )

    print("=" * 110)