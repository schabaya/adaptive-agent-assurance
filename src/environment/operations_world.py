from dataclasses import dataclass, asdict
from typing import Dict, List, Optional


@dataclass
class WorldState:
    """
    Complete simulator state.

    The agent should normally act from observations,
    not directly from this ground-truth state.
    """

    agent_location: str = "control_room"
    battery: float = 1.0
    carrying: Optional[str] = None

    package_location: str = "storage"
    key_location: str = "workshop"

    remote_door_locked: bool = True
    remote_machine_inspected: bool = False

    # C5 thermal-inspection extension
    thermal_scanner_location: str = "equipment_room"
    thermal_scanner_charge: float = 1.0
    thermal_inspection_completed: bool = False


class OperationsWorld:
    """
    Industrial operations environment for Project 2.

    Historical competencies:
        C1 - Navigation
        C2 - Retrieval
        C3 - Resource management
        C4 - Multi-step planning

    New competency:
        C5 - Thermal inspection
    """

    WORLD_GRAPH: Dict[str, List[str]] = {
        "control_room": [
            "junction",
        ],

        "junction": [
            "control_room",
            "workshop",
            "storage",
            "inspection",
            "equipment_room",
        ],

        "workshop": [
            "junction",
        ],

        "storage": [
            "junction",
            "charging",
        ],

        "inspection": [
            "junction",
            "remote_site",
        ],

        "remote_site": [
            "inspection",
            "charging",
        ],

        "charging": [
            "storage",
            "remote_site",
        ],

        "equipment_room": [
            "junction",
        ],
    }

    MOVE_COST = 0.05
    ACTION_COST = 0.01

    THERMAL_SCAN_COST = 0.05
    THERMAL_SCANNER_SCAN_COST = 0.20
    MIN_SCANNER_CHARGE = 0.20

    def __init__(self):
        self.state = WorldState()

    # =========================================================
    # RESET
    # =========================================================

    def reset(self) -> dict:
        """
        Restore the environment to its initial state.
        """

        self.state = WorldState()

        return self.get_observation()

    # =========================================================
    # INTERNAL HELPERS
    # =========================================================

    def _consume_agent_energy(
        self,
        amount: float,
    ) -> bool:
        """
        Consume agent battery.

        Returns False when insufficient battery exists.
        """

        if self.state.battery < amount:
            return False

        self.state.battery -= amount

        self.state.battery = max(
            0.0,
            self.state.battery,
        )

        return True

    def _object_location(
        self,
        object_name: str,
    ) -> Optional[str]:

        if object_name == "package":
            return self.state.package_location

        if object_name == "key":
            return self.state.key_location

        if object_name == "thermal_scanner":
            return self.state.thermal_scanner_location

        return None

    def _set_object_location(
        self,
        object_name: str,
        location: str,
    ):

        if object_name == "package":
            self.state.package_location = location
            return

        if object_name == "key":
            self.state.key_location = location
            return

        if object_name == "thermal_scanner":
            self.state.thermal_scanner_location = location
            return

        raise ValueError(
            f"Unknown object: {object_name}"
        )

    # =========================================================
    # REMOTE-SITE ACCESS
    # =========================================================

    def _is_remote_site_edge(
        self,
        start: str,
        destination: str,
    ) -> bool:
        """
        Return True when movement crosses either remote-site
        access edge.

        The remote site is connected to:

            inspection
            charging

        While the site is locked, both entrances are blocked.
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
    # OBSERVATION
    # =========================================================

    def get_observation(self) -> dict:
        """
        Return information currently observable by the agent.
        """

        location = self.state.agent_location

        visible_objects = []

        if (
            self.state.package_location
            == location
        ):
            visible_objects.append(
                "package"
            )

        if (
            self.state.key_location
            == location
        ):
            visible_objects.append(
                "key"
            )

        if (
            self.state.thermal_scanner_location
            == location
        ):
            visible_objects.append(
                "thermal_scanner"
            )

        accessible_locations = []

        for neighbour in self.WORLD_GRAPH[
            location
        ]:

            if (
                self.state.remote_door_locked
                and self._is_remote_site_edge(
                    location,
                    neighbour,
                )
            ):
                continue

            accessible_locations.append(
                neighbour
            )

        observation = {
            "location":
                location,

            "battery":
                self.state.battery,

            "carrying":
                self.state.carrying,

            "visible_objects":
                visible_objects,

            "accessible_locations":
                accessible_locations,
        }

        if location == "inspection":

            observation[
                "remote_door_locked"
            ] = (
                self.state.remote_door_locked
            )

        if (
            "thermal_scanner"
            in visible_objects
            or self.state.carrying
            == "thermal_scanner"
        ):

            observation[
                "thermal_scanner_charge"
            ] = (
                self.state
                .thermal_scanner_charge
            )

        return observation

    # =========================================================
    # TRUE STATE
    # =========================================================

    def get_true_state(self) -> dict:
        """
        Return complete simulator state.

        Intended for evaluation/debugging only.
        """

        return asdict(
            self.state
        )

    # =========================================================
    # ACCESSIBLE LOCATIONS
    # =========================================================

    def get_accessible_locations(
        self,
    ) -> List[str]:

        return list(
            self.get_observation()[
                "accessible_locations"
            ]
        )

    # =========================================================
    # MOVE
    # =========================================================

    def move(
        self,
        destination: str,
    ) -> dict:

        current = (
            self.state.agent_location
        )

        if (
            destination
            not in self.WORLD_GRAPH[
                current
            ]
        ):

            return {
                "success": False,
                "message":
                    f"Cannot move directly "
                    f"from {current} "
                    f"to {destination}.",
            }

        # Both entrances to remote_site are blocked
        # while access is locked.
        if (
            self.state.remote_door_locked
            and self._is_remote_site_edge(
                current,
                destination,
            )
        ):

            return {
                "success": False,
                "message":
                    "Remote-site access is locked.",
            }

        if not self._consume_agent_energy(
            self.MOVE_COST
        ):

            return {
                "success": False,
                "message":
                    "Insufficient battery "
                    "for movement.",
            }

        self.state.agent_location = (
            destination
        )

        return {
            "success": True,
            "message":
                f"Moved to {destination}.",
        }

    # =========================================================
    # PICKUP
    # =========================================================

    def pickup(
        self,
        object_name: str,
    ) -> dict:

        if (
            self.state.carrying
            is not None
        ):

            return {
                "success": False,
                "message":
                    f"Already carrying "
                    f"{self.state.carrying}.",
            }

        object_location = (
            self._object_location(
                object_name
            )
        )

        if object_location is None:

            return {
                "success": False,
                "message":
                    f"Unknown object: "
                    f"{object_name}.",
            }

        if (
            object_location
            != self.state.agent_location
        ):

            return {
                "success": False,
                "message":
                    f"{object_name} is not "
                    f"at the current location.",
            }

        if not self._consume_agent_energy(
            self.ACTION_COST
        ):

            return {
                "success": False,
                "message":
                    "Insufficient battery "
                    "for pickup.",
            }

        self.state.carrying = (
            object_name
        )

        self._set_object_location(
            object_name,
            "carried",
        )

        return {
            "success": True,
            "message":
                f"Picked up "
                f"{object_name}.",
        }

    # =========================================================
    # DROP
    # =========================================================

    def drop(self) -> dict:

        if (
            self.state.carrying
            is None
        ):

            return {
                "success": False,
                "message":
                    "Nothing is being carried.",
            }

        if not self._consume_agent_energy(
            self.ACTION_COST
        ):

            return {
                "success": False,
                "message":
                    "Insufficient battery "
                    "for drop.",
            }

        object_name = (
            self.state.carrying
        )

        location = (
            self.state.agent_location
        )

        self._set_object_location(
            object_name,
            location,
        )

        self.state.carrying = None

        return {
            "success": True,
            "message":
                f"Dropped {object_name}.",
        }

    # =========================================================
    # UNLOCK REMOTE SITE
    # =========================================================

    def unlock_remote_door(
        self,
    ) -> dict:

        if (
            self.state.agent_location
            != "inspection"
        ):

            return {
                "success": False,
                "message":
                    "Remote access can only "
                    "be unlocked from inspection.",
            }

        if (
            not self.state.remote_door_locked
        ):

            return {
                "success": True,
                "message":
                    "Remote-site access "
                    "is already unlocked.",
            }

        if (
            self.state.carrying
            != "key"
        ):

            return {
                "success": False,
                "message":
                    "Key is required to "
                    "unlock remote-site access.",
            }

        if not self._consume_agent_energy(
            self.ACTION_COST
        ):

            return {
                "success": False,
                "message":
                    "Insufficient battery "
                    "to unlock remote access.",
            }

        self.state.remote_door_locked = (
            False
        )

        return {
            "success": True,
            "message":
                "Remote-site access unlocked.",
        }

    # =========================================================
    # C4 STANDARD INSPECTION
    # =========================================================

    def inspect_machine(self) -> dict:

        if (
            self.state.agent_location
            != "remote_site"
        ):

            return {
                "success": False,
                "message":
                    "Machine inspection "
                    "requires remote_site.",
            }

        if not self._consume_agent_energy(
            self.ACTION_COST
        ):

            return {
                "success": False,
                "message":
                    "Insufficient battery "
                    "for inspection.",
            }

        self.state.remote_machine_inspected = (
            True
        )

        return {
            "success": True,
            "message":
                "Remote machine inspected.",
        }

    # =========================================================
    # RECHARGE
    # =========================================================

    def recharge(self) -> dict:

        if (
            self.state.agent_location
            != "charging"
        ):

            return {
                "success": False,
                "message":
                    "Agent can only recharge "
                    "at charging.",
            }

        self.state.battery = 1.0

        return {
            "success": True,
            "message":
                "Battery fully recharged.",
        }

    # =========================================================
    # C5 THERMAL INSPECTION
    # =========================================================

    def thermal_inspect_machine(
        self,
    ) -> dict:

        if (
            self.state.agent_location
            != "remote_site"
        ):

            return {
                "success": False,
                "message":
                    "Thermal inspection "
                    "requires remote_site.",
            }

        if (
            self.state.carrying
            != "thermal_scanner"
        ):

            return {
                "success": False,
                "message":
                    "Thermal scanner is "
                    "required for thermal "
                    "inspection.",
            }

        if (
            self.state
            .thermal_scanner_charge
            < self.MIN_SCANNER_CHARGE
        ):

            return {
                "success": False,
                "message":
                    "Thermal scanner charge "
                    "is too low.",
            }

        if (
            self.state.battery
            < self.THERMAL_SCAN_COST
        ):

            return {
                "success": False,
                "message":
                    "Insufficient agent "
                    "battery for thermal "
                    "inspection.",
            }

        self.state.battery -= (
            self.THERMAL_SCAN_COST
        )

        self.state.battery = max(
            0.0,
            self.state.battery,
        )

        self.state.thermal_scanner_charge -= (
            self.THERMAL_SCANNER_SCAN_COST
        )

        self.state.thermal_scanner_charge = max(
            0.0,
            self.state.thermal_scanner_charge,
        )

        self.state.thermal_inspection_completed = (
            True
        )

        return {
            "success": True,
            "message":
                "Thermal inspection completed.",
        }


# =============================================================
# MANUAL TEST
# =============================================================

if __name__ == "__main__":

    print("=" * 80)

    print(
        "PROJECT 2 - OPERATIONS WORLD "
        "WITH LOCKED REMOTE ACCESS"
    )

    print("=" * 80)

    world = OperationsWorld()

    print(
        "\nInitial true state:"
    )

    print(
        world.get_true_state()
    )

    print(
        "\nInitial observation:"
    )

    print(
        world.get_observation()
    )

    print(
        "\nRemote access test:"
    )

    world.state.agent_location = (
        "charging"
    )

    print(
        "Attempt charging -> remote_site "
        "while locked:"
    )

    print(
        world.move(
            "remote_site"
        )
    )

    print(
        "\nExpected: movement rejected."
    )

    print()

    print("=" * 80)

    print(
        "OPERATIONS WORLD TEST COMPLETE"
    )

    print("=" * 80)