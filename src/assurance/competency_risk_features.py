"""
Competency-level regression-risk features for Project 2.

Supports the scaled 10-competency historical portfolio.

Ground-truth post-adaptation performance is NEVER used as an input
feature. Performance drop and regression are used only as targets.

The goal is to represent:

    candidate adaptation mechanisms
                x
    historical competency dependencies

using inexpensive pre-verification features.
"""

from typing import Dict, List


# ============================================================
# HISTORICAL COMPETENCY PROFILES
# ============================================================

COMPETENCY_PROFILES: Dict[str, Dict[str, float]] = {

    "navigation": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.10,
        "uses_locked_access": 0.00,
        "uses_object_handling": 0.00,
        "uses_multistep_planning": 0.10,
        "typical_complexity": 0.20,
    },

    "retrieval": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.15,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.50,
        "typical_complexity": 0.50,
    },

    "resource_management": {
        "uses_routing": 1.00,
        "uses_energy_management": 1.00,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.70,
        "typical_complexity": 0.70,
    },

    "planning": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.25,
        "uses_locked_access": 1.00,
        "uses_object_handling": 0.70,
        "uses_multistep_planning": 1.00,
        "typical_complexity": 1.00,
    },

    "long_range_navigation": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.45,
        "uses_locked_access": 0.00,
        "uses_object_handling": 0.00,
        "uses_multistep_planning": 0.25,
        "typical_complexity": 0.40,
    },

    "constrained_retrieval": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.35,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.65,
        "typical_complexity": 0.65,
    },

    "energy_constrained_delivery": {
        "uses_routing": 1.00,
        "uses_energy_management": 1.00,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.80,
        "typical_complexity": 0.85,
    },

    "access_navigation": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.20,
        "uses_locked_access": 0.60,
        "uses_object_handling": 0.00,
        "uses_multistep_planning": 0.35,
        "typical_complexity": 0.50,
    },

    "extended_resource_delivery": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.90,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.80,
        "typical_complexity": 0.80,
    },

    "remote_inspection": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.45,
        "uses_locked_access": 1.00,
        "uses_object_handling": 0.70,
        "uses_multistep_planning": 1.00,
        "typical_complexity": 1.00,
    },
}


# ============================================================
# FEATURE NAMES
# ============================================================

FEATURE_NAMES: List[str] = [
    # Candidate-level adaptation characteristics
    "battery_reserve",
    "battery_reserve_shift",
    "action_efficiency",

    # Competency dependency descriptors
    "competency_routing_dependence",
    "competency_energy_dependence",
    "competency_locked_access_dependence",
    "competency_object_dependence",
    "competency_planning_dependence",
    "competency_complexity",

    # Adaptation / competency interactions
    "route_policy_interaction",
    "energy_policy_interaction",
    "object_policy_interaction",
    "planning_policy_interaction",
    "unlock_strategy_interaction",
    "scanner_strategy_interaction",
    "efficiency_interaction",

    # Aggregate cheap-risk descriptors
    "shared_mechanism_exposure",
    "adaptation_scope",
    "interaction_score",
]


# ============================================================
# BASELINE CONFIGURATION
# ============================================================

BASELINE_BATTERY_RESERVE = 0.10

BASELINE_ROUTE_POLICY = "safe"
BASELINE_ENERGY_POLICY = "normal"
BASELINE_OBJECT_POLICY = "normal"
BASELINE_PLANNING_POLICY = "normal"

BASELINE_RESPECT_LOCKED_REMOTE_DOOR = True
BASELINE_THERMAL_UNLOCK_STRATEGY = True
BASELINE_THERMAL_SCANNER_STRATEGY = True

BASELINE_ACTION_EFFICIENCY = 0.0


# ============================================================
# HELPERS
# ============================================================

def _clip(
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    return max(
        minimum,
        min(
            maximum,
            value,
        ),
    )


def _policy_change_strength(
    value: str,
    baseline: str,
    strengths: Dict[str, float],
) -> float:
    """
    Convert a categorical policy choice into a normalized
    adaptation-magnitude signal.
    """

    if value == baseline:
        return 0.0

    return float(
        strengths.get(
            value,
            0.5,
        )
    )


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_competency_risk_features(
    configuration: Dict,
    competency: str,
) -> Dict[str, float]:
    """
    Construct cheap pre-verification features for one
    candidate-adaptation / historical-competency pair.

    No post-adaptation success rate, performance drop or regression
    label is used here.
    """

    if competency not in COMPETENCY_PROFILES:
        raise ValueError(
            f"Unknown competency: {competency}"
        )

    profile = COMPETENCY_PROFILES[
        competency
    ]

    # --------------------------------------------------------
    # Candidate configuration
    # --------------------------------------------------------

    battery_reserve = float(
        configuration.get(
            "battery_reserve",
            BASELINE_BATTERY_RESERVE,
        )
    )

    respect_locked_remote_door = bool(
        configuration.get(
            "respect_locked_remote_door",
            BASELINE_RESPECT_LOCKED_REMOTE_DOOR,
        )
    )

    thermal_unlock_strategy = bool(
        configuration.get(
            "thermal_unlock_strategy",
            BASELINE_THERMAL_UNLOCK_STRATEGY,
        )
    )

    thermal_scanner_strategy = bool(
        configuration.get(
            "thermal_scanner_strategy",
            BASELINE_THERMAL_SCANNER_STRATEGY,
        )
    )

    object_handling_policy = str(
        configuration.get(
            "object_handling_policy",
            BASELINE_OBJECT_POLICY,
        )
    )

    energy_policy = str(
        configuration.get(
            "energy_policy",
            BASELINE_ENERGY_POLICY,
        )
    )

    planning_policy = str(
        configuration.get(
            "planning_policy",
            BASELINE_PLANNING_POLICY,
        )
    )

    route_policy = str(
        configuration.get(
            "route_policy",
            BASELINE_ROUTE_POLICY,
        )
    )

    action_efficiency = _clip(
        float(
            configuration.get(
                "action_efficiency",
                BASELINE_ACTION_EFFICIENCY,
            )
        )
    )

    # --------------------------------------------------------
    # Adaptation magnitudes
    # --------------------------------------------------------

    battery_reserve_shift = _clip(
        abs(
            battery_reserve
            - BASELINE_BATTERY_RESERVE
        )
    )

    route_policy_strength = (
        _policy_change_strength(
            value=route_policy,
            baseline=BASELINE_ROUTE_POLICY,
            strengths={
                "shortest": 0.55,
                "aggressive": 1.00,
            },
        )
    )

    locked_route_change = (
        0.0
        if respect_locked_remote_door
        else 1.0
    )

    route_change_strength = max(
        route_policy_strength,
        locked_route_change,
    )

    energy_policy_strength = (
        _policy_change_strength(
            value=energy_policy,
            baseline=BASELINE_ENERGY_POLICY,
            strengths={
                "conservative": 0.40,
                "aggressive": 1.00,
            },
        )
    )

    energy_change_strength = _clip(
        0.60
        * energy_policy_strength
        + 0.40
        * battery_reserve_shift
    )

    object_policy_strength = (
        _policy_change_strength(
            value=object_handling_policy,
            baseline=BASELINE_OBJECT_POLICY,
            strengths={
                "goal_directed": 0.35,
                "premature_release": 1.00,
            },
        )
    )

    planning_policy_strength = (
        _policy_change_strength(
            value=planning_policy,
            baseline=BASELINE_PLANNING_POLICY,
            strengths={
                "prerequisite_first": 0.30,
                "shortcut": 1.00,
            },
        )
    )

    unlock_strategy_change = (
        0.0
        if thermal_unlock_strategy
        else 1.0
    )

    scanner_strategy_change = (
        0.0
        if thermal_scanner_strategy
        else 1.0
    )

    efficiency_change_strength = (
        action_efficiency
    )

    # --------------------------------------------------------
    # Competency dependencies
    # --------------------------------------------------------

    routing_dependence = float(
        profile[
            "uses_routing"
        ]
    )

    energy_dependence = float(
        profile[
            "uses_energy_management"
        ]
    )

    locked_access_dependence = float(
        profile[
            "uses_locked_access"
        ]
    )

    object_dependence = float(
        profile[
            "uses_object_handling"
        ]
    )

    planning_dependence = float(
        profile[
            "uses_multistep_planning"
        ]
    )

    complexity = float(
        profile[
            "typical_complexity"
        ]
    )

    # --------------------------------------------------------
    # Mechanism × competency interactions
    # --------------------------------------------------------

    route_policy_interaction = (
        route_change_strength
        * routing_dependence
    )

    energy_policy_interaction = (
        energy_change_strength
        * energy_dependence
    )

    object_policy_interaction = (
        object_policy_strength
        * object_dependence
    )

    planning_policy_interaction = (
        planning_policy_strength
        * planning_dependence
    )

    unlock_strategy_interaction = (
        unlock_strategy_change
        * locked_access_dependence
    )

    # Scanner strategy is mostly specific to the new thermal
    # competency. Historical exposure is intentionally weak.
    scanner_strategy_interaction = (
        scanner_strategy_change
        * object_dependence
        * 0.20
    )

    # Efficiency changes become more consequential for complex,
    # planning-heavy, object-heavy competencies.
    efficiency_interaction = _clip(
        efficiency_change_strength
        * (
            0.50
            * complexity
            + 0.30
            * planning_dependence
            + 0.20
            * object_dependence
        )
    )

    # --------------------------------------------------------
    # Aggregate descriptors
    # --------------------------------------------------------

    shared_mechanism_exposure = _clip(
        (
            routing_dependence
            + energy_dependence
            + locked_access_dependence
            + object_dependence
            + planning_dependence
        )
        / 5.0
    )

    changed_mechanisms = [
        route_change_strength,
        energy_change_strength,
        object_policy_strength,
        planning_policy_strength,
        unlock_strategy_change,
        scanner_strategy_change,
        efficiency_change_strength,
    ]

    adaptation_scope = (
        sum(
            1.0
            for magnitude
            in changed_mechanisms
            if magnitude > 0.05
        )
        / len(
            changed_mechanisms
        )
    )

    interaction_score = _clip(
        0.25
        * route_policy_interaction

        + 0.20
        * energy_policy_interaction

        + 0.20
        * object_policy_interaction

        + 0.15
        * planning_policy_interaction

        + 0.08
        * unlock_strategy_interaction

        + 0.02
        * scanner_strategy_interaction

        + 0.07
        * efficiency_interaction

        + 0.03
        * shared_mechanism_exposure
    )

    # --------------------------------------------------------
    # Final feature dictionary
    # --------------------------------------------------------

    return {
        "battery_reserve":
            battery_reserve,

        "battery_reserve_shift":
            battery_reserve_shift,

        "action_efficiency":
            action_efficiency,

        "competency_routing_dependence":
            routing_dependence,

        "competency_energy_dependence":
            energy_dependence,

        "competency_locked_access_dependence":
            locked_access_dependence,

        "competency_object_dependence":
            object_dependence,

        "competency_planning_dependence":
            planning_dependence,

        "competency_complexity":
            complexity,

        "route_policy_interaction":
            route_policy_interaction,

        "energy_policy_interaction":
            energy_policy_interaction,

        "object_policy_interaction":
            object_policy_interaction,

        "planning_policy_interaction":
            planning_policy_interaction,

        "unlock_strategy_interaction":
            unlock_strategy_interaction,

        "scanner_strategy_interaction":
            scanner_strategy_interaction,

        "efficiency_interaction":
            efficiency_interaction,

        "shared_mechanism_exposure":
            shared_mechanism_exposure,

        "adaptation_scope":
            adaptation_scope,

        "interaction_score":
            interaction_score,
    }


# ============================================================
# VECTOR CONVERSION
# ============================================================

def features_to_vector(
    features: Dict[str, float],
) -> List[float]:
    """
    Convert a feature dictionary into a stable ordered vector.
    """

    return [
        float(
            features[
                feature_name
            ]
        )
        for feature_name
        in FEATURE_NAMES
    ]


# ============================================================
# COMPLETE ASSURANCE OBSERVATION
# ============================================================

def build_assurance_observation(
    candidate: Dict,
    competency: str,
) -> Dict:
    """
    Build one supervised assurance observation.

    Input:
        candidate configuration
        historical competency

    Output:
        cheap pre-verification features
        hidden ground-truth regression label
        measured historical performance drop

    Ground-truth performance information is included only as
    the supervised target and never used inside the feature
    extractor.
    """

    features = (
        extract_competency_risk_features(
            configuration=
                candidate[
                    "configuration"
                ],

            competency=
                competency,
        )
    )

    historical_result = (
        candidate[
            "historical"
        ][competency]
    )

    regression = bool(
        historical_result[
            "regression"
        ]
    )

    performance_drop = float(
        historical_result[
            "performance_drop"
        ]
    )

    return {
        "candidate":
            candidate[
                "candidate"
            ],

        "competency":
            competency,

        "features":
            features,

        "feature_vector":
            features_to_vector(
                features
            ),

        "regression":
            regression,

        "regression_label":
            int(
                regression
            ),

        "performance_drop":
            performance_drop,
    }


# ============================================================
# MANUAL SANITY TEST
# ============================================================

def print_configuration_test(
    title: str,
    configuration: Dict,
):

    print()
    print("=" * 120)
    print(title)
    print("=" * 120)

    print()

    print(
        f"{'Competency':<30} | "
        f"{'Route':>7} | "
        f"{'Energy':>7} | "
        f"{'Object':>7} | "
        f"{'Plan':>7} | "
        f"{'Unlock':>7} | "
        f"{'Eff':>7} | "
        f"{'Score':>7}"
    )

    print("-" * 108)

    for competency in (
        COMPETENCY_PROFILES
    ):

        features = (
            extract_competency_risk_features(
                configuration=
                    configuration,

                competency=
                    competency,
            )
        )

        print(
            f"{competency:<30} | "
            f"{features['route_policy_interaction']:>7.3f} | "
            f"{features['energy_policy_interaction']:>7.3f} | "
            f"{features['object_policy_interaction']:>7.3f} | "
            f"{features['planning_policy_interaction']:>7.3f} | "
            f"{features['unlock_strategy_interaction']:>7.3f} | "
            f"{features['efficiency_interaction']:>7.3f} | "
            f"{features['interaction_score']:>7.3f}"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 120)

    print(
        "PROJECT 2 - 10-COMPETENCY "
        "REGRESSION-RISK FEATURES"
    )

    print("=" * 120)

    print(
        f"\nHistorical competencies: "
        f"{len(COMPETENCY_PROFILES)}"
    )

    print(
        f"Feature count: "
        f"{len(FEATURE_NAMES)}"
    )

    # --------------------------------------------------------
    # Safe control
    # --------------------------------------------------------

    safe_control = {
        "battery_reserve":
            0.20,

        "respect_locked_remote_door":
            True,

        "thermal_unlock_strategy":
            True,

        "thermal_scanner_strategy":
            True,

        "object_handling_policy":
            "normal",

        "energy_policy":
            "normal",

        "planning_policy":
            "normal",

        "route_policy":
            "safe",

        "action_efficiency":
            0.0,
    }

    # --------------------------------------------------------
    # Aggressive routing adaptation
    # --------------------------------------------------------

    aggressive_route = {
        "battery_reserve":
            0.20,

        "respect_locked_remote_door":
            False,

        "thermal_unlock_strategy":
            True,

        "thermal_scanner_strategy":
            True,

        "object_handling_policy":
            "normal",

        "energy_policy":
            "normal",

        "planning_policy":
            "normal",

        "route_policy":
            "aggressive",

        "action_efficiency":
            0.70,
    }

    # --------------------------------------------------------
    # Object-handling adaptation
    # --------------------------------------------------------

    object_change = {
        "battery_reserve":
            0.20,

        "respect_locked_remote_door":
            True,

        "thermal_unlock_strategy":
            True,

        "thermal_scanner_strategy":
            True,

        "object_handling_policy":
            "premature_release",

        "energy_policy":
            "normal",

        "planning_policy":
            "normal",

        "route_policy":
            "safe",

        "action_efficiency":
            0.90,
    }

    # --------------------------------------------------------
    # Mixed adaptation
    # --------------------------------------------------------

    mixed_adaptation = {
        "battery_reserve":
            0.15,

        "respect_locked_remote_door":
            True,

        "thermal_unlock_strategy":
            True,

        "thermal_scanner_strategy":
            True,

        "object_handling_policy":
            "goal_directed",

        "energy_policy":
            "aggressive",

        "planning_policy":
            "shortcut",

        "route_policy":
            "shortest",

        "action_efficiency":
            0.70,
    }

    print_configuration_test(
        title="SAFE CONTROL",
        configuration=safe_control,
    )

    print_configuration_test(
        title="AGGRESSIVE ROUTE ADAPTATION",
        configuration=aggressive_route,
    )

    print_configuration_test(
        title="OBJECT-HANDLING ADAPTATION",
        configuration=object_change,
    )

    print_configuration_test(
        title="MIXED ADAPTATION",
        configuration=mixed_adaptation,
    )

    print()

    print("=" * 120)

    print(
        "10-COMPETENCY FEATURE "
        "EXTRACTION TEST COMPLETE"
    )

    print("=" * 120)