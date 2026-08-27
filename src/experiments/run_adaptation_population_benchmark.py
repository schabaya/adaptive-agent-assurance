"""
Competency-level regression-risk features for Project 2.

Purpose
-------
Given:

    1. a candidate adaptation configuration, and
    2. one historical competency,

construct inexpensive pre-verification features describing how
strongly the adaptation may interact with that competency.

IMPORTANT
---------
Ground-truth post-adaptation performance is NOT used as an input
feature. It is used only later as the regression label.

The feature representation intentionally focuses on interactions
between:

    candidate adaptation mechanisms
                x
    historical competency dependencies

rather than simply exposing a competency's measured post-adaptation
performance.

This version supports the scaled 10-competency historical portfolio.
"""

from typing import Dict, List


# ============================================================
# HISTORICAL COMPETENCY DESCRIPTIONS
# ============================================================

COMPETENCY_PROFILES: Dict[str, Dict[str, float]] = {

    # --------------------------------------------------------
    # C1 - Basic navigation
    # --------------------------------------------------------

    "navigation": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.10,
        "uses_locked_access": 0.00,
        "uses_object_handling": 0.00,
        "uses_multistep_planning": 0.10,
        "typical_complexity": 0.20,
    },

    # --------------------------------------------------------
    # C2 - Retrieval
    # --------------------------------------------------------

    "retrieval": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.15,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.50,
        "typical_complexity": 0.50,
    },

    # --------------------------------------------------------
    # C3 - Resource-aware delivery
    # --------------------------------------------------------

    "resource_management": {
        "uses_routing": 1.00,
        "uses_energy_management": 1.00,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.70,
        "typical_complexity": 0.70,
    },

    # --------------------------------------------------------
    # C4 - Multi-step inspection planning
    # --------------------------------------------------------

    "planning": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.25,
        "uses_locked_access": 1.00,
        "uses_object_handling": 0.70,
        "uses_multistep_planning": 1.00,
        "typical_complexity": 1.00,
    },

    # --------------------------------------------------------
    # C5 - Long-range navigation
    # --------------------------------------------------------

    "long_range_navigation": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.45,
        "uses_locked_access": 0.00,
        "uses_object_handling": 0.00,
        "uses_multistep_planning": 0.25,
        "typical_complexity": 0.40,
    },

    # --------------------------------------------------------
    # C6 - Constrained retrieval
    # --------------------------------------------------------

    "constrained_retrieval": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.35,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.65,
        "typical_complexity": 0.65,
    },

    # --------------------------------------------------------
    # C7 - Energy-constrained delivery
    # --------------------------------------------------------

    "energy_constrained_delivery": {
        "uses_routing": 1.00,
        "uses_energy_management": 1.00,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.80,
        "typical_complexity": 0.85,
    },

    # --------------------------------------------------------
    # C8 - Access-sensitive navigation
    # --------------------------------------------------------

    "access_navigation": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.20,
        "uses_locked_access": 0.60,
        "uses_object_handling": 0.00,
        "uses_multistep_planning": 0.35,
        "typical_complexity": 0.50,
    },

    # --------------------------------------------------------
    # C9 - Extended resource delivery
    # --------------------------------------------------------

    "extended_resource_delivery": {
        "uses_routing": 1.00,
        "uses_energy_management": 0.90,
        "uses_locked_access": 0.00,
        "uses_object_handling": 1.00,
        "uses_multistep_planning": 0.80,
        "typical_complexity": 0.80,
    },

    # --------------------------------------------------------
    # C10 - Remote inspection
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Candidate-level adaptation magnitude
    # --------------------------------------------------------

    "battery_reserve",
    "battery_reserve_shift",
    "action_efficiency",

    # --------------------------------------------------------
    # Competency dependency descriptors
    # --------------------------------------------------------

    "competency_routing_dependence",
    "competency_energy_dependence",
    "competency_locked_access_dependence",
    "competency_object_dependence",
    "competency_planning_dependence",
    "competency_complexity",

    # --------------------------------------------------------
    # Adaptation / competency interactions
    # --------------------------------------------------------

    "route_policy_interaction",
    "energy_policy_interaction",
    "object_policy_interaction",
    "planning_policy_interaction",
    "unlock_strategy_interaction",
    "scanner_strategy_interaction",
    "efficiency_interaction",

    # --------------------------------------------------------
    # Aggregate cheap-risk descriptors
    # --------------------------------------------------------

    "shared_mechanism_exposure",
    "adaptation_scope",
    "interaction_score",
]


# ============================================================
# BASELINE POLICY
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

    profile = (
        COMPETENCY_PROFILES[
            competency
        ]
    )

    # ========================================================
    # CANDIDATE CONFIGURATION
    # ========================================================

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

    # ========================================================
    # ADAPTATION MAGNITUDES
    # ========================================================

    battery_reserve_shift = _clip(
        abs(
            battery_reserve
            - BASELINE_BATTERY_RESERVE
        )
    )

    # Route modification has two sources:
    #
    # 1. explicit route_policy
    # 2. abandoning locked-door-aware routing
    #
    # We combine them rather than leaking the raw flags directly.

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

    # Battery reserve itself also modifies resource behaviour.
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

    # ========================================================
    # COMPETENCY DEPENDENCIES
    # ========================================================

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

    # ========================================================
    # MECHANISM × COMPETENCY INTERACTIONS
    # ========================================================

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

    # Thermal scanner behaviour primarily concerns the new
    # competency. Historical exposure is therefore intentionally
    # weak and mediated through shared object handling.

    scanner_strategy_interaction = (
        scanner_strategy_change
        * object_dependence
        * 0.20
    )

    # Efficiency-oriented adaptations can become more consequential
    # for competencies that are both complex and planning dependent.

    efficiency_interaction = (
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

    efficiency_interaction = _clip(
        efficiency_interaction
    )

    # ========================================================
    # SHARED MECHANISM EXPOSURE
    # ========================================================

    shared_mechanism_exposure = (
        routing_dependence
        + energy_dependence
        + locked_access_dependence
        + object_dependence
        + planning_dependence
    ) / 5.0

    shared_mechanism_exposure = _clip(
        shared_mechanism_exposure
    )

    # ========================================================
    # ADAPTATION SCOPE
    # ========================================================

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
        / len(changed_mechanisms)
    )

    # ========================================================
    # AGGREGATE INTERACTION SCORE
    # ========================================================

    interaction_score = (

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

    interaction_score = _clip(
        interaction_score
    )

    # ========================================================
    # FINAL FEATURE VECTOR
    # ========================================================

    features = {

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

    return features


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
    the supervised target and is never used inside the feature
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
# MANUAL FEATURE TEST
# ============================================================

def print_configuration_test(
    title: str,
    configuration: Dict,
):

    print()
    print("=" * 110)
    print(title)
    print("=" * 110)

    print(
        f"\n{'Competency':<30} | "
        f"{'Route':>7} | "
        f"{'Energy':>7} | "
        f"{'Object':>7} | "
        f"{'Plan':>7} | "
        f"{'Eff':>7} | "
        f"{'Score':>7}"
    )

    print("-" * 90)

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
            f"{features['efficiency_interaction']:>7.3f} | "
            f"{features['interaction_score']:>7.3f}"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 110)

    print(
        "PROJECT 2 - 10-COMPETENCY "
        "REGRESSION-RISK FEATURES"
    )

    print("=" * 110)

    print(
        f"\nHistorical competencies: "
        f"{len(COMPETENCY_PROFILES)}"
    )

    print(
        f"Feature count: "
        f"{len(FEATURE_NAMES)}"
    )

    # --------------------------------------------------------
    # Safe / low-interference configuration
    # --------------------------------------------------------

    example_safe = {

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
    # Aggressive route adaptation
    # --------------------------------------------------------

    example_route_change = {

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

    example_object_change = {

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

    example_mixed = {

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
        configuration=example_safe,
    )

    print_configuration_test(
        title="AGGRESSIVE ROUTE ADAPTATION",
        configuration=example_route_change,
    )

    print_configuration_test(
        title="OBJECT-HANDLING ADAPTATION",
        configuration=example_object_change,
    )

    print_configuration_test(
        title="MIXED ADAPTATION",
        configuration=example_mixed,
    )

    print()

    print("=" * 110)

    print(
        "10-COMPETENCY FEATURE "
        "EXTRACTION TEST COMPLETE"
    )

    print("=" * 110)