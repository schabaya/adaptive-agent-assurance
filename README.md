# Adaptive Agent Assurance

## Risk-Aware Selective Verification for Continually Adapting Autonomous Agents

This project investigates a central reliability problem in long-lived autonomous agents:

> **How can an autonomous agent determine whether a proposed adaptation is safe to accept without exhaustively re-testing every previously learned competency?**

Continually adapting agents may improve their ability to solve new tasks while unintentionally degrading capabilities that previously worked correctly.

Traditional regression testing addresses this problem by re-evaluating the entire historical test suite. For autonomous agents with a growing set of competencies, however, exhaustive verification becomes increasingly expensive.

This project explores an alternative:

**predict which historical competencies are most likely to regress, selectively verify them, and use the resulting evidence to support adaptation acceptance or rejection.**

The experimental results demonstrate that competency–adaptation interaction structure can substantially reduce the amount of historical verification required while maintaining strong detection of unsafe adaptations.

---

# 1. Research Motivation

Consider a long-running autonomous agent that has already learned many competencies:

```text
C1
C2
C3
...
Cn
```

The agent then acquires or adapts to a new competency:

```text
C(n+1)
```

The adaptation may improve the new capability while modifying shared mechanisms such as:

- routing
- planning
- resource management
- object handling
- access-control behaviour
- action efficiency

Those modifications can introduce regressions in earlier competencies.

A conservative assurance strategy would execute:

```text
adapt
   ↓
re-test C1
re-test C2
re-test C3
...
re-test Cn
   ↓
accept / reject
```

As the competency set grows, this becomes expensive.

The research question explored here is whether the agent can instead perform:

```text
candidate adaptation
        ↓
estimate regression risk
        ↓
rank historical competencies
        ↓
selectively verify
        ↓
observe evidence
        ↓
accept / reject adaptation
```

This converts adaptation assurance into a **risk-aware verification allocation problem**.

---

# 2. Research Hypothesis

The core hypothesis is:

> Historical competencies are not equally vulnerable to every adaptation. If the mechanisms affected by an adaptation overlap with the mechanisms required by a competency, that interaction can provide useful evidence about regression risk.

For example, an adaptation that significantly changes route selection should be more relevant to competencies that depend strongly on routing than to competencies that rarely use navigation.

The project therefore constructs **competency–adaptation interaction features** and tests whether they can predict regression risk.

---

# 3. Experimental Environment

The project uses a synthetic autonomous operations environment.

The agent operates across locations, manipulates objects, manages energy, handles restricted access, and completes multi-step missions.

The environment provides controlled ground truth, allowing adaptations to be deliberately introduced and their consequences measured.

This is important because the project distinguishes between:

```text
features available before verification
```

and:

```text
ground-truth regression outcomes observed after testing
```

Post-adaptation performance is used only as the experimental label and is **not exposed to the risk model as an input feature**.

---

# 4. Historical Competency Suite

The final experimental benchmark contains **10 historical competencies**.

| Competency | Description |
|---|---|
| Navigation | Reach a specified destination |
| Retrieval | Locate, collect and deliver an object |
| Resource Management | Complete delivery while respecting energy constraints |
| Planning | Execute a multi-step inspection mission |
| Long-Range Navigation | Navigate across longer routes |
| Constrained Retrieval | Retrieve objects under additional operational constraints |
| Energy-Constrained Delivery | Complete deliveries with stronger energy requirements |
| Access Navigation | Navigate through restricted-access areas |
| Extended Resource Delivery | Perform longer resource-aware delivery missions |
| Remote Inspection | Complete remote inspection missions requiring multiple mechanisms |

The randomized baseline evaluates each competency over **100 episodes**.

Baseline performance:

```text
navigation                     100/100
retrieval                      100/100
resource_management            100/100
planning                       100/100
long_range_navigation          100/100
constrained_retrieval          100/100
energy_constrained_delivery    100/100
access_navigation              100/100
extended_resource_delivery     100/100
remote_inspection              100/100
```

This establishes a stable pre-adaptation competency baseline.

---

# 5. Candidate Adaptations

Candidate adaptations modify behavioural mechanisms used by the agent.

Examples include changes affecting:

- route selection
- battery reserve behaviour
- energy policy
- object handling
- planning behaviour
- action efficiency
- access strategy
- scanner behaviour

Candidate adaptations are first evaluated on the **new target competency**.

Only candidates that successfully acquire the new competency are retained for historical regression analysis.

This produces an important distinction:

```text
SAFE_SUCCESS
```

The candidate succeeds on the new competency and does not produce unacceptable historical regression.

```text
UNSAFE_SUCCESS
```

The candidate succeeds on the new competency but damages one or more historical competencies.

This represents the central continual-adaptation problem:

> **Successful learning does not imply safe learning.**

---

# 6. Assurance Dataset

The final 10-competency experiment produced:

```text
Source candidate adaptations:       120
Successful candidates retained:      82

SAFE_SUCCESS:                        47
UNSAFE_SUCCESS:                      35

Historical competencies:             10

Total assurance observations:       820
Regression observations:            215
Non-regression observations:        605

Observation-level regression rate: 26.22%
```

Each candidate contributes one assurance observation for each historical competency:

```text
82 candidates × 10 competencies = 820 observations
```

The prediction unit is therefore:

> **candidate adaptation × historical competency**

rather than simply the candidate adaptation itself.

---

# 7. Regression Distribution

Regression rates differ substantially across competencies.

| Competency | Regression Rate |
|---|---:|
| Navigation | 32.93% |
| Retrieval | 8.54% |
| Resource Management | 32.93% |
| Planning | 7.32% |
| Long-Range Navigation | 32.93% |
| Constrained Retrieval | 40.24% |
| Energy-Constrained Delivery | 34.15% |
| Access Navigation | 32.93% |
| Extended Resource Delivery | 32.93% |
| Remote Inspection | 7.32% |

This heterogeneity is useful for selective verification because adaptation risk is not distributed uniformly across historical capabilities.

![Regression Rate by Competency](results/figures/01_regression_rate_by_competency.png)

---

# 8. Regression-Risk Features

Each candidate–competency pair is represented using **19 assurance features**.

The features describe both the adaptation and the competency's dependency on mechanisms that may have changed.

Examples include:

```text
battery_reserve
battery_reserve_shift
action_efficiency

competency_routing_dependence
competency_energy_dependence
competency_locked_access_dependence
competency_object_dependence
competency_planning_dependence
competency_complexity

route_policy_interaction
energy_policy_interaction
object_policy_interaction
planning_policy_interaction
unlock_strategy_interaction
scanner_strategy_interaction
efficiency_interaction

shared_mechanism_exposure
adaptation_scope
interaction_score
```

The most important design principle is that these features are intended to be available **before exhaustive historical verification**.

---

# 9. Competency–Adaptation Interaction

Suppose a candidate adaptation strongly modifies routing.

A routing-dependent competency should receive a large:

```text
route_policy_interaction
```

while a competency that does not depend strongly on routing should receive a smaller value.

The same principle applies to:

```text
energy
object handling
planning
access
efficiency
```

An aggregate interaction score summarizes the estimated exposure of a historical competency to the proposed adaptation.

Conceptually:

```text
interaction risk
       =
adaptation magnitude
       ×
competency dependence
```

This creates an inexpensive structural prior about where regressions may occur.

---

# 10. Regression-Risk Model

A supervised regression-risk model estimates:

```text
P(
    historical competency regresses
    |
    candidate adaptation,
    competency profile
)
```

The model does **not** receive the actual post-adaptation performance result as an input.

Ground truth is used only for training and evaluation.

---

# 11. Leakage-Resistant Candidate-Level Evaluation

Because every candidate produces multiple competency observations, randomly splitting individual rows would leak information.

For example:

```text
candidate 17 / navigation → training
candidate 17 / retrieval  → testing
```

would allow the model to indirectly encounter the same adaptation in both sets.

The project therefore splits at the **candidate level**.

```text
training candidates
        ∩
test candidates
        =
∅
```

Thirty independent candidate-held-out splits are evaluated.

---

# 12. Multiseed Risk-Model Results

Across **30 independent candidate-level splits**, the regression-risk model achieved:

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| ROC-AUC | **95.98%** | 1.40% |
| PR-AUC | **86.48%** | 4.92% |
| Recall @ 0.50 | **94.56%** | 4.36% |
| Precision @ 0.50 | **76.40%** | 3.93% |

ROC-AUC ranged from:

```text
92.05% → 99.11%
```

across the 30 held-out splits.

![Multiseed ROC-AUC](results/figures/06_multiseed_roc_auc.png)

These results suggest that adaptation–competency interaction features contain substantial information about historical regression risk in the current experimental environment.

---

# 13. Assurance-Oriented Thresholding

Standard classification thresholding is not necessarily appropriate for assurance.

Missing a regression may be substantially more costly than verifying an additional safe competency.

The project therefore evaluates an assurance-oriented operating point emphasizing regression recall.

Across the 30 splits:

```text
Mean assurance recall:        87.53%
Mean assurance precision:     81.60%
Mean verification fraction:   28.59%
```

This means the model flagged approximately **28.6% of historical competency observations for verification on average** under this operating procedure.

![Verification Fraction](results/figures/07_multiseed_verification_fraction.png)

---

# 14. Selective Verification

The central experiment asks:

> If only a limited fraction of historical competencies can be re-tested, which ones should be selected?

Four strategies are compared:

### Learned Risk Ranking

Rank competencies using predicted regression probability.

### Interaction Ranking

Rank using the engineered competency–adaptation interaction score.

### Random Verification

Randomly select competencies.

### Oracle

Rank using ground-truth regression outcomes.

The oracle is not deployable. It represents an experimental upper bound.

---

# 15. Regression Detection Under Limited Verification

The learned risk model substantially improves regression detection over random selection at important verification budgets.

| Budget | Risk Ranked | Interaction | Random | Oracle |
|---:|---:|---:|---:|---:|
| 10% | 12.67% | 12.85% | 10.01% | 15.86% |
| 20% | 25.25% | 24.93% | 19.98% | 31.28% |
| 30% | 38.04% | 36.29% | 30.12% | 45.38% |
| 40% | **52.72%** | 46.19% | 39.91% | 59.48% |
| 50% | **66.52%** | 50.93% | 49.97% | 72.06% |
| 75% | **95.43%** | 75.23% | 79.95% | 98.86% |
| 100% | 100% | 100% | 100% | 100% |

![Regression Detection Recall](results/figures/04_selective_verification_regression_recall.png)

At a 50% verification budget, learned risk ranking detects:

```text
66.52% of regressions
```

compared with approximately:

```text
49.97% under random verification.
```

---

# 16. Unsafe Adaptation Detection

Regression-level recall is not the only relevant safety metric.

An adaptation may produce multiple regressions. For deployment decisions, the critical question is often:

> **Did selective verification discover enough evidence to identify that the candidate adaptation is unsafe?**

The experiment therefore measures **unsafe-adaptation detection**.

Results:

| Budget | Risk Ranked | Interaction | Random | Oracle |
|---:|---:|---:|---:|---:|
| 10% | 80.46% | 81.46% | 63.51% | 100% |
| 20% | 80.79% | 84.48% | 85.08% | 100% |
| 30% | 82.00% | 84.48% | 92.29% | 100% |
| 40% | **97.54%** | **100.00%** | 95.08% | 100% |
| 50% | **98.61%** | **100.00%** | 96.68% | 100% |
| 75% | 100% | 100% | 99.32% | 100% |
| 100% | 100% | 100% | 100% | 100% |

![Unsafe Adaptation Detection](results/figures/02_verification_vs_unsafe_detection.png)

---

# 17. Primary Experimental Result

The strongest operating point observed in the current experiment is:

```text
Interaction-ranked verification
Verification budget:       40%
Unsafe detection:         100%
Unsafe acceptance:          0%
```

In other words:

> **Within this synthetic 10-competency environment and candidate-adaptation distribution, all unsafe candidate adaptations were detected while explicitly re-testing only 40% of historical competencies.**

This should **not** be interpreted as a universal guarantee that 40% verification is sufficient for arbitrary autonomous agents.

It is an empirical result for the current experimental system.

---

# 18. Adaptation Decision Policies

Selective verification becomes useful when connected to an adaptation decision.

The project evaluates four verification policies:

```text
Learned risk
Interaction ranking
Hybrid risk + interaction
Random verification
```

The decision pipeline is:

```text
candidate adaptation
        ↓
risk estimation
        ↓
competency ranking
        ↓
selective verification
        ↓
regression evidence
        ↓
ACCEPT / REJECT
```

---

# 19. Safety–Cost Trade-Off

At a 40% verification budget:

| Policy | Unsafe Detection | Unsafe Acceptance | Decision Accuracy |
|---|---:|---:|---:|
| Learned Risk | 97.54% | 2.46% | 98.93% |
| Interaction | **100.00%** | **0.00%** | **100.00%** |
| Hybrid | 98.99% | 1.01% | 99.60% |
| Random | 95.08% | 4.92% | 97.82% |

![Unsafe Acceptance](results/figures/03_verification_vs_unsafe_acceptance.png)

![Safety Cost Frontier](results/figures/08_safety_cost_frontier.png)

The results expose the fundamental assurance trade-off:

```text
less verification
        ↓
lower cost
        ↓
greater probability of missing regression
```

versus:

```text
more verification
        ↓
higher cost
        ↓
greater assurance
```

---

# 20. Regression Severity

Not all regressions have equal consequences.

The project therefore also measures how much of the total observed regression severity is captured by each verification strategy.

![Regression Severity Capture](results/figures/05_regression_severity_capture.png)

This distinguishes:

```text
How many regressions were detected?
```

from:

```text
How much total performance degradation was detected?
```

This distinction is important for future risk-aware assurance systems where regression consequences differ substantially.

---

# 21. System Architecture

The experimental pipeline can be summarized as:

```text
┌───────────────────────────────┐
│ Baseline Autonomous Agent     │
│ 10 historical competencies   │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│ Candidate Adaptation          │
│ Behaviour/policy changes      │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│ New-Competency Evaluation     │
└───────────────┬───────────────┘
                │
          successful only
                │
                ▼
┌───────────────────────────────┐
│ Assurance Feature Extraction  │
│                               │
│ adaptation properties         │
│ competency dependencies       │
│ interaction features          │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│ Regression-Risk Estimation    │
│ P(regression | features)      │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│ Competency Ranking            │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│ Selective Verification        │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│ Adaptation Decision           │
│ ACCEPT / REJECT               │
└───────────────────────────────┘
```

---

# 22. Repository Structure

```text
adaptive-agent-assurance/
│
├── src/
│   │
│   ├── agents/
│   │   └── rule_based_agent.py
│   │
│   ├── assurance/
│   │   └── competency_risk_features.py
│   │
│   ├── competencies/
│   │   └── randomized_competencies.py
│   │
│   └── experiments/
│       ├── build_assurance_dataset.py
│       ├── run_assurance_risk_model.py
│       ├── run_assurance_risk_multiseed.py
│       ├── run_selective_verification_benchmark.py
│       ├── run_severity_aware_verification.py
│       ├── run_adaptation_decision_policy.py
│       ├── run_decision_policy_sweep.py
│       └── generate_project2_figures.py
│
├── results/
│   ├── assurance_dataset_10.json
│   ├── assurance_risk_multiseed_10.json
│   ├── selective_verification_benchmark_10.json
│   ├── decision_policy_sweep_10.json
│   │
│   └── figures/
│       ├── 01_regression_rate_by_competency.png
│       ├── 02_verification_vs_unsafe_detection.png
│       ├── 03_verification_vs_unsafe_acceptance.png
│       ├── 04_selective_verification_regression_recall.png
│       ├── 05_regression_severity_capture.png
│       ├── 06_multiseed_roc_auc.png
│       ├── 07_multiseed_verification_fraction.png
│       └── 08_safety_cost_frontier.png
│
├── requirements.txt
└── README.md
```

---

# 23. Reproducing the Experiments

## Create a virtual environment

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

---

## Validate the 10-competency baseline

```powershell
python -m src.competencies.randomized_competencies
```

---

## Test assurance feature extraction

```powershell
python -m src.assurance.competency_risk_features
```

---

## Build the assurance dataset

```powershell
python -m src.experiments.build_assurance_dataset
```

Expected final dataset size:

```text
820 observations
215 regressions
605 non-regressions
```

---

## Evaluate multiseed risk prediction

```powershell
python -m src.experiments.run_assurance_risk_multiseed
```

Expected approximate mean:

```text
ROC-AUC ≈ 95.98%
```

---

## Run selective verification

```powershell
python -m src.experiments.run_selective_verification_benchmark
```

---

## Run the adaptation decision-policy sweep

```powershell
python -m src.experiments.run_decision_policy_sweep
```

---

## Generate final figures

```powershell
python -m src.experiments.generate_project2_figures
```

Figures are written to:

```text
results/figures/
```

---

# 24. Key Findings

The experiments provide evidence for four main observations.

### 1. Adaptation interactions contain predictive information

The regression-risk model achieved a mean ROC-AUC of:

```text
95.98%
```

across 30 candidate-held-out splits.

### 2. Verification does not need to be uniformly allocated

Risk-informed ranking concentrates verification effort on competencies more likely to regress.

### 3. Structural interaction information can be extremely useful

In this environment, interaction ranking achieved:

```text
100% unsafe-adaptation detection
```

at:

```text
40% historical verification
```

### 4. Adaptation assurance is naturally a cost–risk problem

The objective is not simply to maximize predictive accuracy.

The operational problem is:

> **How much historical verification is necessary to reduce unsafe adaptation risk to an acceptable level?**

---

# 25. What This Project Does Not Claim

The current results should not be interpreted as proof that selective verification will always detect regressions in real autonomous systems.

The environment is synthetic.

The agent is deliberately interpretable.

The competency set is limited to 10 historical capabilities.

Candidate adaptations are generated from a controlled adaptation space.

The engineered features contain explicit knowledge about competency dependencies.

The experiments therefore demonstrate **feasibility and mechanism**, not universal safety guarantees.

---

# 26. Current Limitations

Important limitations include:

1. **Synthetic environment**  
   Real autonomous systems contain much richer state spaces and failure modes.

2. **Small competency set**  
   Ten competencies are sufficient for demonstrating selective verification, but long-lived agents may accumulate hundreds or thousands of capabilities.

3. **Engineered dependency information**  
   The current assurance system has explicit knowledge about competency–mechanism relationships.

4. **Controlled adaptation distribution**  
   Real adaptations may modify mechanisms in ways that are difficult to characterize beforehand.

5. **No formal safety guarantee**  
   The current system provides empirical risk estimation rather than mathematical guarantees.

6. **Limited model diversity**  
   The current experiment focuses on a relatively simple interpretable risk model.

7. **Verification remains necessary**  
   Risk prediction prioritizes testing; it does not replace ground-truth verification.

---

# 27. Future Research

Several extensions follow naturally from the current system.

### Scaling the competency library

Increase from:

```text
10 competencies
```

toward:

```text
100+
1,000+
continually growing competency sets
```

This would directly test whether selective verification becomes increasingly advantageous as exhaustive re-testing becomes expensive.

### Learned competency representations

Replace manually specified dependency profiles with representations inferred from:

- execution traces
- neural activations
- tool usage
- causal dependencies
- behavioural trajectories

### Uncertainty-aware assurance

Extend:

```text
P(regression)
```

toward:

```text
P(regression | evidence)
+
predictive uncertainty
```

so that unfamiliar adaptations automatically trigger more conservative verification.

### Sequential verification

Instead of selecting the entire verification set in advance:

```text
select test
    ↓
observe result
    ↓
update belief
    ↓
select next test
```

Verification then becomes an active information-gathering problem.

### Severity-aware assurance

Estimate:

```text
Expected Harm
=
P(regression)
×
Expected Regression Severity
```

rather than treating every regression as equally costly.

### Rollback policies

Extend the current accept/reject decision toward:

```text
ACCEPT
REJECT
ROLL BACK
RESTRICT
REQUEST ADDITIONAL VERIFICATION
```

### Real agent systems

Future experiments can transfer the assurance framework to:

- LLM tool-using agents
- continually learning robotic systems
- autonomous inspection agents
- industrial AI systems
- long-running software agents

---

# 28. Broader Research Direction

This project is an experimental step toward **Reliable Adaptation Assurance for Continually Learning Agents**.

The broader problem is:

> How can a long-lived autonomous agent efficiently determine whether a proposed adaptation should be accepted when exhaustive re-testing of all prior capabilities is impractical?

A mature assurance architecture could combine:

```text
adaptation characterization
        +
competency dependency modelling
        +
regression-risk estimation
        +
uncertainty estimation
        +
selective verification
        +
sequential evidence gathering
        +
risk-aware decision policies
        +
rollback
```

The long-term objective is not merely an agent that can continually learn.

It is an agent that can continually learn **while producing evidence that its adaptations have not unacceptably damaged what it could already do**.

---

# 29. Status

Current Project 2 milestones:

```text
[✓] Stable historical agent baseline
[✓] 10 historical competencies
[✓] Randomized competency evaluation
[✓] Candidate adaptation population
[✓] Historical regression measurement
[✓] Competency-level assurance dataset
[✓] 19 regression-risk features
[✓] Candidate-level train/test separation
[✓] 30-seed robustness evaluation
[✓] Selective verification benchmark
[✓] Regression severity analysis
[✓] Adaptation decision-policy sweep
[✓] Safety-cost analysis
[✓] Final research figures
```

---

## Research Theme

**Reliable Adaptation Assurance for Continually Learning Agents**

### Core Question

**How can a long-lived autonomous agent efficiently and reliably determine whether a proposed adaptation should be accepted when exhaustive re-testing of all prior capabilities is impractical?**