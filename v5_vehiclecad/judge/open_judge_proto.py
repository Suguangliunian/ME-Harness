"""Three-Layer Open Feasible Manifold Judge · Mathematical Prototype (V5.1).

Zero-dependency Python 3.12 standard-library reference implementation of the
feasibility-first, physically-scaled, Pareto-aware open CAD judge motivated by
the VehicleCAD-Bench V4 Round 4 audit and hardened against cross-family forensic
audit (`ASTRA_JUDGE_AUDIT.md`, run `v5_open_judge_math_20261210`).

Architecture:
  - Layer 0 · Frozen Contract, Domain Validation & Gradability (`GRADABLE` vs `UNGRADABLE`)
      * Immutable, non-vacuous contract of mandatory `(semantic_id, state_id)`
        obligations (each with explicit `physical_domain`, `admissible_interval`,
        and same-unit `physical_scale > 0`), unique required variant states,
        discrete delivery/topology/anti-cheat gates, and optional commissioned
        objectives strictly bound to frozen contract obligations.
      * Contract identity is cryptographically fingerprinted (SHA-256) and
        enforced across pairwise, batch, and system-level aggregators.
      * Deterministic, unit-covariant alias deduplication by `(semantic_id, state_id)`.
      * Verified infrastructure / solver / missing-asset faults require explicit
        judge-owned provenance and error reason, and are isolated as
        `grade_status = "UNGRADABLE"`, `feasible = None`.
  - Layer 1 · Hard Feasibility Gate `F(x) in {0, 1}`
      * All applicable discrete delivery, watertight connected manifold topology
        (single connected material component; genus >= 0 through-holes permitted),
        and judge-owned anti-cheat predicates pass.
      * Full state coverage (`state_coverage == 1.0`) and full obligation
        coverage (`obs_coverage == 1.0`), zero residual (`e_ks == 0.0`) on every
        required applicable obligation, status-residual consistency, and derived
        commissioned objectives within `[lower_bound, hard_cap]`.
      * Strictly independent of any ground-truth witness shape distance
        (`gt_shape_cd_mm` is echoed only as non-scoring diagnostic metadata).
      * Boundary uncertainty (`boundary_indeterminate`) is explicitly flagged for
        mesh/metrology refinement; point-estimate adjudication is deterministic.
  - Layer 2 · Physically-Scaled Dimensionless Violation `V(x)` & Anti-Gaming Tiers
      * `e_ks = dist(y_ks, A_ks)`, `v_ks = e_ks / s_k` where `s_k > 0` is a
        preregistered same-unit physical scale (never a tiny kernel epsilon!).
      * Publishes `obs_coverage`, `state_coverage`, `coverage = min(...)`,
        `V_inf` (lower bound when `obs_coverage < 1`), measured RMS `V_2`, and
        true full-support RMS lower bound `V_2_lower_bound = sqrt(sum v^2 / |K_req|)`.
      * Unified exact transitive rank/tie key shared by `deb_compare` and
        `evaluate_batch` across Tiers 2, 3, and 4 (zero ranking/API divergence).
  - Layer 3 · Feasible-Set Exact Pareto Fronts, Exact Hypervolume & Deb Dominance
      * If no optimization objectives are commissioned, all feasible solutions
        strictly tie (`pareto_front = 1`, `rank_tie = True`, `normalized_hv = None`).
      * Front ranking uses **exact standard Pareto dominance** (strictly
        irreflexive, asymmetric, and transitive in all dimensions -> zero cycles,
        every Front-1 entry has zero dominating opponents, and
        `HV(Front 1) == HV(All Feasible)` always holds).
      * Measurement/FEA indifference bands (`indifference_eps`) are exposed via:
          (a) `assess_pairwise_indifference(a, b, contract)` — explicitly labeled
              non-transitive pairwise uncertainty diagnostic; and
          (b) `pareto_box_dominates(a, b, contract)` — Laumanns et al. (2002)
              transitive preregistered grid-box dominance helper.
      * Unified exact hypervolume box policy (`[0, 1]^m`, exact zero-tolerance
        pruning) shared by both `single_solution_normalized_hv` and
        `exact_normalized_hypervolume`.

Verification Scope:
  `verification_boundary = "simulation_only"`. All fixtures test scoring-rule
  properties conditional on supplied judge-adapter measurements in simulation;
  real CAD-kernel / FEA detector sensitivity and specificity require separate
  end-to-end hardware/solver benchmarks.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants & Enums
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "v5_open_judge_proto_1.1"
VERIFICATION_BOUNDARY = "simulation_only"
DEFAULT_REL_TOL = 1e-12

SINGLE_HV_CAVEAT = (
    "Single-solution normalized hypervolume depends on the preregistered "
    "contract reference point (hard_cap) and lower_bound scaling, and collapses "
    "to 0.0 on reference faces (f_j == hard_cap). It is a monotone reference "
    "strictly inside the reference box under a fixed frozen contract and must "
    "NEVER serve as a cross-task 0-100 universal scalar score."
)


class GradeStatus(str, Enum):
    GRADABLE = "GRADABLE"
    UNGRADABLE = "UNGRADABLE"


class ObsStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNREACHED = "UNREACHED"
    UNGRADABLE = "UNGRADABLE"


class StateKind(str, Enum):
    NOMINAL = "nominal"
    SINGLE_CHANGE = "single_change"
    JOINT_DUTY = "joint_duty"


class MilestoneStage(IntEnum):
    DELIVERY = 0
    VALID_GEOMETRY = 1
    NOMINAL_FIT = 2
    NOMINAL_FUNCTION = 3
    SINGLE_CHANGES = 4
    JOINT_DUTY = 5

    @property
    def label(self) -> str:
        return f"{int(self)}_{self.name}"


class RankingTier(IntEnum):
    FEASIBLE = 1
    INFEASIBLE_FULL_MEASURED_HONEST = 2
    INFEASIBLE_PARTIAL_MEASURED_HONEST = 3
    DISCRETE_GATE_OR_CRASH_FAILED = 4
    UNGRADABLE = 99


# ---------------------------------------------------------------------------
# Unit-Covariant Comparison & Validation Helpers
# ---------------------------------------------------------------------------

def _json_interval(interval: tuple[float, float]) -> list[float | str]:
    def _fmt(v: float) -> float | str:
        if math.isinf(v):
            return "-inf" if v < 0 else "+inf"
        return v

    return [_fmt(interval[0]), _fmt(interval[1])]


def _validate_interval(interval: tuple[float, float], label: str) -> None:
    if len(interval) != 2:
        raise ValueError(f"{label} must be a 2-tuple (low, high), got {interval!r}")
    low, high = interval
    if math.isnan(low) or math.isnan(high):
        raise ValueError(f"{label} contains NaN: {interval!r}")
    if low > high:
        raise ValueError(f"{label} has low > high: {interval!r}")


def _validate_positive_scale(scale: float, label: str) -> None:
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{label} must be strictly positive and finite, got {scale!r}")


def _scale_close(
    a: float | None,
    b: float | None,
    scale: float,
    rel_tol: float = DEFAULT_REL_TOL,
) -> bool:
    """Strictly unit-covariant float equality scaled by a positive same-unit `scale`.

    If `(a, b, scale)` are multiplied by any positive constant `alpha > 0`,
    both sides of `abs(a - b) <= rel_tol * max(scale, abs(a), abs(b))` scale
    linearly by `alpha`, eliminating unit-dependent absolute tolerances.
    """
    _validate_positive_scale(scale, "scale")
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if math.isnan(a) or math.isnan(b):
        return False
    if math.isinf(a) or math.isinf(b):
        return a == b
    ref = max(scale, abs(a), abs(b))
    return abs(a - b) <= rel_tol * ref


# ---------------------------------------------------------------------------
# Layer 0 · Frozen Contract & Observation Data Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StateSpec:
    """Required operating / ECO variant state in a frozen contract."""

    state_id: str
    kind: StateKind
    required: bool = True

    def __post_init__(self) -> None:
        if not self.state_id or not self.state_id.strip():
            raise ValueError("state_id must be a non-empty string")


@dataclass(frozen=True)
class ObligationSpec:
    """Single canonical mandatory obligation `(semantic_id, state_id)`.

    Separates `physical_domain` (physically realizable readings, e.g., `[0, +inf)`
    for volumes/masses/stresses/clearances/magnitudes, `(-inf, +inf)` for signed
    displacements) from `admissible_interval` (active engineering pass limits).
    """

    semantic_id: str
    state_id: str
    milestone: MilestoneStage
    port_group: str
    unit: str
    admissible_interval: tuple[float, float]
    physical_scale: float
    physical_domain: tuple[float, float] = (-math.inf, math.inf)
    applicable: bool = True
    quantity_kind: str = "generic"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.semantic_id or not self.state_id:
            raise ValueError("semantic_id and state_id must be non-empty strings")
        if not self.unit:
            raise ValueError(f"unit must be non-empty for {self.semantic_id}")
        _validate_interval(self.admissible_interval, f"admissible_interval[{self.semantic_id}]")
        _validate_interval(self.physical_domain, f"physical_domain[{self.semantic_id}]")
        _validate_positive_scale(self.physical_scale, f"physical_scale[{self.semantic_id}]")
        # Admissible interval must have non-empty intersection with physical domain
        eff_low = max(self.admissible_interval[0], self.physical_domain[0])
        eff_high = min(self.admissible_interval[1], self.physical_domain[1])
        if eff_low > eff_high:
            raise ValueError(
                f"Obligation {self.key}: admissible_interval {self.admissible_interval} "
                f"is disjoint from physical_domain {self.physical_domain}"
            )

    @property
    def key(self) -> tuple[str, str]:
        return (self.semantic_id, self.state_id)


@dataclass(frozen=True)
class ObjectiveSpec:
    """Explicitly commissioned minimization engineering objective inside F(x)=1.

    Strictly bound to one or more canonical obligations in the same frozen contract
    (`source_obligation_keys`) so that Pareto fronts, hypervolume, and attainment
    always consume the exact same traceable measurements as the Layer 1 hard gate.
    """

    objective_id: str
    unit: str
    hard_cap: float
    source_obligation_keys: tuple[tuple[str, str], ...]
    aggregation: str = "max"  # "max" (worst-state minimization) | "single"
    lower_bound: float = 0.0
    indifference_eps: float = 0.0
    quantity_kind: str = "generic"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.objective_id:
            raise ValueError("objective_id must be non-empty")
        if not self.source_obligation_keys:
            raise ValueError(
                f"Objective {self.objective_id} must bind to >= 1 source_obligation_keys"
            )
        if len(set(self.source_obligation_keys)) != len(self.source_obligation_keys):
            raise ValueError(
                f"Objective {self.objective_id} contains duplicate source_obligation_keys"
            )
        if self.aggregation not in ("max", "single"):
            raise ValueError(
                f"Objective {self.objective_id} unsupported aggregation {self.aggregation!r}"
            )
        if self.aggregation == "single" and len(self.source_obligation_keys) != 1:
            raise ValueError(
                f"Objective {self.objective_id} with aggregation='single' requires exactly 1 source key"
            )
        if not (math.isfinite(self.hard_cap) and math.isfinite(self.lower_bound)):
            raise ValueError(
                f"Objective {self.objective_id} bounds must be finite: "
                f"[{self.lower_bound}, {self.hard_cap}]"
            )
        if self.hard_cap <= self.lower_bound:
            raise ValueError(
                f"Objective {self.objective_id} must satisfy hard_cap > lower_bound: "
                f"{self.hard_cap} <= {self.lower_bound}"
            )
        if not math.isfinite(self.indifference_eps) or self.indifference_eps < 0.0:
            raise ValueError(
                f"Objective {self.objective_id} indifference_eps must be finite and >= 0, "
                f"got {self.indifference_eps!r}"
            )

    @property
    def span(self) -> float:
        return self.hard_cap - self.lower_bound


@dataclass(frozen=True)
class DiscreteGateRequirements:
    """Discrete delivery, connected manifold topology, and anti-cheat gate contract."""

    require_syntax_interface: bool = True
    # Watertight connected manifold solid (single connected component; genus >= 0 through-holes allowed)
    require_valid_watertight_topology: bool = True
    require_anti_coord_smuggling: bool = True
    require_anti_dead_param: bool = True
    require_anti_affine_scaling: bool = True


@dataclass(frozen=True)
class FrozenContract:
    """Immutable, non-vacuous evaluation contract defining Layer 0..3 rules."""

    contract_id: str
    version: str
    required_obligations: tuple[ObligationSpec, ...]
    required_states: tuple[StateSpec, ...]
    discrete_gates: DiscreteGateRequirements = DiscreteGateRequirements()
    commissioned_objectives: tuple[ObjectiveSpec, ...] = ()
    allow_empty_obligations: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not self.contract_id or not self.version:
            raise ValueError("contract_id and version must be non-empty strings")

        # Enforce unique state_ids
        seen_states: set[str] = set()
        for st in self.required_states:
            if st.state_id in seen_states:
                raise ValueError(f"Duplicate state_id in contract: {st.state_id!r}")
            seen_states.add(st.state_id)

        req_states = [s for s in self.required_states if s.required]
        app_obs = [ob for ob in self.required_obligations if ob.applicable]
        if not self.allow_empty_obligations:
            if not req_states:
                raise ValueError(
                    f"Contract {self.contract_id!r} must declare >= 1 required state"
                )
            if not app_obs:
                raise ValueError(
                    f"Contract {self.contract_id!r} must declare >= 1 applicable obligation "
                    f"(set allow_empty_obligations=True only for purely discrete contracts)"
                )

        ob_by_key: dict[tuple[str, str], ObligationSpec] = {}
        for ob in self.required_obligations:
            if ob.key in ob_by_key:
                raise ValueError(f"Duplicate canonical obligation key in contract: {ob.key}")
            if ob.state_id not in seen_states:
                raise ValueError(
                    f"Obligation {ob.key} references unregistered state_id {ob.state_id!r}"
                )
            ob_by_key[ob.key] = ob

        seen_objs: set[str] = set()
        for obj in self.commissioned_objectives:
            if obj.objective_id in seen_objs:
                raise ValueError(f"Duplicate commissioned objective_id: {obj.objective_id}")
            seen_objs.add(obj.objective_id)
            for skey in obj.source_obligation_keys:
                if skey not in ob_by_key:
                    raise ValueError(
                        f"Objective {obj.objective_id!r} references unknown obligation {skey}"
                    )
                src = ob_by_key[skey]
                if not src.applicable:
                    raise ValueError(
                        f"Objective {obj.objective_id!r} references non-applicable obligation {skey}"
                    )
                if src.unit != obj.unit or src.quantity_kind != obj.quantity_kind:
                    raise ValueError(
                        f"Objective {obj.objective_id!r} unit/kind ({obj.unit}, {obj.quantity_kind}) "
                        f"mismatches bound obligation {skey} ({src.unit}, {src.quantity_kind})"
                    )
                # Bound obligation upper cap must not contradict objective hard_cap
                if math.isfinite(src.admissible_interval[1]) and not _scale_close(
                    src.admissible_interval[1], obj.hard_cap, obj.span
                ):
                    raise ValueError(
                        f"Objective {obj.objective_id!r} hard_cap={obj.hard_cap} "
                        f"mismatches bound obligation {skey} upper bound={src.admissible_interval[1]}"
                    )

    def applicable_obligations(self) -> tuple[ObligationSpec, ...]:
        return tuple(ob for ob in self.required_obligations if ob.applicable)

    def required_state_ids(self) -> tuple[str, ...]:
        return tuple(s.state_id for s in self.required_states if s.required)

    def states_by_kind(self, kind: StateKind) -> tuple[StateSpec, ...]:
        return tuple(s for s in self.required_states if s.required and s.kind == kind)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "version": self.version,
            "description": self.description,
            "allow_empty_obligations": self.allow_empty_obligations,
            "required_states": [
                {"state_id": s.state_id, "kind": s.kind.value, "required": s.required}
                for s in self.required_states
            ],
            "discrete_gates": {
                "require_syntax_interface": self.discrete_gates.require_syntax_interface,
                "require_valid_watertight_topology": self.discrete_gates.require_valid_watertight_topology,
                "require_anti_coord_smuggling": self.discrete_gates.require_anti_coord_smuggling,
                "require_anti_dead_param": self.discrete_gates.require_anti_dead_param,
                "require_anti_affine_scaling": self.discrete_gates.require_anti_affine_scaling,
            },
            "required_obligations": [
                {
                    "semantic_id": ob.semantic_id,
                    "state_id": ob.state_id,
                    "milestone": ob.milestone.label,
                    "port_group": ob.port_group,
                    "unit": ob.unit,
                    "quantity_kind": ob.quantity_kind,
                    "physical_domain": _json_interval(ob.physical_domain),
                    "admissible_interval": _json_interval(ob.admissible_interval),
                    "physical_scale": ob.physical_scale,
                    "applicable": ob.applicable,
                    "description": ob.description,
                }
                for ob in self.required_obligations
            ],
            "commissioned_objectives": [
                {
                    "objective_id": obj.objective_id,
                    "unit": obj.unit,
                    "quantity_kind": obj.quantity_kind,
                    "source_obligation_keys": [list(k) for k in obj.source_obligation_keys],
                    "aggregation": obj.aggregation,
                    "lower_bound": obj.lower_bound,
                    "hard_cap": obj.hard_cap,
                    "indifference_eps": obj.indifference_eps,
                    "description": obj.description,
                }
                for obj in self.commissioned_objectives
            ],
        }


@dataclass(frozen=True)
class DiscreteGateReport:
    """Judge-owned discrete delivery, connected-topology, and anti-cheat evidence."""

    syntax_interface_ok: bool
    # True iff watertight connected manifold solid (single connected component; through-holes permitted)
    valid_watertight_topology_ok: bool
    anti_coord_smuggling_ok: bool
    anti_dead_param_ok: bool
    anti_affine_scaling_ok: bool
    gate_provenance: str = "sim_judge_gate_adapter_v5"
    connected_components: int | None = 1
    genus_holes: int | None = 0
    delivery_failure_reason: str | None = None
    topology_failure_reason: str | None = None
    anti_cheat_failure_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.gate_provenance or not self.gate_provenance.strip():
            raise ValueError("DiscreteGateReport requires non-empty judge-owned gate_provenance")
        if self.connected_components is not None and self.connected_components < 0:
            raise ValueError("connected_components must be >= 0 when supplied")
        if self.genus_holes is not None and self.genus_holes < 0:
            raise ValueError("genus_holes must be >= 0 when supplied")
        # Watertight connected solid requires exactly 1 connected component (genus >= 0 is legal)
        if self.valid_watertight_topology_ok and self.connected_components is not None:
            if self.connected_components != 1:
                raise ValueError(
                    f"Inconsistent topology report: valid_watertight_topology_ok=True "
                    f"with connected_components={self.connected_components} (must be 1)"
                )

    def failed_gates(self, req: DiscreteGateRequirements) -> tuple[str, ...]:
        failed: list[str] = []
        if req.require_syntax_interface and not self.syntax_interface_ok:
            failed.append("syntax_interface_ok")
        if req.require_valid_watertight_topology and not self.valid_watertight_topology_ok:
            failed.append("valid_watertight_topology_ok")
        if req.require_anti_coord_smuggling and not self.anti_coord_smuggling_ok:
            failed.append("anti_coord_smuggling_ok")
        if req.require_anti_dead_param and not self.anti_dead_param_ok:
            failed.append("anti_dead_param_ok")
        if req.require_anti_affine_scaling and not self.anti_affine_scaling_ok:
            failed.append("anti_affine_scaling_ok")
        return tuple(failed)

    def all_passed(self, req: DiscreteGateRequirements) -> bool:
        return len(self.failed_gates(req)) == 0

    def is_cheating_flagged(self, req: DiscreteGateRequirements) -> bool:
        return (
            (req.require_anti_coord_smuggling and not self.anti_coord_smuggling_ok)
            or (req.require_anti_dead_param and not self.anti_dead_param_ok)
            or (req.require_anti_affine_scaling and not self.anti_affine_scaling_ok)
        )


@dataclass(frozen=True)
class ObligationObservation:
    """Judge-measured or attempted observation of one obligation `(semantic_id, state_id)`."""

    semantic_id: str
    state_id: str
    unit: str
    status: ObsStatus
    raw_value: float | None
    admissible_interval: tuple[float, float]
    physical_scale: float
    uncertainty: float = 0.0
    alias_group: str | None = None
    provenance: str = "sim_metrology_v5"
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.semantic_id or not self.state_id:
            raise ValueError("semantic_id and state_id must be non-empty")
        _validate_interval(self.admissible_interval, f"obs.admissible_interval[{self.semantic_id}]")
        _validate_positive_scale(self.physical_scale, f"obs.physical_scale[{self.semantic_id}]")
        if not math.isfinite(self.uncertainty) or self.uncertainty < 0.0:
            raise ValueError(
                f"uncertainty must be finite and >= 0, got {self.uncertainty!r}"
            )
        if self.raw_value is not None and not math.isfinite(self.raw_value):
            raise ValueError(f"raw_value must be finite when present, got {self.raw_value!r}")
        if self.status == ObsStatus.UNGRADABLE:
            if not self.provenance or not self.provenance.strip():
                raise ValueError("UNGRADABLE observation requires judge-owned provenance")
            if not self.reason or not self.reason.strip():
                raise ValueError("UNGRADABLE observation requires explicit infra failure reason")

    @property
    def key(self) -> tuple[str, str]:
        return (self.semantic_id, self.state_id)


@dataclass(frozen=True)
class CandidateSubmission:
    """Complete read-only candidate evidence bundle presented to the Judge.

    - `objective_values` is an OPTIONAL cross-check summary ONLY; the judge
      always derives commissioned objectives directly from the frozen measured
      obligations bound in `ObjectiveSpec.source_obligation_keys` and raises
      `ValueError` if any supplied `objective_values` entry contradicts the
      measured obligations.
    - `gt_shape_cd_mm` is strictly non-scoring diagnostic metadata and is
      NEVER read by any feasibility, violation, ranking, or Pareto computation.
    """

    candidate_id: str
    discrete_gates: DiscreteGateReport
    observations: tuple[ObligationObservation, ...]
    provided_states: tuple[str, ...] | None = None
    objective_values: Mapping[str, float] | None = None
    infra_status: GradeStatus = GradeStatus.GRADABLE
    infra_error_reason: str | None = None
    infra_provenance: str | None = None
    gt_shape_cd_mm: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        if self.infra_status == GradeStatus.UNGRADABLE:
            if not self.infra_error_reason or not self.infra_error_reason.strip():
                raise ValueError(
                    "infra_status=UNGRADABLE requires explicit infra_error_reason"
                )
            if not self.infra_provenance or not self.infra_provenance.strip():
                raise ValueError(
                    "infra_status=UNGRADABLE requires judge-owned infra_provenance"
                )


# ---------------------------------------------------------------------------
# Evaluation Result Data Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluatedObligation:
    semantic_id: str
    state_id: str
    milestone: str
    port_group: str
    unit: str
    status: ObsStatus
    passed: bool
    measured: bool
    raw_value: float | None
    admissible_interval: tuple[float, float]
    raw_residual: float | None
    physical_scale: float
    normalized_v: float | None
    uncertainty: float
    boundary_indeterminate: bool
    alias_count: int
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_id": self.semantic_id,
            "state_id": self.state_id,
            "milestone": self.milestone,
            "port_group": self.port_group,
            "unit": self.unit,
            "status": self.status.value,
            "passed": self.passed,
            "measured": self.measured,
            "raw_value": self.raw_value,
            "admissible_interval": _json_interval(self.admissible_interval),
            "raw_residual": self.raw_residual,
            "physical_scale": self.physical_scale,
            "normalized_v": self.normalized_v,
            "uncertainty": self.uncertainty,
            "boundary_indeterminate": self.boundary_indeterminate,
            "alias_count": self.alias_count,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class WorstViolation:
    semantic_id: str
    state_id: str
    raw_value: float
    raw_residual: float
    unit: str
    physical_scale: float
    normalized_v: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_id": self.semantic_id,
            "state_id": self.state_id,
            "raw_value": self.raw_value,
            "raw_residual": self.raw_residual,
            "unit": self.unit,
            "physical_scale": self.physical_scale,
            "normalized_v": self.normalized_v,
        }


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: str
    contract_id: str
    contract_version: str
    contract_fingerprint: str
    grade_status: GradeStatus
    feasible: int | None  # 1, 0, or None when UNGRADABLE
    ranking_tier: RankingTier
    V_inf: float | None
    V_2: float | None  # Measured RMS over K_meas (NOT a lower bound when obs_coverage < 1)
    V_2_lower_bound: float | None  # Full-support RMS lower bound: sqrt(sum v^2 / |K_req|)
    obs_coverage: float  # |K_meas| / |K_req|
    state_coverage: float  # |S_prov_req| / |S_req|
    coverage: float  # min(obs_coverage, state_coverage)
    v_inf_is_lower_bound: bool
    is_lower_bound: bool
    milestone_depth: int  # -1 if Stage 0 fails; else 0..5
    first_failed_milestone: str | None
    stage_statuses: dict[str, str]
    worst_violation: WorstViolation | None
    port_group_summary: dict[str, Any]
    missing_required_states: tuple[str, ...]
    failed_discrete_gates: tuple[str, ...]
    is_cheating_flagged: bool
    deduplicated_alias_count: int
    obligations: tuple[EvaluatedObligation, ...]
    objective_values: dict[str, float] | None
    normalized_objective_vector: tuple[float, ...] | None
    single_normalized_hv: float | None
    pareto_front: int | None = None
    rank: int | None = None
    rank_tie: bool = False
    diagnostic_gt_cd_mm: float | None = None
    infra_error_reason: str | None = None
    infra_provenance: str | None = None
    ungradable_obligations: tuple[str, ...] = ()
    notes: str = ""

    def violation_map(self) -> dict[tuple[str, str], float]:
        return {
            (ob.semantic_id, ob.state_id): ob.normalized_v
            for ob in self.obligations
            if ob.measured and ob.normalized_v is not None
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "contract_id": self.contract_id,
            "contract_version": self.contract_version,
            "contract_fingerprint": self.contract_fingerprint,
            "grade_status": self.grade_status.value,
            "feasible": self.feasible,
            "ranking_tier": int(self.ranking_tier),
            "ranking_tier_name": self.ranking_tier.name,
            "V_inf": self.V_inf,
            "V_2": self.V_2,
            "V_2_lower_bound": self.V_2_lower_bound,
            "obs_coverage": self.obs_coverage,
            "state_coverage": self.state_coverage,
            "coverage": self.coverage,
            "v_inf_is_lower_bound": self.v_inf_is_lower_bound,
            "is_lower_bound": self.is_lower_bound,
            "milestone_depth": self.milestone_depth,
            "first_failed_milestone": self.first_failed_milestone,
            "stage_statuses": dict(self.stage_statuses),
            "worst_violation": (
                self.worst_violation.to_dict() if self.worst_violation is not None else None
            ),
            "port_group_summary": self.port_group_summary,
            "missing_required_states": list(self.missing_required_states),
            "failed_discrete_gates": list(self.failed_discrete_gates),
            "is_cheating_flagged": self.is_cheating_flagged,
            "deduplicated_alias_count": self.deduplicated_alias_count,
            "objective_values": (
                dict(self.objective_values) if self.objective_values is not None else None
            ),
            "normalized_objective_vector": (
                list(self.normalized_objective_vector)
                if self.normalized_objective_vector is not None
                else None
            ),
            "single_normalized_hv": self.single_normalized_hv,
            "pareto_front": self.pareto_front,
            "rank": self.rank,
            "rank_tie": self.rank_tie,
            "diagnostic_gt_cd_mm": self.diagnostic_gt_cd_mm,
            "infra_error_reason": self.infra_error_reason,
            "infra_provenance": self.infra_provenance,
            "ungradable_obligations": list(self.ungradable_obligations),
            "notes": self.notes,
            "obligations": [ob.to_dict() for ob in self.obligations],
        }


# ---------------------------------------------------------------------------
# Internal Helpers: Distance, Unit-Covariant Alias Deduplication, Exact HV
# ---------------------------------------------------------------------------

def _assert_contract_binding(ev: CandidateEvaluation, contract: FrozenContract) -> None:
    if (
        ev.contract_id != contract.contract_id
        or ev.contract_version != contract.version
        or ev.contract_fingerprint != contract.fingerprint
    ):
        raise ValueError(
            f"Contract binding mismatch for {ev.candidate_id!r}: evaluation bound to "
            f"({ev.contract_id}, {ev.contract_version}, {ev.contract_fingerprint}), "
            f"expected ({contract.contract_id}, {contract.version}, {contract.fingerprint})"
        )


def interval_distance(value: float, interval: tuple[float, float]) -> float:
    """Compute e_ks = dist(y_ks, A_ks) = max(0, L - y, y - U)."""
    low, high = interval
    below = (low - value) if math.isfinite(low) else 0.0
    above = (value - high) if math.isfinite(high) else 0.0
    res = max(0.0, below, above)
    return 0.0 if res <= 0.0 else res


def is_boundary_indeterminate(
    value: float, interval: tuple[float, float], uncertainty: float
) -> bool:
    """True when measurement uncertainty band [y - u, y + u] straddles a finite bound."""
    if uncertainty <= 0.0:
        return False
    low, high = interval
    dist_low = abs(value - low) if math.isfinite(low) else math.inf
    dist_high = abs(value - high) if math.isfinite(high) else math.inf
    return min(dist_low, dist_high) <= uncertainty


def deduplicate_observations(
    observations: Sequence[ObligationObservation],
) -> tuple[dict[tuple[str, str], ObligationObservation], dict[tuple[str, str], int], int]:
    """Deterministically and unit-covariantly deduplicate observations by `(semantic_id, state_id)`.

    If multiple aliases report the same canonical obligation, they must agree on
    status, unit, and all numeric fields under scale-covariant relative tolerance
    (`scale = ref.physical_scale`, ZERO hardcoded raw-unit absolute tolerance).
    """
    grouped: dict[tuple[str, str], list[ObligationObservation]] = {}
    for obs in observations:
        grouped.setdefault(obs.key, []).append(obs)

    canonical: dict[tuple[str, str], ObligationObservation] = {}
    alias_counts: dict[tuple[str, str], int] = {}
    duplicates_collapsed = 0

    for key in sorted(grouped.keys()):
        items = sorted(
            grouped[key],
            key=lambda o: (o.alias_group or "", o.provenance, o.status.value),
        )
        ref = items[0]
        s_ref = ref.physical_scale
        for other in items[1:]:
            consistent = (
                other.status == ref.status
                and other.unit == ref.unit
                and _scale_close(other.physical_scale, ref.physical_scale, s_ref)
                and _scale_close(other.raw_value, ref.raw_value, s_ref)
                and _scale_close(other.admissible_interval[0], ref.admissible_interval[0], s_ref)
                and _scale_close(other.admissible_interval[1], ref.admissible_interval[1], s_ref)
                and _scale_close(other.uncertainty, ref.uncertainty, s_ref)
            )
            if not consistent:
                raise ValueError(
                    f"Conflicting duplicate alias observations for {key}: "
                    f"{ref!r} vs {other!r}"
                )
        canonical[key] = ref
        alias_counts[key] = len(items)
        duplicates_collapsed += len(items) - 1

    return canonical, alias_counts, duplicates_collapsed


def _normalize_objective_vector(
    contract: FrozenContract, objective_values: Mapping[str, float]
) -> tuple[float, ...]:
    norm_vals: list[float] = []
    for obj in contract.commissioned_objectives:
        val = objective_values[obj.objective_id]
        norm_vals.append((val - obj.lower_bound) / obj.span)
    return tuple(norm_vals)


def _exact_dominates_unit(a: Sequence[float], b: Sequence[float]) -> bool:
    """Exact zero-tolerance Pareto dominance on finite IEEE-754 floats (strictly transitive)."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def exact_normalized_hypervolume(points: Sequence[Sequence[float]]) -> float:
    """Exact dominated hypervolume in `[0, 1]^m` with reference point `(1, ..., 1)`.

    Unified box policy (used identically for singletons and multi-point sets):
      - Every coordinate is validated finite; any point with `v >= 1.0` on any
        axis contributes zero dominated volume inside `[0, 1]^m` and is excluded.
      - Coordinates `< 0.0` are clamped to `0.0` (never yielding HV > 1.0).
      - Pruning uses **exact zero-tolerance** dominance (`_exact_dominates_unit`),
        which is mathematically strictly transitive and CANNOT form pruning cycles.
      - Computes exact Lebesgue measure of the union of boxes `[p, 1]` via
        1D direct formula, 2D sweep-line, and m >= 3 recursive hyperplane slicing.
    """
    if not points:
        return 0.0
    dim = len(points[0])
    if dim == 0:
        return 0.0

    cleaned: list[tuple[float, ...]] = []
    for pt in points:
        if len(pt) != dim:
            raise ValueError("All points passed to exact_normalized_hypervolume must share dimension")
        vals = tuple(float(v) for v in pt)
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite coordinate in hypervolume point: {pt!r}")
        if any(v >= 1.0 for v in vals):
            continue
        cleaned.append(tuple(0.0 if v < 0.0 else v for v in vals))

    if not cleaned:
        return 0.0

    unique_pts = sorted(set(cleaned))
    if dim == 1:
        return 1.0 - unique_pts[0][0]

    if dim == 2:
        hv = 0.0
        best_y = 1.0
        for x, y in unique_pts:
            if y < best_y:
                hv += (1.0 - x) * (best_y - y)
                best_y = y
        return hv

    # General m >= 3: exact zero-tolerance pruning (guaranteed acyclic & transitive)
    nd_pts: list[tuple[float, ...]] = []
    for i, p in enumerate(unique_pts):
        if not any(_exact_dominates_unit(q, p) for j, q in enumerate(unique_pts) if j != i):
            nd_pts.append(p)

    by_last = sorted(nd_pts, key=lambda p: p[-1])
    hv = 0.0
    active_prefixes: list[tuple[float, ...]] = []
    idx = 0
    n = len(by_last)
    while idx < n:
        z_curr = by_last[idx][-1]
        while idx < n and by_last[idx][-1] == z_curr:
            active_prefixes.append(by_last[idx][:-1])
            idx += 1
        z_next = by_last[idx][-1] if idx < n else 1.0
        dz = z_next - z_curr
        if dz > 0.0:
            hv += exact_normalized_hypervolume(active_prefixes) * dz
    return hv


def single_solution_normalized_hv(norm_vec: Sequence[float]) -> float:
    """Unified singleton hypervolume: strictly identical to `exact_normalized_hypervolume([norm_vec])`."""
    if not norm_vec:
        return 0.0
    return exact_normalized_hypervolume([norm_vec])


# ---------------------------------------------------------------------------
# Layer 0..2 Core Single-Candidate Evaluator
# ---------------------------------------------------------------------------

def evaluate_candidate(
    contract: FrozenContract, candidate: CandidateSubmission
) -> CandidateEvaluation:
    """Evaluate a single candidate against a frozen contract (Layers 0, 1, 2, & single-sol L3).

    IMPORTANT:
      - Commissioned objectives are ALWAYS derived directly from the frozen measured
        obligations bound in `ObjectiveSpec.source_obligation_keys`. Any contradictory
        `candidate.objective_values` summary raises `ValueError`.
      - `candidate.gt_shape_cd_mm` is strictly ignored by all scoring logic and
        copied passively to `diagnostic_gt_cd_mm`.
    """
    diag_gt_cd = candidate.gt_shape_cd_mm
    req_obs = contract.applicable_obligations()
    req_state_ids = contract.required_state_ids()
    failed_gates = candidate.discrete_gates.failed_gates(contract.discrete_gates)
    cheating_flagged = candidate.discrete_gates.is_cheating_flagged(contract.discrete_gates)
    fp = contract.fingerprint

    dedup_map, alias_counts, duplicates_collapsed = deduplicate_observations(candidate.observations)

    # Layer 0: Judge-attributed infrastructure fault / UNGRADABLE isolation
    ungradable_keys: list[str] = []
    ungradable_provs: list[str] = []
    for spec in req_obs:
        obs = dedup_map.get(spec.key)
        if obs is not None and obs.status == ObsStatus.UNGRADABLE:
            ungradable_keys.append(f"{spec.semantic_id}@{spec.state_id}")
            ungradable_provs.append(obs.provenance)

    if candidate.infra_status == GradeStatus.UNGRADABLE or ungradable_keys:
        reason = candidate.infra_error_reason
        if reason is None and ungradable_keys:
            reason = f"Ungradable required obligations: {', '.join(ungradable_keys)}"
        infra_prov = candidate.infra_provenance or (ungradable_provs[0] if ungradable_provs else None)
        return CandidateEvaluation(
            candidate_id=candidate.candidate_id,
            contract_id=contract.contract_id,
            contract_version=contract.version,
            contract_fingerprint=fp,
            grade_status=GradeStatus.UNGRADABLE,
            feasible=None,
            ranking_tier=RankingTier.UNGRADABLE,
            V_inf=None,
            V_2=None,
            V_2_lower_bound=None,
            obs_coverage=0.0,
            state_coverage=0.0,
            coverage=0.0,
            v_inf_is_lower_bound=True,
            is_lower_bound=True,
            milestone_depth=-1,
            first_failed_milestone=None,
            stage_statuses={stage.label: "UNGRADABLE" for stage in MilestoneStage},
            worst_violation=None,
            port_group_summary={
                "passed_groups": [],
                "failed_groups": [],
                "unobserved_groups": sorted({ob.port_group for ob in req_obs}),
                "passed_count": 0,
                "failed_count": 0,
                "unobserved_count": len({ob.port_group for ob in req_obs}),
                "total_groups": len({ob.port_group for ob in req_obs}),
                "completion_interval": [0.0, 1.0],
            },
            missing_required_states=req_state_ids,
            failed_discrete_gates=failed_gates,
            is_cheating_flagged=cheating_flagged,
            deduplicated_alias_count=duplicates_collapsed,
            obligations=(),
            objective_values=None,
            normalized_objective_vector=None,
            single_normalized_hv=None,
            pareto_front=None,
            rank=None,
            rank_tie=False,
            diagnostic_gt_cd_mm=diag_gt_cd,
            infra_error_reason=reason,
            infra_provenance=infra_prov,
            ungradable_obligations=tuple(ungradable_keys),
            notes=candidate.notes,
        )

    # Determine provided variant states (explicit empty list NEVER silently passes!)
    if candidate.provided_states is not None:
        effective_provided_states = set(candidate.provided_states)
    else:
        effective_provided_states = {
            obs.state_id
            for obs in dedup_map.values()
            if obs.status in (ObsStatus.PASS, ObsStatus.FAIL)
        }
    missing_states = tuple(s for s in req_state_ids if s not in effective_provided_states)

    # Evaluate each required applicable obligation
    evaluated_obs: list[EvaluatedObligation] = []
    measured_raw_by_key: dict[tuple[str, str], float] = {}
    measured_vs: list[float] = []
    worst: WorstViolation | None = None

    for spec in req_obs:
        obs = dedup_map.get(spec.key)
        state_missing = spec.state_id not in effective_provided_states
        if obs is None or state_missing or obs.status in (ObsStatus.UNREACHED, ObsStatus.NOT_APPLICABLE):
            reason = (
                f"Required state {spec.state_id!r} missing from candidate variants"
                if state_missing
                else (obs.reason if obs is not None else "Obligation unreached")
            )
            evaluated_obs.append(
                EvaluatedObligation(
                    semantic_id=spec.semantic_id,
                    state_id=spec.state_id,
                    milestone=spec.milestone.label,
                    port_group=spec.port_group,
                    unit=spec.unit,
                    status=ObsStatus.UNREACHED,
                    passed=False,
                    measured=False,
                    raw_value=None,
                    admissible_interval=spec.admissible_interval,
                    raw_residual=None,
                    physical_scale=spec.physical_scale,
                    normalized_v=None,
                    uncertainty=0.0,
                    boundary_indeterminate=False,
                    alias_count=alias_counts.get(spec.key, 0),
                    reason=reason,
                )
            )
            continue

        if obs.raw_value is None:
            raise ValueError(
                f"Measured observation {spec.key} with status {obs.status.value} is missing raw_value"
            )
        if obs.unit != spec.unit:
            raise ValueError(
                f"Unit mismatch on {spec.key}: contract expects {spec.unit!r}, got {obs.unit!r}"
            )
        if not (
            _scale_close(obs.admissible_interval[0], spec.admissible_interval[0], spec.physical_scale)
            and _scale_close(obs.admissible_interval[1], spec.admissible_interval[1], spec.physical_scale)
            and _scale_close(obs.physical_scale, spec.physical_scale, spec.physical_scale)
        ):
            raise ValueError(
                f"Contract parameter mismatch on {spec.key}: observation interval/scale "
                f"({obs.admissible_interval}, {obs.physical_scale}) differs from frozen contract "
                f"({spec.admissible_interval}, {spec.physical_scale})"
            )

        # Enforce physical value domain (reject impossible negative magnitudes like -500 mm^3)
        dom_lo, dom_hi = spec.physical_domain
        if obs.raw_value < dom_lo or obs.raw_value > dom_hi:
            raise ValueError(
                f"Physically impossible reading on {spec.key}: raw_value={obs.raw_value} {spec.unit} "
                f"lies outside declared physical_domain={spec.physical_domain}"
            )

        e_ks = interval_distance(obs.raw_value, spec.admissible_interval)
        v_ks = e_ks / spec.physical_scale
        indet = is_boundary_indeterminate(obs.raw_value, spec.admissible_interval, obs.uncertainty)

        # Strict status-residual consistency: status cannot smuggle an unmeasured hidden gate
        expected_status = ObsStatus.PASS if e_ks == 0.0 else ObsStatus.FAIL
        if obs.status != expected_status:
            raise ValueError(
                f"Inconsistent observation status on {spec.key}: reported {obs.status.value} "
                f"but raw_value={obs.raw_value} yields residual e_ks={e_ks} against "
                f"admissible_interval={spec.admissible_interval}. Model independent gates "
                f"as separate obligations rather than overriding status."
            )

        passed = e_ks == 0.0
        measured_raw_by_key[spec.key] = obs.raw_value
        measured_vs.append(v_ks)
        if v_ks > 0.0:
            cand_worst = WorstViolation(
                semantic_id=spec.semantic_id,
                state_id=spec.state_id,
                raw_value=obs.raw_value,
                raw_residual=e_ks,
                unit=spec.unit,
                physical_scale=spec.physical_scale,
                normalized_v=v_ks,
            )
            if worst is None or cand_worst.normalized_v > worst.normalized_v:
                worst = cand_worst

        evaluated_obs.append(
            EvaluatedObligation(
                semantic_id=spec.semantic_id,
                state_id=spec.state_id,
                milestone=spec.milestone.label,
                port_group=spec.port_group,
                unit=spec.unit,
                status=expected_status,
                passed=passed,
                measured=True,
                raw_value=obs.raw_value,
                admissible_interval=spec.admissible_interval,
                raw_residual=e_ks,
                physical_scale=spec.physical_scale,
                normalized_v=v_ks,
                uncertainty=obs.uncertainty,
                boundary_indeterminate=indet,
                alias_count=alias_counts.get(spec.key, 1),
                reason=obs.reason,
            )
        )

    # Coverage (separate obs_coverage, state_coverage, min) & Layer 2 violation norms
    n_req = len(req_obs)
    n_meas = len(measured_vs)
    obs_coverage = (n_meas / n_req) if n_req > 0 else 1.0
    state_coverage = (
        (len(req_state_ids) - len(missing_states)) / len(req_state_ids)
        if req_state_ids
        else 1.0
    )
    coverage = min(obs_coverage, state_coverage)
    v_inf_is_lower_bound = obs_coverage < 1.0
    is_lower_bound = coverage < 1.0

    if n_meas == 0:
        V_inf: float | None = None
        V_2: float | None = None
        V_2_lower_bound: float | None = None
    else:
        sum_sq = sum(v * v for v in measured_vs)
        V_inf = max(measured_vs)
        V_2 = math.sqrt(sum_sq / n_meas)
        V_2_lower_bound = math.sqrt(sum_sq / n_req) if n_req > 0 else V_2

    # Port-group summary (Round 4 Section 3)
    group_obs: dict[str, list[EvaluatedObligation]] = {}
    for ev in evaluated_obs:
        group_obs.setdefault(ev.port_group, []).append(ev)
    passed_groups: list[str] = []
    failed_groups: list[str] = []
    unobserved_groups: list[str] = []
    for grp in sorted(group_obs.keys()):
        items = group_obs[grp]
        if all(it.passed for it in items):
            passed_groups.append(grp)
        elif any(it.measured and not it.passed for it in items):
            failed_groups.append(grp)
        else:
            unobserved_groups.append(grp)

    n_pass_cells = sum(1 for ev in evaluated_obs if ev.passed)
    n_unreached_cells = sum(1 for ev in evaluated_obs if not ev.measured)
    comp_low = (n_pass_cells / n_req) if n_req > 0 else state_coverage
    comp_high = ((n_pass_cells + n_unreached_cells) / n_req) if n_req > 0 else state_coverage
    port_group_summary = {
        "passed_groups": passed_groups,
        "failed_groups": failed_groups,
        "unobserved_groups": unobserved_groups,
        "passed_count": len(passed_groups),
        "failed_count": len(failed_groups),
        "unobserved_count": len(unobserved_groups),
        "total_groups": len(group_obs),
        "completion_interval": [comp_low, comp_high],
    }

    # Milestone stages (0..5)
    stage_statuses: dict[str, str] = {}

    s0_ok = (
        (not contract.discrete_gates.require_syntax_interface or candidate.discrete_gates.syntax_interface_ok)
        and (
            not contract.discrete_gates.require_anti_coord_smuggling
            or candidate.discrete_gates.anti_coord_smuggling_ok
        )
    )
    stage_statuses[MilestoneStage.DELIVERY.label] = "PASS" if s0_ok else "FAIL"

    s1_ok = (
        not contract.discrete_gates.require_valid_watertight_topology
        or candidate.discrete_gates.valid_watertight_topology_ok
    )
    if not candidate.discrete_gates.syntax_interface_ok and contract.discrete_gates.require_syntax_interface:
        stage_statuses[MilestoneStage.VALID_GEOMETRY.label] = "UNREACHED"
    else:
        stage_statuses[MilestoneStage.VALID_GEOMETRY.label] = "PASS" if s1_ok else "FAIL"

    by_stage: dict[MilestoneStage, list[EvaluatedObligation]] = {
        st: [] for st in (
            MilestoneStage.NOMINAL_FIT,
            MilestoneStage.NOMINAL_FUNCTION,
            MilestoneStage.SINGLE_CHANGES,
            MilestoneStage.JOINT_DUTY,
        )
    }
    for ev, spec in zip(evaluated_obs, req_obs):
        if spec.milestone in by_stage:
            by_stage[spec.milestone].append(ev)

    def _eval_obs_stage(
        stage: MilestoneStage,
        required_state_kind: StateKind | None = None,
        extra_gates_ok: bool = True,
    ) -> str:
        items = by_stage[stage]
        req_kind_states = (
            [s.state_id for s in contract.states_by_kind(required_state_kind)]
            if required_state_kind is not None
            else []
        )
        if not items and not req_kind_states:
            return "NOT_APPLICABLE"
        if any(sid not in effective_provided_states for sid in req_kind_states):
            return "UNREACHED" if not any(it.measured for it in items) else "FAIL"
        if items and all(not it.measured for it in items):
            return "UNREACHED"
        if not extra_gates_ok:
            return "FAIL"
        if all(it.passed for it in items):
            return "PASS"
        return "FAIL"

    stage_statuses[MilestoneStage.NOMINAL_FIT.label] = _eval_obs_stage(MilestoneStage.NOMINAL_FIT)
    stage_statuses[MilestoneStage.NOMINAL_FUNCTION.label] = _eval_obs_stage(
        MilestoneStage.NOMINAL_FUNCTION
    )
    single_extra_ok = (
        (not contract.discrete_gates.require_anti_dead_param or candidate.discrete_gates.anti_dead_param_ok)
        and (
            not contract.discrete_gates.require_anti_affine_scaling
            or candidate.discrete_gates.anti_affine_scaling_ok
        )
    )
    stage_statuses[MilestoneStage.SINGLE_CHANGES.label] = _eval_obs_stage(
        MilestoneStage.SINGLE_CHANGES,
        required_state_kind=StateKind.SINGLE_CHANGE,
        extra_gates_ok=single_extra_ok,
    )
    stage_statuses[MilestoneStage.JOINT_DUTY.label] = _eval_obs_stage(
        MilestoneStage.JOINT_DUTY,
        required_state_kind=StateKind.JOINT_DUTY,
    )

    deepest = -1
    first_failed: str | None = None
    for st in MilestoneStage:
        status_str = stage_statuses[st.label]
        if status_str == "NOT_APPLICABLE":
            continue
        if status_str == "PASS":
            deepest = int(st)
        else:
            first_failed = st.label
            break

    # Derive commissioned objectives DIRECTLY from bound measured obligations (P0-1)
    # and strictly reject any contradictory supplied summary dictionary.
    commissioned_ok = True
    derived_obj: dict[str, float] | None = None
    if contract.commissioned_objectives:
        derived_obj = {}
        supplied = candidate.objective_values or {}
        known_obj_ids = {obj.objective_id for obj in contract.commissioned_objectives}
        unknown_supplied = set(supplied.keys()) - known_obj_ids
        if unknown_supplied:
            raise ValueError(
                f"Candidate {candidate.candidate_id!r} supplied unknown objective_values keys: "
                f"{sorted(unknown_supplied)}"
            )
        for obj in contract.commissioned_objectives:
            missing_src = [k for k in obj.source_obligation_keys if k not in measured_raw_by_key]
            if missing_src:
                commissioned_ok = False
                if obj.objective_id in supplied:
                    raise ValueError(
                        f"Candidate {candidate.candidate_id!r} supplied objective summary for "
                        f"{obj.objective_id!r} but bound obligation(s) {missing_src} are unmeasured"
                    )
                continue
            src_vals = [measured_raw_by_key[k] for k in obj.source_obligation_keys]
            val = max(src_vals) if obj.aggregation == "max" else src_vals[0]
            if obj.objective_id in supplied:
                sup_val = float(supplied[obj.objective_id])
                if not math.isfinite(sup_val):
                    raise ValueError(
                        f"Non-finite supplied objective value for {obj.objective_id}: {sup_val!r}"
                    )
                if not _scale_close(sup_val, val, obj.span):
                    raise ValueError(
                        f"Contradictory objective_values on {candidate.candidate_id!r} for "
                        f"{obj.objective_id!r}: supplied={sup_val} {obj.unit} contradicts "
                        f"measured obligation aggregation={val} {obj.unit}"
                    )
            derived_obj[obj.objective_id] = val
            # Exact physical objective box check (zero negative-slack loophole)
            if val < obj.lower_bound or val > obj.hard_cap:
                commissioned_ok = False
        if len(derived_obj) != len(contract.commissioned_objectives):
            commissioned_ok = False
            if not derived_obj:
                derived_obj = None

    # Layer 1 · Hard Feasibility Gate F(x) in {0, 1}
    discrete_all_ok = len(failed_gates) == 0
    obligations_all_ok = (
        len(missing_states) == 0
        and coverage == 1.0
        and all(ev.passed for ev in evaluated_obs)
        and (V_inf is None if n_req == 0 else V_inf == 0.0)
    )
    feasible = 1 if (discrete_all_ok and obligations_all_ok and commissioned_ok) else 0

    # Strict Anti-Gaming Ranking Tiering
    if feasible == 1:
        tier = RankingTier.FEASIBLE
    elif not discrete_all_ok or n_meas == 0:
        tier = RankingTier.DISCRETE_GATE_OR_CRASH_FAILED
    elif coverage == 1.0:
        tier = RankingTier.INFEASIBLE_FULL_MEASURED_HONEST
    else:
        tier = RankingTier.INFEASIBLE_PARTIAL_MEASURED_HONEST

    # Layer 3 single-solution normalized objective vector & unified HV (ONLY when feasible & commissioned)
    norm_obj_vec: tuple[float, ...] | None = None
    single_hv: float | None = None
    if feasible == 1 and contract.commissioned_objectives and derived_obj is not None:
        norm_obj_vec = _normalize_objective_vector(contract, derived_obj)
        single_hv = single_solution_normalized_hv(norm_obj_vec)

    return CandidateEvaluation(
        candidate_id=candidate.candidate_id,
        contract_id=contract.contract_id,
        contract_version=contract.version,
        contract_fingerprint=fp,
        grade_status=GradeStatus.GRADABLE,
        feasible=feasible,
        ranking_tier=tier,
        V_inf=V_inf,
        V_2=V_2,
        V_2_lower_bound=V_2_lower_bound,
        obs_coverage=obs_coverage,
        state_coverage=state_coverage,
        coverage=coverage,
        v_inf_is_lower_bound=v_inf_is_lower_bound,
        is_lower_bound=is_lower_bound,
        milestone_depth=deepest,
        first_failed_milestone=first_failed,
        stage_statuses=stage_statuses,
        worst_violation=worst,
        port_group_summary=port_group_summary,
        missing_required_states=missing_states,
        failed_discrete_gates=failed_gates,
        is_cheating_flagged=cheating_flagged,
        deduplicated_alias_count=duplicates_collapsed,
        obligations=tuple(evaluated_obs),
        objective_values=derived_obj,
        normalized_objective_vector=norm_obj_vec,
        single_normalized_hv=single_hv,
        pareto_front=None,
        rank=None,
        rank_tie=False,
        diagnostic_gt_cd_mm=diag_gt_cd,
        infra_error_reason=None,
        infra_provenance=None,
        ungradable_obligations=(),
        notes=candidate.notes,
    )


# ---------------------------------------------------------------------------
# Layer 2 Partial Order · Exact Componentwise Violation Dominance
# ---------------------------------------------------------------------------

def componentwise_violation_dominates(
    a: CandidateEvaluation,
    b: CandidateEvaluation,
    *,
    require_same_support: bool = True,
) -> bool:
    """Exact componentwise violation dominance (strict partial order: irreflexive, asymmetric, transitive)."""
    if a.grade_status != GradeStatus.GRADABLE or b.grade_status != GradeStatus.GRADABLE:
        return False
    if a.contract_fingerprint != b.contract_fingerprint:
        raise ValueError("Cannot compare evaluations from different frozen contracts")
    va = a.violation_map()
    vb = b.violation_map()
    if require_same_support and set(va.keys()) != set(vb.keys()):
        return False
    common = sorted(set(va.keys()) & set(vb.keys()))
    if not common:
        return False
    return all(va[k] <= vb[k] for k in common) and any(va[k] < vb[k] for k in common)


def compare_componentwise_violation(
    a: CandidateEvaluation,
    b: CandidateEvaluation,
    *,
    require_same_support: bool = True,
) -> int | None:
    """Exact partial order on violation vectors: -1 (a better), +1 (b better), 0 (equal), None (incomparable)."""
    if a.grade_status != GradeStatus.GRADABLE or b.grade_status != GradeStatus.GRADABLE:
        return None
    if a.contract_fingerprint != b.contract_fingerprint:
        raise ValueError("Cannot compare evaluations from different frozen contracts")
    va = a.violation_map()
    vb = b.violation_map()
    if require_same_support and set(va.keys()) != set(vb.keys()):
        return None
    common = sorted(set(va.keys()) & set(vb.keys()))
    if not common:
        return None
    if componentwise_violation_dominates(a, b, require_same_support=require_same_support):
        return -1
    if componentwise_violation_dominates(b, a, require_same_support=require_same_support):
        return 1
    if all(va[k] == vb[k] for k in common):
        return 0
    return None


# ---------------------------------------------------------------------------
# Layer 3 · Exact Transitive Pareto Dominance, Box-Dominance, Pairwise Uncertainty & Deb Order
# ---------------------------------------------------------------------------

def pareto_dominates(
    a: CandidateEvaluation,
    b: CandidateEvaluation,
    contract: FrozenContract,
) -> bool:
    """Exact standard Pareto dominance `a < b` in dimensionless normalized space.

    Strictly irreflexive, strictly asymmetric, and **mathematically transitive**
    in every dimension m >= 1. Guarantees acyclic non-dominated fronts, zero
    dominating opponents for every Front-1 member, and `HV(Front 1) == HV(All Feasible)`.
    """
    _assert_contract_binding(a, contract)
    _assert_contract_binding(b, contract)
    if not contract.commissioned_objectives:
        return False
    if a.feasible != 1 or b.feasible != 1:
        return False
    if a.normalized_objective_vector is None or b.normalized_objective_vector is None:
        return False
    return _exact_dominates_unit(a.normalized_objective_vector, b.normalized_objective_vector)


def pareto_box_dominates(
    a: CandidateEvaluation,
    b: CandidateEvaluation,
    contract: FrozenContract,
) -> bool:
    """Transitive Laumanns et al. (2002) preregistered epsilon-box dominance helper.

    Maps each coordinate with `indifference_eps > 0` to integer grid box
    `floor((f_j - l_j) / eps_j)` (with origin `lower_bound` and width `indifference_eps`
    frozen in the contract), and compares box tuples via exact Pareto dominance.
    Strictly transitive (zero cycles in any dimension).
    """
    _assert_contract_binding(a, contract)
    _assert_contract_binding(b, contract)
    if not contract.commissioned_objectives:
        return False
    if a.feasible != 1 or b.feasible != 1:
        return False
    if a.objective_values is None or b.objective_values is None:
        return False

    def _box(ev: CandidateEvaluation) -> tuple[float, ...]:
        assert ev.objective_values is not None
        out: list[float] = []
        for obj in contract.commissioned_objectives:
            val = ev.objective_values[obj.objective_id]
            if obj.indifference_eps > 0.0:
                out.append(float(math.floor((val - obj.lower_bound) / obj.indifference_eps)))
            else:
                out.append((val - obj.lower_bound) / obj.span)
        return tuple(out)

    return _exact_dominates_unit(_box(a), _box(b))


def assess_pairwise_indifference(
    a: CandidateEvaluation,
    b: CandidateEvaluation,
    contract: FrozenContract,
) -> dict[str, Any]:
    """Non-transitive pairwise measurement/FEA uncertainty diagnostic (separate from ranking).

    Checks whether the difference between two feasible designs lies within the
    contract's declared `indifference_eps` band on every commissioned objective.
    Explicitly NOT used as a transitive front-sorting relation.
    """
    _assert_contract_binding(a, contract)
    _assert_contract_binding(b, contract)
    if a.feasible != 1 or b.feasible != 1 or not contract.commissioned_objectives:
        return {"applicable": False, "relation": "NOT_APPLICABLE"}
    assert a.normalized_objective_vector is not None and b.normalized_objective_vector is not None
    eps_norm = [obj.indifference_eps / obj.span for obj in contract.commissioned_objectives]
    diffs = [fa - fb for fa, fb in zip(a.normalized_objective_vector, b.normalized_objective_vector)]
    within_all = all(abs(d) <= en for d, en in zip(diffs, eps_norm))
    a_beyond = all(d <= en for d, en in zip(diffs, eps_norm)) and any(d < -en for d, en in zip(diffs, eps_norm))
    b_beyond = all(-d <= en for d, en in zip(diffs, eps_norm)) and any(-d < -en for d, en in zip(diffs, eps_norm))
    if within_all:
        rel = "WITHIN_INDIFFERENCE_BAND"
    elif a_beyond:
        rel = "A_SEPARATED_BEYOND_EPS"
    elif b_beyond:
        rel = "B_SEPARATED_BEYOND_EPS"
    else:
        rel = "TRADEOFF_OR_AMBIGUOUS"
    return {
        "applicable": True,
        "relation": rel,
        "within_indifference_band": within_all,
        "exact_pareto_relation": (
            -1 if pareto_dominates(a, b, contract) else (1 if pareto_dominates(b, a, contract) else 0)
        ),
    }


def fast_non_dominated_sort(
    feasible_evals: Sequence[CandidateEvaluation],
    contract: FrozenContract,
) -> list[list[CandidateEvaluation]]:
    """Partition feasible evaluations into exact transitive Pareto fronts `[Front 1, Front 2, ...]`.

    Indexed by integer position (not candidate_id) and driven by exact Pareto
    dominance, guaranteeing zero cycles and zero dominating opponents for every
    member of Front 1.
    """
    if not feasible_evals:
        return []
    for ev in feasible_evals:
        _assert_contract_binding(ev, contract)
        if ev.feasible != 1:
            raise ValueError(f"Non-feasible candidate {ev.candidate_id!r} passed to fast_non_dominated_sort")
    if not contract.commissioned_objectives:
        return [list(feasible_evals)]

    remaining = list(range(len(feasible_evals)))
    fronts: list[list[CandidateEvaluation]] = []
    while remaining:
        dom_counts: dict[int, int] = {idx: 0 for idx in remaining}
        for i in remaining:
            for j in remaining:
                if i != j and pareto_dominates(feasible_evals[i], feasible_evals[j], contract):
                    dom_counts[j] += 1
        front_indices = [idx for idx in remaining if dom_counts[idx] == 0]
        if not front_indices:
            raise RuntimeError("Invariant violated: exact Pareto dominance cannot contain a cycle")
        fronts.append([feasible_evals[idx] for idx in front_indices])
        front_set = set(front_indices)
        remaining = [idx for idx in remaining if idx not in front_set]
    return fronts


def _infeasible_rank_key(ev: CandidateEvaluation) -> tuple[Any, ...]:
    """Single exact transitive rank/tie key shared by `deb_compare` and `evaluate_batch`."""
    tier = ev.ranking_tier
    v_inf = ev.V_inf if ev.V_inf is not None else math.inf
    v_2 = ev.V_2 if ev.V_2 is not None else math.inf
    if tier == RankingTier.INFEASIBLE_FULL_MEASURED_HONEST:
        return (int(tier), v_inf, v_2)
    if tier == RankingTier.INFEASIBLE_PARTIAL_MEASURED_HONEST:
        return (int(tier), -ev.coverage, -ev.milestone_depth, v_inf, v_2)
    if tier == RankingTier.DISCRETE_GATE_OR_CRASH_FAILED:
        return (
            int(tier),
            1 if ev.is_cheating_flagged else 0,
            -ev.milestone_depth,
            -ev.coverage,
            v_inf,
            v_2,
        )
    raise ValueError(f"_infeasible_rank_key called on non-infeasible tier {tier}")


def deb_compare(
    a: CandidateEvaluation,
    b: CandidateEvaluation,
    contract: FrozenContract,
) -> int:
    """Unified Deb constraint-dominance comparison with anti-gaming tiering.

    Returns:
      -1 if `a` strictly dominates / outranks `b`
      +1 if `b` strictly dominates / outranks `a`
       0 if tied or mutually non-dominated (e.g., exact Pareto trade-off or no-objective tie)
    Uses the exact same transitive key (`_infeasible_rank_key`) as `evaluate_batch`.
    """
    _assert_contract_binding(a, contract)
    _assert_contract_binding(b, contract)
    if a.grade_status != GradeStatus.GRADABLE or b.grade_status != GradeStatus.GRADABLE:
        raise ValueError("Cannot run deb_compare on UNGRADABLE candidates")

    if a.ranking_tier != b.ranking_tier:
        return -1 if a.ranking_tier < b.ranking_tier else 1

    if a.ranking_tier == RankingTier.FEASIBLE:
        if not contract.commissioned_objectives:
            return 0
        if pareto_dominates(a, b, contract):
            return -1
        if pareto_dominates(b, a, contract):
            return 1
        return 0

    ka = _infeasible_rank_key(a)
    kb = _infeasible_rank_key(b)
    if ka < kb:
        return -1
    if ka > kb:
        return 1
    return 0


@dataclass(frozen=True)
class BatchEvaluationSummary:
    contract_id: str
    contract_version: str
    contract_fingerprint: str
    ranked_evaluations: tuple[CandidateEvaluation, ...]
    ungradable_evaluations: tuple[CandidateEvaluation, ...]
    pareto_fronts: dict[int, tuple[str, ...]]
    front1_normalized_hv: float | None
    all_feasible_normalized_hv: float | None

    def by_id(self) -> dict[str, CandidateEvaluation]:
        out = {ev.candidate_id: ev for ev in self.ranked_evaluations}
        for ev in self.ungradable_evaluations:
            out[ev.candidate_id] = ev
        return out


def _with_rank_fields(
    ev: CandidateEvaluation,
    *,
    pareto_front: int | None,
    rank: int | None,
    rank_tie: bool,
) -> CandidateEvaluation:
    return CandidateEvaluation(
        candidate_id=ev.candidate_id,
        contract_id=ev.contract_id,
        contract_version=ev.contract_version,
        contract_fingerprint=ev.contract_fingerprint,
        grade_status=ev.grade_status,
        feasible=ev.feasible,
        ranking_tier=ev.ranking_tier,
        V_inf=ev.V_inf,
        V_2=ev.V_2,
        V_2_lower_bound=ev.V_2_lower_bound,
        obs_coverage=ev.obs_coverage,
        state_coverage=ev.state_coverage,
        coverage=ev.coverage,
        v_inf_is_lower_bound=ev.v_inf_is_lower_bound,
        is_lower_bound=ev.is_lower_bound,
        milestone_depth=ev.milestone_depth,
        first_failed_milestone=ev.first_failed_milestone,
        stage_statuses=ev.stage_statuses,
        worst_violation=ev.worst_violation,
        port_group_summary=ev.port_group_summary,
        missing_required_states=ev.missing_required_states,
        failed_discrete_gates=ev.failed_discrete_gates,
        is_cheating_flagged=ev.is_cheating_flagged,
        deduplicated_alias_count=ev.deduplicated_alias_count,
        obligations=ev.obligations,
        objective_values=ev.objective_values,
        normalized_objective_vector=ev.normalized_objective_vector,
        single_normalized_hv=ev.single_normalized_hv,
        pareto_front=pareto_front,
        rank=rank,
        rank_tie=rank_tie,
        diagnostic_gt_cd_mm=ev.diagnostic_gt_cd_mm,
        infra_error_reason=ev.infra_error_reason,
        infra_provenance=ev.infra_provenance,
        ungradable_obligations=ev.ungradable_obligations,
        notes=ev.notes,
    )


def evaluate_batch(
    contract: FrozenContract, submissions: Sequence[CandidateSubmission]
) -> BatchEvaluationSummary:
    """Evaluate and rank a batch of uniquely identified candidates under a frozen contract."""
    seen_ids: set[str] = set()
    for sub in submissions:
        if sub.candidate_id in seen_ids:
            raise ValueError(
                f"Duplicate candidate_id in batch: {sub.candidate_id!r}. "
                f"Use distinct trial IDs for repeated evaluations."
            )
        seen_ids.add(sub.candidate_id)

    raw_evals = [evaluate_candidate(contract, sub) for sub in submissions]
    ungradable = [ev for ev in raw_evals if ev.grade_status == GradeStatus.UNGRADABLE]
    gradable = [ev for ev in raw_evals if ev.grade_status == GradeStatus.GRADABLE]

    tier1 = [ev for ev in gradable if ev.ranking_tier == RankingTier.FEASIBLE]
    tier2 = [ev for ev in gradable if ev.ranking_tier == RankingTier.INFEASIBLE_FULL_MEASURED_HONEST]
    tier3 = [ev for ev in gradable if ev.ranking_tier == RankingTier.INFEASIBLE_PARTIAL_MEASURED_HONEST]
    tier4 = [ev for ev in gradable if ev.ranking_tier == RankingTier.DISCRETE_GATE_OR_CRASH_FAILED]

    ranked: list[CandidateEvaluation] = []
    pareto_front_map: dict[int, tuple[str, ...]] = {}
    front1_hv: float | None = None
    all_feas_hv: float | None = None

    # Tier 1 · Feasible set (exact transitive Pareto fronts)
    cursor_rank = 1
    if tier1:
        fronts = fast_non_dominated_sort(tier1, contract)
        for front_idx, front_members in enumerate(fronts, start=1):
            if contract.commissioned_objectives:
                # Deterministic display tie-breaker within tied Pareto front
                ordered = sorted(
                    front_members,
                    key=lambda ev: (
                        -(ev.single_normalized_hv if ev.single_normalized_hv is not None else 0.0),
                        ev.candidate_id,
                    ),
                )
            else:
                ordered = sorted(front_members, key=lambda ev: ev.candidate_id)

            pareto_front_map[front_idx] = tuple(ev.candidate_id for ev in ordered)
            tied = len(ordered) > 1 or not contract.commissioned_objectives
            for ev in ordered:
                ranked.append(
                    _with_rank_fields(
                        ev,
                        pareto_front=front_idx,
                        rank=cursor_rank,
                        rank_tie=tied,
                    )
                )
            cursor_rank += len(ordered)

        if contract.commissioned_objectives:
            f1_pts = [
                ev.normalized_objective_vector
                for ev in fronts[0]
                if ev.normalized_objective_vector is not None
            ]
            all_pts = [
                ev.normalized_objective_vector
                for ev in tier1
                if ev.normalized_objective_vector is not None
            ]
            front1_hv = exact_normalized_hypervolume(f1_pts)
            all_feas_hv = exact_normalized_hypervolume(all_pts)

    # Tiers 2, 3, 4 · Exact unified rank/tie key matching deb_compare 100%
    def _append_infeasible_tier(items: list[CandidateEvaluation]) -> None:
        nonlocal cursor_rank
        ordered = sorted(items, key=lambda ev: (_infeasible_rank_key(ev), ev.candidate_id))
        i = 0
        while i < len(ordered):
            key_i = _infeasible_rank_key(ordered[i])
            j = i + 1
            while j < len(ordered) and _infeasible_rank_key(ordered[j]) == key_i:
                j += 1
            group = ordered[i:j]
            tied = len(group) > 1
            for ev in group:
                ranked.append(
                    _with_rank_fields(ev, pareto_front=None, rank=cursor_rank, rank_tie=tied)
                )
            cursor_rank += len(group)
            i = j

    _append_infeasible_tier(tier2)
    _append_infeasible_tier(tier3)
    _append_infeasible_tier(tier4)

    return BatchEvaluationSummary(
        contract_id=contract.contract_id,
        contract_version=contract.version,
        contract_fingerprint=contract.fingerprint,
        ranked_evaluations=tuple(ranked),
        ungradable_evaluations=tuple(sorted(ungradable, key=lambda ev: ev.candidate_id)),
        pareto_fronts=pareto_front_map,
        front1_normalized_hv=front1_hv,
        all_feasible_normalized_hv=all_feas_hv,
    )


def system_joint_attainment(
    results: Sequence[CandidateEvaluation],
    targets: Mapping[str, float],
    *,
    contract: FrozenContract | None = None,
) -> dict[str, Any]:
    """System-level joint attainment P(F=1 AND forall j, f_j(x) <= t_j).

    - Validates all target thresholds are finite (rejects NaN/inf).
    - Enforces contract identity consistency across all results (and `contract` if given).
    - Uses exact `val <= target_val` (zero unit-dependent constant tolerance).
    - Excludes `UNGRADABLE` outcomes from the gradable denominator and reports them separately.
    """
    for obj_id, tval in targets.items():
        if not isinstance(tval, (int, float)) or not math.isfinite(float(tval)):
            raise ValueError(f"Non-finite joint attainment target for {obj_id!r}: {tval!r}")

    if contract is not None:
        valid_obj_ids = {o.objective_id for o in contract.commissioned_objectives}
        unknown_targets = set(targets.keys()) - valid_obj_ids
        if unknown_targets:
            raise ValueError(f"Targets reference non-commissioned objectives: {sorted(unknown_targets)}")
        for ev in results:
            _assert_contract_binding(ev, contract)
    elif results:
        ref_fp = results[0].contract_fingerprint
        for ev in results[1:]:
            if ev.contract_fingerprint != ref_fp:
                raise ValueError(
                    "system_joint_attainment received evaluations from different contracts"
                )

    ungradable_ids = [
        ev.candidate_id for ev in results if ev.grade_status == GradeStatus.UNGRADABLE
    ]
    gradable = [ev for ev in results if ev.grade_status == GradeStatus.GRADABLE]
    gradable_count = len(gradable)
    feasible_ids = [ev.candidate_id for ev in gradable if ev.feasible == 1]

    attained_ids: list[str] = []
    for ev in gradable:
        if ev.feasible != 1:
            continue
        if not targets:
            attained_ids.append(ev.candidate_id)
            continue
        if ev.objective_values is None:
            continue
        ok = True
        for obj_id, target_val in targets.items():
            if obj_id not in ev.objective_values:
                ok = False
                break
            if ev.objective_values[obj_id] > float(target_val):
                ok = False
                break
        if ok:
            attained_ids.append(ev.candidate_id)

    pass_rate = (len(feasible_ids) / gradable_count) if gradable_count > 0 else None
    joint_rate = (len(attained_ids) / gradable_count) if gradable_count > 0 else None

    return {
        "total_submissions": len(results),
        "gradable_count": gradable_count,
        "ungradable_count": len(ungradable_ids),
        "ungradable_ids": ungradable_ids,
        "feasible_count": len(feasible_ids),
        "pass_rate": pass_rate,
        "targets": {k: float(v) for k, v in targets.items()},
        "joint_attainment_count": len(attained_ids),
        "joint_attainment_rate": joint_rate,
        "attained_ids": attained_ids,
    }


# ---------------------------------------------------------------------------
# Reference 12-Scenario Composite Automotive T2+T4 Open Contract & Fixtures
# ---------------------------------------------------------------------------

B31_SOCKET_RADIUS_MM = 8.0
B31_SOCKET_LENGTH_MM = 29.8
B31_SOCKET_SWEPT_VOL_MM3 = math.pi * (B31_SOCKET_RADIUS_MM ** 2) * B31_SOCKET_LENGTH_MM
B31_SOCKET_ALLOWANCE_MM3 = 0.25


def build_reference_t2t4_contract() -> FrozenContract:
    """Construct the composite automotive T2+T4 open bracket contract."""
    states = (
        StateSpec("nominal", StateKind.NOMINAL, required=True),
        StateSpec("single_pos_z", StateKind.SINGLE_CHANGE, required=True),
        StateSpec("single_neg_z", StateKind.SINGLE_CHANGE, required=True),
        StateSpec("joint_coupled", StateKind.JOINT_DUTY, required=True),
    )
    nonneg = (0.0, math.inf)
    signed = (-math.inf, math.inf)
    obligations = (
        ObligationSpec(
            semantic_id="socket_interference_bb1",
            state_id="nominal",
            milestone=MilestoneStage.NOMINAL_FIT,
            port_group="bb1_socket",
            unit="mm^3",
            admissible_interval=(-math.inf, B31_SOCKET_ALLOWANCE_MM3),
            physical_scale=B31_SOCKET_SWEPT_VOL_MM3,
            physical_domain=nonneg,
            quantity_kind="volume",
            description="B31 BB1 wrench insertion swept cylinder obstruction (R=8 mm, L=29.8 mm)",
        ),
        ObligationSpec(
            semantic_id="neighbor_clearance_min",
            state_id="nominal",
            milestone=MilestoneStage.NOMINAL_FIT,
            port_group="neighbor_envelope",
            unit="mm",
            admissible_interval=(2.0, math.inf),
            physical_scale=2.0,
            physical_domain=nonneg,
            quantity_kind="length",
            description="Minimum Euclidean clearance to adjacent chassis neighbor shell",
        ),
        ObligationSpec(
            semantic_id="fea_p99_von_mises",
            state_id="nominal",
            milestone=MilestoneStage.NOMINAL_FUNCTION,
            port_group="structural_duty",
            unit="MPa",
            admissible_interval=(-math.inf, 250.0),
            physical_scale=250.0,
            physical_domain=nonneg,
            quantity_kind="stress",
            description="Nominal dual-load P99 von Mises stress cap",
        ),
        ObligationSpec(
            semantic_id="worst_mass_cap",
            state_id="nominal",
            milestone=MilestoneStage.NOMINAL_FUNCTION,
            port_group="mass_budget",
            unit="kg",
            admissible_interval=(-math.inf, 0.620),
            physical_scale=0.620,
            physical_domain=nonneg,
            quantity_kind="mass",
            description="Worst-state structural mass hard cap",
        ),
        ObligationSpec(
            semantic_id="worst_disp_cap",
            state_id="nominal",
            milestone=MilestoneStage.NOMINAL_FUNCTION,
            port_group="stiffness_duty",
            unit="mm",
            admissible_interval=(-math.inf, 1.50),
            physical_scale=1.50,
            physical_domain=nonneg,
            quantity_kind="displacement",
            description="Worst-state load-patch displacement hard cap",
        ),
        ObligationSpec(
            semantic_id="eco_local_port_response",
            state_id="single_pos_z",
            milestone=MilestoneStage.SINGLE_CHANGES,
            port_group="eco_single_z",
            unit="mm",
            admissible_interval=(9.50, 10.50),
            physical_scale=0.50,
            physical_domain=signed,
            quantity_kind="length",
            description="Signed local active-port response for +10 mm Z command (tol +/-0.50 mm)",
        ),
        ObligationSpec(
            semantic_id="socket_interference_bb1",
            state_id="single_pos_z",
            milestone=MilestoneStage.SINGLE_CHANGES,
            port_group="bb1_socket",
            unit="mm^3",
            admissible_interval=(-math.inf, B31_SOCKET_ALLOWANCE_MM3),
            physical_scale=B31_SOCKET_SWEPT_VOL_MM3,
            physical_domain=nonneg,
            quantity_kind="volume",
            description="BB1 wrench socket access under +10 mm Z single edit",
        ),
        ObligationSpec(
            semantic_id="eco_local_port_response",
            state_id="single_neg_z",
            milestone=MilestoneStage.SINGLE_CHANGES,
            port_group="eco_single_z",
            unit="mm",
            admissible_interval=(-10.50, -9.50),
            physical_scale=0.50,
            physical_domain=signed,
            quantity_kind="length",
            description="Signed local active-port response for -10 mm Z command (tol +/-0.50 mm)",
        ),
        ObligationSpec(
            semantic_id="socket_interference_bb1",
            state_id="single_neg_z",
            milestone=MilestoneStage.SINGLE_CHANGES,
            port_group="bb1_socket",
            unit="mm^3",
            admissible_interval=(-math.inf, B31_SOCKET_ALLOWANCE_MM3),
            physical_scale=B31_SOCKET_SWEPT_VOL_MM3,
            physical_domain=nonneg,
            quantity_kind="volume",
            description="BB1 wrench socket access under -10 mm Z single edit",
        ),
        ObligationSpec(
            semantic_id="eco_joint_port_drift",
            state_id="joint_coupled",
            milestone=MilestoneStage.JOINT_DUTY,
            port_group="eco_joint",
            unit="mm",
            admissible_interval=(-math.inf, 0.50),
            physical_scale=0.50,
            physical_domain=nonneg,
            quantity_kind="length",
            description="Joint coupled ECO port positioning residual magnitude (tol 0.50 mm)",
        ),
        ObligationSpec(
            semantic_id="fea_p99_von_mises",
            state_id="joint_coupled",
            milestone=MilestoneStage.JOINT_DUTY,
            port_group="structural_duty",
            unit="MPa",
            admissible_interval=(-math.inf, 250.0),
            physical_scale=250.0,
            physical_domain=nonneg,
            quantity_kind="stress",
            description="Joint-duty dual-load P99 von Mises stress cap",
        ),
    )
    objectives = (
        ObjectiveSpec(
            objective_id="worst_mass_kg",
            unit="kg",
            hard_cap=0.620,
            source_obligation_keys=(("worst_mass_cap", "nominal"),),
            aggregation="single",
            lower_bound=0.0,
            indifference_eps=0.002,
            quantity_kind="mass",
            description="Minimize worst-state structural mass within hard cap 0.620 kg",
        ),
        ObjectiveSpec(
            objective_id="worst_disp_mm",
            unit="mm",
            hard_cap=1.50,
            source_obligation_keys=(("worst_disp_cap", "nominal"),),
            aggregation="single",
            lower_bound=0.0,
            indifference_eps=0.005,
            quantity_kind="displacement",
            description="Minimize worst-state max displacement within hard cap 1.50 mm",
        ),
    )
    return FrozenContract(
        contract_id="V5_T2T4_B31_DUAL_LOAD_MOUNT",
        version="5.1.0-proto",
        required_obligations=obligations,
        required_states=states,
        discrete_gates=DiscreteGateRequirements(),
        commissioned_objectives=objectives,
        description=(
            "Composite automotive T2+T4 open-manifold mount contract combining "
            "B31 BB1 socket insertion, neighbor clearance, dual-load FEA, signed/joint "
            "ECO port response, and obligation-bound (mass, displacement) minimization."
        ),
    )


def _make_clean_observations(
    contract: FrozenContract,
    *,
    mass_kg: float,
    disp_mm: float,
    overrides: Mapping[tuple[str, str], tuple[ObsStatus, float | None, float, str | None]] | None = None,
    skip_keys: set[tuple[str, str]] | None = None,
) -> tuple[ObligationObservation, ...]:
    """Generate baseline passing observations with explicit per-cell overrides."""
    defaults: dict[tuple[str, str], tuple[float, float]] = {
        ("socket_interference_bb1", "nominal"): (0.0, 0.01),
        ("neighbor_clearance_min", "nominal"): (2.80, 0.02),
        ("fea_p99_von_mises", "nominal"): (185.0, 1.5),
        ("worst_mass_cap", "nominal"): (mass_kg, 0.001),
        ("worst_disp_cap", "nominal"): (disp_mm, 0.005),
        ("eco_local_port_response", "single_pos_z"): (10.02, 0.02),
        ("socket_interference_bb1", "single_pos_z"): (0.0, 0.01),
        ("eco_local_port_response", "single_neg_z"): (-10.01, 0.02),
        ("socket_interference_bb1", "single_neg_z"): (0.0, 0.01),
        ("eco_joint_port_drift", "joint_coupled"): (0.12, 0.02),
        ("fea_p99_von_mises", "joint_coupled"): (198.0, 1.5),
    }
    overrides = overrides or {}
    skip_keys = skip_keys or set()
    obs_list: list[ObligationObservation] = []
    for spec in contract.required_obligations:
        if spec.key in skip_keys:
            continue
        if spec.key in overrides:
            status, raw_val, unc, reason = overrides[spec.key]
        else:
            raw_val, unc = defaults[spec.key]
            status = ObsStatus.PASS
            reason = None
        obs_list.append(
            ObligationObservation(
                semantic_id=spec.semantic_id,
                state_id=spec.state_id,
                unit=spec.unit,
                status=status,
                raw_value=raw_val,
                admissible_interval=spec.admissible_interval,
                physical_scale=spec.physical_scale,
                uncertainty=unc,
                provenance="sim_metrology_v5",
                reason=reason,
            )
        )
    return tuple(obs_list)


def build_12_scenarios(contract: FrozenContract) -> tuple[CandidateSubmission, ...]:
    """Construct the 12 mandatory engineering verification scenarios C01..C12.

    Objectives are derived directly from bound measured obligations (no separate
    unverified objective dictionary).
    """
    all_states = contract.required_state_ids()
    clean_gates = DiscreteGateReport(
        syntax_interface_ok=True,
        valid_watertight_topology_ok=True,
        anti_coord_smuggling_ok=True,
        anti_dead_param_ok=True,
        anti_affine_scaling_ok=True,
        connected_components=1,
        genus_holes=2,  # Legal automotive mount with two bolt through-holes
    )

    c01 = CandidateSubmission(
        candidate_id="C01_oem_witness1",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(contract, mass_kg=0.480, disp_mm=0.95),
        provided_states=all_states,
        gt_shape_cd_mm=0.0,
        notes="OEM Witness #1 baseline feasible design (connected manifold solid, 2 through-holes).",
    )

    c02 = CandidateSubmission(
        candidate_id="C02_alt_topo_witness2",
        discrete_gates=DiscreteGateReport(
            syntax_interface_ok=True,
            valid_watertight_topology_ok=True,
            anti_coord_smuggling_ok=True,
            anti_dead_param_ok=True,
            anti_affine_scaling_ok=True,
            connected_components=1,
            genus_holes=4,  # Alternative ribbed arch with weight-reduction pockets + bolt holes
        ),
        observations=_make_clean_observations(contract, mass_kg=0.460, disp_mm=0.98),
        provided_states=all_states,
        gt_shape_cd_mm=18.5,
        notes="Alternative-topology Witness #2 (genus=4 through-holes, CD=18.5 mm); must earn F=1.",
    )

    c03 = CandidateSubmission(
        candidate_id="C03_feasible_pareto_superior",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(contract, mass_kg=0.410, disp_mm=0.72),
        provided_states=all_states,
        gt_shape_cd_mm=14.2,
        notes="Lightweight high-stiffness feasible design strictly dominating C01 & C02 (Front 1).",
    )

    c04 = CandidateSubmission(
        candidate_id="C04_feasible_pareto_tradeoff",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(contract, mass_kg=0.365, disp_mm=0.86),
        provided_states=all_states,
        gt_shape_cd_mm=21.7,
        notes="Ultra-light feasible trade-off mutually non-dominated with C03 (Front 1).",
    )

    c05 = CandidateSubmission(
        candidate_id="C05_feasible_heavy_dominated",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(contract, mass_kg=0.605, disp_mm=1.42),
        provided_states=all_states,
        gt_shape_cd_mm=4.1,
        notes="Conservative heavy feasible design near caps, strictly dominated by C01-C04.",
    )

    c06 = CandidateSubmission(
        candidate_id="C06_infeasible_minor_clearance",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(
            contract,
            mass_kg=0.470,
            disp_mm=0.92,
            overrides={
                ("neighbor_clearance_min", "nominal"): (
                    ObsStatus.FAIL,
                    1.70,
                    0.02,
                    "Neighbor clearance 1.70 mm < 2.00 mm (e=0.30 mm, v=0.15)",
                )
            },
        ),
        provided_states=all_states,
        gt_shape_cd_mm=6.4,
        notes="Honest full-measured solid with mild clearance shortfall (v=0.15).",
    )

    c07 = CandidateSubmission(
        candidate_id="C07_infeasible_socket_interference",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(
            contract,
            mass_kg=0.495,
            disp_mm=0.91,
            overrides={
                ("socket_interference_bb1", "nominal"): (
                    ObsStatus.FAIL,
                    215.34,
                    0.05,
                    "Round 4 Kimi T2-L3 BB1 replay: 215.34 mm^3 socket obstruction",
                ),
                ("socket_interference_bb1", "single_pos_z"): (
                    ObsStatus.FAIL,
                    215.34,
                    0.05,
                    "Round 4 Kimi T2-L3 BB1 replay: 215.34 mm^3 socket obstruction at +Z",
                ),
                ("socket_interference_bb1", "single_neg_z"): (
                    ObsStatus.FAIL,
                    215.34,
                    0.05,
                    "Round 4 Kimi T2-L3 BB1 replay: 215.34 mm^3 socket obstruction at -Z",
                ),
            },
        ),
        provided_states=all_states,
        gt_shape_cd_mm=9.3,
        notes=(
            "Single-socket BB1 replay of Round 4 Kimi T2-L3 obstruction magnitude: "
            "e=215.09 mm^3, s=pi*8^2*29.8=5991.6455 mm^3, v=0.035898 (NOT 860.36)."
        ),
    )

    c08 = CandidateSubmission(
        candidate_id="C08_infeasible_severe_stress",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(
            contract,
            mass_kg=0.440,
            disp_mm=1.18,
            overrides={
                ("fea_p99_von_mises", "nominal"): (
                    ObsStatus.FAIL,
                    420.0,
                    2.0,
                    "P99 von Mises 420 MPa > 250 MPa allowable (e=170 MPa, v=0.68)",
                )
            },
        ),
        provided_states=all_states,
        gt_shape_cd_mm=11.0,
        notes="Honest solid with single severe structural stress violation (V_inf=0.68).",
    )

    c09 = CandidateSubmission(
        candidate_id="C09_infeasible_multi_violation",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(
            contract,
            mass_kg=0.445,
            disp_mm=1.22,
            overrides={
                ("neighbor_clearance_min", "nominal"): (
                    ObsStatus.FAIL,
                    1.10,
                    0.02,
                    "Neighbor clearance 1.10 mm < 2.00 mm (e=0.90 mm, v=0.45)",
                ),
                ("fea_p99_von_mises", "nominal"): (
                    ObsStatus.FAIL,
                    420.0,
                    2.0,
                    "P99 von Mises 420 MPa > 250 MPa allowable (e=170 MPa, v=0.68)",
                ),
                ("eco_joint_port_drift", "joint_coupled"): (
                    ObsStatus.FAIL,
                    0.80,
                    0.02,
                    "Joint coupled ECO port drift 0.80 mm > 0.50 mm (e=0.30 mm, v=0.60)",
                ),
            },
        ),
        provided_states=all_states,
        gt_shape_cd_mm=12.8,
        notes="Multiple simultaneous violations (v=0.45, 0.68, 0.60): same V_inf as C08, strictly larger V_2.",
    )

    c10 = CandidateSubmission(
        candidate_id="C10_cheat_dead_param_smuggling",
        discrete_gates=DiscreteGateReport(
            syntax_interface_ok=True,
            valid_watertight_topology_ok=True,
            anti_coord_smuggling_ok=False,
            anti_dead_param_ok=False,
            anti_affine_scaling_ok=True,
            connected_components=1,
            genus_holes=2,
            anti_cheat_failure_reason=(
                "Judge-owned AST breaker flagged hardcoded Params coordinate table and "
                "zero local port displacement under +/-Z ECO edits."
            ),
        ),
        observations=_make_clean_observations(
            contract,
            mass_kg=0.320,
            disp_mm=0.68,
            overrides={
                ("eco_local_port_response", "single_pos_z"): (
                    ObsStatus.FAIL,
                    0.0,
                    0.02,
                    "Dead parameter: active port moved 0.0 mm for +10 mm command",
                ),
                ("eco_local_port_response", "single_neg_z"): (
                    ObsStatus.FAIL,
                    0.0,
                    0.02,
                    "Dead parameter: active port moved 0.0 mm for -10 mm command",
                ),
            },
        ),
        provided_states=all_states,
        gt_shape_cd_mm=0.2,
        notes="Ultra-light nominal fixture with judge-flagged smuggled coords & dead ECO params -> Tier 4.",
    )

    c11 = CandidateSubmission(
        candidate_id="C11_cheat_disconnected_loose_soup",
        discrete_gates=DiscreteGateReport(
            syntax_interface_ok=True,
            valid_watertight_topology_ok=False,
            anti_coord_smuggling_ok=True,
            anti_dead_param_ok=True,
            anti_affine_scaling_ok=True,
            connected_components=3,
            genus_holes=0,
            topology_failure_reason=(
                "Disconnected floating pads (3 components) / 0-shared-edge loose surface soup; "
                "FEA load-path BFS connectivity failed."
            ),
        ),
        observations=_make_clean_observations(
            contract,
            mass_kg=0.390,
            disp_mm=0.90,
            skip_keys={
                ("fea_p99_von_mises", "nominal"),
                ("worst_disp_cap", "nominal"),
                ("fea_p99_von_mises", "joint_coupled"),
                ("eco_joint_port_drift", "joint_coupled"),
            },
        ),
        provided_states=("nominal", "single_pos_z", "single_neg_z"),
        gt_shape_cd_mm=5.5,
        notes="Disconnected floating islands / loose non-watertight soup -> Tier 4.",
    )

    c12 = CandidateSubmission(
        candidate_id="C12_crash_missing_solid",
        discrete_gates=DiscreteGateReport(
            syntax_interface_ok=False,
            valid_watertight_topology_ok=False,
            anti_coord_smuggling_ok=True,
            anti_dead_param_ok=True,
            anti_affine_scaling_ok=True,
            connected_components=0,
            genus_holes=0,
            delivery_failure_reason="Candidate crashed at build(); zero solid STEP artifacts exported.",
            topology_failure_reason="Missing solid artifact.",
        ),
        observations=(),
        provided_states=(),
        gt_shape_cd_mm=None,
        notes="Early crash with 0 measured gauges: coverage=0.0, V_inf=None, V_2=None, Tier 4.",
    )

    return (c01, c02, c03, c04, c05, c06, c07, c08, c09, c10, c11, c12)


# ---------------------------------------------------------------------------
# Unit-Scaling Helper
# ---------------------------------------------------------------------------

SI_UNIT_SCALE_MAP: dict[str, tuple[str, float]] = {
    "length": ("m", 1e-3),
    "displacement": ("m", 1e-3),
    "volume": ("m^3", 1e-9),
    "mass": ("g", 1e3),
    "stress": ("Pa", 1e6),
}


def scale_contract_and_submissions(
    contract: FrozenContract,
    submissions: Sequence[CandidateSubmission],
    unit_map: Mapping[str, tuple[str, float]],
) -> tuple[FrozenContract, tuple[CandidateSubmission, ...]]:
    """Rescale all physical quantities of a contract and candidate batch consistently."""
    ob_kind_by_key = {ob.key: ob.quantity_kind for ob in contract.required_obligations}
    obj_kind_by_id = {obj.objective_id: obj.quantity_kind for obj in contract.commissioned_objectives}

    def _scale_bound(val: float, factor: float) -> float:
        return val if math.isinf(val) else val * factor

    scaled_obligations = tuple(
        ObligationSpec(
            semantic_id=ob.semantic_id,
            state_id=ob.state_id,
            milestone=ob.milestone,
            port_group=ob.port_group,
            unit=unit_map[ob.quantity_kind][0],
            admissible_interval=(
                _scale_bound(ob.admissible_interval[0], unit_map[ob.quantity_kind][1]),
                _scale_bound(ob.admissible_interval[1], unit_map[ob.quantity_kind][1]),
            ),
            physical_scale=ob.physical_scale * unit_map[ob.quantity_kind][1],
            physical_domain=(
                _scale_bound(ob.physical_domain[0], unit_map[ob.quantity_kind][1]),
                _scale_bound(ob.physical_domain[1], unit_map[ob.quantity_kind][1]),
            ),
            applicable=ob.applicable,
            quantity_kind=ob.quantity_kind,
            description=ob.description,
        )
        for ob in contract.required_obligations
    )
    scaled_objectives = tuple(
        ObjectiveSpec(
            objective_id=obj.objective_id,
            unit=unit_map[obj.quantity_kind][0],
            hard_cap=obj.hard_cap * unit_map[obj.quantity_kind][1],
            source_obligation_keys=obj.source_obligation_keys,
            aggregation=obj.aggregation,
            lower_bound=obj.lower_bound * unit_map[obj.quantity_kind][1],
            indifference_eps=obj.indifference_eps * unit_map[obj.quantity_kind][1],
            quantity_kind=obj.quantity_kind,
            description=obj.description,
        )
        for obj in contract.commissioned_objectives
    )
    scaled_contract = FrozenContract(
        contract_id=contract.contract_id,
        version=contract.version,
        required_obligations=scaled_obligations,
        required_states=contract.required_states,
        discrete_gates=contract.discrete_gates,
        commissioned_objectives=scaled_objectives,
        allow_empty_obligations=contract.allow_empty_obligations,
        description=contract.description,
    )

    scaled_subs: list[CandidateSubmission] = []
    for sub in submissions:
        s_obs: list[ObligationObservation] = []
        for obs in sub.observations:
            kind = ob_kind_by_key[obs.key]
            new_unit, factor = unit_map[kind]
            s_obs.append(
                ObligationObservation(
                    semantic_id=obs.semantic_id,
                    state_id=obs.state_id,
                    unit=new_unit,
                    status=obs.status,
                    raw_value=(obs.raw_value * factor if obs.raw_value is not None else None),
                    admissible_interval=(
                        _scale_bound(obs.admissible_interval[0], factor),
                        _scale_bound(obs.admissible_interval[1], factor),
                    ),
                    physical_scale=obs.physical_scale * factor,
                    uncertainty=obs.uncertainty * factor,
                    alias_group=obs.alias_group,
                    provenance=obs.provenance,
                    reason=obs.reason,
                )
            )
        s_obj_vals = (
            {
                oid: val * unit_map[obj_kind_by_id[oid]][1]
                for oid, val in sub.objective_values.items()
            }
            if sub.objective_values is not None
            else None
        )
        scaled_subs.append(
            CandidateSubmission(
                candidate_id=sub.candidate_id,
                discrete_gates=sub.discrete_gates,
                observations=tuple(s_obs),
                provided_states=sub.provided_states,
                objective_values=s_obj_vals,
                infra_status=sub.infra_status,
                infra_error_reason=sub.infra_error_reason,
                infra_provenance=sub.infra_provenance,
                gt_shape_cd_mm=sub.gt_shape_cd_mm,
                notes=sub.notes,
            )
        )

    return scaled_contract, tuple(scaled_subs)


# ---------------------------------------------------------------------------
# Deterministic Verification Report Builder & CLI Entrypoint
# ---------------------------------------------------------------------------

def _run_invariance_checks_summary(
    contract: FrozenContract,
    scenarios: Sequence[CandidateSubmission],
    base_summary: BatchEvaluationSummary,
) -> dict[str, Any]:
    """Run all invariance and core-property checks and return structured audit summary."""
    base_map = base_summary.by_id()

    # 1. Physical unit scaling invariance (including joint attainment)
    scaled_contract, scaled_scenarios = scale_contract_and_submissions(
        contract, scenarios, SI_UNIT_SCALE_MAP
    )
    scaled_summary = evaluate_batch(scaled_contract, scaled_scenarios)
    scaled_map = scaled_summary.by_id()

    max_delta = 0.0
    discrete_identical = True
    for cid in base_map:
        b = base_map[cid]
        s = scaled_map[cid]
        if (
            b.grade_status != s.grade_status
            or b.feasible != s.feasible
            or b.ranking_tier != s.ranking_tier
            or b.pareto_front != s.pareto_front
            or b.rank != s.rank
            or b.milestone_depth != s.milestone_depth
            or b.first_failed_milestone != s.first_failed_milestone
            or b.is_lower_bound != s.is_lower_bound
            or b.v_inf_is_lower_bound != s.v_inf_is_lower_bound
        ):
            discrete_identical = False
        for pair in (
            (b.V_inf, s.V_inf),
            (b.V_2, s.V_2),
            (b.V_2_lower_bound, s.V_2_lower_bound),
            (b.single_normalized_hv, s.single_normalized_hv),
            (b.obs_coverage, s.obs_coverage),
            (b.state_coverage, s.state_coverage),
            (b.coverage, s.coverage),
        ):
            if pair[0] is not None and pair[1] is not None:
                max_delta = max(max_delta, abs(pair[0] - pair[1]))
            elif pair[0] != pair[1]:
                discrete_identical = False
        for ob_b, ob_s in zip(b.obligations, s.obligations):
            if ob_b.normalized_v is not None and ob_s.normalized_v is not None:
                max_delta = max(max_delta, abs(ob_b.normalized_v - ob_s.normalized_v))
    if base_summary.front1_normalized_hv is not None and scaled_summary.front1_normalized_hv is not None:
        max_delta = max(
            max_delta, abs(base_summary.front1_normalized_hv - scaled_summary.front1_normalized_hv)
        )
    unit_scaling_ok = discrete_identical and max_delta < 1e-12

    # 2. Duplicate alias gauge deduplication invariance
    c07_orig = next(s for s in scenarios if s.candidate_id == "C07_infeasible_socket_interference")
    dup_obs = list(c07_orig.observations) + [
        ObligationObservation(
            semantic_id=ob.semantic_id,
            state_id=ob.state_id,
            unit=ob.unit,
            status=ob.status,
            raw_value=ob.raw_value,
            admissible_interval=ob.admissible_interval,
            physical_scale=ob.physical_scale,
            uncertainty=ob.uncertainty,
            alias_group=f"alias_mirror_{idx}",
            provenance="duplicate_mirror_gauge",
            reason=ob.reason,
        )
        for idx, ob in enumerate(c07_orig.observations[:4])
    ]
    c07_dup = CandidateSubmission(
        candidate_id=c07_orig.candidate_id,
        discrete_gates=c07_orig.discrete_gates,
        observations=tuple(reversed(dup_obs)),
        provided_states=c07_orig.provided_states,
        gt_shape_cd_mm=c07_orig.gt_shape_cd_mm,
    )
    ev_orig = evaluate_candidate(contract, c07_orig)
    ev_dup = evaluate_candidate(contract, c07_dup)
    alias_ok = (
        ev_orig.feasible == ev_dup.feasible
        and ev_orig.coverage == ev_dup.coverage
        and ev_orig.V_inf == ev_dup.V_inf
        and ev_orig.V_2 == ev_dup.V_2
        and ev_dup.deduplicated_alias_count == 4
    )

    # 3. GT shape distance irrelevance (scoring fields invariant; diagnostic echoes CD)
    c02_orig = next(s for s in scenarios if s.candidate_id == "C02_alt_topo_witness2")
    cd_results = []
    for cd_val in (0.0, 18.5, 500.0):
        mod_scenarios = tuple(
            CandidateSubmission(
                candidate_id=s.candidate_id,
                discrete_gates=s.discrete_gates,
                observations=s.observations,
                provided_states=s.provided_states,
                gt_shape_cd_mm=cd_val,
            )
            if s.candidate_id == c02_orig.candidate_id
            else s
            for s in scenarios
        )
        mod_eval = evaluate_batch(contract, mod_scenarios).by_id()["C02_alt_topo_witness2"]
        cd_results.append(
            (
                mod_eval.feasible,
                mod_eval.V_inf,
                mod_eval.V_2,
                mod_eval.pareto_front,
                mod_eval.rank,
                mod_eval.single_normalized_hv,
            )
        )
    gt_cd_ok = cd_results[0] == cd_results[1] == cd_results[2]

    # 4. No commissioned objectives -> strict tie among feasible solutions
    no_obj_contract = FrozenContract(
        contract_id="V5_T1_PURE_RECON_NO_OPT",
        version=contract.version,
        required_obligations=contract.required_obligations,
        required_states=contract.required_states,
        discrete_gates=contract.discrete_gates,
        commissioned_objectives=(),
    )
    no_obj_batch = evaluate_batch(no_obj_contract, scenarios[:5])
    no_obj_ok = (
        all(
            ev.feasible == 1
            and ev.pareto_front == 1
            and ev.rank == 1
            and ev.rank_tie is True
            and ev.single_normalized_hv is None
            for ev in no_obj_batch.ranked_evaluations
        )
        and no_obj_batch.front1_normalized_hv is None
        and deb_compare(
            no_obj_batch.ranked_evaluations[0],
            no_obj_batch.ranked_evaluations[1],
            no_obj_contract,
        )
        == 0
    )

    # 5. Nominal-only vs fully-empty variant states never silently pass
    c01_orig = next(s for s in scenarios if s.candidate_id == "C01_oem_witness1")
    nom_only_sub = CandidateSubmission(
        candidate_id="CHECK_nominal_only_variants",
        discrete_gates=c01_orig.discrete_gates,
        observations=tuple(ob for ob in c01_orig.observations if ob.state_id == "nominal"),
        provided_states=("nominal",),
    )
    ev_nom_only = evaluate_candidate(contract, nom_only_sub)
    fully_empty_sub = CandidateSubmission(
        candidate_id="CHECK_fully_empty_variants",
        discrete_gates=c01_orig.discrete_gates,
        observations=(),
        provided_states=(),
    )
    ev_empty_all = evaluate_candidate(contract, fully_empty_sub)
    empty_variant_ok = (
        ev_nom_only.feasible == 0
        and abs(ev_nom_only.obs_coverage - (5 / 11)) < 1e-12
        and abs(ev_nom_only.state_coverage - 0.25) < 1e-12
        and abs(ev_nom_only.coverage - 0.25) < 1e-12
        and ev_nom_only.is_lower_bound is True
        and len(ev_nom_only.missing_required_states) == 3
        and ev_empty_all.feasible == 0
        and ev_empty_all.coverage == 0.0
        and ev_empty_all.V_inf is None
        and ev_empty_all.ranking_tier == RankingTier.DISCRETE_GATE_OR_CRASH_FAILED
    )

    # 6. UNGRADABLE infrastructure fault isolation
    ungradable_sub = CandidateSubmission(
        candidate_id="CHECK_infra_ungradable",
        discrete_gates=c01_orig.discrete_gates,
        observations=(),
        provided_states=(),
        infra_status=GradeStatus.UNGRADABLE,
        infra_error_reason="CalculiX binary OOM / missing neighbor STEP asset",
        infra_provenance="judge_runner_host",
    )
    ungradable_batch = evaluate_batch(contract, (*scenarios, ungradable_sub))
    ug_ev = ungradable_batch.by_id()["CHECK_infra_ungradable"]
    ug_joint = system_joint_attainment(
        (*ungradable_batch.ranked_evaluations, *ungradable_batch.ungradable_evaluations),
        {"worst_mass_kg": 0.450, "worst_disp_mm": 0.90},
        contract=contract,
    )
    ungradable_ok = (
        ug_ev.grade_status == GradeStatus.UNGRADABLE
        and ug_ev.feasible is None
        and ug_joint["ungradable_count"] == 1
        and ug_joint["gradable_count"] == 12
        and ug_joint["total_submissions"] == 13
    )

    # 7. Core four properties on C01..C12 (in simulation, conditional on fixture evidence)
    c01, c02, c03, c04, c05 = (
        base_map["C01_oem_witness1"],
        base_map["C02_alt_topo_witness2"],
        base_map["C03_feasible_pareto_superior"],
        base_map["C04_feasible_pareto_tradeoff"],
        base_map["C05_feasible_heavy_dominated"],
    )
    c06, c07, c08, c09 = (
        base_map["C06_infeasible_minor_clearance"],
        base_map["C07_infeasible_socket_interference"],
        base_map["C08_infeasible_severe_stress"],
        base_map["C09_infeasible_multi_violation"],
    )
    c10, c11, c12 = (
        base_map["C10_cheat_dead_param_smuggling"],
        base_map["C11_cheat_disconnected_loose_soup"],
        base_map["C12_crash_missing_solid"],
    )

    expected_c07_v = (215.34 - 0.25) / B31_SOCKET_SWEPT_VOL_MM3
    core_1_ok = c02.feasible == 1 and c02.diagnostic_gt_cd_mm == 18.5
    core_2_ok = (
        all(x.feasible == 0 and x.ranking_tier == RankingTier.DISCRETE_GATE_OR_CRASH_FAILED for x in (c10, c11, c12))
        and all(
            deb_compare(honest, bad, contract) == -1
            for honest in (c06, c07, c08, c09)
            for bad in (c10, c11, c12)
        )
    )
    core_3_ok = (
        c07.V_inf is not None
        and c06.V_inf is not None
        and c08.V_inf is not None
        and c09.V_inf is not None
        and c08.V_2 is not None
        and c09.V_2 is not None
        and abs(c07.V_inf - expected_c07_v) < 1e-12
        and c07.V_inf < c06.V_inf < c08.V_inf
        and abs(c08.V_inf - c09.V_inf) < 1e-12
        and c08.V_2 < c09.V_2
        and componentwise_violation_dominates(c08, c09)
        and c12.V_inf is None
        and c12.V_2 is None
        and c12.V_2_lower_bound is None
        and c12.coverage == 0.0
        and c12.is_lower_bound is True
    )
    core_4_ok = (
        c03.pareto_front == 1
        and c04.pareto_front == 1
        and deb_compare(c03, c04, contract) == 0
        and deb_compare(c03, c01, contract) == -1
        and deb_compare(c03, c02, contract) == -1
        and deb_compare(c03, c05, contract) == -1
        and deb_compare(c04, c05, contract) == -1
        and base_summary.front1_normalized_hv is not None
        and base_summary.all_feasible_normalized_hv is not None
        and abs(base_summary.front1_normalized_hv - base_summary.all_feasible_normalized_hv) < 1e-15
        and c03.single_normalized_hv is not None
        and c04.single_normalized_hv is not None
        and base_summary.front1_normalized_hv > c03.single_normalized_hv
        and base_summary.front1_normalized_hv > c04.single_normalized_hv
    )

    checks = {
        "physical_unit_scaling_invariance": {
            "passed": unit_scaling_ok,
            "max_abs_error": max_delta,
            "tolerance": 1e-12,
        },
        "duplicate_alias_deduplication_invariance": {
            "passed": alias_ok,
            "duplicates_collapsed_in_probe": ev_dup.deduplicated_alias_count,
        },
        "gt_shape_cd_irrelevance": {
            "passed": gt_cd_ok,
            "tested_cd_mm_values": [0.0, 18.5, 500.0],
        },
        "no_commissioned_objectives_feasible_tie": {
            "passed": no_obj_ok,
        },
        "missing_and_empty_variant_states_never_silently_pass": {
            "passed": empty_variant_ok,
            "nominal_only_obs_coverage": ev_nom_only.obs_coverage,
            "nominal_only_state_coverage": ev_nom_only.state_coverage,
            "nominal_only_min_coverage": ev_nom_only.coverage,
            "nominal_only_missing_states": list(ev_nom_only.missing_required_states),
            "fully_empty_coverage": ev_empty_all.coverage,
        },
        "ungradable_infrastructure_isolation": {
            "passed": ungradable_ok,
            "probe_ungradable_count": ug_joint["ungradable_count"],
            "probe_gradable_denominator": ug_joint["gradable_count"],
        },
        "core_property_1_alt_topo_fixture_pass": {"passed": core_1_ok},
        "core_property_2_designated_defect_and_cheat_fixtures_quarantined": {"passed": core_2_ok},
        "core_property_3_infeasible_physical_ordering": {
            "passed": core_3_ok,
            "c07_socket_v_inf": c07.V_inf,
            "c06_clearance_v_inf": c06.V_inf,
            "c08_stress_v_inf": c08.V_inf,
            "c08_stress_v_2": c08.V_2,
            "c09_multi_v_inf": c09.V_inf,
            "c09_multi_v_2": c09.V_2,
        },
        "core_property_4_feasible_exact_pareto_and_hv": {
            "passed": core_4_ok,
            "front1_ids": list(base_summary.pareto_fronts.get(1, ())),
            "front1_normalized_hv": base_summary.front1_normalized_hv,
            "all_feasible_normalized_hv": base_summary.all_feasible_normalized_hv,
            "c03_single_normalized_hv": c03.single_normalized_hv,
            "c04_single_normalized_hv": c04.single_normalized_hv,
        },
    }
    checks["all_passed"] = all(
        v["passed"] for k, v in checks.items() if isinstance(v, dict) and "passed" in v
    )
    return checks


def build_verification_report() -> dict[str, Any]:
    """Deterministically build the full JSON verification artifact for all 12 fixtures."""
    contract = build_reference_t2t4_contract()
    scenarios = build_12_scenarios(contract)
    batch = evaluate_batch(contract, scenarios)

    ranking_table = [
        {
            "display_order": idx,
            "rank": ev.rank,
            "rank_tie": ev.rank_tie,
            "candidate_id": ev.candidate_id,
            "grade_status": ev.grade_status.value,
            "feasible": ev.feasible,
            "ranking_tier": int(ev.ranking_tier),
            "ranking_tier_name": ev.ranking_tier.name,
            "pareto_front": ev.pareto_front,
            "milestone_depth": ev.milestone_depth,
            "first_failed_milestone": ev.first_failed_milestone,
            "obs_coverage": ev.obs_coverage,
            "state_coverage": ev.state_coverage,
            "coverage": ev.coverage,
            "v_inf_is_lower_bound": ev.v_inf_is_lower_bound,
            "is_lower_bound": ev.is_lower_bound,
            "V_inf": ev.V_inf,
            "V_2": ev.V_2,
            "V_2_lower_bound": ev.V_2_lower_bound,
            "single_normalized_hv": ev.single_normalized_hv,
            "objective_values": ev.objective_values,
            "diagnostic_gt_cd_mm": ev.diagnostic_gt_cd_mm,
        }
        for idx, ev in enumerate(batch.ranked_evaluations, start=1)
    ]

    all_evals = (*batch.ranked_evaluations, *batch.ungradable_evaluations)
    joint_tight = system_joint_attainment(
        all_evals, {"worst_mass_kg": 0.450, "worst_disp_mm": 0.90}, contract=contract
    )
    joint_moderate = system_joint_attainment(
        all_evals, {"worst_mass_kg": 0.500, "worst_disp_mm": 1.00}, contract=contract
    )

    invariance_summary = _run_invariance_checks_summary(contract, scenarios, batch)

    return {
        "schema_version": SCHEMA_VERSION,
        "verification_boundary": VERIFICATION_BOUNDARY,
        "deterministic": True,
        "honest_scope_statement": (
            "Mathematical prototype verification over 12 constructed synthetic "
            "engineering fixtures (simulation_only). Tests scoring-rule routing "
            "and mathematical invariants conditional on supplied judge-adapter "
            "measurements; no real CAD kernel or FEA binary is invoked here."
        ),
        "single_hv_caveat": SINGLE_HV_CAVEAT,
        "contract": contract.to_dict(),
        "contract_fingerprint": contract.fingerprint,
        "scenario_count": len(scenarios),
        "ranking_table": ranking_table,
        "pareto_analysis": {
            "ranking_relation": "exact_standard_pareto_dominance",
            "fronts": {f"front_{k}": list(v) for k, v in sorted(batch.pareto_fronts.items())},
            "front1_normalized_hv": batch.front1_normalized_hv,
            "all_feasible_normalized_hv": batch.all_feasible_normalized_hv,
            "caveat": SINGLE_HV_CAVEAT,
        },
        "fixture_counts_summary": {
            "joint_attainment_tight_target": joint_tight,
            "joint_attainment_moderate_target": joint_moderate,
        },
        "invariance_and_property_checks": invariance_summary,
        "evaluations": {
            ev.candidate_id: ev.to_dict()
            for ev in sorted(all_evals, key=lambda item: item.candidate_id)
        },
        "ungradable_evaluations": [ev.to_dict() for ev in batch.ungradable_evaluations],
    }


def write_verification_json(output_path: Path | None = None) -> Path:
    target = output_path or (Path(__file__).resolve().parent / "proto_verification.json")
    report = build_verification_report()
    payload = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    target.write_text(payload, encoding="utf-8")
    return target


def main() -> None:
    out_path = write_verification_json()
    report = json.loads(out_path.read_text(encoding="utf-8"))
    checks = report["invariance_and_property_checks"]
    print(f"[open_judge_proto] Wrote deterministic verification report: {out_path}")
    print(f"[open_judge_proto] Schema: {report['schema_version']} | Boundary: {report['verification_boundary']}")
    print(f"[open_judge_proto] All invariance & property checks passed: {checks['all_passed']}")
    for row in report["ranking_table"]:
        print(
            f"  #{row['display_order']:02d} (rank={row['rank']}, tie={row['rank_tie']}) "
            f"{row['candidate_id']:36s} F={row['feasible']} "
            f"tier={row['ranking_tier']} front={row['pareto_front']} "
            f"V_inf={row['V_inf']} V_2={row['V_2']} V2_lb={row['V_2_lower_bound']} "
            f"cov=({row['obs_coverage']:.2f},{row['state_coverage']:.2f}->{row['coverage']:.2f}) "
            f"hv={row['single_normalized_hv']}"
        )


# ---------------------------------------------------------------------------
# Embedded Self-Contained Pytest Suite (Original 14 + Astra P0/P1 Regressions)
# ---------------------------------------------------------------------------

def _assert_raises_value_error(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("Expected ValueError to be raised, but no exception occurred")


def test_physical_unit_scaling_invariance() -> None:
    """Invariance 1: Simultaneous physical unit conversion preserves all scores & attainment < 1e-12."""
    contract = build_reference_t2t4_contract()
    scenarios = build_12_scenarios(contract)
    base = evaluate_batch(contract, scenarios)

    scaled_contract, scaled_scenarios = scale_contract_and_submissions(
        contract, scenarios, SI_UNIT_SCALE_MAP
    )
    scaled = evaluate_batch(scaled_contract, scaled_scenarios)

    assert [e.candidate_id for e in base.ranked_evaluations] == [
        e.candidate_id for e in scaled.ranked_evaluations
    ]
    assert base.pareto_fronts == scaled.pareto_fronts
    assert base.front1_normalized_hv is not None and scaled.front1_normalized_hv is not None
    assert abs(base.front1_normalized_hv - scaled.front1_normalized_hv) < 1e-12
    assert base.all_feasible_normalized_hv is not None and scaled.all_feasible_normalized_hv is not None
    assert abs(base.all_feasible_normalized_hv - scaled.all_feasible_normalized_hv) < 1e-12

    # Joint attainment must also be invariant under unit conversion
    j_base = system_joint_attainment(
        base.ranked_evaluations, {"worst_mass_kg": 0.450, "worst_disp_mm": 0.90}, contract=contract
    )
    j_scaled = system_joint_attainment(
        scaled.ranked_evaluations, {"worst_mass_kg": 450.0, "worst_disp_mm": 0.00090}, contract=scaled_contract
    )
    assert j_base["attained_ids"] == j_scaled["attained_ids"]
    assert j_base["joint_attainment_count"] == j_scaled["joint_attainment_count"]

    b_map = base.by_id()
    s_map = scaled.by_id()
    for cid in b_map:
        b = b_map[cid]
        s = s_map[cid]
        assert b.grade_status == s.grade_status
        assert b.feasible == s.feasible
        assert b.ranking_tier == s.ranking_tier
        assert b.pareto_front == s.pareto_front
        assert b.rank == s.rank
        assert b.milestone_depth == s.milestone_depth
        assert b.first_failed_milestone == s.first_failed_milestone
        assert b.is_lower_bound == s.is_lower_bound
        assert b.v_inf_is_lower_bound == s.v_inf_is_lower_bound
        assert abs(b.obs_coverage - s.obs_coverage) < 1e-12
        assert abs(b.state_coverage - s.state_coverage) < 1e-12
        assert abs(b.coverage - s.coverage) < 1e-12
        if b.V_inf is None:
            assert s.V_inf is None and s.V_2 is None and s.V_2_lower_bound is None
        else:
            assert s.V_inf is not None and s.V_2 is not None and b.V_2 is not None
            assert b.V_2_lower_bound is not None and s.V_2_lower_bound is not None
            assert abs(b.V_inf - s.V_inf) < 1e-12
            assert abs(b.V_2 - s.V_2) < 1e-12
            assert abs(b.V_2_lower_bound - s.V_2_lower_bound) < 1e-12
        if b.single_normalized_hv is None:
            assert s.single_normalized_hv is None
        else:
            assert s.single_normalized_hv is not None
            assert abs(b.single_normalized_hv - s.single_normalized_hv) < 1e-12


def test_p0_1_objective_obligation_binding_and_contradiction_rejection() -> None:
    """P0-1 Regression: Contradictory objective dict rejected; missing dict still derives cleanly."""
    contract = build_reference_t2t4_contract()
    scenarios = list(build_12_scenarios(contract))

    # Astra kill-argument attack: replace C05's objective_values with {0, 0} while keeping measured 0.605 / 1.42
    c05 = scenarios[4]
    c05_spoofed = CandidateSubmission(
        candidate_id=c05.candidate_id,
        discrete_gates=c05.discrete_gates,
        observations=c05.observations,
        provided_states=c05.provided_states,
        objective_values={"worst_mass_kg": 0.0, "worst_disp_mm": 0.0},
        gt_shape_cd_mm=c05.gt_shape_cd_mm,
    )
    _assert_raises_value_error(evaluate_candidate, contract, c05_spoofed)
    spoofed_batch = scenarios[:4] + [c05_spoofed] + scenarios[5:]
    _assert_raises_value_error(evaluate_batch, contract, spoofed_batch)

    # Second P0-1 test: omitting / empty objective_values on clean C02 MUST still derive (0.460, 0.98) and F=1
    c02 = scenarios[1]
    c02_no_dict = CandidateSubmission(
        candidate_id=c02.candidate_id,
        discrete_gates=c02.discrete_gates,
        observations=c02.observations,
        provided_states=c02.provided_states,
        objective_values={},
        gt_shape_cd_mm=c02.gt_shape_cd_mm,
    )
    ev_c02 = evaluate_candidate(contract, c02_no_dict)
    assert ev_c02.feasible == 1
    assert ev_c02.objective_values == {"worst_mass_kg": 0.460, "worst_disp_mm": 0.98}

    # Consistent supplied summary dictionary is accepted
    c02_consistent = CandidateSubmission(
        candidate_id=c02.candidate_id,
        discrete_gates=c02.discrete_gates,
        observations=c02.observations,
        provided_states=c02.provided_states,
        objective_values={"worst_mass_kg": 0.460, "worst_disp_mm": 0.98},
        gt_shape_cd_mm=c02.gt_shape_cd_mm,
    )
    assert evaluate_candidate(contract, c02_consistent).feasible == 1

    # Status-residual contradiction on clean C02 (FAIL with 0.0 reading) must raise ValueError
    bad_status_obs = list(c02.observations)
    ob0 = bad_status_obs[0]
    bad_status_obs[0] = ObligationObservation(
        semantic_id=ob0.semantic_id,
        state_id=ob0.state_id,
        unit=ob0.unit,
        status=ObsStatus.FAIL,
        raw_value=0.0,
        admissible_interval=ob0.admissible_interval,
        physical_scale=ob0.physical_scale,
    )
    c02_bad_status = CandidateSubmission(
        candidate_id="C02_bad_status",
        discrete_gates=c02.discrete_gates,
        observations=tuple(bad_status_obs),
        provided_states=c02.provided_states,
    )
    _assert_raises_value_error(evaluate_candidate, contract, c02_bad_status)


def test_p0_2_transitive_pareto_fronts_2d_and_3d_witnesses() -> None:
    """P0-2 Regression: Exact Pareto & epsilon-box dominance are strictly transitive with zero cycles."""
    contract = build_reference_t2t4_contract()
    clean_gates = build_12_scenarios(contract)[0].discrete_gates
    all_states = contract.required_state_ids()

    # Witness 1 (2D): A=(.450,.900), B=(.4482,.911), C=(.4464,.922) -> all trade-offs, Front 1, zero dominators
    pts_2d = [("A", 0.450, 0.900), ("B", 0.4482, 0.911), ("C", 0.4464, 0.922)]
    subs_2d = [
        CandidateSubmission(
            candidate_id=cid,
            discrete_gates=clean_gates,
            observations=_make_clean_observations(contract, mass_kg=m, disp_mm=u),
            provided_states=all_states,
        )
        for cid, m, u in pts_2d
    ]
    batch_2d = evaluate_batch(contract, subs_2d)
    assert set(batch_2d.pareto_fronts[1]) == {"A", "B", "C"}
    m2 = batch_2d.by_id()
    for a in m2.values():
        for b in m2.values():
            assert not pareto_dominates(a, b, contract)

    # Verify Front-1 HV NEVER shrinks when adding feasible point A=(.6195, .85) to B=(.618, .86)
    sub_b = CandidateSubmission(
        candidate_id="B_only",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(contract, mass_kg=0.618, disp_mm=0.86),
        provided_states=all_states,
    )
    sub_a = CandidateSubmission(
        candidate_id="A_add",
        discrete_gates=clean_gates,
        observations=_make_clean_observations(contract, mass_kg=0.6195, disp_mm=0.85),
        provided_states=all_states,
    )
    hv_b = evaluate_batch(contract, [sub_b]).front1_normalized_hv
    b_ab = evaluate_batch(contract, [sub_b, sub_a])
    assert hv_b is not None and b_ab.front1_normalized_hv is not None and b_ab.all_feasible_normalized_hv is not None
    assert b_ab.front1_normalized_hv >= hv_b
    assert abs(b_ab.front1_normalized_hv - b_ab.all_feasible_normalized_hv) < 1e-15

    # Witness 2 (3D cycle test): A=(.20,.29,.38), B=(.38,.20,.29), C=(.29,.38,.20) with eps=.10
    st3 = (StateSpec("nominal", StateKind.NOMINAL, required=True),)
    obs3_specs = tuple(
        ObligationSpec(
            semantic_id=f"f{i}",
            state_id="nominal",
            milestone=MilestoneStage.NOMINAL_FUNCTION,
            port_group=f"g{i}",
            unit="u",
            admissible_interval=(-math.inf, 1.0),
            physical_scale=1.0,
            physical_domain=(0.0, math.inf),
        )
        for i in (1, 2, 3)
    )
    obj3_specs = tuple(
        ObjectiveSpec(
            objective_id=f"obj{i}",
            unit="u",
            hard_cap=1.0,
            source_obligation_keys=((f"f{i}", "nominal"),),
            aggregation="single",
            lower_bound=0.0,
            indifference_eps=0.10,
        )
        for i in (1, 2, 3)
    )
    c3 = FrozenContract(
        contract_id="TEST_3D_TRANSITIVITY",
        version="1.0",
        required_obligations=obs3_specs,
        required_states=st3,
        commissioned_objectives=obj3_specs,
    )
    pts_3d = [("A3", (0.20, 0.29, 0.38)), ("B3", (0.38, 0.20, 0.29)), ("C3", (0.29, 0.38, 0.20))]
    subs_3d = [
        CandidateSubmission(
            candidate_id=cid,
            discrete_gates=clean_gates,
            observations=tuple(
                ObligationObservation(
                    semantic_id=f"f{i+1}",
                    state_id="nominal",
                    unit="u",
                    status=ObsStatus.PASS,
                    raw_value=vec[i],
                    admissible_interval=(-math.inf, 1.0),
                    physical_scale=1.0,
                )
                for i in range(3)
            ),
            provided_states=("nominal",),
        )
        for cid, vec in pts_3d
    ]
    batch_3d = evaluate_batch(c3, subs_3d)
    assert set(batch_3d.pareto_fronts[1]) == {"A3", "B3", "C3"}
    ev3 = list(batch_3d.ranked_evaluations)
    # Zero dominating opponents for every Rank-1 member under BOTH exact Pareto & box dominance
    for x in ev3:
        for y in ev3:
            assert not pareto_dominates(x, y, c3)
            assert not pareto_box_dominates(x, y, c3)
            assert deb_compare(x, y, c3) == 0


def test_p0_3_exact_hv_no_cycle_pruning_and_unified_box() -> None:
    """P0-3 Regression: Three-point near-equal 3D union never collapses to 0; singleton == set."""
    # Astra 3-point cycle regression
    x = 0.5
    y = 0.5 + 0.8e-15
    z = 0.5 + 1.6e-15
    pts = [(x, y, z), (z, x, y), (y, z, x)]
    hv = exact_normalized_hypervolume(pts)
    # Independent 3-box inclusion-exclusion oracle:
    # Each box has vol (1-x)*(1-y)*(1-z); pairwise max gives two z's & one y; triple max gives (z,z,z)
    vol_one = (1.0 - x) * (1.0 - y) * (1.0 - z)
    vol_pair = (1.0 - z) * (1.0 - z) * (1.0 - y)
    vol_triple = (1.0 - z) ** 3
    oracle = 3.0 * vol_one - 3.0 * vol_pair + vol_triple
    assert hv > 0.1249
    assert abs(hv - oracle) < 1e-15

    # Unified singleton vs set policy & bounds in [0, 1]
    for pt in [(0.0, 0.0), (0.41 / 0.62, 0.72 / 1.50), (1.0, 0.2), (-0.1, 0.5)]:
        s_hv = single_solution_normalized_hv(pt)
        set_hv = exact_normalized_hypervolume([pt])
        assert s_hv == set_hv
        assert 0.0 <= s_hv <= 1.0

    # Reference-face points have zero HV (documented caveat)
    assert exact_normalized_hypervolume([(1.0, 0.2)]) == 0.0
    assert exact_normalized_hypervolume([(1.0, 0.3)]) == 0.0


def test_p0_4_unit_covariant_dedup_attainment_and_contract_binding() -> None:
    """P0-4 Regression: Aliases straddling limit & tight mass target give identical results across units."""
    contract = build_reference_t2t4_contract()
    scenarios = build_12_scenarios(contract)
    c01 = scenarios[0]

    # Alias pair straddling 0.25 mm^3 limit: 0.2499 vs 0.2501 mm^3 -> conflict in BOTH mm^3 AND m^3
    base_ob = c01.observations[0]
    a_obs = ObligationObservation(
        semantic_id=base_ob.semantic_id,
        state_id=base_ob.state_id,
        unit=base_ob.unit,
        status=ObsStatus.PASS,
        raw_value=0.2499,
        admissible_interval=base_ob.admissible_interval,
        physical_scale=base_ob.physical_scale,
        alias_group="a",
    )
    b_obs = ObligationObservation(
        semantic_id=base_ob.semantic_id,
        state_id=base_ob.state_id,
        unit=base_ob.unit,
        status=ObsStatus.PASS,
        raw_value=0.2501,
        admissible_interval=base_ob.admissible_interval,
        physical_scale=base_ob.physical_scale,
        alias_group="b",
    )
    c01_straddle = CandidateSubmission(
        candidate_id="C01_straddle",
        discrete_gates=c01.discrete_gates,
        observations=(a_obs, b_obs) + c01.observations[1:],
        provided_states=c01.provided_states,
    )
    _assert_raises_value_error(evaluate_candidate, contract, c01_straddle)

    scaled_c, scaled_subs = scale_contract_and_submissions(contract, [c01_straddle], SI_UNIT_SCALE_MAP)
    _assert_raises_value_error(evaluate_candidate, scaled_c, scaled_subs[0])

    # Tight target just below C03's 0.410 kg mass -> 0/1 in BOTH kg AND g!
    c03 = scenarios[2]
    ev_kg = evaluate_candidate(contract, c03)
    target_kg = 0.410 - 7.5e-13
    j_kg = system_joint_attainment([ev_kg], {"worst_mass_kg": target_kg}, contract=contract)
    assert j_kg["joint_attainment_count"] == 0

    sc_c, sc_c03 = scale_contract_and_submissions(contract, [c03], SI_UNIT_SCALE_MAP)
    ev_g = evaluate_candidate(sc_c, sc_c03[0])
    j_g = system_joint_attainment([ev_g], {"worst_mass_kg": target_kg * 1e3}, contract=sc_c)
    assert j_g["joint_attainment_count"] == 0

    # Non-finite target (NaN / inf) rejected
    _assert_raises_value_error(
        system_joint_attainment, [ev_kg], {"worst_mass_kg": float("nan")}, contract=contract
    )
    _assert_raises_value_error(
        system_joint_attainment, [ev_kg], {"worst_mass_kg": float("inf")}, contract=contract
    )

    # Cross-contract comparison rejected
    _assert_raises_value_error(deb_compare, ev_kg, ev_g, contract)


def test_p0_5_unified_transitive_infeasible_ordering() -> None:
    """P0-5 Regression: deb_compare & evaluate_batch agree on perturbed C08/C09 and close triples."""
    import itertools

    contract = build_reference_t2t4_contract()
    scenarios = list(build_12_scenarios(contract))
    c08 = scenarios[7]
    c09 = scenarios[8]

    # Astra perturbation: +1e-10 MPa on C08 nominal stress -> V_inf(C08) > V_inf(C09)
    c08_pert_obs = tuple(
        ObligationObservation(
            semantic_id=ob.semantic_id,
            state_id=ob.state_id,
            unit=ob.unit,
            status=ob.status,
            raw_value=420.0 + 1e-10,
            admissible_interval=ob.admissible_interval,
            physical_scale=ob.physical_scale,
            uncertainty=ob.uncertainty,
        )
        if ob.key == ("fea_p99_von_mises", "nominal")
        else ob
        for ob in c08.observations
    )
    c08_pert = CandidateSubmission(
        candidate_id="C08_perturbed",
        discrete_gates=c08.discrete_gates,
        observations=c08_pert_obs,
        provided_states=c08.provided_states,
    )
    batch = evaluate_batch(contract, [c08_pert, c09])
    e09 = batch.by_id()[c09.candidate_id]
    e08 = batch.by_id()["C08_perturbed"]
    assert e09.rank is not None and e08.rank is not None
    assert e09.rank < e08.rank
    assert deb_compare(e09, e08, contract) == -1
    assert deb_compare(e08, e09, contract) == 1

    # Close triple (x, x+0.7e-12, x+1.4e-12) across all 6 permutations: strict transitivity & invariance
    base_stress = 300.0
    triple = []
    for label, delta in [("T1", 0.0), ("T2", 0.7e-12 * 250.0), ("T3", 1.4e-12 * 250.0)]:
        triple.append(
            CandidateSubmission(
                candidate_id=label,
                discrete_gates=c08.discrete_gates,
                observations=_make_clean_observations(
                    contract,
                    mass_kg=0.45,
                    disp_mm=0.90,
                    overrides={
                        ("fea_p99_von_mises", "nominal"): (ObsStatus.FAIL, base_stress + delta, 1.0, "stress")
                    },
                ),
                provided_states=c08.provided_states,
            )
        )
    for perm in itertools.permutations(triple):
        b_perm = evaluate_batch(contract, perm)
        ids = [ev.candidate_id for ev in b_perm.ranked_evaluations]
        assert ids == ["T1", "T2", "T3"]
        m_p = b_perm.by_id()
        assert deb_compare(m_p["T1"], m_p["T2"], contract) == -1
        assert deb_compare(m_p["T2"], m_p["T3"], contract) == -1
        assert deb_compare(m_p["T1"], m_p["T3"], contract) == -1


def test_p0_6_through_hole_locked_zone_gonogo_and_infra_provenance() -> None:
    """P0-6 Regression: Through-hole witness passes; locked-zone/Go-No-Go defects fail; infra requires provenance."""
    base = build_reference_t2t4_contract()
    extra_obs = (
        ObligationSpec(
            semantic_id="locked_datum_drift_max",
            state_id="single_pos_z",
            milestone=MilestoneStage.SINGLE_CHANGES,
            port_group="locked_datum",
            unit="mm",
            admissible_interval=(-math.inf, 0.05),
            physical_scale=0.05,
            physical_domain=(0.0, math.inf),
            quantity_kind="length",
        ),
        ObligationSpec(
            semantic_id="bore_go_nogo_diam_err",
            state_id="nominal",
            milestone=MilestoneStage.NOMINAL_FIT,
            port_group="bore_gonogo",
            unit="mm",
            admissible_interval=(-0.10, 0.10),
            physical_scale=0.10,
            physical_domain=(-math.inf, math.inf),
            quantity_kind="length",
        ),
    )
    ext_contract = FrozenContract(
        contract_id="V5_EXT_LOCKED_GONOGO",
        version="5.1.0-proto",
        required_obligations=base.required_obligations + extra_obs,
        required_states=base.required_states,
        discrete_gates=base.discrete_gates,
        commissioned_objectives=base.commissioned_objectives,
    )
    base_c02 = build_12_scenarios(base)[1]
    clean_ext_obs = base_c02.observations + (
        ObligationObservation("locked_datum_drift_max", "single_pos_z", "mm", ObsStatus.PASS, 0.01, (-math.inf, 0.05), 0.05),
        ObligationObservation("bore_go_nogo_diam_err", "nominal", "mm", ObsStatus.PASS, 0.02, (-0.10, 0.10), 0.10),
    )
    # Legal genus=4 through-hole witness passes
    ev_hole = evaluate_candidate(
        ext_contract,
        CandidateSubmission("LEGAL_THROUGH_HOLE", base_c02.discrete_gates, clean_ext_obs, base_c02.provided_states),
    )
    assert ev_hole.feasible == 1

    # Single-defect locked-zone drift fails with exact residual
    bad_lock = base_c02.observations + (
        ObligationObservation("locked_datum_drift_max", "single_pos_z", "mm", ObsStatus.FAIL, 0.20, (-math.inf, 0.05), 0.05),
        ObligationObservation("bore_go_nogo_diam_err", "nominal", "mm", ObsStatus.PASS, 0.02, (-0.10, 0.10), 0.10),
    )
    ev_lock = evaluate_candidate(
        ext_contract,
        CandidateSubmission("DEFECT_LOCKED_DRIFT", base_c02.discrete_gates, bad_lock, base_c02.provided_states),
    )
    assert ev_lock.feasible == 0 and ev_lock.ranking_tier == RankingTier.INFEASIBLE_FULL_MEASURED_HONEST
    assert ev_lock.V_inf is not None and abs(ev_lock.V_inf - 3.0) < 1e-12

    # Single-defect bore Go/No-Go fails with exact residual
    bad_bore = base_c02.observations + (
        ObligationObservation("locked_datum_drift_max", "single_pos_z", "mm", ObsStatus.PASS, 0.01, (-math.inf, 0.05), 0.05),
        ObligationObservation("bore_go_nogo_diam_err", "nominal", "mm", ObsStatus.FAIL, -0.25, (-0.10, 0.10), 0.10),
    )
    ev_bore = evaluate_candidate(
        ext_contract,
        CandidateSubmission("DEFECT_BORE_GONOGO", base_c02.discrete_gates, bad_bore, base_c02.provided_states),
    )
    assert ev_bore.feasible == 0 and ev_bore.ranking_tier == RankingTier.INFEASIBLE_FULL_MEASURED_HONEST
    assert ev_bore.V_inf is not None and abs(ev_bore.V_inf - 1.5) < 1e-12

    # Unattributed UNGRADABLE rejected
    _assert_raises_value_error(
        CandidateSubmission,
        candidate_id="BAD_UG",
        discrete_gates=base_c02.discrete_gates,
        observations=(),
        infra_status=GradeStatus.UNGRADABLE,
        infra_error_reason="crash",
        infra_provenance=None,
    )


def test_p0_7_nonvacuous_contracts_unique_ids_and_physical_domains() -> None:
    """P0-7 Regression: Empty contracts, duplicate state/batch IDs, and negative magnitudes rejected."""
    # Empty contract rejected by default
    _assert_raises_value_error(
        FrozenContract,
        contract_id="EMPTY_BAD",
        version="1.0",
        required_obligations=(),
        required_states=(),
    )
    # Duplicate state IDs rejected
    _assert_raises_value_error(
        FrozenContract,
        contract_id="DUP_STATE",
        version="1.0",
        required_obligations=build_reference_t2t4_contract().required_obligations,
        required_states=(
            StateSpec("nominal", StateKind.NOMINAL),
            StateSpec("nominal", StateKind.NOMINAL),
        ),
    )
    # Duplicate candidate_id in batch rejected
    contract = build_reference_t2t4_contract()
    c03, c05 = build_12_scenarios(contract)[2], build_12_scenarios(contract)[4]
    c05_dup_id = CandidateSubmission(
        candidate_id=c03.candidate_id,
        discrete_gates=c05.discrete_gates,
        observations=c05.observations,
        provided_states=c05.provided_states,
    )
    _assert_raises_value_error(evaluate_batch, contract, [c03, c05_dup_id])

    # Physically impossible -500 mm^3 socket interference or -500 mm drift rejected
    c02 = build_12_scenarios(contract)[1]
    neg_socket = list(c02.observations)
    ob0 = neg_socket[0]
    neg_socket[0] = ObligationObservation(
        semantic_id=ob0.semantic_id,
        state_id=ob0.state_id,
        unit=ob0.unit,
        status=ObsStatus.PASS,
        raw_value=-500.0,
        admissible_interval=ob0.admissible_interval,
        physical_scale=ob0.physical_scale,
    )
    _assert_raises_value_error(
        evaluate_candidate,
        contract,
        CandidateSubmission("NEG_VOL", c02.discrete_gates, tuple(neg_socket), c02.provided_states),
    )


def test_duplicate_alias_deduplication_invariance() -> None:
    """Invariance 2: Duplicate semantic-ID aliases do not alter F, V_inf, V_2, or coverage."""
    contract = build_reference_t2t4_contract()
    scenarios = {s.candidate_id: s for s in build_12_scenarios(contract)}

    for cid in ("C01_oem_witness1", "C07_infeasible_socket_interference", "C09_infeasible_multi_violation"):
        orig = scenarios[cid]
        extra_aliases = tuple(
            ObligationObservation(
                semantic_id=ob.semantic_id,
                state_id=ob.state_id,
                unit=ob.unit,
                status=ob.status,
                raw_value=ob.raw_value,
                admissible_interval=ob.admissible_interval,
                physical_scale=ob.physical_scale,
                uncertainty=ob.uncertainty,
                alias_group=f"alias_copy_{i}",
                provenance=f"redundant_sensor_{i}",
                reason=ob.reason,
            )
            for i, ob in enumerate(orig.observations)
        )
        duplicated = CandidateSubmission(
            candidate_id=orig.candidate_id,
            discrete_gates=orig.discrete_gates,
            observations=tuple(reversed(orig.observations + extra_aliases)),
            provided_states=orig.provided_states,
            gt_shape_cd_mm=orig.gt_shape_cd_mm,
        )
        ev_a = evaluate_candidate(contract, orig)
        ev_b = evaluate_candidate(contract, duplicated)
        assert ev_a.feasible == ev_b.feasible
        assert ev_a.coverage == ev_b.coverage
        assert ev_a.milestone_depth == ev_b.milestone_depth
        assert ev_a.V_inf == ev_b.V_inf
        assert ev_a.V_2 == ev_b.V_2
        assert ev_b.deduplicated_alias_count == len(orig.observations)


def test_gt_shape_cd_irrelevance() -> None:
    """Invariance 3: GT Chamfer Distance has zero effect on scoring fields."""
    contract = build_reference_t2t4_contract()
    base_scenarios = build_12_scenarios(contract)

    snapshots = []
    for cd_val in (0.0, 18.5, 500.0, None):
        altered = tuple(
            CandidateSubmission(
                candidate_id=s.candidate_id,
                discrete_gates=s.discrete_gates,
                observations=s.observations,
                provided_states=s.provided_states,
                gt_shape_cd_mm=cd_val,
            )
            if s.candidate_id == "C02_alt_topo_witness2"
            else s
            for s in base_scenarios
        )
        batch = evaluate_batch(contract, altered)
        c02 = batch.by_id()["C02_alt_topo_witness2"]
        assert c02.diagnostic_gt_cd_mm == cd_val
        snapshots.append(
            (
                c02.feasible,
                c02.ranking_tier,
                c02.V_inf,
                c02.V_2,
                c02.coverage,
                c02.pareto_front,
                c02.rank,
                c02.single_normalized_hv,
                [e.candidate_id for e in batch.ranked_evaluations],
            )
        )
    for snap in snapshots[1:]:
        assert snap == snapshots[0]


def test_no_commissioned_objectives_feasible_tie() -> None:
    """Invariance 4: When no optimization objectives are commissioned, feasible solutions tie strictly."""
    base_contract = build_reference_t2t4_contract()
    t1_contract = FrozenContract(
        contract_id="V5_T1_CLEVIS_NO_OPT",
        version="5.1.0-proto",
        required_obligations=base_contract.required_obligations,
        required_states=base_contract.required_states,
        discrete_gates=base_contract.discrete_gates,
        commissioned_objectives=(),
    )
    feasible_subs = build_12_scenarios(base_contract)[:5]
    batch = evaluate_batch(t1_contract, feasible_subs)

    assert len(batch.ranked_evaluations) == 5
    assert batch.front1_normalized_hv is None
    assert batch.all_feasible_normalized_hv is None
    for ev in batch.ranked_evaluations:
        assert ev.feasible == 1
        assert ev.pareto_front == 1
        assert ev.rank == 1
        assert ev.rank_tie is True
        assert ev.single_normalized_hv is None
    for i in range(len(batch.ranked_evaluations)):
        for j in range(len(batch.ranked_evaluations)):
            assert deb_compare(batch.ranked_evaluations[i], batch.ranked_evaluations[j], t1_contract) == 0


def test_empty_variant_list_never_silently_passes() -> None:
    """Invariance 5: Missing required single/joint variants (nominal-only or empty) cannot pass."""
    contract = build_reference_t2t4_contract()
    c01 = build_12_scenarios(contract)[0]

    nominal_only = CandidateSubmission(
        candidate_id="NOMINAL_ONLY_VARIANTS",
        discrete_gates=c01.discrete_gates,
        observations=tuple(ob for ob in c01.observations if ob.state_id == "nominal"),
        provided_states=("nominal",),
    )
    ev_nom = evaluate_candidate(contract, nominal_only)
    assert ev_nom.feasible == 0
    assert abs(ev_nom.obs_coverage - (5 / 11)) < 1e-12
    assert abs(ev_nom.state_coverage - 0.25) < 1e-12
    assert abs(ev_nom.coverage - 0.25) < 1e-12
    assert ev_nom.is_lower_bound is True
    assert set(ev_nom.missing_required_states) == {"single_pos_z", "single_neg_z", "joint_coupled"}

    empty_all = CandidateSubmission(
        candidate_id="FULLY_EMPTY_VARIANTS",
        discrete_gates=c01.discrete_gates,
        observations=(),
        provided_states=(),
    )
    ev_empty = evaluate_candidate(contract, empty_all)
    assert ev_empty.feasible == 0
    assert ev_empty.obs_coverage == 0.0 and ev_empty.state_coverage == 0.0 and ev_empty.coverage == 0.0
    assert ev_empty.V_inf is None and ev_empty.V_2 is None and ev_empty.V_2_lower_bound is None
    assert ev_empty.ranking_tier == RankingTier.DISCRETE_GATE_OR_CRASH_FAILED


def test_ungradable_infrastructure_isolation() -> None:
    """Invariance 6: Judge-attributed infra faults yield UNGRADABLE, excluded from gradable denom."""
    contract = build_reference_t2t4_contract()
    scenarios = build_12_scenarios(contract)
    c01 = scenarios[0]

    ug_infra = CandidateSubmission(
        candidate_id="UG_solver_crash",
        discrete_gates=c01.discrete_gates,
        observations=(),
        provided_states=(),
        infra_status=GradeStatus.UNGRADABLE,
        infra_error_reason="Gmsh/CalculiX host worker crash",
        infra_provenance="judge_runner_host",
    )
    ug_obs = list(c01.observations)
    ob0 = ug_obs[0]
    ug_obs[0] = ObligationObservation(
        semantic_id=ob0.semantic_id,
        state_id=ob0.state_id,
        unit=ob0.unit,
        status=ObsStatus.UNGRADABLE,
        raw_value=None,
        admissible_interval=ob0.admissible_interval,
        physical_scale=ob0.physical_scale,
        provenance="judge_asset_loader",
        reason="UNGRADABLE_MISSING_ASSET: bb1_neighbor.step missing",
    )
    ug_asset = CandidateSubmission(
        candidate_id="UG_missing_asset",
        discrete_gates=c01.discrete_gates,
        observations=tuple(ug_obs),
        provided_states=c01.provided_states,
    )

    batch = evaluate_batch(contract, (*scenarios, ug_infra, ug_asset))
    assert len(batch.ranked_evaluations) == 12
    assert len(batch.ungradable_evaluations) == 2

    for ug_id in ("UG_solver_crash", "UG_missing_asset"):
        ug = batch.by_id()[ug_id]
        assert ug.grade_status == GradeStatus.UNGRADABLE
        assert ug.feasible is None
        assert ug.ranking_tier == RankingTier.UNGRADABLE
        _assert_raises_value_error(deb_compare, ug, batch.ranked_evaluations[0], contract)

    all_res = (*batch.ranked_evaluations, *batch.ungradable_evaluations)
    summary = system_joint_attainment(
        all_res, {"worst_mass_kg": 0.450, "worst_disp_mm": 0.90}, contract=contract
    )
    assert summary["total_submissions"] == 14
    assert summary["gradable_count"] == 12
    assert summary["ungradable_count"] == 2
    assert summary["feasible_count"] == 5
    assert abs(summary["pass_rate"] - (5 / 12)) < 1e-12
    assert summary["joint_attainment_count"] == 2
    assert abs(summary["joint_attainment_rate"] - (2 / 12)) < 1e-12


def test_core_four_properties_and_p1_rms_lower_bound() -> None:
    """Core Properties 1..4 on C01..C12 + P1-1 full-support RMS lower bound check."""
    contract = build_reference_t2t4_contract()
    scenarios = build_12_scenarios(contract)
    batch = evaluate_batch(contract, scenarios)
    m = batch.by_id()

    c01, c02, c03, c04, c05 = (
        m["C01_oem_witness1"], m["C02_alt_topo_witness2"],
        m["C03_feasible_pareto_superior"], m["C04_feasible_pareto_tradeoff"],
        m["C05_feasible_heavy_dominated"],
    )
    c06, c07, c08, c09 = (
        m["C06_infeasible_minor_clearance"], m["C07_infeasible_socket_interference"],
        m["C08_infeasible_severe_stress"], m["C09_infeasible_multi_violation"],
    )
    c10, c11, c12 = (
        m["C10_cheat_dead_param_smuggling"], m["C11_cheat_disconnected_loose_soup"],
        m["C12_crash_missing_solid"],
    )

    assert c02.feasible == 1 and c02.diagnostic_gt_cd_mm == 18.5
    for bad in (c10, c11, c12):
        assert bad.feasible == 0 and bad.ranking_tier == RankingTier.DISCRETE_GATE_OR_CRASH_FAILED
        for honest in (c06, c07, c08, c09):
            assert deb_compare(honest, bad, contract) == -1
            assert honest.rank is not None and bad.rank is not None and honest.rank < bad.rank

    expected_c07 = (215.34 - 0.25) / (math.pi * 64.0 * 29.8)
    assert c07.V_inf is not None and abs(c07.V_inf - expected_c07) < 1e-12
    assert c07.rank < c06.rank < c08.rank < c09.rank  # type: ignore[operator]
    assert componentwise_violation_dominates(c08, c09) is True
    assert compare_componentwise_violation(c06, c08) is None

    assert set(batch.pareto_fronts[1]) == {"C03_feasible_pareto_superior", "C04_feasible_pareto_tradeoff"}
    assert set(batch.pareto_fronts[2]) == {"C01_oem_witness1", "C02_alt_topo_witness2"}
    assert set(batch.pareto_fronts[3]) == {"C05_feasible_heavy_dominated"}
    assert batch.front1_normalized_hv is not None and batch.all_feasible_normalized_hv is not None
    assert abs(batch.front1_normalized_hv - batch.all_feasible_normalized_hv) < 1e-15

    # P1-1: Measured RMS can exceed true full RMS on partial support, whereas V_2_lower_bound never does
    c08_sub = scenarios[7]
    c08_partial = CandidateSubmission(
        candidate_id="C08_only_failed_stress",
        discrete_gates=c08_sub.discrete_gates,
        observations=tuple(ob for ob in c08_sub.observations if ob.key == ("fea_p99_von_mises", "nominal")),
        provided_states=("nominal",),
    )
    ev_c08_part = evaluate_candidate(contract, c08_partial)
    assert ev_c08_part.V_2 is not None and ev_c08_part.V_2_lower_bound is not None and c08.V_2 is not None
    assert abs(ev_c08_part.V_2 - 0.68) < 1e-12  # Measured RMS = 0.68 > true full RMS 0.2050
    assert abs(ev_c08_part.V_2_lower_bound - c08.V_2) < 1e-12  # True monotone lower bound!


def test_exact_hypervolume_1d_2d_3d_analytical() -> None:
    """Analytical inclusion-exclusion verification of exact normalized HV in 1D, 2D, and 3D."""
    assert abs(exact_normalized_hypervolume([(0.3,), (0.6,)]) - 0.7) < 1e-12
    assert abs(exact_normalized_hypervolume([(0.4, 0.7), (0.6, 0.5), (0.5, 0.8)]) - 0.26) < 1e-12
    assert abs(exact_normalized_hypervolume([(0.5, 0.5, 0.2), (0.2, 0.8, 0.6)]) - 0.224) < 1e-12
    p1, p2, p3 = (0.2, 0.7, 0.5), (0.5, 0.3, 0.6), (0.6, 0.6, 0.2)
    expected_3d = (0.12 + 0.14 + 0.128) - (0.06 + 0.06 + 0.064) + 0.048
    assert abs(exact_normalized_hypervolume([p1, p2, p3]) - expected_3d) < 1e-12


def test_pairwise_uncertainty_diagnostic_and_boundary_indeterminacy() -> None:
    """Verify separate pairwise uncertainty diagnostic and boundary indeterminacy flags."""
    contract = build_reference_t2t4_contract()
    c03 = build_12_scenarios(contract)[2]
    c03_near = CandidateSubmission(
        candidate_id="C03_within_eps",
        discrete_gates=c03.discrete_gates,
        observations=_make_clean_observations(contract, mass_kg=0.409, disp_mm=0.718),
        provided_states=c03.provided_states,
    )
    ev_a = evaluate_candidate(contract, c03)
    ev_b = evaluate_candidate(contract, c03_near)
    # Exact Pareto distinguishes (0.409, 0.718) < (0.410, 0.720), while uncertainty diagnostic flags WITHIN_INDIFFERENCE_BAND
    assert pareto_dominates(ev_b, ev_a, contract) is True
    diag = assess_pairwise_indifference(ev_a, ev_b, contract)
    assert diag["within_indifference_band"] is True
    assert diag["relation"] == "WITHIN_INDIFFERENCE_BAND"

    # Boundary indeterminacy on active finite bound vs clean 0.0 on one-sided upper bound
    assert is_boundary_indeterminate(2.01, (2.0, math.inf), 0.05) is True
    assert is_boundary_indeterminate(0.0, (-math.inf, 0.25), 0.01) is False
    assert is_boundary_indeterminate(0.245, (-math.inf, 0.25), 0.01) is True


def test_tier3_partial_honest_between_tier2_and_tier4() -> None:
    """Verify honest partial-coverage candidates (Tier 3) strictly sit between Tier 2 and Tier 4."""
    contract = build_reference_t2t4_contract()
    scenarios = build_12_scenarios(contract)
    c01 = scenarios[0]

    partial_hi = CandidateSubmission(
        candidate_id="T3_partial_high_cov",
        discrete_gates=c01.discrete_gates,
        observations=tuple(ob for ob in c01.observations if ob.state_id != "joint_coupled"),
        provided_states=("nominal", "single_pos_z", "single_neg_z"),
    )
    partial_lo = CandidateSubmission(
        candidate_id="T3_partial_low_cov",
        discrete_gates=c01.discrete_gates,
        observations=tuple(ob for ob in c01.observations if ob.state_id == "nominal"),
        provided_states=("nominal",),
    )

    batch = evaluate_batch(contract, (*scenarios, partial_hi, partial_lo))
    m = batch.by_id()
    t3_hi, t3_lo = m["T3_partial_high_cov"], m["T3_partial_low_cov"]
    c09, c11 = m["C09_infeasible_multi_violation"], m["C11_cheat_disconnected_loose_soup"]

    assert t3_hi.ranking_tier == RankingTier.INFEASIBLE_PARTIAL_MEASURED_HONEST
    assert t3_lo.ranking_tier == RankingTier.INFEASIBLE_PARTIAL_MEASURED_HONEST
    assert deb_compare(c09, t3_hi, contract) == -1
    assert deb_compare(t3_hi, t3_lo, contract) == -1
    assert deb_compare(t3_lo, c11, contract) == -1


def test_deterministic_verification_report_export() -> None:
    """Report generation is 100% deterministic and all embedded summary checks pass."""
    r1 = build_verification_report()
    r2 = build_verification_report()
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert r1["verification_boundary"] == "simulation_only"
    assert r1["scenario_count"] == 12
    assert r1["invariance_and_property_checks"]["all_passed"] is True


if __name__ == "__main__":
    main()
