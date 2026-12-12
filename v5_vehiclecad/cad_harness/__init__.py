"""VehicleCAD-Bench 6-Layer CAD-Harness (Stage 0).

Architecture (Physical Three-Power Separation: Harness ⊃ Verify ∥ Air-Gapped Judge):
  - Layer 1: Immutable Task Bundle (public/ vs private/) & manifest_24 adapter
  - Layer 2: Public-only Prompt & Context Builder + dynamic build123d/cad_ops cheatsheet
  - Layer 3: Pluggable SandboxBackend (BwrapAirGap / DockerAirGap / LocalSubprocess) + RunnerAdapter + BudgetLedger
  - Layer 4: Guard & Verifier V1-V3 (zero private/ mount, <1.5KB JSON, zero-rewrite eval_adjustable V1.1 reuse)
  - Layer 5A: UntrustedReplay Sandbox Exporter (in-memory build -> STEP, Hard Baseline ① floats_per_face > 16 breaker)
  - Layer 5B: Read-Only STEP Judge (ZERO untrusted code execution! 5-Init anti-affine ICP + signed direction
              + Y=0 symmetry/locked-zone anchor + Hard Baseline ② analytic feature preservation)
  - Layer 6: Immutable Scorecard, Provenance, Track-separated Leaderboard (main vs advanced_hpdc), Offline Rescore & CI
"""
from __future__ import annotations

__version__ = "0.1.0-stage0"

from .cad_ops_policy import (
    ALLOWED_CAD_OPS_PROFILES,
    CANONICAL_FOUR_PRIMITIVES,
    CadOpsPolicy,
    resolve_cad_ops_policy,
)
from .dual_sandbox_backends import (
    A100DockerAirGapBackend,
    RemotePro6000BwrapBackend,
    RemotePro6000Spec,
    assert_no_private_exposure,
    detect_docker_userns_offset,
    load_dual_sandbox_config,
)
from .dual_sandbox_engine import (
    DualSandboxEpisodeResult,
    DualSandboxV5Engine,
    HandoffIntegrityError,
    V5HandoffBundle,
    seal_v5_handoff_bundle,
    verify_v5_handoff_bundle,
)
from .layer1_bundle import (
    BundleIsolationError,
    EcoParamContract,
    LockedZoneSpec,
    PrivateContract,
    PublicTaskSpec,
    Scenario,
    SymmetryAnchorSpec,
    TaskBundle,
    Track,
    load_task_bundle,
    verify_bundle_isolation,
)
from .layer2_context import ContextPackage, PromptContextBuilder
from .layer3_runner import (
    ApiToolLoopRunner,
    BudgetLedger,
    BwrapAirGapBackend,
    DockerAirGapBackend,
    EpisodeState,
    EvalVaultRecord,
    GatewayConfig,
    LocalSubprocessBackend,
    RunnerAdapter,
    SandboxBackend,
    SandboxExecutionResult,
    default_openai_chat_transport,
    extract_python_code_from_text,
    freeze_submission_to_vault,
)
from .layer4_verifier import (
    FORBIDDEN_VERIFY_KEYS,
    MAX_VERIFY_PAYLOAD_BYTES,
    VerifyReport,
    verify_submission,
)
from .layer5a_exporter import Stage5AExportManifest, export_candidate_stage5a
from .layer5b_judge import JudgeScorecard, judge_stage5b_readonly
from .layer6_report import (
    TrackLeaderboard,
    aggregate_leaderboard_by_track,
    rescore_vault_directory,
    run_security_ci_probes,
)

__all__ = [
    "__version__",
    "ALLOWED_CAD_OPS_PROFILES",
    "CANONICAL_FOUR_PRIMITIVES",
    "CadOpsPolicy",
    "resolve_cad_ops_policy",
    "A100DockerAirGapBackend",
    "RemotePro6000BwrapBackend",
    "RemotePro6000Spec",
    "assert_no_private_exposure",
    "detect_docker_userns_offset",
    "load_dual_sandbox_config",
    "DualSandboxEpisodeResult",
    "DualSandboxV5Engine",
    "HandoffIntegrityError",
    "V5HandoffBundle",
    "seal_v5_handoff_bundle",
    "verify_v5_handoff_bundle",
    "BundleIsolationError",
    "EcoParamContract",
    "LockedZoneSpec",
    "PrivateContract",
    "PublicTaskSpec",
    "Scenario",
    "SymmetryAnchorSpec",
    "TaskBundle",
    "Track",
    "load_task_bundle",
    "verify_bundle_isolation",
    "ContextPackage",
    "PromptContextBuilder",
    "ApiToolLoopRunner",
    "BudgetLedger",
    "BwrapAirGapBackend",
    "DockerAirGapBackend",
    "EpisodeState",
    "EvalVaultRecord",
    "GatewayConfig",
    "LocalSubprocessBackend",
    "RunnerAdapter",
    "SandboxBackend",
    "SandboxExecutionResult",
    "default_openai_chat_transport",
    "extract_python_code_from_text",
    "freeze_submission_to_vault",
    "FORBIDDEN_VERIFY_KEYS",
    "MAX_VERIFY_PAYLOAD_BYTES",
    "VerifyReport",
    "verify_submission",
    "Stage5AExportManifest",
    "export_candidate_stage5a",
    "JudgeScorecard",
    "judge_stage5b_readonly",
    "TrackLeaderboard",
    "aggregate_leaderboard_by_track",
    "rescore_vault_directory",
    "run_security_ci_probes",
]
