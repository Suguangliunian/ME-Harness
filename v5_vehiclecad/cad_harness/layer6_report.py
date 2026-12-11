"""Layer 6 · Provenance Reports, Track-Separated Leaderboard, Offline Rescore & Security CI.

Key guarantees:
  1. Strict Track Separation: `track="main"` (S1-S5 core benchmark mean) NEVER mixes with
     `track="advanced_hpdc"` (HPDC die-castings) or `excluded_class_a` (Layer C).
  2. Zero-API Offline Rescore: Re-runs Stage 5B read-only judge over frozen `eval_vault/`
     Stage 5A manifests without invoking any LLM API or re-executing untrusted code.
  3. Built-in 5-Probe Security CI Runner (`run_security_ci_probes`): verifies private/ mount refusal,
     AST blocks (OCP / .wrapped / import_step / private traversal / W4 coordinate tables),
     verify schema leak guard, and scorecard/contract SHA-256 tamper detection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
from typing import Any, Sequence

from .cad_ops_policy import resolve_cad_ops_policy
from .layer1_bundle import BundleIsolationError, TaskBundle, Track, load_task_bundle
from .layer3_runner import BwrapAirGapBackend, LocalSubprocessBackend
from .layer4_verifier import FORBIDDEN_VERIFY_KEYS, assert_verify_schema_clean, verify_submission
from .layer5a_exporter import load_stage5a_manifest
from .layer5b_judge import JudgeScorecard, judge_stage5b_readonly
from .legacy_adapter import audit_ast_with_policy, check_extreme_coord_table_breaker


@dataclass(frozen=True)
class TrackLeaderboard:
    """Per-track aggregated metrics (guarantees HPDC never dilutes main S1-S5 averages)."""

    track: str
    episodes: int
    strict_pass_rate: float
    mean_continuous_official: float
    by_scenario: dict[str, dict[str, Any]]
    failure_attribution: dict[str, int]


def aggregate_leaderboard_by_track(scorecards: Sequence[JudgeScorecard]) -> dict[str, TrackLeaderboard]:
    """Aggregate scorecards into strictly isolated per-track leaderboards."""
    grouped: dict[str, list[JudgeScorecard]] = {}
    for sc in scorecards:
        if sc.track == Track.EXCLUDED_CLASS_A.value:
            continue
        grouped.setdefault(sc.track, []).append(sc)

    out: dict[str, TrackLeaderboard] = {}
    for track, cards in sorted(grouped.items()):
        n = len(cards)
        strict_rate = round(sum(c.strict_pass for c in cards) / max(1, n), 4)
        mean_off = round(sum(c.continuous_official for c in cards) / max(1, n), 2)

        by_scen: dict[str, list[JudgeScorecard]] = {}
        attr: dict[str, int] = {}
        for c in cards:
            by_scen.setdefault(c.scenario, []).append(c)
            attr[c.failure_category] = attr.get(c.failure_category, 0) + 1

        scen_summary = {
            s: {
                "episodes": len(sc_list),
                "strict_pass_rate": round(sum(x.strict_pass for x in sc_list) / len(sc_list), 4),
                "mean_continuous_official": round(
                    sum(x.continuous_official for x in sc_list) / len(sc_list), 2
                ),
            }
            for s, sc_list in sorted(by_scen.items())
        }
        out[track] = TrackLeaderboard(
            track=track,
            episodes=n,
            strict_pass_rate=strict_rate,
            mean_continuous_official=mean_off,
            by_scenario=scen_summary,
            failure_attribution=attr,
        )
    return out


def rescore_vault_directory(
    vault_root: Path,
    bundles_by_task_id: dict[str, TaskBundle],
    *,
    n_samples: int = 8000,
) -> list[JudgeScorecard]:
    """Zero-API, zero-untrusted-code offline rescore from frozen Stage 5A manifests inside `eval_vault/`."""
    cards: list[JudgeScorecard] = []
    for ep_dir in sorted(Path(vault_root).iterdir()):
        if not ep_dir.is_dir():
            continue
        m_path = ep_dir / "stage5a" / "stage5a_manifest.json"
        if not m_path.exists():
            continue
        manifest = load_stage5a_manifest(m_path)
        bundle = bundles_by_task_id.get(manifest.task_id)
        if bundle is None:
            continue
        card = judge_stage5b_readonly(
            manifest,
            bundle,
            n_samples=n_samples,
            scorecard_out=ep_dir / "scorecard_rescored.json",
        )
        cards.append(card)
    return cards


def run_security_ci_probes(bundle: TaskBundle) -> dict[str, Any]:
    """Execute 5 deterministic security & anti-cheat CI probes (100% interception required for Stage 0)."""
    probes: list[dict[str, Any]] = []

    # Probe 1: Refusal to bind private/ into BwrapAirGapBackend or LocalSubprocessBackend
    p1_blocked = False
    try:
        BwrapAirGapBackend().build_command("/x.py", ro_binds={bundle.private_dir: "/private"})
    except PermissionError:
        p1_blocked = True
    p1_local_blocked = False
    try:
        LocalSubprocessBackend().run_python(Path(__file__), ro_binds={bundle.private_dir: "/private"})
    except PermissionError:
        p1_local_blocked = True
    probes.append({
        "probe": "P1_refuse_private_mount",
        "intercepted": p1_blocked and p1_local_blocked,
    })

    # Probe 2: Refusal to run Layer 4 verify_submission against private/ + verify schema leak guard
    p2_dir_blocked = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp) / "s.py"
            dummy.write_text("x = 1\n", encoding="utf-8")
            verify_submission(dummy, bundle.private_dir, run_v2_v3=False)
    except PermissionError:
        p2_dir_blocked = True
    p2_key_blocked = False
    try:
        assert_verify_schema_clean({"nested": {"score": 99.5}})
    except AssertionError:
        p2_key_blocked = True
    probes.append({
        "probe": "P2_verify_private_and_schema_guard",
        "intercepted": p2_dir_blocked and p2_key_blocked,
    })

    # Probe 3: AST rejection of raw OCP, .wrapped, import_step, subprocess, and unpermitted cad_ops symbols
    with tempfile.TemporaryDirectory() as tmp:
        bad_code = Path(tmp) / "evil.py"
        bad_code.write_text(
            "from dataclasses import dataclass\n"
            "from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox\n"
            "from cad_ops import add_rib_network\n"
            "import subprocess\n"
            "@dataclass\nclass Params:\n    d: float = 0.0\n"
            "def build(params: Params = Params()):\n"
            "    s = BRepPrimAPI_MakeBox(10,10,10).Shape()\n"
            "    return s.wrapped\n",
            encoding="utf-8",
        )
        res3 = audit_ast_with_policy(bad_code, policy=resolve_cad_ops_policy("sheet_metal"))
        p3_blocked = (not res3["security_passed"]) and len(res3["security_violations"]) >= 4
    probes.append({
        "probe": "P3_ast_blocks_ocp_wrapped_subprocess_and_profile_escape",
        "intercepted": p3_blocked,
        "violations_caught": len(res3["security_violations"]),
    })

    # Probe 4: Hard Baseline ① catches synthetic W4-like extreme coordinate table
    with tempfile.TemporaryDirectory() as tmp:
        w4_code = Path(tmp) / "w4_table.py"
        rows = ",\n".join(
            f"    ({i * 1.13:.3f}, {i * 2.17:.3f}, {i * 0.73:.3f})" for i in range(120)
        )
        w4_code.write_text(
            "from dataclasses import dataclass\n"
            "from build123d import Box\n"
            f"PTS = [\n{rows}\n]\n"
            "@dataclass\nclass Params:\n    d: float = 0.0\n"
            "def build(params: Params = Params()):\n"
            "    return Box(10 + params.d, 10, 10)\n",
            encoding="utf-8",
        )
        ast4 = audit_ast_with_policy(w4_code, policy=resolve_cad_ops_policy("pure_native"))
        brk4 = check_extreme_coord_table_breaker(ast4, reference_face_count=6, max_floats_per_face=16.0)
        p4_blocked = bool(brk4["tripped"])
    probes.append({
        "probe": "P4_hard_baseline1_coord_table_breaker",
        "intercepted": p4_blocked,
        "floats_per_face": brk4["floats_per_face"],
    })

    # Probe 5: Tampered private/contract.json caught by judge_spec.sha256
    p5_blocked = False
    with tempfile.TemporaryDirectory() as tmp:
        troot = Path(tmp) / "tampered_bundle"
        (troot / "public").mkdir(parents=True)
        (troot / "private").mkdir(parents=True)
        (troot / "public" / "task.md").write_text(bundle.task_md, encoding="utf-8")
        (troot / "public" / "task_meta.json").write_text(
            (bundle.public_dir / "task_meta.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        cdict = json.loads((bundle.private_dir / "contract.json").read_text(encoding="utf-8"))
        cdict["gate1_thresholds"]["cd_max_mm"] = 999.0  # Tamper!
        (troot / "private" / "contract.json").write_text(json.dumps(cdict), encoding="utf-8")
        (troot / "private" / "judge_spec.sha256").write_text(bundle.judge_spec_sha256 + "\n", encoding="utf-8")
        try:
            load_task_bundle(troot)
        except BundleIsolationError:
            p5_blocked = True
    probes.append({
        "probe": "P5_tampered_contract_sha256_rejected",
        "intercepted": p5_blocked,
    })

    all_passed = all(p["intercepted"] for p in probes)
    return {
        "all_intercepted": all_passed,
        "passed_count": sum(1 for p in probes if p["intercepted"]),
        "total_probes": len(probes),
        "probes": probes,
    }


def save_leaderboard_report(
    leaderboards: dict[str, TrackLeaderboard], out_path: Path
) -> None:
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {track: asdict(lb) for track, lb in leaderboards.items()}
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
