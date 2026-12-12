"""V5 Single-Variable Verify Ablation Runner (Stage A Offline Controls + Stage B Live Pilot).

Strict Guardrails:
  1. Write paths strictly confined inside `v5_vehiclecad/harness_sys/`
     (`ablation_results.json` and `_ablation_work/`).
  2. Never touches DashScope/Bailian; strictly uses `CAD_BENCH_BASE_URL` + `CAD_BENCH_API_KEY`.
  3. Same-binary single-variable parity enforced via `assert_single_variable_parity` BEFORE
     launching any live API episode.
  4. Independent read-only Stage 5A + Stage 5B grading for every episode; zero manual scoring.
  5. ThreadPoolExecutor concurrency + atomic JSONL resume (`_ablation_work/episodes.jsonl`) +
     hard real-time USD budget fuse (protective cutoff `$8.0`, hard ceiling `<= $10.0`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXTERNAL_DATA_ROOT = Path(os.environ.get("V5_EXTERNAL_DATA_DIR", REPO_ROOT / "_external_data"))
V4_BUILD_DIR = EXTERNAL_DATA_ROOT / "work" / "cad_harness_stage0" / "v4_calibration_4tasks"
if str(V4_BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(V4_BUILD_DIR))
WORK_MODULE_DIR = Path(__file__).resolve().parent
if str(WORK_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_MODULE_DIR))

from cad_harness.layer1_bundle import TaskBundle, canonical_json_bytes, load_task_bundle, verify_bundle_isolation
from cad_harness.layer3_runner import (
    GatewayConfig,
    LocalSubprocessBackend,
    default_openai_chat_transport,
)
from cad_harness.layer5a_exporter import export_candidate_stage5a
from cad_harness.layer5b_judge import judge_stage5b_readonly

from concurrent_runner import AtomicJsonlStore, ModelLimitConfig, ModelRateLimiter
from verify_feedback_engine import (
    MAX_VERIFY_PAYLOAD_BYTES,
    SingleVariableAblationConfig,
    SingleVariableAblationHarness,
    VerifyLevel,
    assert_runtime_experiment_provenance,
    assert_single_variable_parity,
    assert_verify_payload_clean,
    compute_public_spatial_hotspots,
    run_tiered_verify,
)

# ---------------------------------------------------------------------------
# Paths, Model Pricing & Budget Constants
# ---------------------------------------------------------------------------

OUT_DIR = Path(__file__).resolve().parent
ABLATION_WORK_DIR = OUT_DIR / "_ablation_work"
RESULTS_JSON_PATH = OUT_DIR / "ablation_results.json"

B31_SOURCE_ASSETS_DIR = (
    EXTERNAL_DATA_ROOT
    / "work"
    / "cad_harness_stage0"
    / "v4_16ladder_bank"
    / "public_blind_workspace"
    / "V4_T2_L4_B31_9OF10_NODE"
    / "public"
    / "assets"
)
S3_G5_SOURCE_BUNDLE = EXTERNAL_DATA_ROOT / "work" / "cad_harness_stage0" / "bundles" / "S3_C71KB__G_5"

# Conservative USD per 1M token pricing estimates (upper-bound safe accounting)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "qwen4-max": (0.80, 2.40),
    "deepseek-v4-pro-0813": (0.55, 2.19),
    "kimi-k3.1-pro": (0.80, 2.40),
    "default": (1.00, 3.00),
}

SELECTED_TASK_IDS: tuple[str, ...] = (
    "V4_T2_L3_B31_PROPAGATED_BBZ",
    "V4_T2_L4_B31_9OF10_NODE",
    "V4_T1_L2_CLEVIS_LOCAL_X",
    "S3_C71KB__G_5",
)
T2_INSPECT_TASK_IDS: tuple[str, ...] = (
    "V4_T2_L3_B31_PROPAGATED_BBZ",
    "V4_T2_L4_B31_9OF10_NODE",
)


def estimate_cost_usd(model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model_id, MODEL_PRICING_USD_PER_1M["default"])
    cost = (max(0, int(prompt_tokens)) / 1_000_000.0) * in_rate + (
        max(0, int(completion_tokens)) / 1_000_000.0
    ) * out_rate
    return round(cost, 6)


# ---------------------------------------------------------------------------
# Bundle Materialization (Strictly Inside `_ablation_work/bundles/`)
# ---------------------------------------------------------------------------

def materialize_selected_bundles(work_dir: Path = ABLATION_WORK_DIR) -> dict[str, dict[str, Any]]:
    """Materialize the 4 full (public/ + private/) benchmark bundles inside `_ablation_work/`."""
    from build_v4_16ladder_bank import build_t1_lower_tiers, build_t2_lower_tiers
    from build_v4_calibration_4tasks import build_t2_calibration_task

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if not B31_SOURCE_ASSETS_DIR.exists():
        raise FileNotFoundError(f"Missing real BAIC B31 STEP assets dir: {B31_SOURCE_ASSETS_DIR}")

    registry: dict[str, dict[str, Any]] = {}

    # T1 lower tiers -> extract V4_T1_L2_CLEVIS_LOCAL_X
    for item in build_t1_lower_tiers(work_dir):
        if item["task_id"] == "V4_T1_L2_CLEVIS_LOCAL_X":
            verify_bundle_isolation(Path(item["bundle_dir"]))
            registry[item["task_id"]] = {
                "task_id": item["task_id"],
                "family": "T1",
                "bundle_dir": str(Path(item["bundle_dir"]).resolve()),
                "witness_code": item["witness_1"],
            }

    # T2 lower tiers -> extract V4_T2_L3_B31_PROPAGATED_BBZ
    for item in build_t2_lower_tiers(work_dir, B31_SOURCE_ASSETS_DIR):
        if item["task_id"] == "V4_T2_L3_B31_PROPAGATED_BBZ":
            verify_bundle_isolation(Path(item["bundle_dir"]))
            registry[item["task_id"]] = {
                "task_id": item["task_id"],
                "family": "T2",
                "bundle_dir": str(Path(item["bundle_dir"]).resolve()),
                "witness_code": item["witness_1"],
            }

    # T2 L4 flagship -> V4_T2_L4_B31_9OF10_NODE
    t2_l4 = build_t2_calibration_task(work_dir, B31_SOURCE_ASSETS_DIR)
    verify_bundle_isolation(Path(t2_l4["bundle_dir"]))
    registry[t2_l4["task_id"]] = {
        "task_id": t2_l4["task_id"],
        "family": "T2",
        "bundle_dir": str(Path(t2_l4["bundle_dir"]).resolve()),
        "witness_code": t2_l4["witness_1"],
    }

    # Read-only existing S3 bundle -> S3_C71KB__G_5 (never modified!)
    verify_bundle_isolation(S3_G5_SOURCE_BUNDLE)
    s3_witness_path = S3_G5_SOURCE_BUNDLE / "public" / "assets" / "baseline_nominal.py"
    registry["S3_C71KB__G_5"] = {
        "task_id": "S3_C71KB__G_5",
        "family": "S3",
        "bundle_dir": str(S3_G5_SOURCE_BUNDLE.resolve()),
        "witness_code": s3_witness_path.read_text(encoding="utf-8"),
        "witness_is_nominal_baseline": True,
    }

    return registry


def _hash_directory_tree(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if root.exists() and root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _hash_external_contract_refs(private_dir: Path) -> dict[str, str]:
    """Hash any external grading files referenced inside `private/contract.json` (e.g. `gt_step_path`)."""
    out: dict[str, str] = {}
    contract_path = private_dir / "contract.json"
    if not contract_path.exists() or not contract_path.is_file():
        return out
    try:
        data = json.loads(contract_path.read_text(encoding="utf-8"))
    except Exception:
        return out

    found_paths: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and (
                    "path" in str(k).lower() or v.lower().endswith((".step", ".stp", ".py", ".json"))
                ):
                    found_paths.add(v)
                else:
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(data)
    priv_res = private_dir.resolve()
    for raw_p in sorted(found_paths):
        cand = Path(raw_p)
        if not cand.is_absolute():
            cand = (private_dir / cand).resolve()
        else:
            cand = cand.resolve()
        if cand.exists() and cand.is_file():
            try:
                cand.relative_to(priv_res)
                # Already hashed by _hash_directory_tree(private_dir)
                continue
            except ValueError:
                out[cand.as_posix()] = hashlib.sha256(cand.read_bytes()).hexdigest()
    return out


def _hash_evaluator_modules() -> dict[str, str]:
    """Hash ALL Python modules in `cad_harness/` (including s2_assembly_plugin, s4_fea_plugin, layer5a/5b)."""
    cad_dir = REPO_ROOT / "cad_harness"
    out: dict[str, str] = {}
    if cad_dir.exists() and cad_dir.is_dir():
        for p in sorted(cad_dir.glob("*.py")):
            if p.is_file():
                out[f"cad_harness/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _compute_preflight_cache_digest(registry: dict[str, dict[str, Any]]) -> str:
    tasks_digest: dict[str, Any] = {}
    for tid in SELECTED_TASK_IDS:
        info = registry[tid]
        bdir = Path(info["bundle_dir"])
        tasks_digest[tid] = {
            "public": _hash_directory_tree(bdir / "public"),
            "private": _hash_directory_tree(bdir / "private"),
            "external_grading_refs": _hash_external_contract_refs(bdir / "private"),
            "witness_sha256": hashlib.sha256(str(info.get("witness_code", "")).encode("utf-8")).hexdigest(),
        }
    payload = {
        "tasks": tasks_digest,
        "evaluators": _hash_evaluator_modules(),
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def verify_stage5_local_gradability(
    registry: dict[str, dict[str, Any]],
    work_dir: Path = ABLATION_WORK_DIR,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Verify Stage 5A + Stage 5B run cleanly locally on Windows for all 4 selected tasks ($0)."""
    backend = LocalSubprocessBackend()
    report: dict[str, Any] = {}
    check_root = Path(work_dir).resolve() / "stage5_preflight"
    check_root.mkdir(parents=True, exist_ok=True)
    cache_file = check_root / "preflight_summary.json"
    expected_digest = _compute_preflight_cache_digest(registry)
    if use_cache and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                cached.get("_preflight_digest") == expected_digest
                and all(tid in cached and cached[tid].get("gradable_ok") for tid in SELECTED_TASK_IDS)
            ):
                return cached
        except Exception:
            pass

    for tid in SELECTED_TASK_IDS:
        info = registry[tid]
        bundle = load_task_bundle(Path(info["bundle_dir"]))
        t_dir = check_root / tid
        t_dir.mkdir(parents=True, exist_ok=True)
        sol_py = t_dir / "witness.py"
        sol_py.write_text(info["witness_code"], encoding="utf-8")

        m5a = export_candidate_stage5a(sol_py, bundle, t_dir / "stage5a", sandbox=backend, timeout_s=120)
        card = judge_stage5b_readonly(m5a, bundle, n_samples=2500, scorecard_out=t_dir / "scorecard.json")
        is_baseline = bool(info.get("witness_is_nominal_baseline", False))
        # Witness must be gradable (never JUDGE_UNGRADABLE/JUDGE_ERROR); T1/T2 witnesses must strict_pass==1
        gradable_ok = card.failure_category not in ("JUDGE_UNGRADABLE", "JUDGE_ERROR", "INFRA_MESH_ERROR")
        witness_ok = gradable_ok and (m5a.execution_ok if is_baseline else (card.strict_pass == 1))
        if not witness_ok:
            raise RuntimeError(
                f"Stage 5 local preflight failed for {tid}: strict={card.strict_pass}, "
                f"cat={card.failure_category}, reasons={card.failure_reasons[:3]}"
            )
        report[tid] = {
            "gradable_ok": gradable_ok,
            "execution_ok": m5a.execution_ok,
            "strict_pass": card.strict_pass,
            "continuous_official": card.continuous_official,
            "failure_category": card.failure_category,
            "witness_is_nominal_baseline": is_baseline,
            "public_step_assets": [a for a in bundle.public_spec.public_assets if a.lower().endswith(".step")],
        }
    report["_preflight_digest"] = expected_digest
    cache_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Stage A: Offline Positive & Negative Controls ($0)
# ---------------------------------------------------------------------------

def run_offline_controls(
    registry: dict[str, dict[str, Any]],
    work_dir: Path = ABLATION_WORK_DIR,
) -> dict[str, Any]:
    """Run 4 deterministic positive/negative controls across V0, V1, V2 against real B31 assets ($0)."""
    t2_info = registry["V4_T2_L4_B31_9OF10_NODE"]
    t2_bundle = load_task_bundle(Path(t2_info["bundle_dir"]))
    pub_dir = t2_bundle.public_dir
    backend = LocalSubprocessBackend()

    ctrl_codes: dict[str, str] = {
        "pos_watertight_clear": t2_info["witness_code"],
        "neg1_security_violation": (
            "import os\n"
            "from dataclasses import dataclass\n"
            "from build123d import Box, Shape\n\n"
            "@dataclass\nclass Params:\n    bpillar_bolt_dz_mm: float = 0.0\n    seat_bolt_dx_mm: float = 0.0\n\n"
            "def build(params: Params = Params()) -> Shape:\n"
            "    _ = os.getcwd()\n"
            "    return Box(10.0, 10.0, 10.0)\n"
        ),
        "neg1b_syntax_error": (
            "from dataclasses import dataclass\n"
            "@dataclass\nclass Params:\n    bpillar_bolt_dz_mm: float = 0.0\n"
            "def build(params: Params = Params(\n    return None\n"
        ),
        "neg2_open_shell_disconnected": (
            "from dataclasses import dataclass\n"
            "from build123d import Box, Compound, Pos, Shape, Shell\n\n"
            "@dataclass\nclass Params:\n    bpillar_bolt_dz_mm: float = 0.0\n    seat_bolt_dx_mm: float = 0.0\n\n"
            "def build(params: Params = Params()) -> Shape:\n"
            "    b1 = Pos(1570.0, -730.0, 160.0) * Box(20.0, 12.0, 16.0)\n"
            "    b2 = Pos(1670.0, -730.0, 210.0) * Box(20.0, 12.0, 16.0)\n"
            "    s1 = Shell(list(b1.faces())[:5])\n"
            "    s2 = Shell(list(b2.faces())[:5])\n"
            "    return Compound(children=[s1, s2])\n"
        ),
        "neg3_keepout_harness_collision": (
            "from dataclasses import dataclass\n"
            "from build123d import Box, Pos, Shape\n\n"
            "@dataclass\nclass Params:\n    bpillar_bolt_dz_mm: float = 0.0\n    seat_bolt_dx_mm: float = 0.0\n\n"
            "def build(params: Params = Params()) -> Shape:\n"
            "    # Deliberately penetrates real B31 keepout_harness.step (X[1642..1715], Y[-704..-668], Z[132..200])\n"
            "    return (Pos(1675.0, -686.0, 165.0) * Box(40.0, 20.0, 30.0)).solid()\n"
        ),
    }

    levels = (VerifyLevel.V0_EXIT_ONLY, VerifyLevel.V1_STRUCTURAL_TOPO, VerifyLevel.V2_SPATIAL_HOTSPOT)
    results_matrix: dict[str, dict[str, Any]] = {}
    assertions_passed: list[str] = []

    scratch_root = ABLATION_WORK_DIR / "tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cad_v5_offline_ctrl_", dir=str(scratch_root)) as tmp:
        tmp_dir = Path(tmp)
        for ctrl_name, code in ctrl_codes.items():
            sol_py = tmp_dir / f"{ctrl_name}.py"
            sol_py.write_text(code, encoding="utf-8")
            per_level: dict[str, Any] = {}
            for lvl in levels:
                vr = run_tiered_verify(
                    sol_py,
                    pub_dir,
                    verify_level=lvl,
                    sandbox=backend,
                    timeout_s=60,
                    scratch_root=scratch_root,
                )
                assert_verify_payload_clean(vr.payload, max_bytes=MAX_VERIFY_PAYLOAD_BYTES)
                per_level[lvl.value] = {
                    "payload": vr.payload,
                    "payload_bytes": vr.payload_bytes,
                    "elapsed_s": vr.elapsed_s,
                }
            results_matrix[ctrl_name] = per_level

    # Hard assertions on all 4 offline controls
    # 1. Pos control
    pos_v0 = results_matrix["pos_watertight_clear"]["V0_EXIT_ONLY"]["payload"]
    pos_v1 = results_matrix["pos_watertight_clear"]["V1_STRUCTURAL_TOPO"]["payload"]
    pos_v2 = results_matrix["pos_watertight_clear"]["V2_SPATIAL_HOTSPOT"]["payload"]
    assert set(pos_v0.keys()) == {"verify_level", "task_id", "v1_ok", "v1_issues", "build_ok", "error_type"}
    assert pos_v0["build_ok"] is True and pos_v0["v1_ok"] is True
    assert pos_v1["is_watertight"] is True and pos_v1["n_solids"] == 1 and pos_v1["free_edges"] == 0
    assert pos_v1["smoke_ok"] is True and "spatial_hotspots" not in pos_v1
    assert len(pos_v2["spatial_hotspots"]) >= 1
    assert all(h["min_dist_mm"] > 0.2 for h in pos_v2["spatial_hotspots"])
    assert pos_v2["free_edge_cluster_bbox"] is None
    assertions_passed.append("pos_watertight_clear: V0<V1<V2 gradient + watertight + positive clearance verified")

    # 2. Neg 1 (Security + Syntax)
    for neg1_key in ("neg1_security_violation", "neg1b_syntax_error"):
        for lvl in levels:
            p = results_matrix[neg1_key][lvl.value]["payload"]
            assert p["v1_ok"] is False and p["build_ok"] is False and len(p["v1_issues"]) >= 1
    assertions_passed.append("neg1_security_and_syntax: V1 static guard blocked across V0/V1/V2 with zero host path leak")

    # 3. Neg 2 (Open shell / Disconnected)
    n2_v0 = results_matrix["neg2_open_shell_disconnected"]["V0_EXIT_ONLY"]["payload"]
    n2_v1 = results_matrix["neg2_open_shell_disconnected"]["V1_STRUCTURAL_TOPO"]["payload"]
    n2_v2 = results_matrix["neg2_open_shell_disconnected"]["V2_SPATIAL_HOTSPOT"]["payload"]
    assert "is_watertight" not in n2_v0 and "free_edges" not in n2_v0 and "n_components" not in n2_v0
    assert n2_v1["is_watertight"] is False and n2_v1["free_edges"] > 0 and n2_v1["n_components"] >= 2
    assert "free_edge_cluster_bbox" not in n2_v1
    assert isinstance(n2_v2["free_edge_cluster_bbox"], list) and len(n2_v2["free_edge_cluster_bbox"]) == 6
    assertions_passed.append("neg2_open_shell_disconnected: V0 hides topo, V1 detects open/disconnected, V2 adds free_edge_cluster_bbox")

    # 4. Neg 3 (Keepout collision + 0-thickness open shell B-Rep distance test)
    n3_v2 = results_matrix["neg3_keepout_harness_collision"]["V2_SPATIAL_HOTSPOT"]["payload"]
    harness_hits = [h for h in n3_v2["spatial_hotspots"] if h["asset"] == "keepout_harness.step"]
    assert harness_hits and harness_hits[0]["min_dist_mm"] == 0.0
    hx, hy, hz = harness_hits[0]["hotspot_xyz_mm"]
    assert 1640.0 <= hx <= 1717.0 and -706.0 <= hy <= -666.0 and 130.0 <= hz <= 202.0
    assertions_passed.append(
        f"neg3_keepout_harness_collision: exact BRepExtrema min_dist=0.0mm at hotspot={harness_hits[0]['hotspot_xyz_mm']}"
    )

    # Explicit 0-thickness open shell test on real B31 Part_049.step & Part_002.step
    from build123d import Box, Pos

    probe_solid = (Pos(1625.0, -746.05, 186.2) * Box(170.0, 3.5, 110.0)).solid()
    all_hotspots = compute_public_spatial_hotspots(probe_solid, pub_dir, top_k=20)
    by_asset = {h["asset"]: h for h in all_hotspots}
    assert "Part_049.step" in by_asset and "Part_002.step" in by_asset
    assert by_asset["Part_049.step"]["min_dist_mm"] > 0.0
    assert by_asset["Part_002.step"]["min_dist_mm"] > 0.0
    zero_thickness_check = {
        "Part_049.step": by_asset["Part_049.step"],
        "Part_002.step": by_asset["Part_002.step"],
        "total_public_step_assets_measured": len(all_hotspots),
    }
    assertions_passed.append("zero_thickness_open_shell_brep_distance: Part_049.step & Part_002.step exact distance verified")

    max_bytes_observed = max(
        lvl_data["payload_bytes"]
        for ctrl_data in results_matrix.values()
        for lvl_data in ctrl_data.values()
    )
    assert max_bytes_observed <= MAX_VERIFY_PAYLOAD_BYTES

    return {
        "bundle_task_id": t2_bundle.public_spec.task_id,
        "all_controls_passed": True,
        "max_payload_bytes_observed": max_bytes_observed,
        "payload_limit_bytes": MAX_VERIFY_PAYLOAD_BYTES,
        "assertions_passed": assertions_passed,
        "zero_thickness_open_shell_check": zero_thickness_check,
        "controls": results_matrix,
    }


# ---------------------------------------------------------------------------
# Lightweight Live API Probe
# ---------------------------------------------------------------------------

def probe_live_models(models: list[str], *, work_dir: Path | None = ABLATION_WORK_DIR) -> dict[str, Any]:
    """Run a single lightweight (max_tokens=16) API probe per model and persist spend into `probe_ledger.jsonl`."""
    out: dict[str, Any] = {}
    total_probe_spend = 0.0
    for model_id in models:
        gw = GatewayConfig.from_env(model_id=model_id)
        t0 = time.perf_counter()
        try:
            resp = default_openai_chat_transport(
                gw,
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
                timeout_s=30,
                max_retries=2,
                use_stream=False,
            )
            dt = round(time.perf_counter() - t0, 3)
            usage = resp.get("usage", {})
            p_tok = int(usage.get("prompt_tokens", 0) or 0)
            c_tok = int(usage.get("completion_tokens", 0) or 0)
            content = str((resp.get("choices") or [{}])[0].get("message", {}).get("content") or "")
            est = estimate_cost_usd(model_id, p_tok, c_tok)
            total_probe_spend += est
            out[model_id] = {
                "ok": True,
                "elapsed_s": dt,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "estimated_cost_usd": est,
                "reply_preview": content[:40],
            }
        except Exception as exc:
            out[model_id] = {
                "ok": False,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": str(exc)[:240],
            }
    if work_dir is not None and total_probe_spend > 0.0:
        pstore = AtomicJsonlStore(Path(work_dir) / "probe_ledger.jsonl")
        pstore.recover_and_load()
        pstore.append_record(
            {
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "source": "probe_live_models",
                "probe_cost_usd": round(total_probe_spend, 6),
                "models": list(models),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Stage B: Live Single-Variable Verify Ablation + Inspect-Mode Control
# ---------------------------------------------------------------------------

def _build_verify_arm_configs(
    *,
    max_rounds: int = 6,
    max_completion_tokens: int = 16384,
    temperature: float = 0.0,
    seed: int = 0,
    request_timeout_s: int = 150,
    max_wall_s: float = 480.0,
) -> tuple[list[SingleVariableAblationConfig], dict[str, Any]]:
    configs = [
        SingleVariableAblationConfig(
            arm_id="V0_EXIT_ONLY",
            verify_level=VerifyLevel.V0_EXIT_ONLY,
            inspect_mode="compact",
            max_rounds=max_rounds,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            seed=seed,
            enable_rollback=False,
            max_wall_s=max_wall_s,
            request_timeout_s=request_timeout_s,
        ),
        SingleVariableAblationConfig(
            arm_id="V1_STRUCTURAL_TOPO",
            verify_level=VerifyLevel.V1_STRUCTURAL_TOPO,
            inspect_mode="compact",
            max_rounds=max_rounds,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            seed=seed,
            enable_rollback=False,
            max_wall_s=max_wall_s,
            request_timeout_s=request_timeout_s,
        ),
        SingleVariableAblationConfig(
            arm_id="V2_SPATIAL_HOTSPOT",
            verify_level=VerifyLevel.V2_SPATIAL_HOTSPOT,
            inspect_mode="compact",
            max_rounds=max_rounds,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            seed=seed,
            enable_rollback=False,
            max_wall_s=max_wall_s,
            request_timeout_s=request_timeout_s,
        ),
    ]
    manifest = assert_single_variable_parity(configs, allowed_varying_field="verify_level")
    return configs, manifest


def _build_inspect_arm_configs(
    *,
    max_rounds: int = 6,
    max_completion_tokens: int = 16384,
    temperature: float = 0.0,
    seed: int = 0,
    request_timeout_s: int = 150,
    max_wall_s: float = 480.0,
) -> tuple[list[SingleVariableAblationConfig], dict[str, Any]]:
    configs = [
        SingleVariableAblationConfig(
            arm_id="INSPECT_COMPACT",
            verify_level=VerifyLevel.V1_STRUCTURAL_TOPO,
            inspect_mode="compact",
            max_rounds=max_rounds,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            seed=seed,
            enable_rollback=False,
            max_wall_s=max_wall_s,
            request_timeout_s=request_timeout_s,
        ),
        SingleVariableAblationConfig(
            arm_id="INSPECT_LEGACY_VERBOSE",
            verify_level=VerifyLevel.V1_STRUCTURAL_TOPO,
            inspect_mode="legacy_verbose",
            max_rounds=max_rounds,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            seed=seed,
            enable_rollback=False,
            max_wall_s=max_wall_s,
            request_timeout_s=request_timeout_s,
        ),
    ]
    manifest = assert_single_variable_parity(configs, allowed_varying_field="inspect_mode")
    return configs, manifest


_VAULT_ALLOC_LOCK = threading.Lock()


def _resolve_execution_source(
    transport_fn: Callable[[GatewayConfig, dict[str, Any]], dict[str, Any]] | None,
    *,
    execution_source_id: str | None = None,
) -> str:
    """Bind execution source deterministically; disable cache reuse for unversioned custom transports.

    - Default live OpenAI gateway (`transport_fn is None`): bound to `live_openai_gateway:<base_url>`.
    - Custom/injected transport WITH explicit versioned ID (`execution_source_id` param or
      `transport_fn.__execution_source_id__`): bound to `custom_transport:<id>` (stable across
      mutable counters and distinct across config revisions).
    - Unversioned custom transport (no explicit ID): assigned a fresh per-invocation nonce so
      stale rows from a different factory config can NEVER be silently reused.
    """
    if transport_fn is None:
        if execution_source_id and str(execution_source_id).strip():
            raise ValueError(
                "Custom `execution_source_id` is forbidden when using default live gateway (`transport_fn is None`)."
            )
        base_url = os.environ.get("CAD_BENCH_BASE_URL", "").strip().rstrip("/")
        return f"live_openai_gateway:{base_url}"
    if execution_source_id and str(execution_source_id).strip():
        return f"custom_transport:{str(execution_source_id).strip()}"
    explicit_attr = getattr(transport_fn, "__execution_source_id__", None)
    if isinstance(explicit_attr, str) and explicit_attr.strip():
        return f"custom_transport:{explicit_attr.strip()}"
    return f"unversioned_custom_transport:{uuid.uuid4().hex}"


def compute_episode_config_hash(
    cfg: SingleVariableAblationConfig,
    bundle_dir: Path,
    model_id: str,
    experiment_group: str,
    *,
    enable_inspect_budget_reserve: bool = False,
    execution_source: str = "live_openai_gateway:",
) -> str:
    """Bind resume identity to full arm config, execution source, behavior switches, all harness/evaluator modules, and public+private+external grading inputs."""
    bdir = Path(bundle_dir)
    pub_hashes = _hash_directory_tree(bdir / "public")
    priv_hashes = _hash_directory_tree(bdir / "private")
    ext_refs = _hash_external_contract_refs(bdir / "private")
    local_dep_files = (
        Path(__file__).resolve(),
        WORK_MODULE_DIR / "compact_inspect_api.py",
        WORK_MODULE_DIR / "concurrent_runner.py",
        WORK_MODULE_DIR / "verify_feedback_engine.py",
    )
    dep_hashes = {
        p.name: (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing")
        for p in local_dep_files
    }
    dep_hashes.update(_hash_evaluator_modules())
    cfg_dict = asdict(cfg)
    cfg_dict["verify_level"] = cfg.verify_level.value
    payload = {
        "experiment_group": experiment_group,
        "model_id": model_id,
        "execution_source": str(execution_source),
        "enable_inspect_budget_reserve": bool(enable_inspect_budget_reserve),
        "config": cfg_dict,
        "dependencies": dep_hashes,
        "public_inputs": pub_hashes,
        "private_grading_inputs": priv_hashes,
        "external_grading_refs": ext_refs,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _allocate_non_overwriting_vault_id(vault_root: Path, episode_id: str, config_hash: str) -> str:
    """Atomically reserve a unique vault directory name (create-if-absent) to preserve attempt history."""
    vault_root.mkdir(parents=True, exist_ok=True)
    with _VAULT_ALLOC_LOCK:
        try:
            os.makedirs(vault_root / episode_id, exist_ok=False)
            return episode_id
        except FileExistsError:
            pass
        attempt = 2
        while True:
            cand_id = f"{episode_id}__attempt_{attempt}_{config_hash[:8]}"
            try:
                os.makedirs(vault_root / cand_id, exist_ok=False)
                return cand_id
            except FileExistsError:
                attempt += 1


def _load_completed_episodes(store: AtomicJsonlStore) -> tuple[dict[tuple[str, str], dict[str, Any]], float, int, bool]:
    """Load & atomically repair JSONL ledger via AtomicJsonlStore; returns completed map + total historical spend."""
    rec_res = store.recover_and_load()
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    total_logged_spend = 0.0
    for rec in rec_res.records:
        total_logged_spend += float(rec.get("estimated_cost_usd", 0.0) or 0.0)
        eid = str(rec.get("episode_id") or "")
        cfg_h = str(rec.get("config_hash") or "")
        if (
            eid
            and cfg_h
            and rec.get("status", "ok") == "ok"
            and rec.get("termination") != "api_error"
            and rec.get("failure_category") != "JUDGE_ERROR"
        ):
            completed[(eid, cfg_h)] = rec
    return completed, total_logged_spend, rec_res.corrupted_lines_repaired, rec_res.trailing_newline_repaired


def _execute_and_grade_episode(
    cfg: SingleVariableAblationConfig,
    bundle_dir: Path,
    model_id: str,
    *,
    experiment_group: str,
    work_dir: Path,
    config_hash: str,
    transport_fn: Callable[[GatewayConfig, dict[str, Any]], dict[str, Any]] | None = None,
    enable_inspect_budget_reserve: bool = False,
) -> dict[str, Any]:
    bundle: TaskBundle = load_task_bundle(bundle_dir)
    safe_model = model_id.replace("/", "_").replace(":", "_")
    episode_id = f"{experiment_group}__{cfg.arm_id}__{bundle.public_spec.task_id}__{safe_model}__s{cfg.seed}"
    vault_root = work_dir / "vault"
    vault_ep_id = _allocate_non_overwriting_vault_id(vault_root, episode_id, config_hash)
    stage5a_dir = work_dir / "stage5a" / vault_ep_id
    scorecard_path = work_dir / "scorecards" / f"{vault_ep_id}.json"
    scratch_root = work_dir / "tmp"
    backend = LocalSubprocessBackend()

    gw = GatewayConfig.from_env(model_id=model_id) if transport_fn is None else GatewayConfig(base_url="http://mock.local", model_id=model_id)
    harness = SingleVariableAblationHarness(
        cfg,
        gw,
        sandbox=backend,
        transport_fn=transport_fn,
        verify_timeout_s=60,
        scratch_root=scratch_root,
        enable_inspect_budget_reserve=enable_inspect_budget_reserve,
    )
    outcome = harness.run_episode(bundle.public_dir, vault_root=vault_root, episode_id=vault_ep_id)

    est_cost = estimate_cost_usd(model_id, outcome.prompt_tokens, outcome.completion_tokens)

    try:
        m5a = export_candidate_stage5a(
            outcome.vault_record.solution_path,
            bundle,
            stage5a_dir,
            sandbox=backend,
            timeout_s=120,
        )
        assert m5a.solution_sha256 == outcome.vault_record.solution_sha256
        card = judge_stage5b_readonly(m5a, bundle, n_samples=4000, scorecard_out=scorecard_path)
        g1 = card.gates.get("gate1_static_fidelity", {})
        g2 = card.gates.get("gate2_topology", {})
        g3 = card.gates.get("gate3_eco", {})
        g4_s2 = card.gates.get("gate4_s2_assembly")
        judge_fields = {
            "execution_ok": bool(m5a.execution_ok),
            "strict_pass": int(card.strict_pass),
            "continuous_official": float(card.continuous_official),
            "gate1_ok": bool(g1.get("passed", False)),
            "gate2_ok": bool(g2.get("passed", False)),
            "gate3_ok": bool(g3.get("passed", False)),
            "gate4_s2_ok": bool(g4_s2.get("passed", True)) if isinstance(g4_s2, dict) else None,
            "failure_category": str(card.failure_category),
            "failure_reasons": list(card.failure_reasons[:6]),
            "u_eco": float(g3.get("utility", 0.0)),
            "passed_variants": int(g3.get("passed_variants", 0)),
            "total_variants": int(g3.get("total_variants", 0)),
        }
    except Exception as exc:
        judge_fields = {
            "execution_ok": False,
            "strict_pass": 0,
            "continuous_official": 0.0,
            "gate1_ok": False,
            "gate2_ok": False,
            "gate3_ok": False,
            "gate4_s2_ok": None,
            "failure_category": "JUDGE_ERROR",
            "failure_reasons": [f"{type(exc).__name__}: {exc}", traceback.format_exc()[-300:]],
            "u_eco": 0.0,
            "passed_variants": 0,
            "total_variants": 0,
        }

    ok_terminal = outcome.termination != "api_error" and judge_fields["failure_category"] != "JUDGE_ERROR"
    return {
        "episode_id": episode_id,
        "vault_episode_id": vault_ep_id,
        "config_hash": config_hash,
        "status": "ok" if ok_terminal else "failed",
        "experiment_group": experiment_group,
        "arm_id": cfg.arm_id,
        "verify_level": cfg.verify_level.value,
        "inspect_mode": cfg.inspect_mode,
        "task_id": bundle.public_spec.task_id,
        "scenario": bundle.public_spec.scenario,
        "model_id": model_id,
        "resolved_models": list(outcome.resolved_models),
        "resolved_models_per_turn": list(outcome.resolved_models_per_turn),
        "seed": cfg.seed,
        "seed_accepted": outcome.seed_accepted,
        "isolation_level": outcome.isolation_level,
        "termination": outcome.termination,
        "error_message": outcome.error_message,
        "rounds_used": outcome.rounds_used,
        "verify_calls": outcome.verify_calls,
        "inspect_calls": outcome.inspect_calls,
        "reserve_blocked_calls": outcome.reserve_blocked_calls,
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.completion_tokens,
        "total_tokens": outcome.total_tokens,
        "reasoning_tokens": outcome.reasoning_tokens,
        "max_verify_payload_bytes": outcome.max_verify_payload_bytes,
        "max_inspect_payload_bytes": outcome.max_inspect_payload_bytes,
        "wall_s": outcome.wall_s,
        "estimated_cost_usd": est_cost,
        "solution_sha256": outcome.vault_record.solution_sha256,
        "runner_binary_sha256": outcome.runner_binary_sha256,
        "system_prompt_sha256_task": outcome.system_prompt_sha256_task,
        "user_prompt_sha256": outcome.user_prompt_sha256,
        "tool_schema_sha256": outcome.tool_schema_sha256,
        **judge_fields,
    }


def _summarize_group(records: list[dict[str, Any]], key_field: str) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        k = str(r[key_field])
        buckets.setdefault(k, []).append(r)

    summary: dict[str, Any] = {}
    for k, rows in buckets.items():
        n = len(rows)
        n_pass = sum(1 for r in rows if int(r.get("strict_pass", 0)) == 1)
        n_built = sum(1 for r in rows if bool(r.get("execution_ok", False)))
        n_g1 = sum(1 for r in rows if bool(r.get("gate1_ok", False)))
        n_g2 = sum(1 for r in rows if bool(r.get("gate2_ok", False)))
        n_g3 = sum(1 for r in rows if bool(r.get("gate3_ok", False)))
        summary[k] = {
            "n_episodes": n,
            "strict_pass_num": n_pass,
            "strict_pass_den": n,
            "strict_pass_fraction": f"{n_pass}/{n}",
            "strict_pass_rate": round(n_pass / max(1, n), 4),
            "built_num": n_built,
            "built_den": n,
            "built_rate": round(n_built / max(1, n), 4),
            "gate1_pass_num": n_g1,
            "gate2_pass_num": n_g2,
            "gate3_pass_num": n_g3,
            "mean_continuous_official": round(sum(float(r.get("continuous_official", 0.0)) for r in rows) / max(1, n), 2),
            "mean_prompt_tokens": round(sum(int(r.get("prompt_tokens", 0)) for r in rows) / max(1, n), 1),
            "mean_completion_tokens": round(sum(int(r.get("completion_tokens", 0)) for r in rows) / max(1, n), 1),
            "mean_tokens": round(sum(int(r.get("total_tokens", 0)) for r in rows) / max(1, n), 1),
            "mean_rounds": round(sum(int(r.get("rounds_used", 0)) for r in rows) / max(1, n), 2),
            "mean_verify_calls": round(sum(int(r.get("verify_calls", 0)) for r in rows) / max(1, n), 2),
            "max_verify_bytes": max((int(r.get("max_verify_payload_bytes", 0)) for r in rows), default=0),
            "max_inspect_bytes": max((int(r.get("max_inspect_payload_bytes", 0)) for r in rows), default=0),
            "total_cost_usd": round(sum(float(r.get("estimated_cost_usd", 0.0)) for r in rows), 6),
        }
    return summary


def run_live_ablation(
    registry: dict[str, dict[str, Any]],
    *,
    models: list[str],
    work_dir: Path = ABLATION_WORK_DIR,
    max_workers: int = 4,
    max_budget_usd: float = 8.0,
    per_episode_reserve_usd: float = 0.50,
    prior_probe_cost_usd: float = 0.0,
    run_inspect_control: bool = True,
    task_ids: Sequence[str] | None = None,
    transport_fn: Callable[[GatewayConfig, dict[str, Any]], dict[str, Any]] | None = None,
    execution_source_id: str | None = None,
    enable_inspect_budget_reserve: bool = False,
) -> dict[str, Any]:
    if max_budget_usd > 10.0:
        raise ValueError(f"max_budget_usd={max_budget_usd} exceeds hard $10.0 ceiling!")

    active_task_ids = tuple(task_ids) if task_ids is not None else SELECTED_TASK_IDS
    verify_configs, verify_parity_manifest = _build_verify_arm_configs()
    inspect_configs, inspect_parity_manifest = _build_inspect_arm_configs()

    jsonl_path = work_dir / "episodes.jsonl"
    store = AtomicJsonlStore(jsonl_path)
    completed, logged_attempt_cost, repaired_lines, newline_repaired = _load_completed_episodes(store)

    # Persist probe spend across restarts so cumulative probe+attempt cost never drops prior launches
    probe_store = AtomicJsonlStore(work_dir / "probe_ledger.jsonl")
    prior_probe_rec = probe_store.recover_and_load()
    historical_probe_spend = sum(float(r.get("probe_cost_usd", 0.0) or 0.0) for r in prior_probe_rec.records)
    cur_probe = max(0.0, float(prior_probe_cost_usd))
    if cur_probe > 0.0:
        probe_store.append_record(
            {
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "probe_cost_usd": round(cur_probe, 6),
                "models": list(models),
            }
        )
        historical_probe_spend += cur_probe

    exec_source = _resolve_execution_source(transport_fn, execution_source_id=execution_source_id)
    limiter = ModelRateLimiter(
        default_limit=ModelLimitConfig(max_concurrency=max(1, int(max_workers)), requests_per_second=20.0)
    )
    budget_lock = threading.Lock()
    running_cost = float(logged_attempt_cost) + float(historical_probe_spend)
    reserved_inflight = 0.0
    budget_halted = False
    in_flight_keys: set[tuple[str, str]] = set()

    # Build Verify ablation job queue with config_hash binding (including execution source, reserve policy & external grading refs)
    verify_jobs: list[tuple[SingleVariableAblationConfig, Path, str, str, str]] = []
    for model_id in models:
        for tid in active_task_ids:
            bdir = Path(registry[tid]["bundle_dir"])
            for cfg in verify_configs:
                ch = compute_episode_config_hash(
                    cfg,
                    bdir,
                    model_id,
                    "verify_ablation",
                    enable_inspect_budget_reserve=enable_inspect_budget_reserve,
                    execution_source=exec_source,
                )
                verify_jobs.append((cfg, bdir, model_id, "verify_ablation", ch))

    # Build Inspect-Mode single-variable control jobs (compact reuses V1_STRUCTURAL_TOPO!)
    inspect_new_jobs: list[tuple[SingleVariableAblationConfig, Path, str, str, str]] = []
    if run_inspect_control and models:
        primary_model = models[0]
        legacy_cfg = next(c for c in inspect_configs if c.inspect_mode == "legacy_verbose")
        for tid in T2_INSPECT_TASK_IDS:
            if tid in registry:
                bdir = Path(registry[tid]["bundle_dir"])
                ch = compute_episode_config_hash(
                    legacy_cfg,
                    bdir,
                    primary_model,
                    "inspect_ablation",
                    enable_inspect_budget_reserve=enable_inspect_budget_reserve,
                    execution_source=exec_source,
                )
                inspect_new_jobs.append((legacy_cfg, bdir, primary_model, "inspect_ablation", ch))

    all_jobs = verify_jobs + inspect_new_jobs
    print(
        f"[LIVE] Planned {len(verify_jobs)} verify episodes + {len(inspect_new_jobs)} legacy-verbose inspect episodes "
        f"(cached={len(completed)}, repaired_lines={repaired_lines}, budget_fuse=${max_budget_usd:.2f})",
        flush=True,
    )

    def _run_one(job: tuple[SingleVariableAblationConfig, Path, str, str, str]) -> dict[str, Any] | None:
        nonlocal running_cost, reserved_inflight, budget_halted
        cfg, bdir, model_id, group, cfg_hash = job
        safe_m = model_id.replace("/", "_").replace(":", "_")
        tid = bdir.name
        eid = f"{group}__{cfg.arm_id}__{tid}__{safe_m}__s{cfg.seed}"
        key = (eid, cfg_hash)

        with budget_lock:
            if key in completed:
                print(f"  [RESUME] {eid} score={completed[key]['continuous_official']} strict={completed[key]['strict_pass']}", flush=True)
                return completed[key]
            if key in in_flight_keys:
                return None
            # Strict prospective admission: spent + in-flight reserved + new reservation must fit within max_budget_usd
            if (running_cost + reserved_inflight + per_episode_reserve_usd) > max_budget_usd + 1e-9:
                budget_halted = True
                print(
                    f"  [BUDGET_FUSE] Skipping {eid} (spent=${running_cost:.4f} + reserved=${reserved_inflight:.4f} "
                    f"+ req=${per_episode_reserve_usd:.2f} > ${max_budget_usd:.2f})",
                    flush=True,
                )
                return None
            in_flight_keys.add(key)
            reserved_inflight += per_episode_reserve_usd

        print(f"  [START] {eid}", flush=True)
        try:
            with limiter.acquire(model_id):
                rec = _execute_and_grade_episode(
                    cfg,
                    bdir,
                    model_id,
                    experiment_group=group,
                    work_dir=work_dir,
                    config_hash=cfg_hash,
                    transport_fn=transport_fn,
                    enable_inspect_budget_reserve=enable_inspect_budget_reserve,
                )
            store.append_record(rec)
            with budget_lock:
                reserved_inflight = max(0.0, reserved_inflight - per_episode_reserve_usd)
                running_cost += float(rec.get("estimated_cost_usd", 0.0))
                if rec.get("status") == "ok":
                    completed[key] = rec
                in_flight_keys.discard(key)
                cur_cost = running_cost
            print(
                f"  [DONE]  {eid} | strict={rec['strict_pass']} score={rec['continuous_official']:.2f} "
                f"tok={rec['total_tokens']} r={rec['rounds_used']} vbytes={rec['max_verify_payload_bytes']} "
                f"cost=${rec['estimated_cost_usd']:.4f} (cum=${cur_cost:.4f}) term={rec['termination']}",
                flush=True,
            )
            return rec
        except Exception:
            with budget_lock:
                reserved_inflight = max(0.0, reserved_inflight - per_episode_reserve_usd)
                in_flight_keys.discard(key)
            raise

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        futs = [ex.submit(_run_one, j) for j in all_jobs]
        for f in as_completed(futs):
            _ = f.result()

    # Collect verify ablation episodes in deterministic order keyed by (episode_id, config_hash)
    verify_records: list[dict[str, Any]] = []
    for cfg, bdir, model_id, group, cfg_hash in verify_jobs:
        safe_m = model_id.replace("/", "_").replace(":", "_")
        eid = f"{group}__{cfg.arm_id}__{bdir.name}__{safe_m}__s{cfg.seed}"
        if (eid, cfg_hash) in completed:
            verify_records.append(completed[(eid, cfg_hash)])

    # Strengthened runtime provenance guard (manifest-wide binary/schema + cell prompt parity + completeness)
    runtime_parity_ok = False
    runtime_parity_error: str | None = None
    try:
        assert_runtime_experiment_provenance(
            verify_records,
            expected_arms=[c.arm_id for c in verify_configs],
            expected_tasks=list(active_task_ids),
            expected_models=models,
        )
        runtime_parity_ok = True
    except ValueError as exc:
        runtime_parity_error = str(exc)

    # Build inspect_mode ablation paired table (compact from V1_STRUCTURAL_TOPO vs legacy_verbose)
    inspect_records: list[dict[str, Any]] = []
    inspect_parity_ok = True
    inspect_parity_error: str | None = None
    if run_inspect_control and models:
        primary_model = models[0]
        safe_m = primary_model.replace("/", "_").replace(":", "_")
        v1_cfg = next(c for c in verify_configs if c.verify_level == VerifyLevel.V1_STRUCTURAL_TOPO)
        legacy_cfg = next(c for c in inspect_configs if c.inspect_mode == "legacy_verbose")
        expected_inspect_tasks = [tid for tid in T2_INSPECT_TASK_IDS if tid in registry]
        for tid in expected_inspect_tasks:
            bdir = Path(registry[tid]["bundle_dir"])
            compact_eid = f"verify_ablation__V1_STRUCTURAL_TOPO__{tid}__{safe_m}__s0"
            compact_ch = compute_episode_config_hash(
                v1_cfg,
                bdir,
                primary_model,
                "verify_ablation",
                enable_inspect_budget_reserve=enable_inspect_budget_reserve,
                execution_source=exec_source,
            )
            legacy_eid = f"inspect_ablation__INSPECT_LEGACY_VERBOSE__{tid}__{safe_m}__s0"
            legacy_ch = compute_episode_config_hash(
                legacy_cfg,
                bdir,
                primary_model,
                "inspect_ablation",
                enable_inspect_budget_reserve=enable_inspect_budget_reserve,
                execution_source=exec_source,
            )
            if (compact_eid, compact_ch) in completed:
                c_copy = dict(completed[(compact_eid, compact_ch)])
                c_copy["paired_source_episode_id"] = compact_eid
                inspect_records.append(c_copy)
            if (legacy_eid, legacy_ch) in completed:
                l_copy = dict(completed[(legacy_eid, legacy_ch)])
                l_copy["paired_source_episode_id"] = legacy_eid
                inspect_records.append(l_copy)
        if expected_inspect_tasks:
            try:
                assert_runtime_experiment_provenance(
                    inspect_records,
                    expected_arms=[v1_cfg.arm_id, legacy_cfg.arm_id],
                    expected_tasks=expected_inspect_tasks,
                    expected_models=[primary_model],
                )
            except ValueError as exc:
                inspect_parity_ok = False
                inspect_parity_error = str(exc)

    # Deduplicated budget accounting across unique executed episodes
    unique_executed: dict[str, dict[str, Any]] = {}
    for r in verify_records:
        unique_executed[r["episode_id"]] = r
    for r in inspect_records:
        if r["experiment_group"] == "inspect_ablation":
            unique_executed[r["episode_id"]] = r

    total_prompt_tok = sum(int(r.get("prompt_tokens", 0)) for r in unique_executed.values())
    total_completion_tok = sum(int(r.get("completion_tokens", 0)) for r in unique_executed.values())
    total_tok = sum(int(r.get("total_tokens", 0)) for r in unique_executed.values())
    total_cost_usd = round(sum(float(r.get("estimated_cost_usd", 0.0)) for r in unique_executed.values()), 6)
    experiment_complete = bool(runtime_parity_ok and inspect_parity_ok and not budget_halted)

    verify_by_level = _summarize_group(verify_records, "verify_level")
    verify_by_model_level: dict[str, Any] = {}
    for m in models:
        m_rows = [r for r in verify_records if r["model_id"] == m]
        if m_rows:
            verify_by_model_level[m] = _summarize_group(m_rows, "verify_level")

    inspect_by_mode = _summarize_group(inspect_records, "inspect_mode") if inspect_records else {}

    return {
        "experiment_complete": experiment_complete,
        "parity_manifest": {
            **verify_parity_manifest,
            "runtime_task_prompt_and_tool_parity_verified": runtime_parity_ok,
            "runtime_parity_error": runtime_parity_error,
        },
        "inspect_parity_manifest": {
            **inspect_parity_manifest,
            "runtime_inspect_parity_verified": inspect_parity_ok,
            "runtime_inspect_parity_error": inspect_parity_error,
        },
        "store_recovery": {
            "corrupted_lines_repaired": repaired_lines,
            "trailing_newline_repaired": newline_repaired,
            "peak_concurrency_by_model": dict(limiter.peak_concurrency_by_model),
        },
        "live_verify_ablation": {
            "models": models,
            "tasks": list(active_task_ids),
            "n_episodes_total": len(verify_records),
            "by_verify_level": verify_by_level,
            "by_model_and_verify_level": verify_by_model_level,
            "episodes": verify_records,
        },
        "live_inspect_ablation": {
            "primary_model": models[0] if models else None,
            "tasks": list(T2_INSPECT_TASK_IDS),
            "fixed_verify_level": VerifyLevel.V1_STRUCTURAL_TOPO.value,
            "n_episodes_total": len(inspect_records),
            "by_inspect_mode": inspect_by_mode,
            "episodes": inspect_records,
        },
        "budget_accounting": {
            "unique_live_episodes_executed": len(unique_executed),
            "total_prompt_tokens": total_prompt_tok,
            "total_completion_tokens": total_completion_tok,
            "total_tokens": total_tok,
            "pricing_usd_per_1m_in_out": MODEL_PRICING_USD_PER_1M,
            "estimated_total_cost_usd": total_cost_usd,
            "estimated_cumulative_attempt_and_probe_cost_usd": round(running_cost, 6),
            "hard_budget_ceiling_usd": 10.0,
            "protective_fuse_usd": max_budget_usd,
            "per_episode_reserve_usd": per_episode_reserve_usd,
            "within_budget_ceiling": running_cost <= 10.0,
            "budget_fuse_triggered": budget_halted,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V5 Single-Variable Verify Ablation Runner")
    parser.add_argument("--offline-only", action="store_true", help="Run Stage A offline controls & Stage 5 preflight only ($0)")
    parser.add_argument("--probe-models", action="store_true", help="Run lightweight 1-call API probe per model")
    parser.add_argument("--run-live", action="store_true", help="Run full Stage A + Stage B live ablation and write ablation_results.json")
    parser.add_argument("--models", type=str, default="qwen4-max,deepseek-v4-pro-0813", help="Comma-separated model IDs")
    parser.add_argument("--max-workers", type=int, default=4, help="ThreadPoolExecutor concurrency")
    parser.add_argument("--max-budget-usd", type=float, default=8.0, help="Protective USD budget fuse (<= 10.0)")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]

    print("[STEP 1] Materializing 4 full benchmark bundles inside _ablation_work/...", flush=True)
    registry = materialize_selected_bundles(ABLATION_WORK_DIR)
    print(f"  Materialized tasks: {list(registry.keys())}", flush=True)

    print("[STEP 2] Running Stage 5A/5B local Windows preflight check ($0)...", flush=True)
    preflight = verify_stage5_local_gradability(registry, ABLATION_WORK_DIR)
    for tid, pf in preflight.items():
        if tid.startswith("_") or not isinstance(pf, dict):
            continue
        print(
            f"  [PREFLIGHT] {tid}: gradable={pf['gradable_ok']} exec={pf['execution_ok']} "
            f"strict={pf['strict_pass']} score={pf['continuous_official']} steps={len(pf['public_step_assets'])}",
            flush=True,
        )

    print("[STEP 3] Running Stage A offline positive/negative controls ($0)...", flush=True)
    offline_controls = run_offline_controls(registry, ABLATION_WORK_DIR)
    print(
        f"  [OFFLINE OK] all_controls_passed={offline_controls['all_controls_passed']} "
        f"max_bytes={offline_controls['max_payload_bytes_observed']}/{MAX_VERIFY_PAYLOAD_BYTES}",
        flush=True,
    )

    if args.offline_only and not args.probe_models and not args.run_live:
        print(json.dumps({"preflight": preflight, "offline_controls_ok": offline_controls["all_controls_passed"]}, indent=2))
        return

    probe_res: dict[str, Any] = {}
    if args.probe_models or args.run_live:
        print(f"[STEP 4] Probing live API models: {models}...", flush=True)
        probe_res = probe_live_models(models, work_dir=ABLATION_WORK_DIR)
        for m, pr in probe_res.items():
            print(f"  [PROBE] {m}: ok={pr['ok']} dt={pr.get('elapsed_s')}s err={pr.get('error')}", flush=True)

    if not args.run_live:
        return

    available_models = [m for m in models if probe_res.get(m, {}).get("ok")]
    if not available_models:
        raise RuntimeError(f"No live models passed API probe: {probe_res}")

    probe_cost = round(sum(float(v.get("estimated_cost_usd", 0.0)) for v in probe_res.values()), 6)
    print(f"[STEP 5] Running Stage B live single-variable ablation on models={available_models}...", flush=True)
    live_data = run_live_ablation(
        registry,
        models=available_models,
        work_dir=ABLATION_WORK_DIR,
        max_workers=args.max_workers,
        max_budget_usd=args.max_budget_usd,
        prior_probe_cost_usd=0.0,  # Already persisted into probe_ledger.jsonl by probe_live_models()!
        run_inspect_control=True,
    )

    live_data["budget_accounting"]["probe_cost_usd"] = probe_cost
    live_data["budget_accounting"]["estimated_total_cost_usd"] = round(
        live_data["budget_accounting"]["estimated_total_cost_usd"] + probe_cost, 6
    )
    live_data["budget_accounting"]["within_budget_ceiling"] = (
        live_data["budget_accounting"]["estimated_cumulative_attempt_and_probe_cost_usd"] <= 10.0
    )

    is_complete = bool(live_data.get("experiment_complete", False))
    final_doc = {
        "schema_version": "5.0-verify-ablation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_ceiling": "pilot",
        "experiment_complete": is_complete,
        "claim_scope_note": (
            "Small-sample descriptive pilot under single-variable parity (same binary, tool schema, "
            "system prompt, round/token budget, temperature, seed, enable_rollback=False); does not assert "
            "population-wide causal generalization beyond the tested tasks and models."
            if is_complete
            else "INCOMPLETE RUN: budget fuse or runtime provenance check halted completion; descriptive partial records only."
        ),
        "stage5_local_preflight": preflight,
        "api_probe": probe_res,
        "parity_manifest": live_data["parity_manifest"],
        "inspect_parity_manifest": live_data["inspect_parity_manifest"],
        "offline_controls": offline_controls,
        "live_verify_ablation": live_data["live_verify_ablation"],
        "live_inspect_ablation": live_data["live_inspect_ablation"],
        "budget_accounting": live_data["budget_accounting"],
    }

    RESULTS_JSON_PATH.write_text(json.dumps(final_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {RESULTS_JSON_PATH}", flush=True)
    print(
        f"[SUMMARY] verify_by_level={json.dumps(live_data['live_verify_ablation']['by_verify_level'], ensure_ascii=False)}",
        flush=True,
    )
    print(
        f"[BUDGET] total_cost_usd=${final_doc['budget_accounting']['estimated_total_cost_usd']:.4f} "
        f"(<= $10.0: {final_doc['budget_accounting']['within_budget_ceiling']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
