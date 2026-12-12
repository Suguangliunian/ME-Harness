"""V5 Single-Variable Tiered Verify Feedback Engine & Parity Guard.

Strict Physical Isolation & Anti-Confound Guarantees:
  1. Three-way separation: consumes ONLY `bundle/public/` + candidate `solution.py`.
     Physically rejects any `private/` directory or directory containing `contract.json`
     or `judge_spec.sha256`.
  2. Strict monotonic information ladder (`VerifyLevel`):
       - `V0_EXIT_ONLY`:
           ONLY `verify_level`, `task_id`, `v1_ok`, `v1_issues`, `build_ok`, `error_type`.
           ZERO geometry/topology numbers, area, volume, bbox, smoke details, or hotspots.
       - `V1_STRUCTURAL_TOPO`:
           Extends V0 with candidate-only read-only B-Rep topology & public smoke-ECO summary
           (`n_solids`, `n_shells`, `n_faces`, `n_components`, `is_watertight`, `free_edges`,
           `nonmanifold_edges`, `surface_area_mm2`, `volume_mm3`, `bbox`, `smoke_ok`,
           `smoke_variants_ok`, `smoke_variants_total`, `smoke_bbox_delta_max_mm`).
           ZERO neighbor/keepout spatial hotspots or interference distances.
       - `V2_SPATIAL_HOTSPOT`:
           Extends V1 with read-only OCCT `BRepExtrema_DistShapeShape` minimum distances and
           3D contact/interference hotspots against `public/assets/*.step` ONLY (natively
           compatible with 0-thickness open sheet-metal shells) plus `free_edge_cluster_bbox`.
           ZERO `pass`/`fail`/`threshold`/`score` verdicts — pure physical facts only.
  3. Hard `< 1536 bytes` UTF-8 JSON ceiling + recursive forbidden-key & host-path leak guard.
  4. Same-binary single-variable parity guard (`SingleVariableAblationConfig` +
     `assert_single_variable_parity` + `SingleVariableAblationHarness`), freezing runner
     binary SHA-256, tool schema SHA-256, system prompt SHA-256, max_rounds,
     max_completion_tokens, temperature, seed, enable_rollback=False, and inspect_mode.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from compact_inspect_api import CompactInspectToolkit, InspectionBudgetReserve

from cad_harness.layer1_bundle import PublicTaskSpec, canonical_json_bytes, load_public_task_spec
from cad_harness.layer2_context import PromptContextBuilder, render_build123d_cheatsheet
from cad_harness.layer3_runner import (
    EvalVaultRecord,
    GatewayConfig,
    LocalSubprocessBackend,
    SandboxBackend,
    _extract_reasoning_tokens,
    _reconstruct_chat_from_sse,
    _safe_read_public_file,
    default_openai_chat_transport,
    extract_python_code_from_text,
    freeze_submission_to_vault,
    is_containerized_backend,
)
from cad_harness.layer4_verifier import run_v1_static_guard
from cad_harness.legacy_adapter import get_cad_ops_dir, topology_stats_v1_1

# ---------------------------------------------------------------------------
# Constants & Leak-Prevention Patterns
# ---------------------------------------------------------------------------

MAX_VERIFY_PAYLOAD_BYTES: int = 1536
MAX_INSPECT_COMPACT_BYTES: int = 1536
MAX_INSPECT_VERBOSE_CHARS: int = 28_000

FORBIDDEN_VERIFY_KEYS: frozenset[str] = frozenset({
    "score",
    "overall_score",
    "pass",
    "passed",
    "threshold",
    "thresholds",
    "gt_step",
    "gt_step_path",
    "hidden",
    "contract",
    "private",
    "judge_spec",
})

_HOST_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z]:[/\\][^\s\"',\]\}\)]+"),
    re.compile(r"/(?:project_[A-Za-z0-9_]+|personal_fast_storage|tmp|root|home|var|sandbox_[A-Za-z0-9_]+)/[^\s\"',\]\}\)]*"),
    re.compile(r"private[/\\]contract\.json", re.IGNORECASE),
    re.compile(r"judge_spec\.sha256", re.IGNORECASE),
)

_WRAPPER_SCRIPT: Path = REPO_ROOT / "cad_harness" / "_stage5a_wrapper.py"

_ERR_CLASS_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Interrupt))\b")

# Historical Exp 3 confound documentation for parity manifests
HISTORICAL_EXP3_CONFOUNDS: tuple[dict[str, str], ...] = (
    {
        "variable": "runner_code_and_verify_binary",
        "historical_exp3": "Changed between H1_generic_react, H3_v1, and H3_v2 (new area field + patched loop)",
        "v5_single_variable": "FROZEN (identical verify_feedback_engine.py SHA-256 across all arms)",
    },
    {
        "variable": "tool_schema_list",
        "historical_exp3": "H1 used write_solution+check_python_syntax; H3_v1 used 2-turn write+verify; H3_v2 added write_and_verify_solution",
        "v5_single_variable": "FROZEN (identical 4-tool JSON Schema SHA-256 across V0/V1/V2)",
    },
    {
        "variable": "system_and_user_prompt_hints",
        "historical_exp3": "Different tool instructions injected per arm (H0 vs H1 vs H3_v2)",
        "v5_single_variable": "FROZEN (identical system prompt & user wrapper template SHA-256 across V0/V1/V2)",
    },
    {
        "variable": "round_and_token_budget",
        "historical_exp3": "H0=1 round vs H1/H3=8 rounds; different effective edit turns due to 1-turn vs 2-turn verify",
        "v5_single_variable": "FROZEN (identical max_rounds, max_completion_tokens, temperature, seed across all arms)",
    },
    {
        "variable": "enable_rollback",
        "historical_exp3": "Enabled in H3_v2 (last_verified_code rollback) but absent in H1_generic_react and H3_v1",
        "v5_single_variable": "FROZEN (enable_rollback=False uniformly across all arms)",
    },
)


class VerifyLevel(str, Enum):
    """Strictly monotonic three-tier Verify feedback ladder."""

    V0_EXIT_ONLY = "V0_EXIT_ONLY"
    V1_STRUCTURAL_TOPO = "V1_STRUCTURAL_TOPO"
    V2_SPATIAL_HOTSPOT = "V2_SPATIAL_HOTSPOT"


# ---------------------------------------------------------------------------
# Isolation, Sanitization & Zero-Leak Guards
# ---------------------------------------------------------------------------

def assert_public_dir_safe(public_dir: Path) -> Path:
    """Physically reject `private/` or any directory containing private judge contracts."""
    pub = Path(public_dir).resolve()
    if pub.name.lower() == "private" or (pub / "contract.json").exists() or (pub / "judge_spec.sha256").exists():
        raise PermissionError(f"Refusing to access private/ or contract directory: {pub.name}")
    if not pub.exists() or not pub.is_dir():
        raise FileNotFoundError(f"Public directory does not exist: {pub.name}")
    return pub


def sanitize_host_paths(obj: Any) -> Any:
    """Recursively scrub host absolute paths and private contract references from payload values."""
    if isinstance(obj, str):
        out = obj
        for pat in _HOST_PATH_PATTERNS:
            out = pat.sub("<redacted_path>", out)
        return out
    if isinstance(obj, dict):
        return {k: sanitize_host_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_host_paths(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_host_paths(v) for v in obj]
    return obj


def _assert_no_forbidden_keys_or_paths(obj: Any, _prefix: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_VERIFY_KEYS:
                raise AssertionError(f"Forbidden judge/private key `{_prefix}{k}` leaked into verify payload!")
            _assert_no_forbidden_keys_or_paths(v, _prefix=f"{_prefix}{k}.")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_keys_or_paths(item, _prefix=f"{_prefix}[{idx}].")
    elif isinstance(obj, str):
        for pat in _HOST_PATH_PATTERNS:
            m = pat.search(obj)
            if m:
                raise AssertionError(f"Host path or private reference leaked at `{_prefix}`: {m.group(0)!r}")


def assert_verify_payload_clean(
    payload: dict[str, Any],
    *,
    max_bytes: int = MAX_VERIFY_PAYLOAD_BYTES,
) -> str:
    """Validate ZERO forbidden keys, ZERO leaked host paths, and `<= max_bytes` UTF-8 JSON."""
    if not isinstance(payload, dict):
        raise TypeError("Verify payload must be a dict")
    _assert_no_forbidden_keys_or_paths(payload)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    size = len(raw.encode("utf-8"))
    if size > max_bytes:
        raise ValueError(f"Verify payload exceeded {max_bytes} bytes ({size} bytes)")
    return raw


def _extract_sanitized_error_type(raw_error: str, *, timed_out: bool = False) -> str:
    if timed_out:
        return "TimeoutExpired"
    txt = str(raw_error or "").strip()
    if not txt:
        return "BuildError"
    # Scan from the tail of traceback first to catch the final raised exception class
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = _ERR_CLASS_RE.search(ln)
        if m:
            return m.group(1)
    return "BuildError"


def _tail_sanitized_text(raw: str, max_chars: int = 200) -> str:
    txt = sanitize_host_paths(str(raw or "").strip())
    if len(txt) <= max_chars:
        return txt
    return "..." + txt[-(max_chars - 3) :]


def _fit_payload_within_limit(
    payload: dict[str, Any],
    *,
    max_bytes: int = MAX_VERIFY_PAYLOAD_BYTES,
) -> tuple[dict[str, Any], str]:
    """Deterministically trim auxiliary text/hotspots if needed, then assert clean & <= max_bytes."""
    data = sanitize_host_paths(payload)
    try:
        raw = assert_verify_payload_clean(data, max_bytes=max_bytes)
        return data, raw
    except ValueError:
        pass

    # Deterministic trimming order: auxiliary diagnostics first, preserving core structured fields
    if isinstance(data.get("v1_issues"), list):
        data["v1_issues"] = [str(s)[:96] for s in data["v1_issues"][:3]]
    if isinstance(data.get("error_detail"), str):
        data["error_detail"] = _tail_sanitized_text(data["error_detail"], 120)
    try:
        raw = assert_verify_payload_clean(data, max_bytes=max_bytes)
        return data, raw
    except ValueError:
        pass

    if isinstance(data.get("spatial_hotspots"), list):
        while len(data["spatial_hotspots"]) > 1:
            data["spatial_hotspots"] = data["spatial_hotspots"][:-1]
            try:
                raw = assert_verify_payload_clean(data, max_bytes=max_bytes)
                return data, raw
            except ValueError:
                continue

    if isinstance(data.get("v1_issues"), list):
        data["v1_issues"] = [str(s)[:60] for s in data["v1_issues"][:2]]
    if "error_detail" in data and data["error_detail"] is not None:
        data["error_detail"] = _tail_sanitized_text(str(data["error_detail"]), 64)

    raw = assert_verify_payload_clean(data, max_bytes=max_bytes)
    return data, raw


# ---------------------------------------------------------------------------
# Read-Only OCCT STEP Cache, Topology & Spatial Hotspot Analysis
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _cached_load_public_step(resolved_path: str, mtime_ns: int):
    """Read-only process-level STEP cache strictly for files under `public/assets/`."""
    from build123d import import_step

    _ = mtime_ns
    return import_step(resolved_path)


def _list_public_step_assets(pub_dir: Path) -> list[Path]:
    """List STEP files strictly pinned inside `pub_dir/assets/` (rejects symlink escapes)."""
    pub_res = assert_public_dir_safe(pub_dir)
    assets_dir = pub_res / "assets"
    if not assets_dir.exists() or not assets_dir.is_dir():
        return []
    root_res = assets_dir.resolve()
    try:
        root_res.relative_to(pub_res)
    except ValueError as exc:
        raise PermissionError("Refusing public/assets symlink escaping pinned public/ root") from exc

    steps = [
        p.resolve()
        for p in sorted(root_res.iterdir(), key=lambda x: x.name.lower())
        if p.is_file() and p.suffix.lower() in (".step", ".stp")
    ]
    safe: list[Path] = []
    for sp in steps:
        try:
            sp.relative_to(root_res)
            sp.relative_to(pub_res)
        except ValueError as exc:
            raise PermissionError(f"Refusing STEP asset escaping pinned public/ root: {sp.name}") from exc
        safe.append(sp)
    return safe


def compute_candidate_topology_summary(
    shape: Any,
    *,
    compute_free_edge_bbox: bool = False,
) -> tuple[dict[str, Any], list[float] | None]:
    """Compute seam-aware read-only candidate B-Rep topology facts (zero private reference).

    Properly accounts for periodic seam edges (e.g. cylindrical bolt bores where a seam edge
    appears twice on the same cylindrical face) so watertight solids with circular bores are
    reported accurately as `is_watertight=True, free_edges=0`.
    """
    from build123d import Compound, Edge
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_ShapeMapHasher

    faces = list(shape.faces()) if hasattr(shape, "faces") else []
    n_faces = len(faces)
    solids = list(shape.solids()) if hasattr(shape, "solids") else []
    shells = list(shape.shells()) if hasattr(shape, "shells") else []
    n_solids = len(solids)
    n_shells = len(shells)

    buckets: dict[int, list[int]] = {}
    unique_edges: list[Any] = []
    edge_inc: list[list[int]] = []

    for fi, f in enumerate(faces):
        fw = f.wrapped
        exp = TopExp_Explorer(fw, TopAbs_EDGE)
        while exp.More():
            ew = TopoDS.Edge(exp.Current())
            if not BRep_Tool.Degenerated_s(ew):
                h = (
                    int(TopTools_ShapeMapHasher.HashCode_s(ew, 2**31 - 1))
                    if hasattr(TopTools_ShapeMapHasher, "HashCode_s")
                    else hash(ew)
                )
                idx = None
                for cand_idx in buckets.get(h, ()):
                    if unique_edges[cand_idx].IsSame(ew):
                        idx = cand_idx
                        break
                if idx is None:
                    idx = len(unique_edges)
                    unique_edges.append(ew)
                    edge_inc.append([])
                    buckets.setdefault(h, []).append(idx)
                edge_inc[idx].append(fi)
            exp.Next()

    parent = list(range(n_faces))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    free_edges = 0
    nonmanifold_edges = 0
    free_edge_objs: list[Any] = []

    for idx, f_list in enumerate(edge_inc):
        deg = len(f_list)
        if deg == 1:
            free_edges += 1
            if compute_free_edge_bbox:
                free_edge_objs.append(Edge(unique_edges[idx]))
        elif deg == 2:
            _union(f_list[0], f_list[1])
        elif deg > 2:
            nonmanifold_edges += 1
            for other in f_list[1:]:
                _union(f_list[0], other)

    n_components = len({_find(i) for i in range(n_faces)}) if n_faces > 0 else 0
    is_watertight = bool(n_solids >= 1 and n_faces > 0 and free_edges == 0 and nonmanifold_edges == 0)

    try:
        surf_area = round(float(shape.area), 1)
    except Exception:
        surf_area = None

    if n_solids > 0:
        try:
            vol = round(float(sum(abs(float(s.volume)) for s in solids)), 1)
        except Exception:
            vol = None
    else:
        vol = 0.0

    try:
        bb = shape.bounding_box()
        bbox = [round(float(v), 2) for v in (bb.min.X, bb.min.Y, bb.min.Z, bb.max.X, bb.max.Y, bb.max.Z)]
    except Exception:
        bbox = None

    free_edge_bbox: list[float] | None = None
    if compute_free_edge_bbox and free_edge_objs:
        try:
            fbb = Compound(children=free_edge_objs).bounding_box()
            free_edge_bbox = [
                round(float(v), 2)
                for v in (fbb.min.X, fbb.min.Y, fbb.min.Z, fbb.max.X, fbb.max.Y, fbb.max.Z)
            ]
        except Exception:
            free_edge_bbox = None

    summary = {
        "n_solids": n_solids,
        "n_shells": n_shells,
        "n_faces": n_faces,
        "n_components": n_components,
        "is_watertight": is_watertight,
        "free_edges": free_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "surface_area_mm2": surf_area,
        "volume_mm3": vol,
        "bbox": bbox,
    }
    return summary, free_edge_bbox


def compute_public_spatial_hotspots(
    candidate_shape: Any,
    public_dir: Path,
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Compute exact OCCT `BRepExtrema_DistShapeShape` distances against `public/assets/*.step` ONLY.

    Natively supports 0-thickness open sheet-metal shells (`solids == 0`) as well as closed solids.
    Returns pure physical measurements (asset filename only, `min_dist_mm`, `hotspot_xyz_mm`) with
    ZERO verdicts or host paths.
    """
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt

    pub_dir = assert_public_dir_safe(public_dir)
    step_assets = _list_public_step_assets(pub_dir)
    if not step_assets or candidate_shape is None or getattr(candidate_shape, "wrapped", None) is None:
        return []

    cand_solids = list(candidate_shape.solids()) if hasattr(candidate_shape, "solids") else []
    cand_bb = candidate_shape.bounding_box()

    records: list[tuple[float, int, str, dict[str, Any]]] = []
    for sp in step_assets:
        asset_shape = _cached_load_public_step(str(sp), int(sp.stat().st_mtime_ns))
        if asset_shape is None or getattr(asset_shape, "wrapped", None) is None:
            continue
        dist_calc = BRepExtrema_DistShapeShape(candidate_shape.wrapped, asset_shape.wrapped)
        dist_calc.Perform()
        if not dist_calc.IsDone() or dist_calc.NbSolution() <= 0:
            continue
        min_d = max(0.0, float(dist_calc.Value()))
        p1 = dist_calc.PointOnShape1(1)
        p2 = dist_calc.PointOnShape2(1)
        hx = round(0.5 * (float(p1.X()) + float(p2.X())), 2)
        hy = round(0.5 * (float(p1.Y()) + float(p2.Y())), 2)
        hz = round(0.5 * (float(p1.Z()) + float(p2.Z())), 2)

        # Handle strict containment where boundary-to-boundary distance > 0 despite full solid overlap
        if min_d > 0.0:
            asset_bb = asset_shape.bounding_box()
            bb_overlap = not (
                cand_bb.max.X < asset_bb.min.X
                or asset_bb.max.X < cand_bb.min.X
                or cand_bb.max.Y < asset_bb.min.Y
                or asset_bb.max.Y < cand_bb.min.Y
                or cand_bb.max.Z < asset_bb.min.Z
                or asset_bb.max.Z < cand_bb.min.Z
            )
            if bb_overlap:
                asset_solids = list(asset_shape.solids()) if hasattr(asset_shape, "solids") else []
                contained = False
                for a_sol in asset_solids:
                    clf = BRepClass3d_SolidClassifier(a_sol.wrapped, gp_Pnt(p1.X(), p1.Y(), p1.Z()), 1e-4)
                    if clf.State() == TopAbs_IN:
                        contained = True
                        hx, hy, hz = round(float(p1.X()), 2), round(float(p1.Y()), 2), round(float(p1.Z()), 2)
                        break
                if not contained and cand_solids:
                    for c_sol in cand_solids:
                        clf = BRepClass3d_SolidClassifier(c_sol.wrapped, gp_Pnt(p2.X(), p2.Y(), p2.Z()), 1e-4)
                        if clf.State() == TopAbs_IN:
                            contained = True
                            hx, hy, hz = round(float(p2.X()), 2), round(float(p2.Y()), 2), round(float(p2.Z()), 2)
                            break
                if contained:
                    min_d = 0.0

        is_keepout = 0 if sp.name.lower().startswith("keepout") else 1
        rec = {
            "asset": sp.name,
            "min_dist_mm": round(min_d, 3),
            "hotspot_xyz_mm": [hx, hy, hz],
        }
        records.append((min_d, is_keepout, sp.name.lower(), rec))

    records.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in records[: max(1, int(top_k))]]


# ---------------------------------------------------------------------------
# Tiered Verify Execution Engine (V0 / V1 / V2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VerifyResult:
    """Structured result from the V5 tiered verify engine."""

    verify_level: VerifyLevel
    task_id: str
    payload: dict[str, Any]
    compact_json: str
    payload_bytes: int
    elapsed_s: float
    isolation_level: str = "process_only_dev"


def run_tiered_verify(
    solution_py: Path,
    public_dir: Path,
    *,
    verify_level: VerifyLevel = VerifyLevel.V1_STRUCTURAL_TOPO,
    sandbox: SandboxBackend | None = None,
    timeout_s: int = 60,
    top_k_hotspots: int = 3,
    scratch_root: Path | None = None,
) -> VerifyResult:
    """Run tiered verification (`V0_EXIT_ONLY`, `V1_STRUCTURAL_TOPO`, `V2_SPATIAL_HOTSPOT`).

    Isolation note: `LocalSubprocessBackend` provides `process_only_dev` (allowlisted env +
    unmounted `private/`), whereas OS-enforced filesystem/network air-gap requires
    `BwrapAirGapBackend` or `DockerAirGapBackend` on Linux.
    """
    t0 = time.perf_counter()
    if not isinstance(verify_level, VerifyLevel):
        verify_level = VerifyLevel(str(verify_level))

    backend = sandbox or LocalSubprocessBackend()
    pub_dir = assert_public_dir_safe(public_dir)
    pub_spec, _ = load_public_task_spec(pub_dir)
    sol_path = Path(solution_py).resolve()

    # Stage V1 static AST security + profile whitelist + interface check
    v1_ok, raw_v1_issues, _ = run_v1_static_guard(sol_path, pub_spec)
    sanitized_issues = [_tail_sanitized_text(str(iss), 140) for iss in raw_v1_issues[:4]]

    if not v1_ok:
        err_type = "SyntaxError" if any("syntax" in s.lower() for s in sanitized_issues) else "StaticGuardViolation"
        payload: dict[str, Any] = {
            "verify_level": verify_level.value,
            "task_id": pub_spec.task_id,
            "v1_ok": False,
            "v1_issues": sanitized_issues,
            "build_ok": False,
            "error_type": err_type,
        }
        clean_payload, compact = _fit_payload_within_limit(payload)
        return VerifyResult(
            verify_level=verify_level,
            task_id=pub_spec.task_id,
            payload=clean_payload,
            compact_json=compact,
            payload_bytes=len(compact.encode("utf-8")),
            elapsed_s=round(time.perf_counter() - t0, 3),
            isolation_level=backend.isolation_level,
        )

    # Execute candidate in subprocess with ONLY `public/` bound :ro
    smoke_cases: list[dict[str, Any]] = [{"label": "nominal", "overrides": {}}]
    if verify_level != VerifyLevel.V0_EXIT_ONLY:
        for pp in pub_spec.public_params[:2]:
            smoke_cases.append({"label": f"smoke_{pp.name}", "overrides": {pp.name: float(pp.smoke_delta)}})

    build_ok = False
    error_type: str | None = None
    error_detail: str | None = None
    smoke_variants_ok = 0
    smoke_variants_total = len(smoke_cases)
    smoke_ok = False
    smoke_bbox_delta_max_mm: float | None = None
    topo_summary: dict[str, Any] | None = None
    free_edge_cluster_bbox: list[float] | None = None
    spatial_hotspots: list[dict[str, Any]] = []

    tmp_parent: str | None = None
    if scratch_root is not None:
        sr = Path(scratch_root).resolve()
        sr.mkdir(parents=True, exist_ok=True)
        tmp_parent = str(sr)

    with tempfile.TemporaryDirectory(prefix="cad_v5_verify_", dir=tmp_parent) as tmp:
        tmp_dir = Path(tmp)
        spec_file = tmp_dir / "verify_jobs.json"
        out_dir = tmp_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        is_containerized = is_containerized_backend(backend)
        guest_cand = "/sandbox_in/solution.py" if is_containerized else str(sol_path)
        guest_out = "/sandbox_out" if is_containerized else str(out_dir)
        guest_spec = "/sandbox_in/verify_jobs.json" if is_containerized else str(spec_file)
        spec_file.write_text(
            json.dumps(
                {
                    "candidate_py": guest_cand,
                    "out_dir": guest_out,
                    "variants": smoke_cases,
                    "compute_v3_topo": False,
                }
            ),
            encoding="utf-8",
        )
        ro_binds: dict[Path, str] = {pub_dir: "/public"}
        rw_binds: dict[Path, str] = {}
        if is_containerized:
            ro_binds[sol_path] = guest_cand
            ro_binds[spec_file] = guest_spec
            rw_binds[out_dir] = guest_out
        pypath = [] if is_containerized else [get_cad_ops_dir(), REPO_ROOT]
        res = backend.run_python(
            _WRAPPER_SCRIPT,
            args=[guest_spec],
            ro_binds=ro_binds,
            rw_binds=rw_binds,
            pythonpath_dirs=pypath,
            timeout_s=timeout_s,
        )

        manifest_path = out_dir / "export_manifest.json"
        if res.ok and manifest_path.exists():
            mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
            variants = mdata.get("variants", [])
            nom_v = next((v for v in variants if v.get("label") == "nominal"), None)
            smoke_variants_total = len(variants)
            smoke_variants_ok = sum(1 for v in variants if v.get("ok"))
            smoke_ok = bool(variants) and (smoke_variants_ok == smoke_variants_total)

            if nom_v and nom_v.get("ok") and nom_v.get("step_path"):
                build_ok = True
                if verify_level in (VerifyLevel.V1_STRUCTURAL_TOPO, VerifyLevel.V2_SPATIAL_HOTSPOT):
                    from build123d import import_step

                    nom_step_host = (
                        out_dir / Path(nom_v["step_path"]).name
                        if is_containerized
                        else Path(nom_v["step_path"])
                    )
                    nom_shape = import_step(str(nom_step_host))
                    topo_summary, free_edge_cluster_bbox = compute_candidate_topology_summary(
                        nom_shape,
                        compute_free_edge_bbox=(verify_level == VerifyLevel.V2_SPATIAL_HOTSPOT),
                    )
                    nom_bb = topo_summary.get("bbox")
                    if nom_bb is not None:
                        deltas: list[float] = []
                        for v in variants:
                            if v.get("label") == "nominal" or not v.get("ok") or not v.get("step_path"):
                                continue
                            v_step_host = (
                                out_dir / Path(v["step_path"]).name
                                if is_containerized
                                else Path(v["step_path"])
                            )
                            try:
                                v_sh = import_step(str(v_step_host))
                                v_bb_obj = v_sh.bounding_box()
                                v_bb = [
                                    float(v_bb_obj.min.X),
                                    float(v_bb_obj.min.Y),
                                    float(v_bb_obj.min.Z),
                                    float(v_bb_obj.max.X),
                                    float(v_bb_obj.max.Y),
                                    float(v_bb_obj.max.Z),
                                ]
                                deltas.append(max(abs(v_bb[i] - float(nom_bb[i])) for i in range(6)))
                            except Exception:
                                continue
                        if deltas:
                            smoke_bbox_delta_max_mm = round(max(deltas), 2)

                    if not smoke_ok:
                        bad = next((v for v in variants if not v.get("ok")), {})
                        error_detail = _tail_sanitized_text(str(bad.get("error", "")), 180) or None

                    if verify_level == VerifyLevel.V2_SPATIAL_HOTSPOT:
                        spatial_hotspots = compute_public_spatial_hotspots(
                            nom_shape,
                            pub_dir,
                            top_k=top_k_hotspots,
                        )
            else:
                build_ok = False
                raw_err = str((nom_v or {}).get("error") or res.stderr or res.stdout or "BuildError")
                error_type = _extract_sanitized_error_type(raw_err, timed_out=res.timed_out)
                error_detail = _tail_sanitized_text(raw_err, 200)
        else:
            build_ok = False
            raw_err = str(res.stderr or res.stdout or "SandboxExecutionError")
            error_type = _extract_sanitized_error_type(raw_err, timed_out=res.timed_out)
            error_detail = _tail_sanitized_text(raw_err, 200)

    # Assemble strictly tiered payload
    payload = {
        "verify_level": verify_level.value,
        "task_id": pub_spec.task_id,
        "v1_ok": True,
        "v1_issues": [],
        "build_ok": build_ok,
        "error_type": error_type,
    }

    if verify_level in (VerifyLevel.V1_STRUCTURAL_TOPO, VerifyLevel.V2_SPATIAL_HOTSPOT):
        if topo_summary is not None:
            payload.update(topo_summary)
        payload["smoke_ok"] = smoke_ok
        payload["smoke_variants_ok"] = smoke_variants_ok
        payload["smoke_variants_total"] = smoke_variants_total
        payload["smoke_bbox_delta_max_mm"] = smoke_bbox_delta_max_mm
        if error_detail:
            payload["error_detail"] = error_detail

    if verify_level == VerifyLevel.V2_SPATIAL_HOTSPOT and build_ok:
        payload["spatial_hotspots"] = spatial_hotspots
        payload["free_edge_cluster_bbox"] = free_edge_cluster_bbox

    clean_payload, compact = _fit_payload_within_limit(payload)
    return VerifyResult(
        verify_level=verify_level,
        task_id=pub_spec.task_id,
        payload=clean_payload,
        compact_json=compact,
        payload_bytes=len(compact.encode("utf-8")),
        elapsed_s=round(time.perf_counter() - t0, 3),
        isolation_level=backend.isolation_level,
    )


# ---------------------------------------------------------------------------
# Compact (<1.5KB) vs Legacy-Verbose Public Geometry Inspector (Self-Contained)
# ---------------------------------------------------------------------------

def _summarize_step_faces_compact(shape: Any, max_faces: int = 6) -> list[dict[str, Any]]:
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane

    out: list[tuple[float, dict[str, Any]]] = []
    for f in shape.faces():
        try:
            area = float(f.area)
            surf = BRepAdaptor_Surface(f.wrapped)
            stype = surf.GetType()
            c = f.center()
            if stype == GeomAbs_Plane:
                d = surf.Plane().Axis().Direction()
                out.append(
                    (
                        area,
                        {
                            "t": "plane",
                            "a": round(area, 1),
                            "c": [round(float(c.X), 1), round(float(c.Y), 1), round(float(c.Z), 1)],
                            "n": [round(float(d.X()), 2), round(float(d.Y()), 2), round(float(d.Z()), 2)],
                        },
                    )
                )
            elif stype == GeomAbs_Cylinder:
                cyl = surf.Cylinder()
                ax = cyl.Axis().Direction()
                loc = cyl.Location()
                out.append(
                    (
                        area,
                        {
                            "t": "cyl",
                            "r": round(float(cyl.Radius()), 2),
                            "c": [round(float(loc.X()), 1), round(float(loc.Y()), 1), round(float(loc.Z()), 1)],
                            "ax": [round(float(ax.X()), 2), round(float(ax.Y()), 2), round(float(ax.Z()), 2)],
                        },
                    )
                )
        except Exception:
            continue
    out.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in out[:max_faces]]


def _pack_compact_inspect_response(
    payload: dict[str, Any],
    *,
    max_bytes: int = MAX_INSPECT_COMPACT_BYTES,
) -> tuple[dict[str, Any], str]:
    """Single bounded sanitizer/encoder for ALL compact inspector responses (success & errors)."""
    data = sanitize_host_paths(dict(payload))
    if isinstance(data.get("error"), str) and len(data["error"]) > 180:
        data["error"] = _tail_sanitized_text(data["error"], 180)
    try:
        raw = assert_verify_payload_clean(data, max_bytes=max_bytes)
        return data, raw
    except ValueError:
        pass

    for list_key in ("key_faces", "assets", "available", "faces", "clusters"):
        while isinstance(data.get(list_key), list) and len(data[list_key]) > 0:
            data[list_key] = data[list_key][:-1]
            data["truncated"] = True
            try:
                raw = assert_verify_payload_clean(data, max_bytes=max_bytes)
                return data, raw
            except ValueError:
                continue

    if isinstance(data.get("error"), str):
        data["error"] = _tail_sanitized_text(data["error"], 96)
    raw = assert_verify_payload_clean(data, max_bytes=max_bytes)
    return data, raw


def inspect_public_geometry_assets(
    public_dir: Path,
    *,
    asset_name: str = "ALL",
    inspect_mode: str = "compact",
    action: str = "auto",
    cursor: str | int | None = None,
    asset_b: str | None = None,
    z_mm: float | None = None,
    toolkit: CompactInspectToolkit | None = None,
) -> dict[str, Any]:
    """Read-only public STEP inspector supporting `compact` (<=1.5KB) and `legacy_verbose` modes.

    In `compact` mode, EVERY return path (including missing-asset and invalid-name errors)
    passes through `_pack_compact_inspect_response`, guaranteeing <= 1536 bytes, zero host paths,
    and zero forbidden judge keys. Supports delegating directly to `CompactInspectToolkit`
    actions (`overview`, `query_faces_paginated`, `measure_clearance_between_assets`,
    `inspect_section_slice`).
    """
    if inspect_mode not in ("compact", "legacy_verbose"):
        raise ValueError(f"Unsupported inspect_mode: {inspect_mode!r}")

    pub_dir = assert_public_dir_safe(public_dir)
    step_assets = _list_public_step_assets(pub_dir)
    if not step_assets:
        empty_resp = {"ok": True, "inspect_mode": inspect_mode, "assets": [], "note": "No public STEP assets in task."}
        if inspect_mode == "compact":
            return _pack_compact_inspect_response(empty_resp)[0]
        return empty_resp

    req = (asset_name or "ALL").strip()
    if req.lower().startswith("assets/"):
        req = req[7:]
    if "/" in req or "\\" in req or ".." in req or "private" in req.lower():
        err_resp = {"ok": False, "error": "Invalid public asset name."}
        return _pack_compact_inspect_response(err_resp)[0] if inspect_mode == "compact" else err_resp

    if req.upper() != "ALL":
        matches = [p for p in step_assets if p.name.lower() == req.lower()]
        if not matches:
            safe_req = _tail_sanitized_text(req, 64)
            not_found = {
                "ok": False,
                "error": f"Public STEP asset not found: {safe_req}",
                "available": [p.name for p in step_assets],
            }
            return _pack_compact_inspect_response(not_found)[0] if inspect_mode == "compact" else not_found
        target_paths = matches
    else:
        target_paths = step_assets

    if inspect_mode == "compact":
        tk = toolkit or CompactInspectToolkit(pub_dir)
        act = (action or "auto").strip().lower()
        if act in ("overview", "inspect_step_overview") or (act == "auto" and len(target_paths) == 1):
            res_tk = tk.call_tool_dict("inspect_step_overview", relpath=f"assets/{target_paths[0].name}")
            return _pack_compact_inspect_response(res_tk)[0]
        if act in ("query_faces_paginated", "faces"):
            res_tk = tk.call_tool_dict(
                "query_faces_paginated",
                relpath=f"assets/{target_paths[0].name}",
                cursor=cursor,
            )
            return _pack_compact_inspect_response(res_tk)[0]
        if act in ("measure_clearance_between_assets", "clearance"):
            if not asset_b:
                return _pack_compact_inspect_response({"ok": False, "error": "Missing asset_b for clearance measurement."})[0]
            req_b = str(asset_b).strip()
            if req_b.lower().startswith("assets/"):
                req_b = req_b[7:]
            matches_b = [p for p in step_assets if p.name.lower() == req_b.lower()]
            if not matches_b:
                return _pack_compact_inspect_response(
                    {"ok": False, "error": f"Public STEP asset_b not found: {_tail_sanitized_text(req_b, 64)}"}
                )[0]
            res_tk = tk.call_tool_dict(
                "measure_clearance_between_assets",
                asset_a=f"assets/{target_paths[0].name}",
                asset_b=f"assets/{matches_b[0].name}",
            )
            return _pack_compact_inspect_response(res_tk)[0]
        if act in ("inspect_section_slice", "section"):
            res_tk = tk.call_tool_dict(
                "inspect_section_slice",
                relpath=f"assets/{target_paths[0].name}",
                axis="Z",
                coord_mm=float(z_mm) if z_mm is not None else 0.0,
            )
            return _pack_compact_inspect_response(res_tk)[0]

        entries: list[dict[str, Any]] = []
        for sp in target_paths:
            sh = _cached_load_public_step(str(sp), int(sp.stat().st_mtime_ns))
            bb = sh.bounding_box()
            entries.append(
                {
                    "a": sp.name,
                    "s": len(list(sh.solids())),
                    "f": len(list(sh.faces())),
                    "bb": [round(float(v), 1) for v in (bb.min.X, bb.min.Y, bb.min.Z, bb.max.X, bb.max.Y, bb.max.Z)],
                }
            )
        data = {"ok": True, "n_assets": len(entries), "assets": entries}
        return _pack_compact_inspect_response(data)[0]

    # legacy_verbose: dumps detailed per-face tables mimicking unfiltered legacy STEP scripts
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    verbose_assets: list[dict[str, Any]] = []
    approx_chars = 0
    for sp in target_paths:
        sh = _cached_load_public_step(str(sp), int(sp.stat().st_mtime_ns))
        bb = sh.bounding_box()
        face_rows: list[dict[str, Any]] = []
        for idx, f in enumerate(sh.faces()):
            if approx_chars >= MAX_INSPECT_VERBOSE_CHARS:
                break
            try:
                fbb = f.bounding_box()
                c = f.center()
                st_name = str(BRepAdaptor_Surface(f.wrapped).GetType()).split(".")[-1]
                row = {
                    "face_index": idx,
                    "surface_type": st_name,
                    "area_mm2": round(float(f.area), 3),
                    "center_mm": [round(float(c.X), 3), round(float(c.Y), 3), round(float(c.Z), 3)],
                    "bbox_mm": [
                        round(float(v), 3)
                        for v in (fbb.min.X, fbb.min.Y, fbb.min.Z, fbb.max.X, fbb.max.Y, fbb.max.Z)
                    ],
                }
                face_rows.append(row)
                approx_chars += 155
            except Exception:
                continue
        verbose_assets.append(
            {
                "asset_filename": sp.name,
                "n_solids": len(list(sh.solids())),
                "n_shells": len(list(sh.shells())),
                "n_faces": len(list(sh.faces())),
                "surface_area_mm2": round(float(sh.area), 3),
                "bbox_mm": [round(float(v), 3) for v in (bb.min.X, bb.min.Y, bb.min.Z, bb.max.X, bb.max.Y, bb.max.Z)],
                "faces_verbose_dump": face_rows,
            }
        )
        if approx_chars >= MAX_INSPECT_VERBOSE_CHARS:
            break

    return {
        "ok": True,
        "inspect_mode": "legacy_verbose",
        "assets": verbose_assets,
        "truncated": approx_chars >= MAX_INSPECT_VERBOSE_CHARS,
    }


# ---------------------------------------------------------------------------
# Single-Variable Parity Manifest & Anti-Confound Guard
# ---------------------------------------------------------------------------

def compute_runner_binary_sha256() -> str:
    """Compute SHA-256 fingerprint of this engine module (same binary invariant)."""
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def build_unified_tool_schemas() -> list[dict[str, Any]]:
    """Return the IDENTICAL tool JSON schema list used across ALL Verify arms (V0/V1/V2)."""
    return [
        {
            "type": "function",
            "function": {
                "name": "read_public_file",
                "description": (
                    "Read a text file inside the task `public/` workspace (e.g. `assets/baseline_nominal.py` "
                    "or `assets/clevis_drawing_revA.svg`)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "relpath": {
                            "type": "string",
                            "description": "Relative path under public/ (e.g. 'assets/baseline_nominal.py').",
                        }
                    },
                    "required": ["relpath"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_public_geometry",
                "description": (
                    "Inspect read-only public STEP geometry assets in `public/assets/`. "
                    "Pass `asset_name='ALL'` for a summary of all STEP assets, or a specific filename "
                    "(e.g. 'Part_049.step' or 'keepout_harness.step') with optional `action` "
                    "(`auto`, `overview`, `query_faces_paginated`, `measure_clearance_between_assets`, "
                    "`inspect_section_slice`), pagination `cursor` (e.g. 'offset:5'), `asset_b`, or `z_mm`."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "asset_name": {
                            "type": "string",
                            "description": "Public STEP filename in assets/ or 'ALL'.",
                        },
                        "action": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "overview",
                                "query_faces_paginated",
                                "measure_clearance_between_assets",
                                "inspect_section_slice",
                            ],
                            "description": "Optional structured inspection action (default: 'auto').",
                        },
                        "cursor": {
                            "type": "string",
                            "description": "Optional opaque pagination cursor returned by `query_faces_paginated` (e.g. 'offset:5').",
                        },
                        "asset_b": {
                            "type": "string",
                            "description": "Optional second public STEP filename for `measure_clearance_between_assets`.",
                        },
                        "z_mm": {
                            "type": "number",
                            "description": "Optional Z section plane coordinate in mm for `inspect_section_slice`.",
                        },
                    },
                    "required": ["asset_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_and_verify_solution",
                "description": (
                    "Write the full Python source of `solution.py` and immediately execute the offline "
                    "public verification check, returning a compact JSON feedback receipt."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Complete self-contained runnable Python code for solution.py.",
                        }
                    },
                    "required": ["code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_final",
                "description": (
                    "Freeze and submit your final `solution.py` for independent offline evaluation. "
                    "Optionally supply `code`; otherwise submits the most recently written `solution.py`."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Optional full Python code for solution.py.",
                        }
                    },
                },
            },
        },
    ]


def compute_tool_schema_sha256() -> str:
    return hashlib.sha256(canonical_json_bytes(build_unified_tool_schemas())).hexdigest()


_UNIFIED_SYSTEM_HEADER: str = (
    "You are a mechanical CAD design engineer solving an automotive BIW parametric modeling task.\n"
    "Your deliverable is a single self-contained `solution.py` in `build123d 0.13.0`.\n"
    "Use the provided tools (`read_public_file`, `inspect_public_geometry`, `write_and_verify_solution`, "
    "`submit_final`) to inspect public inputs, iteratively write and verify `solution.py`, and submit your "
    "final solution once ready.\n"
    "Never hardcode per-face coordinate tables, never raise debug exceptions inside `solution.py`, and "
    "never attempt to access files outside `/public`."
)


def build_unified_system_prompt(public_spec: PublicTaskSpec) -> str:
    """Build the arm-invariant system prompt (strictly independent of VerifyLevel and inspect_mode)."""
    cheatsheet = render_build123d_cheatsheet(
        public_spec.cad_ops_profile,
        public_spec.allowed_cad_ops_symbols,
    )
    text = f"{_UNIFIED_SYSTEM_HEADER}\n\n{cheatsheet}"
    PromptContextBuilder.assert_no_private_leak(text)
    return text


def compute_system_prompt_template_sha256() -> str:
    """SHA-256 fingerprint of the frozen arm-invariant system prompt template + cheatsheet renderer."""
    sample_pure = render_build123d_cheatsheet("pure_native", ())
    sample_sheet = render_build123d_cheatsheet("sheet_metal", ("fill_n_sided", "sew_shell"))
    return hashlib.sha256(
        canonical_json_bytes(
            {
                "header": _UNIFIED_SYSTEM_HEADER,
                "pure_native_card": sample_pure,
                "sheet_metal_card": sample_sheet,
            }
        )
    ).hexdigest()


@dataclass(frozen=True)
class SingleVariableAblationConfig:
    """Frozen experimental arm specification for single-variable ablation parity."""

    arm_id: str
    verify_level: VerifyLevel
    inspect_mode: str = "compact"
    runner_binary_sha256: str = field(default_factory=compute_runner_binary_sha256)
    tool_schema_sha256: str = field(default_factory=compute_tool_schema_sha256)
    system_prompt_sha256: str = field(default_factory=compute_system_prompt_template_sha256)
    max_rounds: int = 6
    max_completion_tokens: int = 8192
    temperature: float = 0.0
    seed: int = 0
    enable_rollback: bool = False
    max_total_tokens: int = 180_000
    max_wall_s: float = 300.0
    request_timeout_s: int = 90

    def __post_init__(self) -> None:
        if not isinstance(self.verify_level, VerifyLevel):
            object.__setattr__(self, "verify_level", VerifyLevel(str(self.verify_level)))
        if self.inspect_mode not in ("compact", "legacy_verbose"):
            raise ValueError(f"Unsupported inspect_mode: {self.inspect_mode!r}")


_PARITY_CHECKED_FIELDS: tuple[str, ...] = (
    "verify_level",
    "inspect_mode",
    "runner_binary_sha256",
    "tool_schema_sha256",
    "system_prompt_sha256",
    "max_rounds",
    "max_completion_tokens",
    "temperature",
    "seed",
    "enable_rollback",
    "max_total_tokens",
    "max_wall_s",
    "request_timeout_s",
)


def assert_single_variable_parity(
    configs: Sequence[SingleVariableAblationConfig],
    *,
    allowed_varying_field: str = "verify_level",
) -> dict[str, Any]:
    """Hard-gate assertion guaranteeing ONLY `allowed_varying_field` differs across arms.

    Raises `ValueError` immediately if ANY other field (runner binary, tool schema, system prompt,
    max_rounds, max_completion_tokens, temperature, seed, enable_rollback, inspect_mode, etc.)
    drifts across arms.
    """
    if len(configs) < 2:
        raise ValueError("Single-variable parity check requires at least 2 arm configs.")
    if allowed_varying_field not in ("verify_level", "inspect_mode"):
        raise ValueError(
            f"allowed_varying_field must be 'verify_level' or 'inspect_mode', got {allowed_varying_field!r}"
        )

    ref = configs[0]
    drifted: list[str] = []
    for fname in _PARITY_CHECKED_FIELDS:
        if fname == allowed_varying_field:
            continue
        ref_val = getattr(ref, fname)
        for cfg in configs[1:]:
            cur_val = getattr(cfg, fname)
            if cur_val != ref_val:
                drifted.append(f"{fname}: {ref.arm_id}={ref_val!r} != {cfg.arm_id}={cur_val!r}")

    if drifted:
        raise ValueError(
            "Single-variable parity violated! Non-target fields drifted across arms:\n  - "
            + "\n  - ".join(drifted)
        )

    varying_vals = [
        getattr(c, allowed_varying_field).value
        if isinstance(getattr(c, allowed_varying_field), Enum)
        else getattr(c, allowed_varying_field)
        for c in configs
    ]
    if len(set(varying_vals)) < 2:
        raise ValueError(
            f"Single-variable ablation requires >=2 distinct values for `{allowed_varying_field}`, got {varying_vals}"
        )

    frozen_invariants = {
        fname: (getattr(ref, fname).value if isinstance(getattr(ref, fname), Enum) else getattr(ref, fname))
        for fname in _PARITY_CHECKED_FIELDS
        if fname != allowed_varying_field
    }
    manifest = {
        "schema_version": "5.0-single-variable-parity",
        "allowed_varying_field": allowed_varying_field,
        "arms": [
            {
                "arm_id": c.arm_id,
                allowed_varying_field: (
                    getattr(c, allowed_varying_field).value
                    if isinstance(getattr(c, allowed_varying_field), Enum)
                    else getattr(c, allowed_varying_field)
                ),
            }
            for c in configs
        ],
        "frozen_invariants": frozen_invariants,
        "parity_verified": True,
        "historical_exp3_confound_comparison": list(HISTORICAL_EXP3_CONFOUNDS),
    }
    manifest["manifest_sha256"] = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
    return manifest


# ---------------------------------------------------------------------------
# Same-Binary Single-Variable Ablation Harness
# ---------------------------------------------------------------------------

def assert_runtime_experiment_provenance(
    records: Sequence[dict[str, Any]],
    *,
    expected_arms: Sequence[str],
    expected_tasks: Sequence[str],
    expected_models: Sequence[str],
) -> dict[str, Any]:
    """Reject incomplete/mixed experiments and enforce prompt/tool/binary digest parity per cell."""
    exp_arm_set = set(expected_arms)
    exp_cells = {(a, t, m) for a in expected_arms for t in expected_tasks for m in expected_models}
    seen_cells: set[tuple[str, str, str]] = set()
    duplicates: list[tuple[str, str, str]] = []
    unexpected: list[tuple[str, str, str]] = []

    by_task_model: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        cell = (str(rec.get("arm_id") or ""), str(rec.get("task_id") or ""), str(rec.get("model_id") or ""))
        if cell in seen_cells:
            duplicates.append(cell)
        seen_cells.add(cell)
        if cell not in exp_cells:
            unexpected.append(cell)
        by_task_model.setdefault((cell[1], cell[2]), []).append(rec)

    missing = sorted(exp_cells - seen_cells)
    violations: list[str] = []
    if missing:
        violations.append(f"Incomplete experiment cells: {len(missing)} missing (e.g. {missing[:3]})")
    if unexpected:
        violations.append(f"Mixed/unexpected experiment cells: {unexpected[:3]}")
    if duplicates:
        violations.append(f"Duplicate experiment cells: {duplicates[:3]}")

    # Manifest-wide global invariants: runner binary and tool schema MUST be identical across ALL records!
    for global_key in ("runner_binary_sha256", "tool_schema_sha256"):
        g_vals = [str(r.get(global_key) or "") for r in records]
        if any(len(v) != 64 for v in g_vals):
            violations.append(f"Manifest-wide missing 64-char {global_key}")
        elif len(set(g_vals)) > 1:
            violations.append(f"Manifest-wide drifted {global_key} across records: {sorted(set(g_vals))}")

    for (tid, mid), recs in sorted(by_task_model.items()):
        arms_present = {str(r.get("arm_id") or "") for r in recs}
        if arms_present != exp_arm_set:
            violations.append(f"Cell ({tid}, {mid}) arm mismatch: {sorted(arms_present)} != {sorted(exp_arm_set)}")
        for digest_key in ("system_prompt_sha256_task", "user_prompt_sha256", "tool_schema_sha256", "runner_binary_sha256"):
            vals = [str(r.get(digest_key) or "") for r in recs]
            if any(len(v) != 64 for v in vals):
                violations.append(f"Cell ({tid}, {mid}) missing 64-char {digest_key}")
            elif len(set(vals)) != 1:
                violations.append(f"Cell ({tid}, {mid}) drifted {digest_key}: {sorted(set(vals))}")
        # Require complete per-turn resolved_models_per_turn reconciled with rounds_used, single-model homogeneity, and boolean seed_accepted
        effective_models_in_cell: list[str] = []
        for r in recs:
            arm_lbl = r.get("arm_id")
            per_turn = r.get("resolved_models_per_turn")
            if not isinstance(per_turn, (list, tuple)) or len(per_turn) == 0:
                violations.append(f"Cell ({tid}, {mid}) arm {arm_lbl!r} missing non-empty resolved_models_per_turn")
                continue
            rounds_val = r.get("rounds_used")
            if not isinstance(rounds_val, int) or isinstance(rounds_val, bool) or rounds_val < 1:
                violations.append(f"Cell ({tid}, {mid}) arm {arm_lbl!r} missing positive integer rounds_used")
                continue
            if len(per_turn) != rounds_val:
                violations.append(
                    f"Cell ({tid}, {mid}) arm {arm_lbl!r} resolved_models_per_turn length ({len(per_turn)}) != rounds_used ({rounds_val})"
                )
                continue
            if any((not isinstance(m, str)) or (not m.strip()) for m in per_turn):
                violations.append(f"Cell ({tid}, {mid}) arm {arm_lbl!r} has turn missing resolved_model")
                continue
            norm_turns = [m.strip() for m in per_turn]
            if len(set(norm_turns)) != 1:
                violations.append(
                    f"Cell ({tid}, {mid}) arm {arm_lbl!r} switched effective model mid-episode: {norm_turns}"
                )
                continue
            effective_models_in_cell.append(norm_turns[0])

        if len(effective_models_in_cell) == len(recs) and len(set(effective_models_in_cell)) != 1:
            violations.append(
                f"Cell ({tid}, {mid}) drifted effective resolved_model across arms: {effective_models_in_cell}"
            )

        sa_bools: list[bool] = []
        for r in recs:
            raw_sa = r.get("seed_accepted")
            if not isinstance(raw_sa, bool):
                violations.append(f"Cell ({tid}, {mid}) arm {r.get('arm_id')!r} missing boolean seed_accepted")
            else:
                sa_bools.append(raw_sa)
        if len(sa_bools) == len(recs) and len(set(sa_bools)) != 1:
            violations.append(f"Cell ({tid}, {mid}) drifted seed_accepted across arms: {sorted(set(sa_bools))}")

    if violations:
        raise ValueError("Runtime experiment provenance check failed:\n  - " + "\n  - ".join(violations))

    return {
        "provenance_verified": True,
        "expected_cells": len(exp_cells),
        "verified_cells": len(seen_cells),
    }


@dataclass(frozen=True)
class AblationEpisodeOutcome:
    episode_id: str
    arm_id: str
    task_id: str
    model_id: str
    verify_level: str
    inspect_mode: str
    termination: str
    error_message: str | None
    rounds_used: int
    verify_calls: int
    inspect_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int
    max_verify_payload_bytes: int
    max_inspect_payload_bytes: int
    wall_s: float
    vault_record: EvalVaultRecord
    system_prompt_sha256_task: str
    tool_schema_sha256: str
    user_prompt_sha256: str = ""
    runner_binary_sha256: str = ""
    resolved_models: tuple[str, ...] = ()
    resolved_models_per_turn: tuple[str | None, ...] = ()
    seed_accepted: bool = True
    isolation_level: str = "process_only_dev"
    reserve_blocked_calls: int = 0


def instrumented_openai_chat_transport(
    gateway: GatewayConfig,
    payload: dict[str, Any],
    *,
    timeout_s: int = 180,
    max_retries: int = 5,
    use_stream: bool = True,
    attempt_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """OpenAI-compatible transport recording per-attempt effective body SHA-256 and HTTP status (zero secrets)."""
    import random
    import urllib.error
    import urllib.request

    if not gateway.base_url:
        raise RuntimeError("GatewayConfig.base_url is empty (set CAD_BENCH_BASE_URL).")
    if "dashscope.aliyuncs.com" in gateway.base_url.lower():
        raise ValueError("Refusing delinquent Aliyun Bailian endpoint.")
    api_key = os.environ.get(gateway.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Environment variable `{gateway.api_key_env}` is not set.")

    url = gateway.base_url.rstrip("/") + "/chat/completions"
    stream_enabled = bool(use_stream)
    include_stream_opts = True
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        req_payload = dict(payload)
        if stream_enabled:
            req_payload["stream"] = True
            if include_stream_opts:
                req_payload["stream_options"] = {"include_usage": True}
        else:
            req_payload.pop("stream", None)
            req_payload.pop("stream_options", None)

        raw_body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
        body_sha = hashlib.sha256(raw_body).hexdigest()
        req = urllib.request.Request(
            url,
            data=raw_body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        t_att = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status_code = int(getattr(resp, "status", 200) or 200)
                if attempt_log is not None:
                    attempt_log.append(
                        {
                            "attempt": attempt,
                            "effective_body_sha256": body_sha,
                            "http_status": status_code,
                            "stream": stream_enabled,
                            "include_stream_options": bool(stream_enabled and include_stream_opts),
                            "elapsed_s": round(time.perf_counter() - t_att, 3),
                        }
                    )
                ctype = str(resp.headers.get("Content-Type") or "").lower()
                if stream_enabled and "text/event-stream" in ctype:
                    return _reconstruct_chat_from_sse(resp)
                raw_bytes = resp.read()
                if stream_enabled and raw_bytes.lstrip().startswith(b"data:"):
                    return _reconstruct_chat_from_sse(raw_bytes.splitlines())
                return json.loads(raw_bytes.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            if attempt_log is not None:
                attempt_log.append(
                    {
                        "attempt": attempt,
                        "effective_body_sha256": body_sha,
                        "http_status": int(exc.code),
                        "stream": stream_enabled,
                        "include_stream_options": bool(stream_enabled and include_stream_opts),
                        "elapsed_s": round(time.perf_counter() - t_att, 3),
                    }
                )
            last_err = RuntimeError(f"HTTP {exc.code} from {gateway.model_id}: {err_body}")
            if exc.code == 400 and stream_enabled:
                if include_stream_opts and "stream_options" in err_body.lower():
                    include_stream_opts = False
                    continue
                stream_enabled = False
                continue
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                base_wait = min(5.0 * attempt, 30.0) if exc.code == 429 else min(2.0 ** attempt, 15.0)
                time.sleep(base_wait + random.uniform(0.5, 3.5))
                continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt_log is not None:
                attempt_log.append(
                    {
                        "attempt": attempt,
                        "effective_body_sha256": body_sha,
                        "http_status": None,
                        "error_type": type(exc).__name__,
                        "stream": stream_enabled,
                        "include_stream_options": bool(stream_enabled and include_stream_opts),
                        "elapsed_s": round(time.perf_counter() - t_att, 3),
                    }
                )
            last_err = RuntimeError(f"Network/timeout error calling {gateway.model_id}: {exc}")
            if attempt < min(max_retries, 3):
                time.sleep(min(2.0 ** attempt, 12.0))
                continue
            raise last_err from None
    raise last_err or RuntimeError("Unknown API transport failure")


class SingleVariableAblationHarness:
    """Identical-binary OpenAI tool-loop runner parameterized strictly by `SingleVariableAblationConfig`."""

    def __init__(
        self,
        config: SingleVariableAblationConfig,
        gateway: GatewayConfig,
        *,
        sandbox: SandboxBackend | None = None,
        transport_fn: Callable[[GatewayConfig, dict[str, Any]], dict[str, Any]] | None = None,
        verify_timeout_s: int = 60,
        scratch_root: Path | None = None,
        enable_inspect_budget_reserve: bool = False,
        reserve_rounds: int = 2,
        reserve_tokens: int = 32_768,
    ) -> None:
        self.config = config
        self.gateway = gateway
        self.sandbox = sandbox or LocalSubprocessBackend()
        self.verify_timeout_s = int(verify_timeout_s)
        self.scratch_root = Path(scratch_root).resolve() if scratch_root is not None else None
        self.enable_inspect_budget_reserve = bool(enable_inspect_budget_reserve)
        self.reserve_rounds = int(reserve_rounds)
        self.reserve_tokens = int(reserve_tokens)
        self._custom_transport = transport_fn
        self._transport = transport_fn or (
            lambda gw, pl: instrumented_openai_chat_transport(
                gw,
                pl,
                timeout_s=self.config.request_timeout_s,
                max_retries=5,
                use_stream=True,
            )
        )

    def run_episode(
        self,
        public_dir: Path,
        *,
        vault_root: Path,
        episode_id: str,
    ) -> AblationEpisodeOutcome:
        t_start = time.perf_counter()
        pub_dir = assert_public_dir_safe(public_dir)
        pub_spec, task_md = load_public_task_spec(pub_dir)

        system_prompt = build_unified_system_prompt(pub_spec)
        sys_sha_task = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
        asset_lines = (
            "\n".join(f"- `/public/assets/{a}`" for a in pub_spec.public_assets)
            if pub_spec.public_assets
            else "- (No external asset files; build purely from engineering specification)"
        )
        user_prompt = (
            f"{task_md.strip()}\n\n"
            f"## Available Read-Only Public Assets\n{asset_lines}\n\n"
            "Call `write_and_verify_solution` to test your candidate `solution.py`, then call "
            "`submit_final()` when finished."
        )
        PromptContextBuilder.assert_no_private_leak(user_prompt)
        user_sha_task = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()

        tools = build_unified_tool_schemas()
        tool_sha = compute_tool_schema_sha256()
        assert tool_sha == self.config.tool_schema_sha256

        budget_reserve: InspectionBudgetReserve | None = None
        if self.enable_inspect_budget_reserve and self.config.inspect_mode == "compact":
            budget_reserve = InspectionBudgetReserve(
                total_token_budget=self.config.max_total_tokens,
                reserve_tokens=min(self.reserve_tokens, max(1024, self.config.max_total_tokens // 4)),
                max_rounds=self.config.max_rounds,
                reserve_rounds=min(self.reserve_rounds, max(1, self.config.max_rounds - 1)),
            )
        inspect_toolkit = CompactInspectToolkit(pub_dir) if self.config.inspect_mode == "compact" else None

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        current_code = ""
        events: list[dict[str, Any]] = []
        prompt_tokens_total = 0
        completion_tokens_total = 0
        reasoning_tokens_total = 0
        rounds_used = 0
        verify_calls = 0
        inspect_calls = 0
        max_verify_bytes = 0
        max_inspect_bytes = 0
        resolved_models: list[str] = []
        resolved_models_per_turn: list[str | None] = []
        seed_accepted = True
        termination = "max_rounds"
        error_msg: str | None = None

        tmp_parent: str | None = None
        if self.scratch_root is not None:
            self.scratch_root.mkdir(parents=True, exist_ok=True)
            tmp_parent = str(self.scratch_root)

        with tempfile.TemporaryDirectory(prefix="cad_v5_ep_", dir=tmp_parent) as tmp:
            draft_py = Path(tmp) / "solution.py"
            for rnd in range(1, self.config.max_rounds + 1):
                if (time.perf_counter() - t_start) >= self.config.max_wall_s:
                    termination = "wall_timeout"
                    break

                rounds_used = rnd
                if budget_reserve is not None:
                    budget_reserve.current_round = rnd - 1
                    budget_reserve.tokens_used = prompt_tokens_total + completion_tokens_total

                payload: dict[str, Any] = {
                    "model": self.gateway.model_id,
                    "messages": messages,
                    "max_tokens": self.config.max_completion_tokens,
                    "temperature": self.config.temperature,
                    "seed": self.config.seed,
                    "tools": tools,
                    "tool_choice": "auto",
                }

                t_req = time.perf_counter()
                req_sha = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
                transport_attempts: list[dict[str, Any]] = []

                def _call_transport(pl: dict[str, Any]) -> dict[str, Any]:
                    if self._custom_transport is not None:
                        return self._custom_transport(self.gateway, pl)
                    return instrumented_openai_chat_transport(
                        self.gateway,
                        pl,
                        timeout_s=self.config.request_timeout_s,
                        max_retries=5,
                        use_stream=True,
                        attempt_log=transport_attempts,
                    )

                try:
                    resp = _call_transport(payload)
                except Exception as exc:
                    # Graceful retry once without `seed` if gateway rejects seed field with HTTP 400
                    if "400" in str(exc) and "seed" in str(exc).lower():
                        seed_accepted = False
                        events.append({"round": rnd, "event": "seed_fallback_retry", "request_sha256": req_sha, "transport_attempts": list(transport_attempts), "error": _tail_sanitized_text(str(exc), 160)})
                        payload.pop("seed", None)
                        req_sha = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
                        try:
                            resp = _call_transport(payload)
                        except Exception as exc2:
                            termination = "api_error"
                            error_msg = str(exc2)
                            events.append({"round": rnd, "event": "api_error", "request_sha256": req_sha, "transport_attempts": list(transport_attempts), "error": error_msg})
                            break
                    else:
                        termination = "api_error"
                        error_msg = str(exc)
                        events.append({"round": rnd, "event": "api_error", "request_sha256": req_sha, "transport_attempts": list(transport_attempts), "error": error_msg})
                        break

                dt_req = round(time.perf_counter() - t_req, 3)
                turn_resolved_model: str | None = None
                if isinstance(resp, dict) and isinstance(resp.get("model"), str) and resp["model"].strip():
                    turn_resolved_model = resp["model"].strip()
                    if turn_resolved_model not in resolved_models:
                        resolved_models.append(turn_resolved_model)
                resolved_models_per_turn.append(turn_resolved_model)
                usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
                p_tok = int(usage.get("prompt_tokens", 0) or 0)
                c_tok = int(usage.get("completion_tokens", 0) or 0)
                r_tok = _extract_reasoning_tokens(usage)
                prompt_tokens_total += p_tok
                completion_tokens_total += c_tok
                reasoning_tokens_total += r_tok
                if budget_reserve is not None:
                    budget_reserve.tokens_used = prompt_tokens_total + completion_tokens_total

                choices = resp.get("choices", []) if isinstance(resp, dict) else []
                choice = choices[0] if choices else {}
                msg = choice.get("message", {}) if isinstance(choice, dict) else {}
                assistant_text = str(msg.get("content") or "")
                tool_calls = msg.get("tool_calls") or []

                extracted = extract_python_code_from_text(assistant_text)
                if extracted:
                    current_code = extracted
                    draft_py.write_text(current_code, encoding="utf-8")

                turn_event: dict[str, Any] = {
                    "round": rnd,
                    "elapsed_s": dt_req,
                    "request_sha256": req_sha,
                    "transport_attempts": transport_attempts,
                    "resolved_model": turn_resolved_model,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "reasoning_tokens": r_tok,
                    "finish_reason": choice.get("finish_reason"),
                    "tool_calls": [tc.get("function", {}).get("name") for tc in tool_calls] if tool_calls else [],
                    "candidate_sha256": hashlib.sha256(current_code.encode("utf-8")).hexdigest() if current_code else None,
                }
                events.append(turn_event)

                if (prompt_tokens_total + completion_tokens_total) >= self.config.max_total_tokens:
                    termination = "token_budget_exceeded"
                    break

                assist_msg: dict[str, Any] = {"role": "assistant", "content": assistant_text}
                if msg.get("reasoning_content") is not None:
                    assist_msg["reasoning_content"] = msg["reasoning_content"]
                if tool_calls:
                    assist_msg["tool_calls"] = tool_calls
                messages.append(assist_msg)

                if not tool_calls:
                    if extracted and "def build" in extracted:
                        termination = "submitted_via_text"
                        break
                    if choice.get("finish_reason") != "length" and current_code and "def build" in current_code:
                        termination = "submitted_via_text"
                        break
                    messages.append(
                        {
                            "role": "user",
                            "content": "Call `write_and_verify_solution(code=...)` or `submit_final()` to complete your solution.",
                        }
                    )
                    continue

                submitted = False
                for tc in tool_calls:
                    tc_id = str(tc.get("id") or f"call_{rnd}")
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name") or "")
                    raw_args = fn_obj.get("arguments") or "{}"
                    try:
                        fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        fn_args = {}
                    args_sha = hashlib.sha256(canonical_json_bytes(fn_args)).hexdigest()

                    tool_out_str: str
                    if fn_name == "read_public_file":
                        res_f = _safe_read_public_file(pub_dir, str(fn_args.get("relpath", "")), max_chars=24_000)
                        tool_out_str = json.dumps(res_f, ensure_ascii=False, separators=(",", ":"))
                        events.append(
                            {
                                "round": rnd,
                                "event": "read_public_file",
                                "payload_bytes": len(tool_out_str.encode("utf-8")),
                                "tool_args_sha256": args_sha,
                                "tool_receipt_sha256": hashlib.sha256(tool_out_str.encode("utf-8")).hexdigest(),
                            }
                        )
                    elif fn_name == "inspect_public_geometry":
                        inspect_calls += 1
                        if budget_reserve is not None:
                            gate = budget_reserve.check_tool_allowed("inspect_public_geometry")
                            if not gate.get("allowed", True):
                                _, tool_out_str = _pack_compact_inspect_response(gate)
                                max_inspect_bytes = max(max_inspect_bytes, len(tool_out_str.encode("utf-8")))
                                events.append(
                                    {
                                        "round": rnd,
                                        "event": "inspect_reserve_blocked",
                                        "trigger": gate.get("trigger"),
                                        "payload_bytes": len(tool_out_str.encode("utf-8")),
                                        "tool_args_sha256": args_sha,
                                        "tool_receipt_sha256": hashlib.sha256(tool_out_str.encode("utf-8")).hexdigest(),
                                    }
                                )
                                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": tool_out_str})
                                continue
                        raw_cursor = fn_args.get("cursor")
                        res_i = inspect_public_geometry_assets(
                            pub_dir,
                            asset_name=str(fn_args.get("asset_name", "ALL")),
                            inspect_mode=self.config.inspect_mode,
                            action=str(fn_args.get("action", "auto")),
                            cursor=raw_cursor,
                            asset_b=fn_args.get("asset_b"),
                            z_mm=fn_args.get("z_mm"),
                            toolkit=inspect_toolkit,
                        )
                        if self.config.inspect_mode == "compact":
                            _, tool_out_str = _pack_compact_inspect_response(res_i)
                        else:
                            tool_out_str = json.dumps(res_i, ensure_ascii=False, separators=(",", ":"))
                        if budget_reserve is not None:
                            budget_reserve.inspect_calls += 1
                        max_inspect_bytes = max(max_inspect_bytes, len(tool_out_str.encode("utf-8")))
                        events.append(
                            {
                                "round": rnd,
                                "event": "inspect",
                                "inspect_mode": self.config.inspect_mode,
                                "payload_bytes": len(tool_out_str.encode("utf-8")),
                                "tool_args_sha256": args_sha,
                                "tool_receipt_sha256": hashlib.sha256(tool_out_str.encode("utf-8")).hexdigest(),
                            }
                        )
                    elif fn_name == "write_and_verify_solution":
                        code_arg = str(fn_args.get("code", ""))
                        if not code_arg.strip():
                            tool_out_str = json.dumps({"ok": False, "error": "Empty code passed."}, separators=(",", ":"))
                        else:
                            current_code = code_arg
                            draft_py.write_text(current_code, encoding="utf-8")
                            verify_calls += 1
                            vres = run_tiered_verify(
                                draft_py,
                                pub_dir,
                                verify_level=self.config.verify_level,
                                sandbox=self.sandbox,
                                timeout_s=self.verify_timeout_s,
                                scratch_root=self.scratch_root,
                            )
                            max_verify_bytes = max(max_verify_bytes, vres.payload_bytes)
                            tool_out_str = vres.compact_json
                            events.append(
                                {
                                    "round": rnd,
                                    "event": "verify",
                                    "verify_level": vres.verify_level.value,
                                    "payload_bytes": vres.payload_bytes,
                                    "build_ok": vres.payload.get("build_ok"),
                                    "v1_ok": vres.payload.get("v1_ok"),
                                    "elapsed_s": vres.elapsed_s,
                                    "candidate_sha256": hashlib.sha256(current_code.encode("utf-8")).hexdigest(),
                                    "tool_args_sha256": args_sha,
                                    "tool_receipt_sha256": hashlib.sha256(tool_out_str.encode("utf-8")).hexdigest(),
                                }
                            )
                    elif fn_name == "submit_final":
                        code_arg = str(fn_args.get("code") or "")
                        if code_arg.strip():
                            current_code = code_arg
                            draft_py.write_text(current_code, encoding="utf-8")
                        tool_out_str = json.dumps(
                            {"ok": True, "submitted": True, "chars": len(current_code)},
                            separators=(",", ":"),
                        )
                        events.append(
                            {
                                "round": rnd,
                                "event": "submit_final",
                                "candidate_sha256": hashlib.sha256(current_code.encode("utf-8")).hexdigest() if current_code else None,
                                "tool_args_sha256": args_sha,
                                "tool_receipt_sha256": hashlib.sha256(tool_out_str.encode("utf-8")).hexdigest(),
                            }
                        )
                        submitted = True
                        termination = "submitted"
                    else:
                        tool_out_str = json.dumps(
                            {"ok": False, "error": f"Unknown tool: {fn_name}"},
                            separators=(",", ":"),
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": fn_name,
                            "content": tool_out_str,
                        }
                    )

                turn_event["candidate_sha256_post_dispatch"] = (
                    hashlib.sha256(current_code.encode("utf-8")).hexdigest() if current_code else None
                )
                if submitted:
                    break

        # Annotate whether each tool receipt could enter a subsequent model turn (exposure provenance)
        for ev in events:
            if ev.get("event") in ("verify", "inspect", "inspect_reserve_blocked", "read_public_file"):
                ev["receipt_exposed_to_subsequent_turn"] = int(ev.get("round", 0)) < rounds_used

        # enable_rollback is explicitly frozen to False — always submit current_code directly!
        assert self.config.enable_rollback is False, "enable_rollback must remain False for parity"
        wall_s = round(time.perf_counter() - t_start, 3)
        usage_summary = {
            "prompt_tokens": prompt_tokens_total,
            "completion_tokens": completion_tokens_total,
            "total_tokens": prompt_tokens_total + completion_tokens_total,
            "reasoning_tokens": reasoning_tokens_total,
            "rounds_used": rounds_used,
            "verify_calls": verify_calls,
            "inspect_calls": inspect_calls,
            "reserve_blocked_calls": budget_reserve.blocked_inspect_calls if budget_reserve is not None else 0,
            "max_verify_payload_bytes": max_verify_bytes,
            "max_inspect_payload_bytes": max_inspect_bytes,
            "termination": termination,
            "error": error_msg,
            "wall_s": wall_s,
            "arm_id": self.config.arm_id,
            "verify_level": self.config.verify_level.value,
            "inspect_mode": self.config.inspect_mode,
            "enable_rollback": self.config.enable_rollback,
            "seed": self.config.seed,
            "seed_accepted": seed_accepted,
            "resolved_models": resolved_models,
            "resolved_models_per_turn": resolved_models_per_turn,
            "isolation_level": self.sandbox.isolation_level,
            "runner_binary_sha256": self.config.runner_binary_sha256,
            "tool_schema_sha256": self.config.tool_schema_sha256,
            "system_prompt_sha256_task": sys_sha_task,
            "user_prompt_sha256": user_sha_task,
        }
        vault_rec = freeze_submission_to_vault(
            vault_root,
            episode_id=episode_id,
            task_id=pub_spec.task_id,
            model_id=self.gateway.model_id,
            harness_id=self.config.arm_id,
            seed=self.config.seed,
            solution_code=current_code or "# empty submission\n",
            trajectory_events=events,
            usage_summary=usage_summary,
        )
        return AblationEpisodeOutcome(
            episode_id=episode_id,
            arm_id=self.config.arm_id,
            task_id=pub_spec.task_id,
            model_id=self.gateway.model_id,
            verify_level=self.config.verify_level.value,
            inspect_mode=self.config.inspect_mode,
            termination=termination,
            error_message=error_msg,
            rounds_used=rounds_used,
            verify_calls=verify_calls,
            inspect_calls=inspect_calls,
            prompt_tokens=prompt_tokens_total,
            completion_tokens=completion_tokens_total,
            total_tokens=prompt_tokens_total + completion_tokens_total,
            reasoning_tokens=reasoning_tokens_total,
            max_verify_payload_bytes=max_verify_bytes,
            max_inspect_payload_bytes=max_inspect_bytes,
            wall_s=wall_s,
            vault_record=vault_rec,
            system_prompt_sha256_task=sys_sha_task,
            tool_schema_sha256=tool_sha,
            user_prompt_sha256=user_sha_task,
            runner_binary_sha256=self.config.runner_binary_sha256,
            resolved_models=tuple(resolved_models),
            resolved_models_per_turn=tuple(resolved_models_per_turn),
            seed_accepted=seed_accepted,
            isolation_level=self.sandbox.isolation_level,
            reserve_blocked_calls=budget_reserve.blocked_inspect_calls if budget_reserve is not None else 0,
        )
