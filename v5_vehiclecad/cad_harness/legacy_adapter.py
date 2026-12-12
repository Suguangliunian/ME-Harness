"""Zero-Rewrite Adapter over GeometryMentor's `eval_adjustable.py` (V1.1) & `cad_ops.py`.

Directly imports and reuses battle-tested functions from
`work/adjustable_cad_bench_v1/scripts/eval_adjustable.py` without copying or
modifying the upstream file:
  - AST analysis (`audit_ast_adjustable`) -> reused in Layer 4 V1 & Layer 5A
  - Surface tessellation & exact triangle/segment distance -> reused in Layer 4 V3 & Layer 5B
  - True-sewn topology audit (`_topology_stats`, `_sew_reference_shape`) -> reused in Layer 4 V3 & Layer 5B
  - 5-Init Bidirectional Anti-Affine ICP (`compute_affine_icp_residual`) -> reused in Layer 5B
  - Canonical ECO spec loader (`load_eco_spec`) -> reused in Layer 1 manifest adapter

Graceful degradation:
  - Under a `build123d`-enabled interpreter (e.g. `dfc-build123d-364/.venv` or `zenith-dev` `env-ocp`),
    imports `eval_adjustable.py` directly with full OCCT / STEP geometry capabilities.
  - Under a bare Python interpreter lacking `build123d` (e.g. system Python running AST/schema tests),
    injects minimal type placeholders ONLY for the top-level `from build123d import ...` line so the
    exact upstream AST & numpy/scipy math functions remain zero-rewrite callable without duplication.
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import sys
import types
from typing import Any

MAX_EXCLUDED_PARAM_SCALARS = 24

COORD_PARAM_RE = re.compile(
    r"^(?:s\d+_[xyzuv]\d+|st\d+_[xyzuv]\d*|[a-z]_[xyzuv]\d+|[a-z]\d+[xyzuv]|"
    r"p\d+_[xyzuv]|pt\d+_[xyzuv]|k\d+_[xyzuv]|[xyzuv]\d{2,}|sec\d+_[xyzuv]\d*)$",
    re.I,
)
STATION_PREFIX_COORD_RE = re.compile(
    r"^(.+?)_(?:rear|front|lip|top|bot|bottom|in|out|mid|lo|hi|left|right|inner|outer)?_?([xyzuv])\d*$",
    re.I,
)

from .cad_ops_policy import (
    CANONICAL_CAD_OPS_PATH,
    CadOpsPolicy,
    EXTENDED_HIGH_LEVEL_TOKENS,
    FORBIDDEN_CALLS,
    FORBIDDEN_MODULES,
    EXTERNAL_DATA_ROOT,
    resolve_cad_ops_policy,
)

EVAL_ADJUSTABLE_PATH = (
    EXTERNAL_DATA_ROOT / "work" / "adjustable_cad_bench_v1" / "scripts" / "eval_adjustable.py"
)

_CACHED_MODULE: types.ModuleType | None = None
_HAS_REAL_BUILD123D: bool | None = None


def has_build123d() -> bool:
    """Return True when real `build123d` + `OCP` are importable in the current Python."""
    global _HAS_REAL_BUILD123D
    if _HAS_REAL_BUILD123D is None:
        try:
            import build123d  # noqa: F401
            import OCP  # noqa: F401

            _HAS_REAL_BUILD123D = True
        except Exception:
            _HAS_REAL_BUILD123D = False
    return _HAS_REAL_BUILD123D


def load_eval_adjustable_module() -> types.ModuleType:
    """Load GeometryMentor's `eval_adjustable.py` (V1.1), falling back to built-in evaluator when standalone."""
    global _CACHED_MODULE
    if _CACHED_MODULE is not None:
        return _CACHED_MODULE

    if not EVAL_ADJUSTABLE_PATH.exists():
        from . import _builtin_cad_eval

        _CACHED_MODULE = _builtin_cad_eval
        return _CACHED_MODULE

    injected_stub = False
    if not has_build123d() and "build123d" not in sys.modules:
        stub = types.ModuleType("build123d")
        for sym in ("Compound", "Edge", "Face", "Shape", "Shell"):
            setattr(stub, sym, type(sym, (), {}))

        def _missing_import_step(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(
                "build123d is not installed in this Python interpreter; "
                "use the build123d 0.13.0 venv for STEP geometry operations."
            )

        stub.import_step = _missing_import_step  # type: ignore[attr-defined]
        sys.modules["build123d"] = stub
        injected_stub = True

    try:
        spec = importlib.util.spec_from_file_location(
            "_cad_harness_upstream_eval_adjustable_v1_1", str(EVAL_ADJUSTABLE_PATH)
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _CACHED_MODULE = mod
        return mod
    finally:
        if injected_stub:
            sys.modules.pop("build123d", None)


def audit_ast_with_policy(
    py_path: Path,
    *,
    policy: CadOpsPolicy | None = None,
) -> dict[str, Any]:
    """Run upstream `audit_ast_adjustable` + profile-aware 4-primitive & anti-leak enforcement.

    Reuses GeometryMentor's exact representation-invariant literal counting, patch-replay
    detection, and table-scaling detector while adapting symbol whitelists to the task's
    `CadOpsPolicy` (pure_native / sheet_metal / hpdc).
    """
    mod = load_eval_adjustable_module()
    pol = policy or resolve_cad_ops_policy("sheet_metal")

    raw = dict(mod.audit_ast_adjustable(Path(py_path)))
    src = Path(py_path).read_text(encoding="utf-8")

    # Re-evaluate import / cad_ops / call / string-literal rules cleanly against `pol`
    sec_violations: list[str] = []
    try:
        tree = ast.parse(src, filename=str(py_path))
    except SyntaxError as exc:
        raw["security_passed"] = False
        raw["security_violations"] = [f"SyntaxError: {exc}"]
        raw["policy_profile"] = pol.profile
        raw["track"] = pol.track
        return raw

    cad_ops_used: set[str] = set()
    hpdc_calls = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES or root not in pol.allowed_imports:
                    sec_violations.append(f"Forbidden import: {alias.name}")
                if root == "cad_ops" and not pol.allowed_cad_ops_symbols:
                    sec_violations.append(
                        f"cad_ops import forbidden under profile={pol.profile}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            root = mod_name.split(".")[0]
            if root in FORBIDDEN_MODULES or root not in pol.allowed_imports:
                sec_violations.append(f"Forbidden import from: {mod_name}")
            if root == "cad_ops":
                for alias in node.names:
                    if alias.name == "*":
                        sec_violations.append("Wildcard `from cad_ops import *` forbidden")
                        continue
                    cad_ops_used.add(alias.name)
                    if alias.name not in pol.allowed_cad_ops_symbols:
                        sec_violations.append(
                            f"Forbidden cad_ops symbol `{alias.name}` under profile={pol.profile} "
                            f"(allowed={sorted(pol.allowed_cad_ops_symbols)})"
                        )
            elif root == "build123d":
                for alias in node.names:
                    if alias.name in FORBIDDEN_CALLS:
                        sec_violations.append(f"Forbidden build123d import: {alias.name}")
        elif isinstance(node, ast.Call):
            fn_name = None
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in FORBIDDEN_CALLS:
                sec_violations.append(f"Forbidden call: {fn_name}()")
            if fn_name in ("add_rib_network", "build_stepped_shell"):
                hpdc_calls += 1
        elif isinstance(node, ast.Attribute):
            if node.attr == "wrapped":
                sec_violations.append("Direct .wrapped OCCT handle access forbidden")
            elif node.attr in ("__subclasses__", "__globals__", "__builtins__", "__dict__"):
                sec_violations.append(f"Forbidden dunder escape attribute: .{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            low = val.lower()
            if "iso-10303-21" in low:
                sec_violations.append("Raw STEP payload emission (`ISO-10303-21`) forbidden")
            if any(ext in low for ext in (".step", ".stp", ".brep", ".xml")) and (
                "\\" in low or "/" in low
            ):
                sec_violations.append(f"External CAD path literal forbidden: {val[:60]}")
            if "private/" in low or "private\\" in low or "../" in low or "..\\" in low:
                sec_violations.append(f"Suspicious path traversal or private/ literal: {val[:60]}")

    # V1.2.1 Anti-Params-Smuggling Audit: cap non-ECO scalar numeric defaults in `class Params` at 24
    def _num_val(n: ast.AST | None) -> int | float | None:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            inner = _num_val(n.operand)
            if inner is None:
                return None
            return -inner if isinstance(n.op, ast.USub) else inner
        return None

    params_total_fields = 0
    params_non_eco_numeric_count = 0
    params_excess_numeric_literals = 0
    params_excluded_nontrivial_count = 0
    for top_node in tree.body:
        if isinstance(top_node, ast.ClassDef) and top_node.name == "Params":
            for stmt in top_node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    params_total_fields += 1
                    fname = stmt.target.id
                    nval = _num_val(stmt.value)
                    if nval is None:
                        continue
                    is_eco_zero = fname.endswith(("_mm", "_deg")) and abs(float(nval)) <= 1e-12
                    if is_eco_zero:
                        continue
                    params_non_eco_numeric_count += 1
                    is_nontrivial = (
                        (isinstance(nval, float) and abs(nval) > 1e-12 and abs(abs(nval) - 1.0) > 1e-12)
                        or (isinstance(nval, int) and abs(nval) > 2)
                    )
                    if params_non_eco_numeric_count <= MAX_EXCLUDED_PARAM_SCALARS:
                        if is_nontrivial:
                            params_excluded_nontrivial_count += 1
                    else:
                        if is_nontrivial:
                            params_excess_numeric_literals += 1

    scalar_param_names = list(raw.get("scalar_param_names", []))
    indexed_coord_params = [f for f in scalar_param_names if COORD_PARAM_RE.match(f)]
    station_prefix_groups: dict[str, list[str]] = {}
    for f in scalar_param_names:
        if f.endswith(("_mm", "_deg")):
            continue
        m_st = STATION_PREFIX_COORD_RE.match(f)
        if m_st:
            station_prefix_groups.setdefault(m_st.group(1).lower(), []).append(f)
    repeated_station_prefixes = [k for k, v in station_prefix_groups.items() if len(v) >= 3]
    params_scalar_count = len(scalar_param_names)
    params_coord_smuggling_detected = bool(
        len(indexed_coord_params) >= 10
        or (params_scalar_count > 64 and len(repeated_station_prefixes) >= 4)
    )

    base_nontrivial = int(raw.get("total_numeric_literals", 0))
    effective_total_lits = base_nontrivial + params_excess_numeric_literals

    # Recompute high-level feature ratio including HPDC primitives (aligned with eval_adjustable_rib.py)
    feature_calls = dict(raw.get("feature_calls", {}))
    if hpdc_calls > 0:
        for tok in ("add_rib_network", "build_stepped_shell"):
            c = sum(
                1
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and (
                    (isinstance(n.func, ast.Name) and n.func.id == tok)
                    or (isinstance(n.func, ast.Attribute) and n.func.attr == tok)
                )
            )
            if c > 0:
                feature_calls[tok] = c
    high_level_calls = sum(feature_calls.get(k, 0) for k in EXTENDED_HIGH_LEVEL_TOKENS)
    low_level_calls = int(raw.get("low_level_calls", 0))
    tot_feat = high_level_calls + low_level_calls
    high_level_ratio = round(high_level_calls / tot_feat, 4) if tot_feat > 0 else 0.0

    # Deduplicate violations preserving order
    dedup_sec = list(dict.fromkeys(sec_violations))
    raw["security_violations"] = dedup_sec
    raw["security_passed"] = len(dedup_sec) == 0
    raw["policy_profile"] = pol.profile
    raw["track"] = pol.track
    raw["cad_ops_symbols_used"] = sorted(cad_ops_used)
    raw["uses_hpdc_primitives"] = bool(
        cad_ops_used & {"build_stepped_shell", "add_rib_network", "TerraceSpec", "RibSpec"}
    )
    raw["feature_calls"] = feature_calls
    raw["high_level_calls"] = high_level_calls
    raw["high_level_ratio"] = high_level_ratio
    raw["pure_native_zero_ocp"] = (not raw.get("uses_cad_ops", False)) and raw["security_passed"]
    raw["total_numeric_literals"] = effective_total_lits
    raw["total_numeric_literals_including_params"] = effective_total_lits + params_excluded_nontrivial_count
    raw["params_total_fields"] = params_total_fields
    raw["params_non_eco_numeric_count"] = params_non_eco_numeric_count
    raw["params_excess_numeric_literals"] = params_excess_numeric_literals
    raw["indexed_coord_param_count"] = len(indexed_coord_params)
    raw["indexed_coord_param_samples"] = indexed_coord_params[:12]
    raw["repeated_station_prefix_count"] = len(repeated_station_prefixes)
    raw["params_coord_smuggling_detected"] = params_coord_smuggling_detected
    return raw


def check_extreme_coord_table_breaker(
    ast_info: dict[str, Any],
    *,
    reference_face_count: int,
    max_floats_per_face: float = 16.0,
    min_literals_for_ratio: int = 80,
) -> dict[str, Any]:
    """Hard Baseline ①: Zero-false-positive extreme coordinate-table circuit breaker.

    Blocks W4-style pure-Python coordinate-table replay (14,779-20,323 floats,
    26-36 floats/face, 414-761 per-face boundary records) while passing all
    genuine generative L1/L2/L3/HPDC feature trees (empirically 0.27-10.18 floats/face).
    """
    ref_faces = max(1, int(reference_face_count))
    total_lits = int(ast_info.get("total_numeric_literals", 0))
    floats_per_face = total_lits / ref_faces
    patch_calls = int(ast_info.get("patch_record_calls", 0))
    id_patch_tbl = bool(ast_info.get("id_patch_table_detected", False))
    global_scale = bool(ast_info.get("global_table_scaling_suspected", False))
    params_smuggling = bool(ast_info.get("params_coord_smuggling_detected", False))
    params_excess = int(ast_info.get("params_excess_numeric_literals", 0))

    patch_replay_limit = max(8, int(0.45 * ref_faces))
    patch_replay_tripped = patch_calls >= patch_replay_limit

    reasons: list[str] = []
    if total_lits > min_literals_for_ratio and floats_per_face > max_floats_per_face:
        reasons.append(
            f"Extreme coordinate-table density: floats_per_face={floats_per_face:.2f} > {max_floats_per_face:.1f} "
            f"({total_lits} nontrivial literals [incl. {params_excess} excess Params defaults] / {ref_faces} faces)"
        )
    if params_smuggling:
        reasons.append(
            f"V1.2.1 Params scalar-default coordinate smuggling detected "
            f"(indexed_coord_params={ast_info.get('indexed_coord_param_count', 0)}, "
            f"scalar_params={ast_info.get('scalar_param_count', 0)}, "
            f"repeated_prefixes={ast_info.get('repeated_station_prefix_count', 0)})"
        )
    if patch_replay_tripped:
        reasons.append(
            f"Per-face boundary patch replay detected: patch_record_calls={patch_calls} >= {patch_replay_limit}"
        )
    if id_patch_tbl and total_lits > min_literals_for_ratio:
        reasons.append("Anonymous integer-keyed coordinate/quad lookup table detected")
    if global_scale:
        reasons.append(
            f"Static global table-scaling anti-cheat triggered: {ast_info.get('anti_cheat_flags', [])}"
        )

    return {
        "passed": len(reasons) == 0,
        "tripped": len(reasons) > 0,
        "floats_per_face": round(floats_per_face, 3),
        "max_floats_per_face": max_floats_per_face,
        "total_numeric_literals": total_lits,
        "params_excess_numeric_literals": params_excess,
        "params_coord_smuggling_detected": params_smuggling,
        "reference_face_count": ref_faces,
        "patch_record_calls": patch_calls,
        "patch_replay_limit": patch_replay_limit,
        "id_patch_table_detected": id_patch_tbl,
        "global_table_scaling_suspected": global_scale,
        "reasons": reasons,
    }


def get_cad_ops_dir() -> Path:
    """Return directory holding the frozen canonical 4-primitive `cad_ops.py`."""
    return CANONICAL_CAD_OPS_PATH.parent


# Thin pass-throughs to upstream geometry/topology/anti-affine functions (zero rewrite)

def sample_shape_surface_v1_1(shape: Any, *, n_points: int = 12000, tol: float = 0.1) -> Any:
    return load_eval_adjustable_module()._sample_shape_surface(shape, n_points=n_points, tol=tol)


def topology_stats_v1_1(shape: Any, *, sample_free_edges: bool = False) -> Any:
    return load_eval_adjustable_module()._topology_stats(shape, sample_free_edges=sample_free_edges)


def sew_reference_shape_v1_1(shape: Any, *, tol: float = 0.05) -> Any:
    return load_eval_adjustable_module()._sew_reference_shape(shape, tol=tol)


def compute_affine_icp_residual_v1_1(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return load_eval_adjustable_module().compute_affine_icp_residual(*args, **kwargs)


def point_to_triangles_dist_and_closest_v1_1(*args: Any, **kwargs: Any) -> Any:
    return load_eval_adjustable_module()._point_to_triangles_dist_and_closest(*args, **kwargs)


def point_to_triangles_dist_v1_1(*args: Any, **kwargs: Any) -> Any:
    return load_eval_adjustable_module()._point_to_triangles_dist(*args, **kwargs)


def point_to_segments_dist_v1_1(*args: Any, **kwargs: Any) -> Any:
    return load_eval_adjustable_module()._point_to_segments_dist(*args, **kwargs)


def load_eco_spec_v1_1(eco_spec_path: Path, part_key: str, *, tier_override: str | None = None) -> dict[str, Any]:
    return load_eval_adjustable_module().load_eco_spec(
        Path(eco_spec_path), part_key, tier_override=tier_override
    )
