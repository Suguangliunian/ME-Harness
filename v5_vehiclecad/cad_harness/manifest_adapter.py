"""Layer 1 Bridge · Maps GeometryMentor's `manifest_24.json` + Golden Prototypes to Task Bundles.

Key merged-blueprint rules enforced here (pure Benchmark, zero blind bulk-cleaning):
  1. Reuses GeometryMentor's existing `manifest_24.json` and `canonical_eco_specs.json` directly.
  2. Applies the three-tier classification honestly:
       - `B31__Part_070` (1,321-face Class-A sculpted outer skin) -> `track="excluded_class_a"` (`Layer_C`).
       - `C71KB__G_86`, `C71KB__G_87` (HPDC ribbed castings) -> `track="advanced_hpdc"` (`Layer_B_HPDC`,
         4-primitive `hpdc` whitelist), strictly separated from S1/S3 main leaderboard averages.
       - Stamped/sheet parts -> `track="main"` (`Layer_A` pure native or `Layer_B_Sheet` 2-primitive).
  3. Curates ONLY 12 golden main-track parts (+ 2 HPDC Advanced Track parts) for Layer 1 task pools;
     zero bulk cleaning of the 364-part database.
  4. Automatically infers explicit `Y=0` symmetry plane anchors for every half-car centerline part
     (`abs(gt_bounds[4]) <= 1e-3`).
"""
from __future__ import annotations

import ast
from dataclasses import asdict
import json
from pathlib import Path
import re
from typing import Any

from .cad_ops_policy import EXTERNAL_DATA_ROOT, REPO_ROOT, resolve_cad_ops_policy
from .layer1_bundle import (
    EcoParamContract,
    PrivateContract,
    PublicParamRange,
    PublicTaskSpec,
    Scenario,
    SymmetryAnchorSpec,
    TaskBundle,
    Track,
    write_task_bundle,
)
from .legacy_adapter import load_eco_spec_v1_1

DEFAULT_MANIFEST_24 = (
    EXTERNAL_DATA_ROOT / "work" / "adjustable_cad_bench_v1" / "manifest_24.json"
)
DEFAULT_ECO_SPECS = (
    EXTERNAL_DATA_ROOT / "work" / "adjustable_cad_bench_v1" / "canonical_eco_specs.json"
)
ADJ_ROOT = EXTERNAL_DATA_ROOT / "work" / "adjustable_cad_bench_v1"

# Curated golden prototype scripts already built by GeometryMentor (verified locally)
EXISTING_GOLDEN_PROTOTYPES: dict[str, Path] = {
    "C71KB__G_5": ADJ_ROOT / "phase1_prototypes" / "group_a" / "C71KB__G_5_adjustable.py",
    "B31__Part_004": ADJ_ROOT / "phase1_prototypes" / "group_a" / "B31__Part_004_adjustable.py",
    "B31__Part_051": ADJ_ROOT / "phase1_prototypes" / "group_a" / "B31__Part_051_adjustable.py",
    "C71KB__G_87": ADJ_ROOT / "rib_api_exp" / "C71KB__G_87_rib.py",
    "C71KB__G_86": ADJ_ROOT / "rib_api_exp" / "C71KB__G_86_rib.py",
}

# Curated 12 main-track golden base selection (strictly 10-15 parts per merged master doc)
# spanning all non-Class-A structural families across both vehicles
CURATED_MAIN_GOLDEN_KEYS: frozenset[str] = frozenset({
    "C71KB__G_5",      # G_mid_beam_anchor (L1, Y=0, ready prototype)
    "B31__Part_004",   # F_floor_panel (L2, Y=0, ready prototype)
    "B31__Part_051",   # D_pillar_branch (L2, ready prototype)
    "B31__Part_028",   # G_mid_beam_anchor (L1, Y=0, 79 faces)
    "C71KB__G_130",    # D_pillar_branch (L2, 132 faces)
    "B31__Part_118",   # B_rail (L2, 142 faces pure native)
    "B31__Part_009",   # F_floor_panel (L2, Y=0, 166 faces)
    "C71KB__G_205",    # F_floor_panel (L2, Y=0, 156 faces)
    "B31__Part_045",   # E_roof_opening (L3, Y=0, 184 faces)
    "C71KB__G_88",     # D_pillar_branch (L2, 192 faces)
    "B31__Part_135",   # G_mid_beam_anchor (L2, 209 faces)
    "B31__Part_067",   # G_mid_beam_anchor (L2, 231 faces pure native)
})

# Class-A sculpted outer skins excluded from parametric Code-CAD main track (Layer C)
EXCLUDED_CLASS_A_KEYS: frozenset[str] = frozenset({"B31__Part_070"})

# HPDC ribbed die-castings routed to dedicated Advanced Track (Layer B HPDC)
ADVANCED_HPDC_KEYS: frozenset[str] = frozenset({"C71KB__G_86", "C71KB__G_87"})


def classify_manifest_part(
    part: dict[str, Any], eco_spec: dict[str, Any]
) -> tuple[Track, str, str, list[str]]:
    """Return `(track, layer_tier, cad_ops_profile, recommended_scenarios)`."""
    key = part["key"]
    part_class = eco_spec.get("part_class", "stamped_sheet_metal")
    uses_fill = bool(part.get("baseline_s2_metrics", {}).get("uses_fill_n_sided", False))
    target_tier = str(part.get("target_tier", "L2"))

    if key in EXCLUDED_CLASS_A_KEYS:
        return (
            Track.EXCLUDED_CLASS_A,
            "Layer_C",
            "sheet_metal",
            [],
        )
    if key in ADVANCED_HPDC_KEYS or part_class == "HPDC_ribbed_casting":
        return (
            Track.ADVANCED_HPDC,
            "Layer_B_HPDC",
            "hpdc",
            [Scenario.S1_SPEC_MODELING.value, Scenario.S3_PARAMETRIC_ECO.value],
        )

    if target_tier == "L1" and not uses_fill:
        layer_tier = "Layer_A"
        profile = "pure_native"
    elif not uses_fill:
        layer_tier = "Layer_A"
        profile = "sheet_metal"  # Allows sew_shell if needed for multi-patch sheet panels
    else:
        layer_tier = "Layer_B_Sheet"
        profile = "sheet_metal"

    scenarios = [Scenario.S1_SPEC_MODELING.value, Scenario.S3_PARAMETRIC_ECO.value]
    if part.get("family") in ("G_mid_beam_anchor", "D_pillar_branch", "F_floor_panel"):
        scenarios.append(Scenario.S2_ASSEMBLY_CONFORMAL.value)
    return (Track.MAIN, layer_tier, profile, scenarios)


def infer_symmetry_anchors(gt_bounds: list[float] | None) -> tuple[SymmetryAnchorSpec, ...]:
    """Infer explicit Y=0 vehicle-centerline symmetry anchor for half-car BIW parts."""
    if not gt_bounds or len(gt_bounds) != 6:
        return ()
    y_min, y_max = float(gt_bounds[1]), float(gt_bounds[4])
    if abs(y_max) <= 1e-3 and y_min < -10.0:
        return (
            SymmetryAnchorSpec(
                plane_axis="Y",
                plane_coord=0.0,
                band_mm=2.0,
                half_space_side="negative",
                max_drift_mm=0.25,
                p95_drift_mm=0.15,
            ),
        )
    if abs(y_min) <= 1e-3 and y_max > 10.0:
        return (
            SymmetryAnchorSpec(
                plane_axis="Y",
                plane_coord=0.0,
                band_mm=2.0,
                half_space_side="positive",
                max_drift_mm=0.25,
                p95_drift_mm=0.15,
            ),
        )
    return ()


def build_manifest_24_registry(
    manifest_path: Path = DEFAULT_MANIFEST_24,
    eco_spec_path: Path = DEFAULT_ECO_SPECS,
) -> dict[str, Any]:
    """Map GeometryMentor's 24-part manifest into a Stage 0 Layer 1 task registry."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    counts = {
        "total": 0,
        "main_track": 0,
        "advanced_hpdc_track": 0,
        "excluded_class_a": 0,
        "selected_golden_main": 0,
        "selected_golden_hpdc": 0,
        "ready_golden_prototypes": 0,
    }

    for part in raw.get("parts", []):
        key = part["key"]
        eco_spec = load_eco_spec_v1_1(eco_spec_path, key)
        track, layer_tier, profile, scenarios = classify_manifest_part(part, eco_spec)
        pol = resolve_cad_ops_policy(profile, track=track.value)
        metrics = part.get("baseline_s2_metrics", {})
        gt_bounds = metrics.get("gt_bounds")
        sym_anchors = infer_symmetry_anchors(gt_bounds)

        proto_path = EXISTING_GOLDEN_PROTOTYPES.get(key)
        proto_exists = bool(proto_path and proto_path.exists())
        selected_golden = (key in CURATED_MAIN_GOLDEN_KEYS) or (key in ADVANCED_HPDC_KEYS)

        counts["total"] += 1
        if track == Track.MAIN:
            counts["main_track"] += 1
            if selected_golden:
                counts["selected_golden_main"] += 1
        elif track == Track.ADVANCED_HPDC:
            counts["advanced_hpdc_track"] += 1
            if selected_golden:
                counts["selected_golden_hpdc"] += 1
        else:
            counts["excluded_class_a"] += 1
        if proto_exists:
            counts["ready_golden_prototypes"] += 1

        entries.append({
            "task_id": f"VCB_{key}",
            "part_key": key,
            "phase": part.get("phase"),
            "family": part.get("family"),
            "target_tier": part.get("target_tier", "L2"),
            "chinese_name": part.get("chinese_name", ""),
            "track": track.value,
            "layer_tier": layer_tier,
            "cad_ops_profile": profile,
            "allowed_cad_ops_symbols": sorted(pol.allowed_cad_ops_symbols),
            "recommended_scenarios": scenarios,
            "selected_golden_base": selected_golden,
            "golden_prototype_ready": proto_exists,
            "golden_prototype_relpath": (
                str(proto_path.relative_to(REPO_ROOT).as_posix()) if proto_exists and proto_path else None
            ),
            "gt_faces": int(metrics.get("gt_faces", metrics.get("faces", 0))),
            "gt_bounds": gt_bounds,
            "has_y0_symmetry_anchor": len(sym_anchors) > 0,
            "symmetry_anchors": [asdict(a) for a in sym_anchors],
            "eco_param_names": [p["name"] for p in eco_spec.get("eco_params", [])],
        })

    return {
        "schema_version": "1.0-stage0",
        "source_manifest": str(Path(manifest_path).relative_to(REPO_ROOT).as_posix()),
        "source_eco_specs": str(Path(eco_spec_path).relative_to(REPO_ROOT).as_posix()),
        "policy_note": (
            "Pure Benchmark curation: zero bulk cleaning of 364-part DB; "
            "HPDC castings strictly separated into advanced_hpdc track; "
            "Class-A outer skin (Part_070) excluded from Code-CAD main track."
        ),
        "summary": counts,
        "entries": entries,
    }


def _is_zero_const(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == 0.0
    )


def _is_num_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def _is_pure_expr(node: ast.AST, pure_func_names: set[str]) -> bool:
    """Conservatively check whether an AST expression has zero side effects."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if isinstance(fn, ast.Name) and fn.id in ({"abs", "min", "max", "float", "int", "len"} | pure_func_names):
                continue
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "math"
            ):
                continue
            return False
        if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)):
            return False
    return True


def _collect_loaded_names(nodes: list[ast.AST]) -> set[str]:
    loaded: set[str] = set()
    for n in nodes:
        for sub in ast.walk(n):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                loaded.add(sub.id)
    return loaded


def _collect_attr_loads(tree: ast.AST) -> set[str]:
    attrs: set[str] = set()
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load):
            attrs.add(sub.attr)
    return attrs


class _EcoExprFolder(ast.NodeTransformer):
    """Replace ECO parameter reads with 0.0 and fold algebraic/boolean zero identities."""

    def __init__(self, eco_names: set[str], pure_funcs: set[str]) -> None:
        self.eco_names = eco_names
        self.pure_funcs = pure_funcs

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Load) and node.attr in self.eco_names:
            return ast.Constant(value=0.0)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value in self.eco_names
        ):
            return ast.Constant(value=0.0)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "abs"
            and len(node.args) == 1
            and _is_num_const(node.args[0])
        ):
            return ast.Constant(value=abs(node.args[0].value))  # type: ignore[arg-type]
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if _is_zero_const(node.operand) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return ast.Constant(value=0 if isinstance(node.operand.value, int) else 0.0)  # type: ignore[attr-defined]
        if _is_num_const(node.operand):
            v = node.operand.value  # type: ignore[attr-defined]
            if isinstance(node.op, ast.USub):
                return ast.Constant(value=-v)
            if isinstance(node.op, ast.UAdd):
                return ast.Constant(value=+v)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, bool):
            return ast.Constant(value=not node.operand.value)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        left, right, op = node.left, node.right, node.op
        if isinstance(op, ast.Add):
            if _is_zero_const(left):
                return right
            if _is_zero_const(right):
                return left
            if _is_num_const(left) and _is_num_const(right):
                return ast.Constant(value=left.value + right.value)  # type: ignore[operator]
        elif isinstance(op, ast.Sub):
            if _is_zero_const(right):
                return left
            if _is_zero_const(left):
                return self.visit_UnaryOp(ast.UnaryOp(op=ast.USub(), operand=right))
            if _is_num_const(left) and _is_num_const(right):
                return ast.Constant(value=left.value - right.value)  # type: ignore[operator]
        elif isinstance(op, ast.Mult):
            if _is_zero_const(left) and _is_pure_expr(right, self.pure_funcs):
                return ast.Constant(value=0 if (isinstance(left.value, int) and isinstance(right, ast.Constant) and isinstance(right.value, int)) else 0.0)  # type: ignore[attr-defined]
            if _is_zero_const(right) and _is_pure_expr(left, self.pure_funcs):
                return ast.Constant(value=0 if (isinstance(right.value, int) and isinstance(left, ast.Constant) and isinstance(left.value, int)) else 0.0)  # type: ignore[attr-defined]
            if _is_num_const(left) and _is_num_const(right):
                return ast.Constant(value=left.value * right.value)  # type: ignore[operator]
        elif isinstance(op, ast.Div):
            if _is_zero_const(left) and _is_pure_expr(right, self.pure_funcs):
                return ast.Constant(value=0.0)
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) == 1 and len(node.comparators) == 1 and _is_num_const(node.left) and _is_num_const(node.comparators[0]):
            lv = float(node.left.value)  # type: ignore[arg-type]
            rv = float(node.comparators[0].value)  # type: ignore[arg-type]
            op = node.ops[0]
            if isinstance(op, ast.Gt):
                return ast.Constant(value=lv > rv)
            if isinstance(op, ast.GtE):
                return ast.Constant(value=lv >= rv)
            if isinstance(op, ast.Lt):
                return ast.Constant(value=lv < rv)
            if isinstance(op, ast.LtE):
                return ast.Constant(value=lv <= rv)
            if isinstance(op, ast.Eq):
                return ast.Constant(value=lv == rv)
            if isinstance(op, ast.NotEq):
                return ast.Constant(value=lv != rv)
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.And):
            new_vals: list[ast.expr] = []
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, bool):
                    if not v.value:
                        return ast.Constant(value=False)
                    continue
                new_vals.append(v)
            if not new_vals:
                return ast.Constant(value=True)
            if len(new_vals) == 1:
                return new_vals[0]
            node.values = new_vals
        elif isinstance(node.op, ast.Or):
            new_vals = []
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, bool):
                    if v.value:
                        return ast.Constant(value=True)
                    continue
                new_vals.append(v)
            if not new_vals:
                return ast.Constant(value=False)
            if len(new_vals) == 1:
                return new_vals[0]
            node.values = new_vals
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            return node.body if node.test.value else node.orelse
        if ast.dump(node.body) == ast.dump(node.orelse) and _is_pure_expr(node.test, self.pure_funcs):
            return node.body
        return node


def _prune_stmt_list(stmts: list[ast.stmt], pure_funcs: set[str]) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.op, (ast.Add, ast.Sub)) and _is_zero_const(stmt.value):
                continue
            out.append(stmt)
        elif isinstance(stmt, ast.If):
            stmt.body = _prune_stmt_list(stmt.body, pure_funcs)
            stmt.orelse = _prune_stmt_list(stmt.orelse, pure_funcs)
            if isinstance(stmt.test, ast.Constant) and isinstance(stmt.test.value, bool):
                out.extend(stmt.body if stmt.test.value else stmt.orelse)
                continue
            if not stmt.body and not stmt.orelse:
                continue
            if not stmt.body and stmt.orelse:
                stmt.test = ast.UnaryOp(op=ast.Not(), operand=stmt.test)
                stmt.body = stmt.orelse
                stmt.orelse = []
                out.append(stmt)
                continue
            if stmt.orelse and [ast.dump(s) for s in stmt.body] == [ast.dump(s) for s in stmt.orelse] and _is_pure_expr(stmt.test, pure_funcs):
                out.extend(stmt.body)
                continue
            out.append(stmt)
        elif isinstance(stmt, ast.For):
            stmt.body = _prune_stmt_list(stmt.body, pure_funcs)
            stmt.orelse = _prune_stmt_list(stmt.orelse, pure_funcs)
            if not stmt.body and not stmt.orelse:
                continue
            out.append(stmt)
        elif isinstance(stmt, ast.While):
            stmt.body = _prune_stmt_list(stmt.body, pure_funcs)
            stmt.orelse = _prune_stmt_list(stmt.orelse, pure_funcs)
            if isinstance(stmt.test, ast.Constant) and stmt.test.value is False:
                out.extend(stmt.orelse)
                continue
            out.append(stmt)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stmt.body = _prune_stmt_list(stmt.body, pure_funcs) or [ast.Pass()]
            out.append(stmt)
        else:
            out.append(stmt)
    return out


def _propagate_zeros_and_dead_locals(fn: ast.FunctionDef, pure_funcs: set[str]) -> None:
    """Propagate strictly-zero local variables and prune unused pure local assignments in one function scope."""
    for sub in fn.body:
        if isinstance(sub, ast.FunctionDef):
            _propagate_zeros_and_dead_locals(sub, pure_funcs)

    param_names = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
    if fn.args.vararg:
        param_names.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        param_names.add(fn.args.kwarg.arg)

    assigned_zero: set[str] = set()
    assigned_non_zero: set[str] = set()
    global_or_nonlocal: set[str] = set()

    def _scan_assigns(nodes: list[ast.stmt]) -> None:
        for st in nodes:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, (ast.Global, ast.Nonlocal)):
                global_or_nonlocal.update(st.names)
            elif isinstance(st, ast.Assign):
                is_z = _is_zero_const(st.value)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        (assigned_zero if is_z else assigned_non_zero).add(tgt.id)
                    else:
                        for sub in ast.walk(tgt):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                assigned_non_zero.add(sub.id)
            elif isinstance(st, ast.AnnAssign):
                if isinstance(st.target, ast.Name):
                    if st.value is not None and _is_zero_const(st.value):
                        assigned_zero.add(st.target.id)
                    else:
                        assigned_non_zero.add(st.target.id)
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Name):
                    assigned_non_zero.add(st.target.id)
            elif isinstance(st, ast.For):
                for sub in ast.walk(st.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        assigned_non_zero.add(sub.id)
                _scan_assigns(st.body)
                _scan_assigns(st.orelse)
            elif isinstance(st, (ast.If, ast.While)):
                _scan_assigns(st.body)
                _scan_assigns(st.orelse)
            elif isinstance(st, ast.With):
                for item in st.items:
                    if item.optional_vars is not None:
                        for sub in ast.walk(item.optional_vars):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                assigned_non_zero.add(sub.id)
                _scan_assigns(st.body)

    _scan_assigns(fn.body)
    strict_zeros = assigned_zero - assigned_non_zero - param_names - global_or_nonlocal
    if strict_zeros:
        class _ZeroSub(ast.NodeTransformer):
            def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
                return node

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if isinstance(node.ctx, ast.Load) and node.id in strict_zeros:
                    return ast.Constant(value=0.0)
                return node

        subber = _ZeroSub()
        fn.body = [subber.visit(s) for s in fn.body]

    loaded = _collect_loaded_names(fn.body)

    def _drop_dead_assigns(nodes: list[ast.stmt]) -> list[ast.stmt]:
        kept: list[ast.stmt] = []
        for st in nodes:
            if isinstance(st, ast.Assign):
                if (
                    all(isinstance(t, ast.Name) and t.id not in loaded and t.id not in global_or_nonlocal for t in st.targets)
                    and _is_pure_expr(st.value, pure_funcs)
                ):
                    continue
            elif isinstance(st, ast.AnnAssign):
                if (
                    isinstance(st.target, ast.Name)
                    and st.target.id not in loaded
                    and st.target.id not in global_or_nonlocal
                    and (st.value is None or _is_pure_expr(st.value, pure_funcs))
                ):
                    continue
            elif isinstance(st, (ast.If, ast.For, ast.While)):
                st.body = _drop_dead_assigns(st.body)
                st.orelse = _drop_dead_assigns(st.orelse)
            kept.append(st)
        return kept

    fn.body = _drop_dead_assigns(fn.body) or [ast.Pass()]


def _unparse_readable(tree: ast.AST) -> str:
    """Unparse AST cleanly with multi-line formatting for long list/tuple data tables.

    Prevents `ast.unparse()` from collapsing 50+ station tables (e.g. B31__Part_051)
    onto a single 28 KB line that causes LLM truncation during S3 editing.
    """
    try:
        base_cls = ast._Unparser  # type: ignore[attr-defined]
    except AttributeError:
        return ast.unparse(tree)

    class _PrettyTableUnparser(base_cls):  # type: ignore[misc,valid-type]
        def _write_seq_multiline(self, elts: list[ast.expr], open_ch: str, close_ch: str, is_tuple: bool) -> bool:
            if len(elts) < 4:
                return False
            # Format multi-line when sequence has structured items (calls/tuples/lists) or is long
            structured = any(isinstance(e, (ast.Call, ast.Tuple, ast.List, ast.Dict)) for e in elts)
            if not structured and len(elts) < 12:
                return False
            self.write(open_ch)
            self._indent += 1
            for e in elts:
                self.fill()
                self.traverse(e)
                self.write(",")
            self._indent -= 1
            self.fill()
            self.write(close_ch)
            return True

        def visit_List(self, node: ast.List) -> None:
            if not self._write_seq_multiline(node.elts, "[", "]", is_tuple=False):
                super().visit_List(node)

        def visit_Tuple(self, node: ast.Tuple) -> None:
            if len(node.elts) >= 4 and any(isinstance(e, (ast.Call, ast.Tuple, ast.List, ast.Dict)) for e in node.elts):
                self._write_seq_multiline(node.elts, "(", ")", is_tuple=True)
            else:
                super().visit_Tuple(node)

    rendered = _PrettyTableUnparser().visit(tree)
    # Ironclad invariant: formatted source MUST parse to the exact same AST as plain ast.unparse(tree)
    baseline = ast.unparse(tree)
    if ast.dump(ast.parse(rendered)) != ast.dump(ast.parse(baseline)):
        return baseline
    return rendered


def strip_eco_solution_to_nominal_baseline(src_py: str, *, eco_param_names: set[str]) -> str:
    """Create a 100% leak-free static S3 `baseline_nominal.py` via AST constant folding & DCE.

    Guarantees:
      1. Removes `ECO_METADATA`, ECO fields from `Params`, and any ECO comments/docstrings.
      2. Substitutes every read of any `eco_param_names` field with `0.0`, folds arithmetic &
         boolean guards (`if abs(0.0) > 1e-9:`, `+= 0.0`, `0.0 * smoothstep(...)`) to a fixed
         point, and prunes dead ECO helper variables/branches/private functions.
      3. Preserves exact nominal geometry (`CD == 0.000 mm`) while leaving ZERO ECO parameter
         identifiers, formulas, or solution hints in the emitted `baseline_nominal.py`.
    """
    tree = ast.parse(src_py)
    # Also sweep any auxiliary `*_delta_mm` / `*_delta_deg` scalar ECO fields declared on Params
    expanded_eco_names = set(eco_param_names)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Params":
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if item.target.id.endswith(("_delta_mm", "_delta_deg")):
                        expanded_eco_names.add(item.target.id)
                elif isinstance(item, ast.Assign):
                    for t in item.targets:
                        if isinstance(t, ast.Name) and t.id.endswith(("_delta_mm", "_delta_deg")):
                            expanded_eco_names.add(t.id)
    eco_param_names = expanded_eco_names
    eco_lower = {n.lower() for n in eco_param_names}

    def _strip_eco_docstring(body: list[ast.stmt], *, always: bool = False) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            doc_low = body[0].value.value.lower()
            if always or "eco" in doc_low or any(en in doc_low for en in eco_lower):
                return body[1:]
        return body

    tree.body = _strip_eco_docstring(tree.body, always=True)
    new_mod_body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "ECO_METADATA" for t in node.targets
        ):
            continue
        if isinstance(node, ast.ClassDef) and node.name == "Params":
            node.body = _strip_eco_docstring(node.body)
            kept_cls_body: list[ast.stmt] = []
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id in eco_param_names:
                    continue
                if isinstance(item, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id in eco_param_names for t in item.targets
                ):
                    continue
                kept_cls_body.append(item)
            node.body = kept_cls_body or [ast.Pass()]
        elif isinstance(node, ast.FunctionDef):
            node.body = _strip_eco_docstring(node.body)
        new_mod_body.append(node)
    tree.body = new_mod_body

    pure_funcs: set[str] = {"_smoothstep"}

    folder = _EcoExprFolder(eco_param_names, pure_funcs)
    prev_dump = ""
    for _ in range(12):
        tree = folder.visit(tree)
        tree.body = _prune_stmt_list(tree.body, pure_funcs)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                _propagate_zeros_and_dead_locals(node, pure_funcs)
        tree.body = _prune_stmt_list(tree.body, pure_funcs)
        cur_dump = ast.dump(tree)
        if cur_dump == prev_dump:
            break
        prev_dump = cur_dump

    referenced_attrs = _collect_attr_loads(tree)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Params":
            kept_fields: list[ast.stmt] = []
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if item.target.id not in referenced_attrs:
                        continue
                elif isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                    if item.targets[0].id not in referenced_attrs:
                        continue
                kept_fields.append(item)
            node.body = kept_fields or [ast.Pass()]

    for _ in range(4):
        other_loads: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
                continue
            other_loads |= _collect_loaded_names([node])
        changed = True
        live_priv: set[str] = set()
        while changed:
            changed = False
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name.startswith("_") and node.name not in live_priv:
                    if node.name in other_loads:
                        live_priv.add(node.name)
                        other_loads |= _collect_loaded_names(node.body)
                        changed = True
        pruned_body = [
            n
            for n in tree.body
            if not (isinstance(n, ast.FunctionDef) and n.name.startswith("_") and n.name not in live_priv)
        ]
        if len(pruned_body) == len(tree.body):
            break
        tree.body = pruned_body

    ast.fix_missing_locations(tree)
    rendered = _unparse_readable(tree)

    header = (
        '"""Static nominal baseline feature tree (ECO parametric branches stripped for S3 input).\n\n'
        "Submitting this baseline unchanged builds exact nominal geometry ONLY and scores 0 on ECO.\n"
        '"""\n'
    )
    out = header + rendered + "\n"

    for ename in sorted(eco_param_names):
        if re.search(rf"\b{re.escape(ename)}\b", out) or ename in out:
            raise RuntimeError(f"ECO identifier leak survived AST stripping in baseline_nominal.py: {ename!r}")
    return out


def _eco_param_from_dict(p: dict[str, Any]) -> EcoParamContract:
    deltas = tuple(float(d) for d in p.get("deltas", ()))
    exp_axis = str(p.get("expected_active_axis", "XYZ")).upper()
    mode = str(p.get("deformation_mode", "local_feature"))
    check_bbox = bool(p.get("check_bbox_monotonic", False))
    if check_bbox and p.get("expected_bbox_axis") in ("X", "Y", "Z"):
        signed_mode = "bbox_span"
    elif mode == "hole_or_opening":
        signed_mode = "auto"
    elif exp_axis in ("X", "Y", "Z") and (bool(p.get("signed_direction_verified", False)) or "expected_direction_vec" in p):
        signed_mode = "axis_vector"
    elif exp_axis in ("X", "Y", "Z"):
        signed_mode = "axis_coherent"
    else:
        signed_mode = "auto"

    return EcoParamContract(
        name=p["name"],
        deltas=deltas,
        aliases=tuple(p.get("aliases", ())),
        description=p.get("description", ""),
        unit=p.get("unit", "mm"),
        deformation_mode=mode,
        expected_active_axis=exp_axis,
        expected_delta_sign=int(p.get("expected_delta_sign", 1)),
        signed_direction_mode=signed_mode,
        check_bbox_monotonic=check_bbox,
        expected_bbox_axis=p.get("expected_bbox_axis"),
        expected_bbox_sign=int(p.get("expected_bbox_sign", 1)),
        min_p90_disp_mm=float(p.get("min_p90_disp_mm", 0.0)),
        min_p95_disp_mm=float(p.get("min_p95_disp_mm", 1.0)),
        invariant_tol_mm=float(p.get("invariant_tol_mm", 0.25)),
        invariant_fraction_min=float(p.get("invariant_fraction_min", 0.20)),
        active_fraction_min=float(p.get("active_fraction_min", 0.02)),
        non_affine_residual_min_mm=float(p.get("non_affine_residual_min_mm", 0.35)),
        non_affine_residual_min_frac=float(p.get("non_affine_residual_min_frac", 0.07)),
        max_global_affine_r2=float(p.get("max_global_affine_r2", 0.92)),
    )


def materialize_manifest_part_bundle(
    part_key: str,
    out_bundle_dir: Path,
    *,
    scenario: Scenario = Scenario.S3_PARAMETRIC_ECO,
    manifest_path: Path = DEFAULT_MANIFEST_24,
    eco_spec_path: Path = DEFAULT_ECO_SPECS,
) -> TaskBundle:
    """Materialize a single Layer 1 Task Bundle from `manifest_24.json` + `canonical_eco_specs.json`."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    part = next((p for p in raw.get("parts", []) if p.get("key") == part_key), None)
    if part is None:
        raise KeyError(f"Part {part_key!r} not found in {manifest_path}")

    eco_spec = load_eco_spec_v1_1(eco_spec_path, part_key)
    track, layer_tier, profile, _ = classify_manifest_part(part, eco_spec)
    if track == Track.EXCLUDED_CLASS_A:
        raise ValueError(f"Part {part_key!r} is Class-A excluded (Layer_C) and cannot be bundled for main Code-CAD tasks")

    pol = resolve_cad_ops_policy(profile, track=track.value)
    metrics = part.get("baseline_s2_metrics", {})
    gt_bounds = metrics.get("gt_bounds")
    sym_anchors = infer_symmetry_anchors(gt_bounds)

    eco_contracts = tuple(_eco_param_from_dict(p) for p in eco_spec.get("eco_params", []))
    public_params: list[PublicParamRange] = []
    for ec in eco_contracts:
        max_d = max((abs(d) for d in ec.deltas), default=5.0)
        # Expose generous public operational envelope without leaking exact private eval corners
        pub_lim = round(max_d * 1.5, 1)
        smoke_d = round(max(1.0, 0.25 * max_d), 2)
        public_params.append(
            PublicParamRange(
                name=ec.name,
                description=ec.description,
                unit=ec.unit,
                public_range=(-pub_lim, pub_lim),
                smoke_delta=smoke_d,
            )
        )

    public_assets: list[str] = []
    asset_files: dict[str, str | bytes] = {}
    baseline_rel: str | None = None
    pos_controls: list[str] = []

    proto_path = EXISTING_GOLDEN_PROTOTYPES.get(part_key)
    if proto_path and proto_path.exists():
        pos_controls.append(str(proto_path.relative_to(REPO_ROOT).as_posix()))
        if scenario == Scenario.S3_PARAMETRIC_ECO:
            eco_names = {ec.name for ec in eco_contracts} | {
                al for ec in eco_contracts for al in ec.aliases
            }
            nom_src = strip_eco_solution_to_nominal_baseline(
                proto_path.read_text(encoding="utf-8"), eco_param_names=eco_names
            )
            asset_files["baseline_nominal.py"] = nom_src
            public_assets.append("baseline_nominal.py")
            baseline_rel = "assets/baseline_nominal.py"

    sym_hint = (
        "Half-vehicle centerline symmetry plane at Y=0.0 mm (must remain anchored with zero drift; geometry must stay in Y <= 0)."
        if sym_anchors
        else None
    )

    task_id = f"{scenario.value}_{part_key}"
    pub_spec = PublicTaskSpec(
        schema_version="1.0-stage0",
        task_id=task_id,
        title=f"[{scenario.value}] {part_key} ({part.get('chinese_name', '')})",
        scenario=scenario.value,
        track=track.value,
        layer_tier=layer_tier,
        cad_ops_profile=profile,
        allowed_cad_ops_symbols=tuple(sorted(pol.allowed_cad_ops_symbols)),
        part_family=str(part.get("family", "")),
        target_tier=str(part.get("target_tier", "L2")),
        public_params=tuple(public_params),
        public_assets=tuple(public_assets),
        baseline_nominal_relpath=baseline_rel,
        nominal_bounds_hint=tuple(float(x) for x in gt_bounds) if gt_bounds else None,
        symmetry_plane_hint=sym_hint,
        tags=(track.value, layer_tier, str(part.get("family", ""))),
    )

    thr = eco_spec.get("thresholds", {})
    raw_gt = part.get("gt_step")
    resolved_gt = raw_gt
    if not raw_gt or not Path(raw_gt).exists():
        for alt_gt in (
            ADJ_ROOT / "assets" / "gt_step" / f"{part_key}.step",
        ):
            if alt_gt.exists():
                resolved_gt = str(alt_gt.resolve())
                break

    priv_contract = PrivateContract(
        schema_version="1.0-stage0",
        task_id=task_id,
        part_key=part_key,
        scenario=scenario.value,
        track=track.value,
        cad_ops_profile=profile,
        reference_face_count=int(metrics.get("gt_faces", metrics.get("faces", 1))),
        gt_step_path=resolved_gt,
        eco_params=eco_contracts,
        symmetry_anchors=sym_anchors,
        locked_zones=(),
        gate1_thresholds=dict(thr.get("gate1_static_fidelity", {})),
        gate2_thresholds=dict(thr.get("gate2_topology", {})),
        positive_controls=tuple(pos_controls),
    )

    param_bullets = "\n".join(
        f"- `{pp.name}` ({pp.unit}, operational range `[{pp.public_range[0]}, {pp.public_range[1]}]`): {pp.description}"
        for pp in public_params
    )
    allowed_ops_str = (
        ", ".join(f"`{s}`" for s in sorted(pol.allowed_cad_ops_symbols))
        if pol.allowed_cad_ops_symbols
        else "None (100% pure native `build123d` only)"
    )
    task_md = (
        f"# Task {task_id} — {part.get('chinese_name', part_key)}\n\n"
        f"- **Scenario**: `{scenario.value}` | **Track**: `{track.value}` (`{layer_tier}`)\n"
        f"- **Family**: `{part.get('family', '')}` | **Target Tier**: `{part.get('target_tier', 'L2')}`\n"
        f"- **Authorized `cad_ops` symbols**: {allowed_ops_str}\n"
        + (f"- **Nominal Baseline Asset**: `{baseline_rel}` (ECO controls locked at 0; must be parameterized)\n" if baseline_rel else "")
        + (f"- **Symmetry Constraint**: {sym_hint}\n" if sym_hint else "")
        + "\n## Delivery Contract (`solution.py`)\n"
        "Implement `@dataclass class Params` (with all required scalar ECO fields defaulting to nominal `0.0`) "
        "and `def build(params: Params = Params()) -> Shape` strictly in native `build123d 0.13.0`.\n\n"
        "## Required Parametric ECO Controls\n"
        f"{param_bullets}\n\n"
        "## Hard Engineering Constraints\n"
        "- Zero raw `OCP`, zero `.wrapped`, zero `import_step`, zero coordinate-table replay.\n"
        "- Output must be cleanly sewn (`shared_edges > 0`, `all_shells_valid == True`, zero spikes > 2 mm).\n"
        "- Local ECO perturbations must respond cleanly with correct signed direction without distorting circular holes, planar flanges, or anchored zones.\n"
    )

    return write_task_bundle(
        out_bundle_dir,
        public_spec=pub_spec,
        private_contract=priv_contract,
        task_md=task_md,
        public_asset_files=asset_files,
    )
