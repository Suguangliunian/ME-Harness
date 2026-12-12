"""Self-contained built-in CAD AST, OCCT topology, surface sampling & anti-affine ICP evaluator.

Used automatically by `legacy_adapter.py` when the optional external upstream script
(`V5_EXTERNAL_DATA_DIR/work/adjustable_cad_bench_v1/scripts/eval_adjustable.py`) is not
present on disk, enabling full standalone Layer 4 / Stage 5A / Stage 5B / Layer 6 execution
on any clean checkout with `build123d` + `OCP` + `numpy` + `scipy` installed.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

HIGH_LEVEL_TOKENS: frozenset[str] = frozenset({
    "BuildPart",
    "BuildSketch",
    "BuildLine",
    "extrude",
    "loft",
    "make_loft",
    "fillet",
    "chamfer",
    "revolve",
    "sweep",
    "offset",
    "mirror",
    "make_face",
    "split",
    "project",
    "make_spline",
    "make_polyline",
    "make_three_point_arc",
    "make_circle",
    "Circle",
    "Rectangle",
    "Polyline",
    "Spline",
    "Box",
    "Cylinder",
    "Cone",
    "Sphere",
    "Torus",
    "Ellipse",
    "Polygon",
    "add_rib_network",
    "build_stepped_shell",
})

LOW_LEVEL_TOKENS: frozenset[str] = frozenset({
    "make_bezier_surface",
    "make_bspline_surface",
    "coons_face",
    "fill_n_sided",
    "sew_shell",
    "Face",
    "Edge",
    "Wire",
    "Shell",
})

PATCH_RECORD_TOKENS: frozenset[str] = frozenset({
    "coons_face",
    "make_bezier_surface",
    "make_bspline_surface",
    "fill_n_sided",
    "patch_face",
    "build_patch",
    "make_patch",
})


def _extract_numeric_val(node: ast.AST | None) -> int | float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _extract_numeric_val(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _is_nontrivial_num(v: int | float) -> bool:
    if isinstance(v, float):
        return abs(v) > 1e-12 and abs(abs(v) - 1.0) > 1e-12
    return abs(int(v)) > 2


def _is_dataclass_decorator(dec: ast.AST) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id == "dataclass"
    if isinstance(target, ast.Attribute):
        return target.attr == "dataclass"
    return False


def audit_ast_adjustable(py_path: Path) -> dict[str, Any]:
    """Static AST audit compatible with `eval_adjustable.py (V1.1)` contract."""
    src = Path(py_path).read_text(encoding="utf-8")
    lines = src.splitlines()
    total_lines = len(lines)
    code_lines = sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))

    base: dict[str, Any] = {
        "total_lines": total_lines,
        "code_lines": code_lines,
        "security_passed": False,
        "security_violations": [],
        "interface_passed": False,
        "interface_violations": [],
        "scalar_param_count": 0,
        "scalar_param_names": [],
        "total_numeric_literals": 0,
        "frozen_table_lines": 0,
        "frozen_table_ratio": 0.0,
        "coord_tuple_count": 0,
        "flat_coord_array_detected": False,
        "patch_record_calls": 0,
        "id_patch_table_detected": False,
        "semantic_zone_count": 0,
        "feature_calls": {},
        "high_level_calls": 0,
        "low_level_calls": 0,
        "high_level_ratio": 0.0,
        "uses_cad_ops": False,
        "uses_fill_n_sided": False,
        "uses_sew_shell": False,
        "global_table_scaling_suspected": False,
        "anti_cheat_flags": [],
    }

    try:
        tree = ast.parse(src, filename=str(py_path))
    except SyntaxError as exc:
        base["security_violations"] = [f"SyntaxError: {exc}"]
        base["interface_violations"] = [f"SyntaxError: {exc}"]
        return base

    params_node: ast.ClassDef | None = None
    has_build = False
    iface_violations: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Params":
            params_node = node
        elif isinstance(node, ast.FunctionDef) and node.name == "build":
            has_build = True

    if params_node is None:
        iface_violations.append("Missing `@dataclass class Params`")
    elif not any(_is_dataclass_decorator(d) for d in params_node.decorator_list):
        iface_violations.append("`class Params` must be decorated with `@dataclass`")
    if not has_build:
        iface_violations.append("Missing top-level `def build(params)` function")

    scalar_param_names: list[str] = []
    if params_node is not None:
        for stmt in params_node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                val = _extract_numeric_val(stmt.value)
                if val is not None:
                    scalar_param_names.append(stmt.target.id)

    # Walk excluding Params class body for body-literal density (Params defaults are audited by legacy_adapter V1.2.1)
    nontrivial_lits = 0
    coord_tuples = 0
    flat_coord_array = False
    id_patch_table = False
    patch_record_calls = 0
    feature_calls: dict[str, int] = {}
    low_level_calls = 0
    uses_cad_ops = False
    uses_fill_n_sided = False
    uses_sew_shell = False
    global_scale = False
    anti_cheat_flags: list[str] = []
    table_line_nums: set[int] = set()
    semantic_funcs = 0

    def _walk_node(node: ast.AST, in_params: bool = False) -> None:
        nonlocal nontrivial_lits, coord_tuples, flat_coord_array, id_patch_table
        nonlocal patch_record_calls, low_level_calls, uses_cad_ops, uses_fill_n_sided
        nonlocal uses_sew_shell, global_scale, semantic_funcs

        if node is params_node:
            return

        if isinstance(node, ast.FunctionDef) and node.name != "build" and not node.name.startswith("_"):
            semantic_funcs += 1

        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "cad_ops":
                    uses_cad_ops = True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "cad_ops":
                uses_cad_ops = True
                for alias in node.names:
                    if alias.name == "fill_n_sided":
                        uses_fill_n_sided = True
                    elif alias.name == "sew_shell":
                        uses_sew_shell = True

        # Handle signed numeric literal once without double-counting child Constant
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            nv = _extract_numeric_val(node)
            if nv is not None:
                if _is_nontrivial_num(nv):
                    nontrivial_lits += 1
                return
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if _is_nontrivial_num(node.value):
                nontrivial_lits += 1
            return

        if isinstance(node, (ast.Tuple, ast.List)):
            elts = node.elts
            if 2 <= len(elts) <= 3 and all(_extract_numeric_val(e) is not None for e in elts):
                coord_tuples += 1
                if hasattr(node, "lineno"):
                    table_line_nums.add(int(node.lineno))
            elif len(elts) >= 30 and all(_extract_numeric_val(e) is not None for e in elts):
                flat_coord_array = True
                if hasattr(node, "lineno") and hasattr(node, "end_lineno") and node.end_lineno:
                    table_line_nums.update(range(int(node.lineno), int(node.end_lineno) + 1))

        if isinstance(node, ast.Dict) and len(node.keys) >= 20:
            int_keys = sum(
                1 for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, int) and not isinstance(k.value, bool)
            )
            if int_keys >= 20:
                id_patch_table = True
                if hasattr(node, "lineno") and hasattr(node, "end_lineno") and node.end_lineno:
                    table_line_nums.update(range(int(node.lineno), int(node.end_lineno) + 1))

        if isinstance(node, ast.Call):
            fn_name: str | None = None
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name:
                if fn_name in HIGH_LEVEL_TOKENS:
                    feature_calls[fn_name] = feature_calls.get(fn_name, 0) + 1
                if fn_name in LOW_LEVEL_TOKENS:
                    low_level_calls += 1
                if fn_name in PATCH_RECORD_TOKENS:
                    patch_record_calls += 1
                if fn_name == "scale":
                    global_scale = True
                    anti_cheat_flags.append("explicit_scale_call")

        for child in ast.iter_child_nodes(node):
            _walk_node(child, in_params=in_params)

    for top in tree.body:
        _walk_node(top)

    high_level_calls = sum(feature_calls.values())
    tot_feat = high_level_calls + low_level_calls
    frozen_table_lines = len(table_line_nums) if coord_tuples >= 20 or flat_coord_array or id_patch_table else 0

    base.update({
        "security_passed": True,
        "security_violations": [],
        "interface_passed": len(iface_violations) == 0,
        "interface_violations": iface_violations,
        "scalar_param_count": len(scalar_param_names),
        "scalar_param_names": scalar_param_names,
        "total_numeric_literals": nontrivial_lits,
        "frozen_table_lines": frozen_table_lines,
        "frozen_table_ratio": round(frozen_table_lines / max(1, code_lines), 4),
        "coord_tuple_count": coord_tuples,
        "flat_coord_array_detected": flat_coord_array,
        "patch_record_calls": patch_record_calls,
        "id_patch_table_detected": id_patch_table,
        "semantic_zone_count": semantic_funcs,
        "feature_calls": feature_calls,
        "high_level_calls": high_level_calls,
        "low_level_calls": low_level_calls,
        "high_level_ratio": round(high_level_calls / tot_feat, 4) if tot_feat > 0 else 0.0,
        "uses_cad_ops": uses_cad_ops,
        "uses_fill_n_sided": uses_fill_n_sided,
        "uses_sew_shell": uses_sew_shell,
        "global_table_scaling_suspected": global_scale,
        "anti_cheat_flags": anti_cheat_flags,
    })
    return base


def _sew_reference_shape(shape: Any, tol: float = 0.05) -> Any:
    """Sew all faces of a build123d shape into a clean stitched Shape via OCCT."""
    from build123d import Shape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    sewer = BRepBuilderAPI_Sewing(float(tol))
    exp = TopExp_Explorer(shape.wrapped, TopAbs_FACE)
    added = 0
    while exp.More():
        sewer.Add(exp.Current())
        added += 1
        exp.Next()
    if added == 0:
        return shape
    sewer.Perform()
    return Shape(sewer.SewedShape())


def _sample_edge_polyline(topo_edge: Any, n_steps: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample points & segments along a single OCCT TopoDS_Edge."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    try:
        curve = BRepAdaptor_Curve(topo_edge)
        u0 = float(curve.FirstParameter())
        u1 = float(curve.LastParameter())
        if not (math.isfinite(u0) and math.isfinite(u1)) or abs(u1 - u0) < 1e-12:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
        us = np.linspace(u0, u1, max(2, int(n_steps) + 1))
        pts = np.empty((len(us), 3), dtype=np.float64)
        for i, u in enumerate(us):
            p = curve.Value(float(u))
            pts[i] = (p.X(), p.Y(), p.Z())
        return pts, pts[:-1], pts[1:]
    except Exception:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))


def _topology_stats(
    shape: Any,
    sample_free_edges: bool = False,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute true-sewn OCCT topology statistics and optional free-edge geometry."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    wrapped = shape.wrapped

    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(wrapped, TopAbs_FACE, face_map)
    n_faces = int(face_map.Extent())

    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(wrapped, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    # Disjoint-set union over face indices (1..n_faces) via shared edges
    parent = list(range(n_faces + 1))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    shared_edges = 0
    free_edges = 0
    nonmanifold_edges = 0
    free_edge_shapes: list[Any] = []
    free_edge_midpoints: list[np.ndarray] = []
    free_edge_lengths: list[float] = []

    for i in range(1, edge_face_map.Extent() + 1):
        edge_shape = edge_face_map.FindKey(i)
        topo_edge = TopoDS.Edge_s(edge_shape)
        if BRep_Tool.Degenerated_s(topo_edge):
            continue
        adj_list = edge_face_map.FindFromIndex(i)
        adj_fids: list[int] = []
        seen_fids: set[int] = set()
        for fshape in adj_list:
            fid = int(face_map.FindIndex(fshape))
            if fid > 0 and fid not in seen_fids:
                seen_fids.add(fid)
                adj_fids.append(fid)

        deg = len(adj_fids)
        if deg >= 2:
            shared_edges += 1
            if deg >= 3:
                nonmanifold_edges += 1
            first = adj_fids[0]
            for other in adj_fids[1:]:
                _union(first, other)
        elif deg == 1:
            free_edges += 1
            free_edge_shapes.append(topo_edge)
            try:
                c = BRepAdaptor_Curve(topo_edge)
                u0, u1 = float(c.FirstParameter()), float(c.LastParameter())
                if math.isfinite(u0) and math.isfinite(u1) and abs(u1 - u0) > 1e-12:
                    p0 = c.Value(u0)
                    pm = c.Value(0.5 * (u0 + u1))
                    p1 = c.Value(u1)
                    free_edge_midpoints.append(np.array([pm.X(), pm.Y(), pm.Z()], dtype=np.float64))
                    free_edge_lengths.append(
                        math.dist((p0.X(), p0.Y(), p0.Z()), (pm.X(), pm.Y(), pm.Z()))
                        + math.dist((pm.X(), pm.Y(), pm.Z()), (p1.X(), p1.Y(), p1.Z()))
                    )
            except Exception:
                pass

    # Connected face components
    comp_sizes: dict[int, int] = {}
    for fid in range(1, n_faces + 1):
        r = _find(fid)
        comp_sizes[r] = comp_sizes.get(r, 0) + 1
    n_components = len(comp_sizes)
    n_major_shells = sum(1 for cnt in comp_sizes.values() if cnt >= 2) or n_components

    # Raw OCCT shells validity
    raw_shells = 0
    valid_shells = 0
    sh_exp = TopExp_Explorer(wrapped, TopAbs_SHELL)
    while sh_exp.More():
        raw_shells += 1
        try:
            if BRepCheck_Analyzer(sh_exp.Current(), True).IsValid():
                valid_shells += 1
        except Exception:
            pass
        sh_exp.Next()

    # Count unsewn coincident free-edge pairs (midpoint within 0.05 mm & length within 0.1 mm)
    unsewn_pairs = 0
    if len(free_edge_midpoints) >= 2:
        mids = np.vstack(free_edge_midpoints)
        lens = np.asarray(free_edge_lengths, dtype=np.float64)
        tree = cKDTree(mids)
        for a, b in tree.query_pairs(r=0.05):
            if abs(lens[a] - lens[b]) <= max(0.1, 0.05 * max(lens[a], lens[b])):
                unsewn_pairs += 1

    denom = shared_edges + free_edges
    shared_ratio = round(shared_edges / denom, 6) if denom > 0 else 0.0

    topo_dict: dict[str, Any] = {
        "n_faces": n_faces,
        "n_shells": n_components,
        "n_major_shells": n_major_shells,
        "raw_shells": raw_shells,
        "valid_shells": valid_shells,
        "all_shells_valid": (valid_shells == raw_shells) if raw_shells > 0 else True,
        "shared_edges": shared_edges,
        "free_edges": free_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "shared_edge_ratio": shared_ratio,
        "unsewn_coincident_pairs": unsewn_pairs,
    }

    if sample_free_edges and free_edge_shapes:
        pts_list: list[np.ndarray] = []
        sa_list: list[np.ndarray] = []
        sb_list: list[np.ndarray] = []
        for te in free_edge_shapes:
            ep, sa, sb = _sample_edge_polyline(te, n_steps=10)
            if len(ep) > 0:
                pts_list.append(ep)
                sa_list.append(sa)
                sb_list.append(sb)
        if pts_list:
            edge_geom = (
                np.vstack(pts_list),
                np.vstack(sa_list),
                np.vstack(sb_list),
            )
        else:
            empty = np.zeros((0, 3), dtype=np.float64)
            edge_geom = (empty, empty, empty)
    else:
        empty = np.zeros((0, 3), dtype=np.float64)
        edge_geom = (empty, empty, empty)

    return topo_dict, edge_geom


def _sample_shape_surface(
    shape: Any,
    n_points: int = 12000,
    tol: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Tessellate B-Rep shape and deterministically area-sample surface points."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    wrapped = shape.wrapped
    BRepMesh_IncrementalMesh(wrapped, float(tol), False, 0.5, True)

    shape_box = Bnd_Box()
    BRepBndLib.Add_s(wrapped, shape_box)
    if not shape_box.IsVoid():
        sxmin, symin, szmin, sxmax, symax, szmax = shape_box.Get()
        s_min = np.array([sxmin, symin, szmin], dtype=np.float64)
        s_max = np.array([sxmax, symax, szmax], dtype=np.float64)
    else:
        s_min = np.zeros(3, dtype=np.float64)
        s_max = np.zeros(3, dtype=np.float64)

    all_verts: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    tri_face_ids: list[np.ndarray] = []

    n_faces = 0
    valid_faces = 0
    unmeshed_faces = 0
    spikes_gt_2mm = 0
    max_overshoot = 0.0
    v_offset = 0

    exp = TopExp_Explorer(wrapped, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        face_idx = n_faces
        n_faces += 1
        try:
            if BRepCheck_Analyzer(face, True).IsValid():
                valid_faces += 1
        except Exception:
            pass

        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or tri.NbNodes() < 3 or tri.NbTriangles() < 1:
            unmeshed_faces += 1
            exp.Next()
            continue

        trsf = loc.Transformation()
        n_nodes = int(tri.NbNodes())
        verts = np.empty((n_nodes, 3), dtype=np.float64)
        for i in range(1, n_nodes + 1):
            p = tri.Node(i).Transformed(trsf)
            verts[i - 1] = (p.X(), p.Y(), p.Z())

        # Check mesh vertex overshoot against analytic shape bounding box
        if not shape_box.IsVoid():
            over = np.maximum(0.0, np.maximum(s_min - verts, verts - s_max))
            face_over = float(np.max(over)) if len(over) else 0.0
            if face_over > max_overshoot:
                max_overshoot = face_over
            if face_over > 2.0:
                spikes_gt_2mm += 1

        n_t = int(tri.NbTriangles())
        tris = np.empty((n_t, 3), dtype=np.int64)
        for j in range(1, n_t + 1):
            t = tri.Triangle(j)
            i1, i2, i3 = t.Get()
            tris[j - 1] = (i1 - 1 + v_offset, i2 - 1 + v_offset, i3 - 1 + v_offset)

        all_verts.append(verts)
        all_tris.append(tris)
        tri_face_ids.append(np.full(n_t, face_idx, dtype=np.int64))
        v_offset += n_nodes
        exp.Next()

    if not all_verts or not all_tris:
        empty_f = np.zeros((0, 3), dtype=np.float64)
        empty_i = np.zeros((0, 3), dtype=np.int64)
        mesh_dict = {
            "n_faces": n_faces,
            "valid_faces": valid_faces,
            "valid_face_ratio": round(valid_faces / max(1, n_faces), 6),
            "unmeshed_faces": unmeshed_faces,
            "total_triangles": 0,
            "spikes_gt_2mm": spikes_gt_2mm,
            "max_face_overshoot_mm": round(max_overshoot, 4),
            "_sample_face_idx": np.zeros(0, dtype=np.int64),
        }
        return empty_f, empty_f, empty_i, empty_f, mesh_dict

    V = np.vstack(all_verts)
    T = np.vstack(all_tris)
    tri_fidx = np.concatenate(tri_face_ids)

    v0 = V[T[:, 0]]
    v1 = V[T[:, 1]]
    v2 = V[T[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * double_area
    total_area = float(np.sum(areas))

    if total_area <= 1e-12 or n_points <= 0:
        pts = np.zeros((0, 3), dtype=np.float64)
        normals = np.zeros((0, 3), dtype=np.float64)
        sample_fidx = np.zeros(0, dtype=np.int64)
    else:
        rng = np.random.default_rng(42)
        probs = areas / total_area
        chosen = rng.choice(len(T), size=int(n_points), p=probs)
        r1 = np.sqrt(rng.random(int(n_points)))
        r2 = rng.random(int(n_points))
        a = 1.0 - r1
        b = r1 * (1.0 - r2)
        c = r1 * r2
        pts = a[:, None] * v0[chosen] + b[:, None] * v1[chosen] + c[:, None] * v2[chosen]
        cn = cross[chosen]
        cn_norm = np.linalg.norm(cn, axis=1, keepdims=True)
        normals = cn / np.maximum(cn_norm, 1e-12)
        sample_fidx = tri_fidx[chosen]

    mesh_dict = {
        "n_faces": n_faces,
        "valid_faces": valid_faces,
        "valid_face_ratio": round(valid_faces / max(1, n_faces), 6),
        "unmeshed_faces": unmeshed_faces,
        "total_triangles": int(len(T)),
        "spikes_gt_2mm": spikes_gt_2mm,
        "max_face_overshoot_mm": round(max_overshoot, 4),
        "_sample_face_idx": sample_fidx,
    }
    return pts, V, T, normals, mesh_dict


def _closest_points_on_triangles_batch(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact vectorized closest point on triangle (a, b, c) for broadcastable arrays (..., 3).

    Implements Christer Ericson's Voronoi-region algorithm.
    """
    ab = b - a
    ac = c - a
    ap = pts - a

    d1 = np.einsum("...i,...i->...", ab, ap)
    d2 = np.einsum("...i,...i->...", ac, ap)

    bp = pts - b
    d3 = np.einsum("...i,...i->...", ab, bp)
    d4 = np.einsum("...i,...i->...", ac, bp)

    cp = pts - c
    d5 = np.einsum("...i,...i->...", ab, cp)
    d6 = np.einsum("...i,...i->...", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default: inside face region
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-15, denom, 1.0)
    v_face = vb / safe_denom
    w_face = vc / safe_denom
    out = a + ab * v_face[..., None] + ac * w_face[..., None]

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    bc_den = (d4 - d3) + (d5 - d6)
    w_bc = np.where(np.abs(bc_den) > 1e-15, (d4 - d3) / np.where(np.abs(bc_den) > 1e-15, bc_den, 1.0), 0.0)
    w_bc = np.clip(w_bc, 0.0, 1.0)
    out = np.where(m_bc[..., None], b + (c - b) * w_bc[..., None], out)

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    ac_den = d2 - d6
    w_ac = np.where(np.abs(ac_den) > 1e-15, d2 / np.where(np.abs(ac_den) > 1e-15, ac_den, 1.0), 0.0)
    w_ac = np.clip(w_ac, 0.0, 1.0)
    out = np.where(m_ac[..., None], a + ac * w_ac[..., None], out)

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    ab_den = d1 - d3
    v_ab = np.where(np.abs(ab_den) > 1e-15, d1 / np.where(np.abs(ab_den) > 1e-15, ab_den, 1.0), 0.0)
    v_ab = np.clip(v_ab, 0.0, 1.0)
    out = np.where(m_ab[..., None], a + ab * v_ab[..., None], out)

    # Vertex C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    out = np.where(m_c[..., None], c, out)

    # Vertex B
    m_b = (d3 >= 0.0) & (d4 <= d3)
    out = np.where(m_b[..., None], b, out)

    # Vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    out = np.where(m_a[..., None], a, out)

    return out


def _point_to_triangles_dist_and_closest(
    pts: np.ndarray,
    V: np.ndarray,
    T: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact point-to-mesh distance & closest points using hybrid exact/KD-tree search."""
    pts = np.asarray(pts, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    T = np.asarray(T, dtype=np.int64)
    n_pts = len(pts)
    n_tris = len(T)
    if n_pts == 0 or n_tris == 0:
        return np.zeros(n_pts, dtype=np.float64), np.zeros((n_pts, 3), dtype=np.float64)

    A = V[T[:, 0]]
    B = V[T[:, 1]]
    C = V[T[:, 2]]

    best_d2 = np.full(n_pts, np.inf, dtype=np.float64)
    best_cp = np.zeros((n_pts, 3), dtype=np.float64)

    if n_tris <= 384:
        # Exact all-pairs chunked evaluation (fast and zero approximation error)
        chunk = 512
        for start in range(0, n_pts, chunk):
            end = min(n_pts, start + chunk)
            p = pts[start:end, None, :]  # (B, 1, 3)
            cp = _closest_points_on_triangles_batch(p, A[None, :, :], B[None, :, :], C[None, :, :])
            diff = cp - p
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            idx = np.argmin(d2, axis=1)
            rows = np.arange(end - start)
            best_d2[start:end] = d2[rows, idx]
            best_cp[start:end] = cp[rows, idx]
        return np.sqrt(np.maximum(best_d2, 0.0)), best_cp

    # Large mesh: index 7 anchor points per triangle (3 verts + centroid + 3 edge midpoints)
    # and always evaluate the largest 48 triangles to guarantee large planar plates are never missed.
    cent = (A + B + C) / 3.0
    m_ab = 0.5 * (A + B)
    m_bc = 0.5 * (B + C)
    m_ca = 0.5 * (C + A)
    anchors = np.vstack([A, B, C, cent, m_ab, m_bc, m_ca])
    anchor_tri = np.tile(np.arange(n_tris, dtype=np.int64), 7)
    tree = cKDTree(anchors)

    k = min(36, len(anchors))
    _, nn_idx = tree.query(pts, k=k)
    if k == 1:
        nn_idx = nn_idx[:, None]
    cand_tris = anchor_tri[nn_idx]  # (N, k)

    # Also evaluate top-48 largest triangles by area
    tri_areas = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    large_n = min(48, n_tris)
    large_tris = np.argpartition(tri_areas, -large_n)[-large_n:]

    chunk = 512
    for start in range(0, n_pts, chunk):
        end = min(n_pts, start + chunk)
        p = pts[start:end]
        ct = cand_tris[start:end]  # (B, k)
        cp = _closest_points_on_triangles_batch(p[:, None, :], A[ct], B[ct], C[ct])
        diff = cp - p[:, None, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        idx = np.argmin(d2, axis=1)
        rows = np.arange(end - start)
        best_d2[start:end] = d2[rows, idx]
        best_cp[start:end] = cp[rows, idx]

        # Check large triangles
        cp_l = _closest_points_on_triangles_batch(
            p[:, None, :], A[large_tris][None, :, :], B[large_tris][None, :, :], C[large_tris][None, :, :]
        )
        diff_l = cp_l - p[:, None, :]
        d2_l = np.einsum("ijk,ijk->ij", diff_l, diff_l)
        idx_l = np.argmin(d2_l, axis=1)
        d2_l_min = d2_l[rows, idx_l]
        better = d2_l_min < best_d2[start:end]
        best_d2[start:end] = np.where(better, d2_l_min, best_d2[start:end])
        best_cp[start:end] = np.where(better[:, None], cp_l[rows, idx_l], best_cp[start:end])

    return np.sqrt(np.maximum(best_d2, 0.0)), best_cp


def _point_to_triangles_dist(pts: np.ndarray, V: np.ndarray, T: np.ndarray) -> np.ndarray:
    d, _ = _point_to_triangles_dist_and_closest(pts, V, T)
    return d


def _point_to_segments_dist(pts: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    """Exact vectorized point-to-segment distances."""
    pts = np.asarray(pts, dtype=np.float64)
    seg_a = np.asarray(seg_a, dtype=np.float64)
    seg_b = np.asarray(seg_b, dtype=np.float64)
    n_pts = len(pts)
    n_seg = len(seg_a)
    if n_pts == 0 or n_seg == 0:
        return np.zeros(n_pts, dtype=np.float64)

    ab = seg_b - seg_a
    ab_len2 = np.einsum("ij,ij->i", ab, ab)
    safe_len2 = np.where(ab_len2 > 1e-15, ab_len2, 1.0)

    out = np.empty(n_pts, dtype=np.float64)
    if n_seg <= 512:
        chunk = 512
        for start in range(0, n_pts, chunk):
            end = min(n_pts, start + chunk)
            p = pts[start:end, None, :]
            ap = p - seg_a[None, :, :]
            t = np.einsum("ijk,jk->ij", ap, ab) / safe_len2[None, :]
            t = np.clip(t, 0.0, 1.0)
            proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", p - proj, p - proj)
            out[start:end] = np.sqrt(np.maximum(np.min(d2, axis=1), 0.0))
        return out

    mids = 0.5 * (seg_a + seg_b)
    anchors = np.vstack([seg_a, seg_b, mids])
    anchor_seg = np.tile(np.arange(n_seg, dtype=np.int64), 3)
    tree = cKDTree(anchors)
    k = min(32, len(anchors))
    _, nn = tree.query(pts, k=k)
    if k == 1:
        nn = nn[:, None]
    cs = anchor_seg[nn]
    chunk = 512
    for start in range(0, n_pts, chunk):
        end = min(n_pts, start + chunk)
        p = pts[start:end, None, :]
        c_idx = cs[start:end]
        sa = seg_a[c_idx]
        sv = ab[c_idx]
        sl2 = safe_len2[c_idx]
        t = np.clip(np.einsum("ijk,ijk->ij", p - sa, sv) / sl2, 0.0, 1.0)
        proj = sa + t[:, :, None] * sv
        d2 = np.einsum("ijk,ijk->ij", p - proj, p - proj)
        out[start:end] = np.sqrt(np.maximum(np.min(d2, axis=1), 0.0))
    return out


def _fit_affine_lstsq(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit 3x3 matrix A and 3-vector t minimizing ||src @ A.T + t - dst||_F^2."""
    X = np.hstack([src, np.ones((len(src), 1), dtype=np.float64)])
    # Small Tikhonov regularization for degenerate/coplanar point sets
    XtX = X.T @ X + 1e-8 * np.eye(4, dtype=np.float64)
    XtY = X.T @ dst
    W = np.linalg.solve(XtX, XtY)  # (4, 3)
    A = W[:3, :].T  # (3, 3)
    t = W[3, :]
    return A, t


def compute_affine_icp_residual(
    nom_pts: np.ndarray,
    nom_V: np.ndarray,
    nom_T: np.ndarray,
    pert_pts: np.ndarray,
    pert_V: np.ndarray,
    pert_T: np.ndarray,
    nom_edge_geom: tuple[np.ndarray, np.ndarray, np.ndarray],
    pert_edge_geom: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    """5-Init Bidirectional Anti-Affine ICP measuring global-affine explainability."""
    nom_pts = np.asarray(nom_pts, dtype=np.float64)
    pert_pts = np.asarray(pert_pts, dtype=np.float64)
    if len(nom_pts) < 8 or len(pert_pts) < 8 or len(nom_T) == 0 or len(pert_T) == 0:
        return {
            "affine_residual_p95_mm": 0.0,
            "affine_residual_p98_mm": 0.0,
            "affine_residual_p99_mm": 0.0,
            "affine_edge_residual_p95_mm": 0.0,
            "affine_edge_residual_p99_mm": 0.0,
            "best_init": "empty",
        }

    # Subsample deterministically for fast ICP iterations, then evaluate on full sets
    max_sub = 1200
    idx_n = np.linspace(0, len(nom_pts) - 1, min(len(nom_pts), max_sub), dtype=np.int64)
    idx_p = np.linspace(0, len(pert_pts) - 1, min(len(pert_pts), max_sub), dtype=np.int64)
    n_sub = nom_pts[idx_n]
    p_sub = pert_pts[idx_p]

    n_min, n_max = nom_pts.min(axis=0), nom_pts.max(axis=0)
    p_min, p_max = pert_pts.min(axis=0), pert_pts.max(axis=0)
    n_span = np.maximum(n_max - n_min, 1e-6)
    p_span = np.maximum(p_max - p_min, 1e-6)
    n_mean = nom_pts.mean(axis=0)
    p_mean = pert_pts.mean(axis=0)
    n_std = np.maximum(nom_pts.std(axis=0), 1e-6)
    p_std = np.maximum(pert_pts.std(axis=0), 1e-6)

    # 5 initializations: identity, bbox-scale, centroid-isotropic, std-anisotropic, PCA-aligned
    s_bbox = p_span / n_span
    A_bbox = np.diag(s_bbox)
    t_bbox = p_min - s_bbox * n_min

    s_iso = float(np.linalg.norm(p_std) / np.linalg.norm(n_std))
    A_iso = np.eye(3) * s_iso
    t_iso = p_mean - A_iso @ n_mean

    s_std = p_std / n_std
    A_std = np.diag(s_std)
    t_std = p_mean - A_std @ n_mean

    # PCA init
    _, _, Vt_n = np.linalg.svd(n_sub - n_mean, full_matrices=False)
    _, _, Vt_p = np.linalg.svd(p_sub - p_mean, full_matrices=False)
    R_pca = Vt_p.T @ Vt_n
    if np.linalg.det(R_pca) < 0:
        Vt_p[-1, :] *= -1.0
        R_pca = Vt_p.T @ Vt_n
    A_pca = R_pca * s_iso
    t_pca = p_mean - A_pca @ n_mean

    inits = [
        ("identity", np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)),
        ("bbox_aniso", A_bbox, t_bbox),
        ("centroid_iso", A_iso, t_iso),
        ("std_aniso", A_std, t_std),
        ("pca_iso", A_pca, t_pca),
    ]

    pert_tree = cKDTree(pert_pts)
    nom_tree = cKDTree(nom_pts)

    best_score = float("inf")
    best_A = np.eye(3, dtype=np.float64)
    best_t = np.zeros(3, dtype=np.float64)
    best_name = "identity"

    for name, A0, t0 in inits:
        A = A0.copy()
        t = t0.copy()
        for _ in range(10):
            warped = n_sub @ A.T + t
            _, nn_p = pert_tree.query(warped)
            A_new, t_new = _fit_affine_lstsq(n_sub, pert_pts[nn_p])
            det = float(np.linalg.det(A_new))
            if not (0.05 <= abs(det) <= 20.0):
                break
            if np.max(np.abs(A_new - A)) < 1e-4 and np.max(np.abs(t_new - t)) < 1e-3:
                A, t = A_new, t_new
                break
            A, t = A_new, t_new

        det = float(np.linalg.det(A))
        if not (0.05 <= abs(det) <= 20.0):
            continue
        A_inv = np.linalg.inv(A)
        w_n2p = n_sub @ A.T + t
        w_p2n = (p_sub - t) @ A_inv.T
        d1, _ = pert_tree.query(w_n2p)
        d2, _ = nom_tree.query(w_p2n)
        sc = float(max(np.percentile(d1, 95), np.percentile(d2, 95)))
        if sc < best_score:
            best_score = sc
            best_A = A
            best_t = t
            best_name = name

    # Final exact mesh-surface evaluation with best global affine transform
    A_inv = np.linalg.inv(best_A)
    warped_nom = nom_pts @ best_A.T + best_t
    warped_pert = (pert_pts - best_t) @ A_inv.T
    d_n2p = _point_to_triangles_dist(warped_nom, pert_V, pert_T)
    d_p2n = _point_to_triangles_dist(warped_pert, nom_V, nom_T)

    res_p95 = float(max(np.percentile(d_n2p, 95), np.percentile(d_p2n, 95)))
    res_p98 = float(max(np.percentile(d_n2p, 98), np.percentile(d_p2n, 98)))
    res_p99 = float(max(np.percentile(d_n2p, 99), np.percentile(d_p2n, 99)))

    edge_p95 = 0.0
    edge_p99 = 0.0
    if len(nom_edge_geom[0]) > 0 and len(pert_edge_geom[0]) > 0:
        w_ne = nom_edge_geom[0] @ best_A.T + best_t
        w_pe = (pert_edge_geom[0] - best_t) @ A_inv.T
        de1 = _point_to_segments_dist(w_ne, pert_edge_geom[1], pert_edge_geom[2])
        de2 = _point_to_segments_dist(w_pe, nom_edge_geom[1], nom_edge_geom[2])
        edge_p95 = float(max(np.percentile(de1, 95), np.percentile(de2, 95)))
        edge_p99 = float(max(np.percentile(de1, 99), np.percentile(de2, 99)))

    return {
        "affine_residual_p95_mm": round(res_p95, 5),
        "affine_residual_p98_mm": round(res_p98, 5),
        "affine_residual_p99_mm": round(res_p99, 5),
        "affine_edge_residual_p95_mm": round(edge_p95, 5),
        "affine_edge_residual_p99_mm": round(edge_p99, 5),
        "best_init": best_name,
    }


def load_eco_spec(eco_spec_path: Path, part_key: str, *, tier_override: str | None = None) -> dict[str, Any]:
    """Minimal fallback ECO spec loader when upstream script is absent."""
    import json

    raw = json.loads(Path(eco_spec_path).read_text(encoding="utf-8"))
    parts = raw.get("parts", raw) if isinstance(raw, dict) else {}
    entry = dict(parts.get(part_key, {}))
    if tier_override:
        entry["tier"] = tier_override
    return entry
