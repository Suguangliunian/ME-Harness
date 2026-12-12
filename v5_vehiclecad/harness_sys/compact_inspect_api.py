"""Compact, Zero-Leak Structured Geometry Inspection API & Budget Reserve Guardrail.

Addresses Round 4 T2 context-window exhaustion (240k tokens) by replacing unbounded
stdout/B-Rep dumps with deterministic, schema-guarded, read-only public geometry tools:
  1. Strict `<= 1536` UTF-8 bytes payload ceiling on every tool call.
  2. Physical isolation from `private/`, `contract.json`, path traversal (`..`),
     absolute/drive paths, symlink escapes, and non-geometry extensions.
  3. Static + dynamic zero-leak guards blocking all forbidden judge keys and
     redacting any host filesystem paths.
  4. Native support for 0-thickness open shells (e.g. BAIC B31 stamping sheet parts)
     using OCCT BRepExtrema_DistShapeShape and BRepAlgoAPI_Section.
  5. InspectionBudgetReserve guardrail preventing inspection starvation so the agent
     always retains dedicated rounds and token budget for coding and submission.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import time
from typing import Any

MAX_INSPECT_PAYLOAD_BYTES = 1536

ALLOWED_GEOMETRY_EXTENSIONS: frozenset[str] = frozenset({".step", ".stp", ".brep"})

# Aligned with cad_harness/layer4_verifier.py FORBIDDEN_VERIFY_KEYS
FORBIDDEN_INSPECT_KEYS: frozenset[str] = frozenset({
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

_INSPECTION_TOOL_PREFIXES: tuple[str, ...] = (
    "inspect_",
    "query_",
    "measure_",
    "read_",
    "list_",
    "probe_",
)

_ALWAYS_ALLOWED_TOOLS: frozenset[str] = frozenset({
    "write_solution",
    "write_and_verify_solution",
    "verify_submission",
    "submit_final",
    "edit_solution",
    "run_verify",
    "submit_solution",
})

# Patterns detecting host filesystem paths (Windows drive, UNC, and Unix root prefixes)
_WINDOWS_DRIVE_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"'<>|,\}\]]*")
_WINDOWS_UNC_PATH_RE = re.compile(r"\\\\[A-Za-z0-9_.\-]+\\[^\s\"'<>|,\}\]]*")
_UNIX_HOST_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-])/(?:project_[^\s\"'<>|,\}\]]*|root|tmp|home|Users|var|etc|opt|usr|mnt|srv|workspace|sandbox)(?:/[^\s\"'<>|,\}\]]*)?"
)
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class InspectSecurityError(PermissionError):
    """Raised when an inspection request violates physical isolation or leak guards."""


# ---------------------------------------------------------------------------
# Path Isolation & Zero-Leak Output Sanitization
# ---------------------------------------------------------------------------

def _check_public_dir_safe(public_dir: Path | str) -> Path:
    raw = Path(public_dir)
    if not raw.exists():
        raise FileNotFoundError(f"Public directory does not exist: {raw.name}")
    pub_root = raw.resolve()
    if not pub_root.is_dir():
        raise InspectSecurityError("public_dir must be a directory")
    if pub_root.name.lower() == "private" or any(p.lower() == "private" for p in pub_root.parts):
        raise InspectSecurityError("Inspection API refuses to read a private/ directory")
    if (pub_root / "contract.json").exists():
        raise InspectSecurityError("Inspection API refuses to read a directory containing contract.json")
    return pub_root


def resolve_safe_public_asset(public_dir: Path | str, relpath: str | Path) -> tuple[Path, str]:
    """Resolve a read-only public geometry asset while blocking all escape/leak vectors.

    Returns:
        (resolved_host_path, normalized_posix_relpath)
    """
    pub_root = _check_public_dir_safe(public_dir)

    if relpath is None:
        raise InspectSecurityError("Asset relpath must not be None")
    raw_rel = str(relpath).strip()
    if not raw_rel:
        raise InspectSecurityError("Asset relpath must not be empty")
    if "\x00" in raw_rel:
        raise InspectSecurityError("Null byte in asset relpath")

    # Block absolute paths, drive letters, home expansion, UNC prefixes
    if (
        raw_rel.startswith(("/", "\\", "~"))
        or _DRIVE_PREFIX_RE.match(raw_rel) is not None
        or Path(raw_rel).is_absolute()
    ):
        raise InspectSecurityError("Absolute or drive-qualified paths are forbidden")

    # Split on both POSIX and Windows separators to catch traversal / private / contract
    parts = [p for p in re.split(r"[\\/]+", raw_rel) if p not in ("", ".")]
    if not parts:
        raise InspectSecurityError("Asset relpath resolves to directory root")
    for part in parts:
        pl = part.lower()
        if part == "..":
            raise InspectSecurityError("Path traversal ('..') is forbidden")
        if pl == "private":
            raise InspectSecurityError("Access to 'private/' segments is forbidden")
        if pl == "contract.json":
            raise InspectSecurityError("Access to 'contract.json' is forbidden")

    candidate = pub_root.joinpath(*parts)

    # Check unresolved symlink escape BEFORE existence check so dangling escape symlinks
    # always raise InspectSecurityError rather than leaking FileNotFoundError.
    resolved_non_strict = candidate.resolve(strict=False)
    try:
        resolved_non_strict.relative_to(pub_root)
    except ValueError as exc:
        raise InspectSecurityError("Resolved path escapes public_dir (symlink or traversal)") from exc

    # Also walk intermediate directories inside pub_root for private/contract.json
    cur = pub_root
    for part in parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            target = cur.resolve(strict=False)
            try:
                target.relative_to(pub_root)
            except ValueError as exc:
                raise InspectSecurityError("Intermediate symlink escapes public_dir") from exc
        if cur.exists() and cur.is_dir() and (cur / "contract.json").exists():
            raise InspectSecurityError("Directory containing contract.json is forbidden")

    if not candidate.exists():
        raise FileNotFoundError(f"Public geometry asset not found: {'/'.join(parts)}")
    if not candidate.is_file():
        raise InspectSecurityError("Target asset must be a regular file")

    resolved = candidate.resolve(strict=True)
    try:
        rel_final = resolved.relative_to(pub_root)
    except ValueError as exc:
        raise InspectSecurityError("Resolved target escapes public_dir") from exc

    if resolved.parent != pub_root and (resolved.parent / "contract.json").exists():
        raise InspectSecurityError("Target parent contains contract.json")
    if any(p.lower() == "private" for p in rel_final.parts):
        raise InspectSecurityError("Resolved target falls inside private/")
    if resolved.suffix.lower() not in ALLOWED_GEOMETRY_EXTENSIONS:
        raise InspectSecurityError(
            f"Unsupported asset extension '{resolved.suffix}'; allowed: {sorted(ALLOWED_GEOMETRY_EXTENSIONS)}"
        )

    return resolved, rel_final.as_posix()


def strip_host_paths(text: str) -> str:
    """Strip any Windows or Unix host absolute filesystem paths from a string."""
    s = str(text)
    s = _WINDOWS_UNC_PATH_RE.sub("<redacted_path>", s)
    s = _WINDOWS_DRIVE_PATH_RE.sub("<redacted_path>", s)
    s = _UNIX_HOST_PATH_RE.sub("<redacted_path>", s)
    return s


def _contains_host_path(text: str) -> bool:
    return bool(
        _WINDOWS_UNC_PATH_RE.search(text)
        or _WINDOWS_DRIVE_PATH_RE.search(text)
        or _UNIX_HOST_PATH_RE.search(text)
    )


def _round_float(val: float, digits: int = 2) -> float:
    if not math.isfinite(val):
        return 0.0
    r = round(float(val), digits)
    return 0.0 if r == 0.0 else r


def _sanitize_obj(obj: Any, *, float_digits: int = 3) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_obj(v, float_digits=float_digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_obj(v, float_digits=float_digits) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_obj(v, float_digits=float_digits) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _round_float(obj, float_digits)
    if isinstance(obj, Path):
        return strip_host_paths(obj.as_posix())
    return strip_host_paths(str(obj))


def assert_inspect_payload_clean(obj: Any, _prefix: str = "") -> None:
    """Recursively assert ZERO forbidden judge keys and ZERO leaked host absolute paths."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_INSPECT_KEYS:
                raise AssertionError(f"Forbidden key `{_prefix}{k}` leaked into inspect payload!")
            if _contains_host_path(str(k)):
                raise AssertionError(f"Host path leaked in key `{_prefix}{k}`!")
            assert_inspect_payload_clean(v, _prefix=f"{_prefix}{k}.")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_inspect_payload_clean(item, _prefix=f"{_prefix}[{idx}].")
    elif isinstance(obj, str):
        if _contains_host_path(obj):
            raise AssertionError(f"Host absolute path leaked in `{_prefix}`: {obj!r}")


def dumps_compact(obj: Any) -> str:
    """Serialize deterministically to compact UTF-8 JSON."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _finalize_payload_bytes(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Set exact UTF-8 byte length inside `payload_bytes` via fixed-point iteration."""
    data["payload_bytes"] = 0
    raw = dumps_compact(data)
    for _ in range(4):
        n_bytes = len(raw.encode("utf-8"))
        if data["payload_bytes"] == n_bytes:
            break
        data["payload_bytes"] = n_bytes
        raw = dumps_compact(data)
    return data, raw


def _truncate_strings_inplace(obj: Any, max_chars: int) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("asset", "asset_a", "asset_b", "next_cursor", "reason", "tool", "shell_type", "clearance_state"):
                out[k] = v
            else:
                out[k] = _truncate_strings_inplace(v, max_chars)
        return out
    if isinstance(obj, list):
        return [_truncate_strings_inplace(v, max_chars) for v in obj]
    if isinstance(obj, str) and len(obj) > max_chars:
        return obj[: max(1, max_chars - 3)] + "..."
    return obj


def sanitize_and_pack_payload(
    payload: dict[str, Any],
    *,
    max_bytes: int = MAX_INSPECT_PAYLOAD_BYTES,
    list_field: str | None = None,
    next_cursor: str | None = None,
    truncated: bool = False,
    float_digits: int = 3,
) -> tuple[dict[str, Any], str]:
    """Sanitize, statically verify zero forbidden keys/host paths, and pack <= max_bytes."""
    data = _sanitize_obj(payload, float_digits=float_digits)
    if not isinstance(data, dict):
        raise TypeError("payload must be a dict")

    # Verify BEFORE packing so forbidden keys are never silently stripped away
    assert_inspect_payload_clean(data)

    data["truncated"] = bool(truncated)
    data["next_cursor"] = next_cursor
    data, raw = _finalize_payload_bytes(data)

    # 1. Trim list_field deterministically if oversized
    if len(raw.encode("utf-8")) > max_bytes and list_field and isinstance(data.get(list_field), list):
        items = list(data[list_field])
        while items and len(raw.encode("utf-8")) > max_bytes:
            items.pop()
            data[list_field] = items
            data["truncated"] = True
            data, raw = _finalize_payload_bytes(data)

    # 2. Progressively cap long free-text strings if still oversized
    for cap in (160, 96, 48, 24):
        if len(raw.encode("utf-8")) <= max_bytes:
            break
        data = _truncate_strings_inplace(data, cap)
        data["truncated"] = True
        data, raw = _finalize_payload_bytes(data)

    # 3. Drop non-essential secondary detail fields if extreme payload still exceeds limit
    if len(raw.encode("utf-8")) > max_bytes:
        for drop_key in ("top_normals", "face_types", "components", "faces", "guidance", "notes"):
            if drop_key in data and len(raw.encode("utf-8")) > max_bytes:
                if isinstance(data[drop_key], list):
                    data[drop_key] = []
                elif isinstance(data[drop_key], dict):
                    data[drop_key] = {}
                else:
                    data.pop(drop_key, None)
                data["truncated"] = True
                data, raw = _finalize_payload_bytes(data)

    assert_inspect_payload_clean(data)
    byte_len = len(raw.encode("utf-8"))
    if byte_len > max_bytes:
        raise ValueError(f"Inspect payload exceeded {max_bytes} bytes ({byte_len} bytes)")
    return data, raw


# ---------------------------------------------------------------------------
# OCCT / build123d Geometry Loading & Helpers (Read-Only, Open-Shell Native)
# ---------------------------------------------------------------------------

_SHAPE_CACHE: dict[tuple[str, int, int], Any] = {}
_SHAPE_CACHE_MAX = 32


def clear_shape_cache() -> None:
    """Clear the in-memory read-only geometry cache (useful for cold-load benchmarks)."""
    _SHAPE_CACHE.clear()


def _load_occt_shape(resolved_path: Path, *, use_cache: bool = True) -> Any:
    """Load a STEP or BREP file into an OCCT TopoDS_Shape (read-only)."""
    st = resolved_path.stat()
    cache_key = (str(resolved_path), st.st_mtime_ns, st.st_size)
    if use_cache and cache_key in _SHAPE_CACHE:
        return _SHAPE_CACHE[cache_key]

    from build123d import import_brep, import_step

    ext = resolved_path.suffix.lower()
    if ext in (".step", ".stp"):
        b3d_shape = import_step(str(resolved_path))
    elif ext == ".brep":
        b3d_shape = import_brep(str(resolved_path))
    else:
        raise InspectSecurityError(f"Unsupported extension: {ext}")

    topo_shape = b3d_shape.wrapped
    if use_cache:
        if len(_SHAPE_CACHE) >= _SHAPE_CACHE_MAX:
            _SHAPE_CACHE.pop(next(iter(_SHAPE_CACHE)))
        _SHAPE_CACHE[cache_key] = topo_shape
    return topo_shape


def _unwrap_shape(shape_obj: Any) -> Any:
    """Accept either a build123d Shape (has .wrapped) or a raw OCCT TopoDS_Shape."""
    if hasattr(shape_obj, "wrapped"):
        return shape_obj.wrapped
    return shape_obj


def _shape_bbox(topo_shape: Any) -> list[float]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(topo_shape, box, False, False)
    if box.IsVoid():
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    cmin = box.CornerMin()
    cmax = box.CornerMax()
    return [
        float(cmin.X()),
        float(cmin.Y()),
        float(cmin.Z()),
        float(cmax.X()),
        float(cmax.Y()),
        float(cmax.Z()),
    ]


def _make_indexed_shape_map() -> Any:
    try:
        from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher

        return IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    except ImportError:
        from OCP.TopTools import TopTools_IndexedMapOfShape

        return TopTools_IndexedMapOfShape()


def _make_indexed_shape_list_map() -> Any:
    try:
        from OCP.collections import (
            IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher,
        )

        return IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher()
    except ImportError:
        from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

        return TopTools_IndexedDataMapOfShapeListOfShape()


def _count_subshapes(topo_shape: Any, shape_type: Any) -> int:
    from OCP.TopExp import TopExp

    imap = _make_indexed_shape_map()
    TopExp.MapShapes_s(topo_shape, shape_type, imap)
    return int(imap.Extent())


def _classify_shell_topology(topo_shape: Any) -> dict[str, Any]:
    """Compute topology counts, surface area, volume, free edges, and watertight classification."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import (
        TopAbs_EDGE,
        TopAbs_FACE,
        TopAbs_SHELL,
        TopAbs_SOLID,
        TopAbs_VERTEX,
    )
    from OCP.TopExp import TopExp

    n_solids = _count_subshapes(topo_shape, TopAbs_SOLID)
    n_shells = _count_subshapes(topo_shape, TopAbs_SHELL)
    n_faces = _count_subshapes(topo_shape, TopAbs_FACE)
    n_edges = _count_subshapes(topo_shape, TopAbs_EDGE)
    n_vertices = _count_subshapes(topo_shape, TopAbs_VERTEX)

    # Free edge count via edge -> face incidence map
    ef_map = _make_indexed_shape_list_map()
    TopExp.MapShapesAndAncestors_s(topo_shape, TopAbs_EDGE, TopAbs_FACE, ef_map)
    free_edges = 0
    for i in range(1, ef_map.Extent() + 1):
        if ef_map.FindFromIndex(i).Extent() == 1:
            free_edges += 1

    # Surface area
    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(topo_shape, sprops)
    area_mm2 = max(0.0, float(sprops.Mass()))

    # Volume (only physically meaningful for closed solids)
    vprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(topo_shape, vprops)
    raw_vol = abs(float(vprops.Mass()))

    if n_faces == 0:
        is_watertight = False
        shell_type = "empty_or_wire"
        volume_mm3 = None
    elif n_solids > 0 and free_edges == 0 and raw_vol > 1e-6:
        is_watertight = True
        shell_type = "closed_solid"
        volume_mm3 = _round_float(raw_vol, 2)
    elif n_solids == 0:
        is_watertight = False
        shell_type = "open_shell"
        volume_mm3 = None
    else:
        is_watertight = False
        shell_type = "mixed"
        volume_mm3 = _round_float(raw_vol, 2) if raw_vol > 1e-6 else None

    return {
        "n_solids": n_solids,
        "n_shells": n_shells,
        "n_faces": n_faces,
        "n_edges": n_edges,
        "n_vertices": n_vertices,
        "free_edges": free_edges,
        "is_watertight": is_watertight,
        "shell_type": shell_type,
        "area_mm2": _round_float(area_mm2, 2),
        "volume_mm3": volume_mm3,
    }


def _surface_type_name(geom_type: Any) -> str:
    from OCP.GeomAbs import (
        GeomAbs_BezierSurface,
        GeomAbs_BSplineSurface,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_SurfaceOfExtrusion,
        GeomAbs_SurfaceOfRevolution,
        GeomAbs_Torus,
    )

    mapping = {
        GeomAbs_Plane: "plane",
        GeomAbs_Cylinder: "cylinder",
        GeomAbs_Cone: "cone",
        GeomAbs_Sphere: "sphere",
        GeomAbs_Torus: "torus",
        GeomAbs_BSplineSurface: "bspline",
        GeomAbs_BezierSurface: "bezier",
        GeomAbs_SurfaceOfRevolution: "revolution",
        GeomAbs_SurfaceOfExtrusion: "extrusion",
    }
    return mapping.get(geom_type, "other")


def _as_face(shape: Any) -> Any:
    from OCP.TopoDS import TopoDS

    fn = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    return fn(shape)


def _as_edge(shape: Any) -> Any:
    from OCP.TopoDS import TopoDS

    fn = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    return fn(shape)


def _extract_face_info(face_shape: Any, face_id: int) -> dict[str, Any]:
    """Extract compact geometric summary of a single OCCT TopoDS_Face."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_REVERSED

    face = _as_face(face_shape)
    adaptor = BRepAdaptor_Surface(face, True)
    ftype = _surface_type_name(adaptor.GetType())

    # Area and centroid
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area = max(0.0, float(props.Mass()))
    cog = props.CentreOfMass()
    center = [_round_float(cog.X(), 2), _round_float(cog.Y(), 2), _round_float(cog.Z(), 2)]

    # Orientation-aware normal at UV midpoint (or plane normal)
    sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    normal: list[float] | None = None
    extra: dict[str, Any] = {}

    if ftype == "plane":
        d = adaptor.Plane().Axis().Direction()
        normal = [
            _round_float(sign * d.X(), 3),
            _round_float(sign * d.Y(), 3),
            _round_float(sign * d.Z(), 3),
        ]
    else:
        u_mid = 0.5 * (adaptor.FirstUParameter() + adaptor.LastUParameter())
        v_mid = 0.5 * (adaptor.FirstVParameter() + adaptor.LastVParameter())
        try:
            slp = BRepLProp_SLProps(adaptor, u_mid, v_mid, 1, 1e-6)
            if slp.IsNormalDefined():
                nd = slp.Normal()
                normal = [
                    _round_float(sign * nd.X(), 3),
                    _round_float(sign * nd.Y(), 3),
                    _round_float(sign * nd.Z(), 3),
                ]
        except Exception:
            normal = None

        if ftype == "cylinder":
            cyl = adaptor.Cylinder()
            ax = cyl.Axis().Direction()
            extra["axis"] = [_round_float(ax.X(), 3), _round_float(ax.Y(), 3), _round_float(ax.Z(), 3)]
            extra["r_mm"] = _round_float(cyl.Radius(), 2)
        elif ftype == "cone":
            cone = adaptor.Cone()
            ax = cone.Axis().Direction()
            extra["axis"] = [_round_float(ax.X(), 3), _round_float(ax.Y(), 3), _round_float(ax.Z(), 3)]
            extra["r_mm"] = _round_float(cone.RefRadius(), 2)
            extra["semi_deg"] = _round_float(math.degrees(cone.SemiAngle()), 1)
        elif ftype == "sphere":
            extra["r_mm"] = _round_float(adaptor.Sphere().Radius(), 2)
        elif ftype == "torus":
            tor = adaptor.Torus()
            extra["r_maj"] = _round_float(tor.MajorRadius(), 2)
            extra["r_min"] = _round_float(tor.MinorRadius(), 2)

    bb = _shape_bbox(face)
    info: dict[str, Any] = {
        "id": face_id,
        "type": ftype,
        "area": _round_float(area, 2),
        "c": center,
        "bb": [_round_float(v, 1) for v in bb],
    }
    if normal is not None:
        info["n"] = normal
    info.update(extra)
    return info


def _quantize_normal(n: list[float], step: float = 0.05) -> tuple[float, float, float]:
    qx = round(n[0] / step) * step
    qy = round(n[1] / step) * step
    qz = round(n[2] / step) * step
    norm = math.sqrt(qx * qx + qy * qy + qz * qz)
    if norm < 1e-9:
        return (0.0, 0.0, 0.0)
    return (_round_float(qx / norm, 2), _round_float(qy / norm, 2), _round_float(qz / norm, 2))


def _iter_indexed_faces(topo_shape: Any) -> list[Any]:
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp

    fmap = _make_indexed_shape_map()
    TopExp.MapShapes_s(topo_shape, TopAbs_FACE, fmap)
    return [fmap.FindKey(i) for i in range(1, fmap.Extent() + 1)]


# ---------------------------------------------------------------------------
# Tool 1: inspect_step_overview
# ---------------------------------------------------------------------------

def inspect_step_overview(
    public_dir: Path | str,
    relpath: str | Path,
    *,
    top_k_normals: int = 5,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Return a compact (<1.5KB) topological & geometric overview of a public STEP/BREP asset."""
    resolved, norm_rel = resolve_safe_public_asset(public_dir, relpath)
    topo_shape = _load_occt_shape(resolved, use_cache=use_cache)

    topo = _classify_shell_topology(topo_shape)
    bb = _shape_bbox(topo_shape)
    bbox_mm = [_round_float(v, 2) for v in bb]
    dims_mm = [
        _round_float(bb[3] - bb[0], 2),
        _round_float(bb[4] - bb[1], 2),
        _round_float(bb[5] - bb[2], 2),
    ]

    faces = _iter_indexed_faces(topo_shape)
    type_counts: Counter[str] = Counter()
    normal_area: defaultdict[tuple[float, float, float], float] = defaultdict(float)
    normal_faces: Counter[tuple[float, float, float]] = Counter()
    total_face_area = 0.0

    for idx, fshape in enumerate(faces):
        finfo = _extract_face_info(fshape, idx)
        type_counts[finfo["type"]] += 1
        a = float(finfo["area"])
        total_face_area += a
        if "n" in finfo:
            qn = _quantize_normal(finfo["n"])
            normal_area[qn] += a
            normal_faces[qn] += 1

    denom = total_face_area if total_face_area > 1e-9 else 1.0
    k = max(1, min(int(top_k_normals), 8))
    ranked = sorted(normal_area.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    top_normals = [
        {
            "n": [qn[0], qn[1], qn[2]],
            "area": _round_float(area_val, 1),
            "ratio": _round_float(area_val / denom, 3),
            "faces": int(normal_faces[qn]),
        }
        for qn, area_val in ranked
    ]

    payload = {
        "asset": norm_rel,
        "n_solids": topo["n_solids"],
        "n_shells": topo["n_shells"],
        "n_faces": topo["n_faces"],
        "n_edges": topo["n_edges"],
        "n_vertices": topo["n_vertices"],
        "free_edges": topo["free_edges"],
        "is_watertight": topo["is_watertight"],
        "shell_type": topo["shell_type"],
        "bbox_mm": bbox_mm,
        "dims_mm": dims_mm,
        "area_mm2": topo["area_mm2"],
        "volume_mm3": topo["volume_mm3"],
        "face_types": dict(sorted(type_counts.items())),
        "top_normals": top_normals,
    }
    packed, _ = sanitize_and_pack_payload(
        payload,
        max_bytes=MAX_INSPECT_PAYLOAD_BYTES,
        list_field="top_normals",
        next_cursor=None,
        truncated=False,
        float_digits=3,
    )
    return packed


# ---------------------------------------------------------------------------
# Tool 2: query_faces_paginated
# ---------------------------------------------------------------------------

def _parse_cursor(cursor: str | int | None) -> int:
    if cursor is None:
        return 0
    if isinstance(cursor, int):
        return max(0, cursor)
    s = str(cursor).strip()
    if not s:
        return 0
    if s.startswith("offset:"):
        s = s.split(":", 1)[1]
    val = int(s)
    if val < 0:
        raise ValueError(f"Cursor offset must be >= 0, got {val}")
    return val


def _parse_bbox_filter(bbox_filter: Any) -> list[float] | None:
    if bbox_filter is None:
        return None
    if isinstance(bbox_filter, dict):
        return [
            float(bbox_filter.get("xmin", -1e18)),
            float(bbox_filter.get("ymin", -1e18)),
            float(bbox_filter.get("zmin", -1e18)),
            float(bbox_filter.get("xmax", 1e18)),
            float(bbox_filter.get("ymax", 1e18)),
            float(bbox_filter.get("zmax", 1e18)),
        ]
    if isinstance(bbox_filter, (list, tuple)) and len(bbox_filter) == 6:
        return [float(x) for x in bbox_filter]
    raise ValueError("bbox_filter must be a 6-element [xmin,ymin,zmin,xmax,ymax,zmax] sequence or dict")


def _bboxes_overlap(a: list[float], b: list[float]) -> bool:
    return not (
        a[3] < b[0] or a[0] > b[3]
        or a[4] < b[1] or a[1] > b[4]
        or a[5] < b[2] or a[2] > b[5]
    )


def _matches_normal_axis(finfo: dict[str, Any], normal_axis: str) -> bool:
    spec = normal_axis.strip().upper()
    sign = 0
    if spec.startswith("+"):
        sign = 1
        spec = spec[1:]
    elif spec.startswith("-"):
        sign = -1
        spec = spec[1:]
    axis_map = {"X": 0, "Y": 1, "Z": 2}
    if spec not in axis_map:
        raise ValueError(f"normal_axis must be X/Y/Z (optionally +/- prefixed), got {normal_axis!r}")
    idx = axis_map[spec]

    vectors: list[list[float]] = []
    if "n" in finfo:
        vectors.append(finfo["n"])
    if "axis" in finfo:
        vectors.append(finfo["axis"])
    if not vectors:
        return False

    for vec in vectors:
        comp = float(vec[idx])
        if sign == 0 and abs(comp) >= 0.9:
            return True
        if sign > 0 and comp >= 0.9:
            return True
        if sign < 0 and comp <= -0.9:
            return True
    return False


def query_faces_paginated(
    public_dir: Path | str,
    relpath: str | Path,
    *,
    face_type: str | list[str] | tuple[str, ...] | None = None,
    normal_axis: str | None = None,
    bbox_filter: list[float] | tuple[float, ...] | dict[str, float] | None = None,
    min_area_mm2: float = 0.0,
    cursor: str | int | None = None,
    page_size: int = 5,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Filter and deterministically paginate B-Rep faces strictly within <= 1536 bytes."""
    resolved, norm_rel = resolve_safe_public_asset(public_dir, relpath)
    topo_shape = _load_occt_shape(resolved, use_cache=use_cache)

    start_idx = _parse_cursor(cursor)
    eff_page_size = max(1, int(page_size))
    bb_filt = _parse_bbox_filter(bbox_filter)

    allowed_types: set[str] | None = None
    if face_type is not None:
        if isinstance(face_type, str):
            allowed_types = {face_type.strip().lower()}
        else:
            allowed_types = {str(t).strip().lower() for t in face_type}

    raw_faces = _iter_indexed_faces(topo_shape)
    total_faces = len(raw_faces)

    matched: list[dict[str, Any]] = []
    for idx, fshape in enumerate(raw_faces):
        finfo = _extract_face_info(fshape, idx)
        if allowed_types is not None and finfo["type"] not in allowed_types:
            continue
        if float(finfo["area"]) < float(min_area_mm2):
            continue
        if normal_axis is not None and not _matches_normal_axis(finfo, normal_axis):
            continue
        if bb_filt is not None and not _bboxes_overlap(finfo["bb"], bb_filt):
            continue
        matched.append(finfo)

    matched_total = len(matched)
    candidates = matched[start_idx : start_idx + eff_page_size]

    # Dynamically pack faces one-by-one so serialized payload NEVER exceeds 1536 bytes
    # and next_cursor points accurately to the very first unreturned face index.
    packed_faces: list[dict[str, Any]] = []
    for item in candidates:
        trial_faces = packed_faces + [item]
        next_idx = start_idx + len(trial_faces)
        has_more = next_idx < matched_total
        trial_cursor = f"offset:{next_idx}" if has_more else None
        trial_payload = {
            "asset": norm_rel,
            "total_faces": total_faces,
            "matched_faces": matched_total,
            "offset": start_idx,
            "returned": len(trial_faces),
            "faces": trial_faces,
            "truncated": has_more,
            "next_cursor": trial_cursor,
        }
        _, trial_raw = _finalize_payload_bytes(trial_payload)
        if len(trial_raw.encode("utf-8")) <= MAX_INSPECT_PAYLOAD_BYTES:
            packed_faces = trial_faces
        else:
            break

    next_offset = start_idx + len(packed_faces)
    has_more = next_offset < matched_total
    next_cur = f"offset:{next_offset}" if has_more else None

    payload = {
        "asset": norm_rel,
        "total_faces": total_faces,
        "matched_faces": matched_total,
        "offset": start_idx,
        "returned": len(packed_faces),
        "faces": packed_faces,
    }
    packed, _ = sanitize_and_pack_payload(
        payload,
        max_bytes=MAX_INSPECT_PAYLOAD_BYTES,
        list_field="faces",
        next_cursor=next_cur,
        truncated=has_more,
        float_digits=3,
    )
    return packed


# ---------------------------------------------------------------------------
# Tool 3: measure_clearance_between_assets
# ---------------------------------------------------------------------------

def _as_solid(shape: Any) -> Any:
    from OCP.TopoDS import TopoDS

    fn = getattr(TopoDS, "Solid_s", None) or TopoDS.Solid
    return fn(shape)


def _point_inside_any_solid(topo_shape: Any, pt: Any, tol: float = 1e-4) -> bool:
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    exp = TopExp_Explorer(topo_shape, TopAbs_SOLID)
    while exp.More():
        solid = _as_solid(exp.Current())
        exp.Next()
        clf = BRepClass3d_SolidClassifier(solid, pt, tol)
        if clf.State() == TopAbs_IN:
            return True
    return False


def _aabb_min_gap(bb_a: list[float], bb_b: list[float]) -> float:
    dx = max(0.0, bb_a[0] - bb_b[3], bb_b[0] - bb_a[3])
    dy = max(0.0, bb_a[1] - bb_b[4], bb_b[1] - bb_a[4])
    dz = max(0.0, bb_a[2] - bb_b[5], bb_b[2] - bb_a[5])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def measure_clearance_between_assets(
    public_dir: Path | str,
    asset_a: str | Path | None,
    asset_b: str | Path | None,
    *,
    candidate_shape: Any | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Compute exact OCCT B-Rep minimum surface distance (mm) between two shapes.

    Natively supports 0-thickness open shells (sheet-metal stamping parts) as well as
    watertight solids (including strict nested-solid containment detection).
    Emits pure physical measurements only (zero pass/fail/threshold keys).
    """
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    # Always validate public_dir first even if candidate_shape is provided
    _check_public_dir_safe(public_dir)

    if candidate_shape is None:
        path_a, label_a = resolve_safe_public_asset(public_dir, asset_a)  # type: ignore[arg-type]
        path_b, label_b = resolve_safe_public_asset(public_dir, asset_b)  # type: ignore[arg-type]
        shape_a = _load_occt_shape(path_a, use_cache=use_cache)
        shape_b = _load_occt_shape(path_b, use_cache=use_cache)
    else:
        cand_topo = _unwrap_shape(candidate_shape)
        if asset_a is None or str(asset_a).strip().lower() == "candidate":
            label_a = "candidate"
            shape_a = cand_topo
            path_b, label_b = resolve_safe_public_asset(public_dir, asset_b)  # type: ignore[arg-type]
            shape_b = _load_occt_shape(path_b, use_cache=use_cache)
        elif asset_b is None or str(asset_b).strip().lower() == "candidate":
            path_a, label_a = resolve_safe_public_asset(public_dir, asset_a)
            shape_a = _load_occt_shape(path_a, use_cache=use_cache)
            label_b = "candidate"
            shape_b = cand_topo
        else:
            # Default: treat candidate_shape as A and asset_b as reference B
            label_a = "candidate"
            shape_a = cand_topo
            path_b, label_b = resolve_safe_public_asset(public_dir, asset_b)
            shape_b = _load_occt_shape(path_b, use_cache=use_cache)

    topo_a = _classify_shell_topology(shape_a)
    topo_b = _classify_shell_topology(shape_b)
    bb_a = _shape_bbox(shape_a)
    bb_b = _shape_bbox(shape_b)
    bbox_gap = _aabb_min_gap(bb_a, bb_b)

    ext = BRepExtrema_DistShapeShape(shape_a, shape_b)
    ext.Perform()
    if not ext.IsDone() or ext.NbSolution() < 1:
        raise RuntimeError(f"BRepExtrema_DistShapeShape failed for {label_a} vs {label_b}")

    min_dist = float(ext.Value())
    p1 = ext.PointOnShape1(1)
    p2 = ext.PointOnShape2(1)
    pt_a = [_round_float(p1.X(), 2), _round_float(p1.Y(), 2), _round_float(p1.Z(), 2)]
    pt_b = [_round_float(p2.X(), 2), _round_float(p2.Y(), 2), _round_float(p2.Z(), 2)]

    # Detect strict containment inside a closed solid (BRepExtrema measures boundary-to-boundary)
    contained_overlap = False
    if min_dist > 1e-3 and bbox_gap <= 1e-6:
        if (topo_b["n_solids"] > 0 and _point_inside_any_solid(shape_b, p1)) or (
            topo_a["n_solids"] > 0 and _point_inside_any_solid(shape_a, p2)
        ):
            contained_overlap = True
            min_dist = 0.0

    state = "contact_or_overlap" if (contained_overlap or min_dist <= 1e-3) else "separated"

    payload = {
        "asset_a": label_a,
        "asset_b": label_b,
        "shell_type_a": topo_a["shell_type"],
        "shell_type_b": topo_b["shell_type"],
        "min_distance_mm": _round_float(min_dist, 3),
        "bbox_gap_mm": _round_float(bbox_gap, 3),
        "point_a_mm": pt_a,
        "point_b_mm": pt_b,
        "n_solutions": int(ext.NbSolution()),
        "clearance_state": state,
    }
    packed, _ = sanitize_and_pack_payload(
        payload,
        max_bytes=MAX_INSPECT_PAYLOAD_BYTES,
        next_cursor=None,
        truncated=False,
        float_digits=3,
    )
    return packed


# ---------------------------------------------------------------------------
# Tool 4: inspect_section_slice
# ---------------------------------------------------------------------------

def _project_2d(pt: tuple[float, float, float], axis: str) -> tuple[float, float]:
    if axis == "X":
        return (pt[1], pt[2])
    if axis == "Y":
        return (pt[0], pt[2])
    return (pt[0], pt[1])


def inspect_section_slice(
    public_dir: Path | str,
    relpath: str | Path,
    *,
    axis: str = "Z",
    coord_mm: float = 0.0,
    max_loops: int = 6,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Slice a public B-Rep asset with an axis-aligned plane and return a <=1.5KB summary."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
    from OCP.BRepGProp import BRepGProp
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    resolved, norm_rel = resolve_safe_public_asset(public_dir, relpath)
    topo_shape = _load_occt_shape(resolved, use_cache=use_cache)

    ax = str(axis).strip().upper()
    if ax not in ("X", "Y", "Z"):
        raise ValueError(f"axis must be 'X', 'Y', or 'Z', got {axis!r}")
    c = float(coord_mm)

    if ax == "X":
        pln = gp_Pln(gp_Pnt(c, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0))
        plane_axes = ["Y", "Z"]
    elif ax == "Y":
        pln = gp_Pln(gp_Pnt(0.0, c, 0.0), gp_Dir(0.0, 1.0, 0.0))
        plane_axes = ["X", "Z"]
    else:
        pln = gp_Pln(gp_Pnt(0.0, 0.0, c), gp_Dir(0.0, 0.0, 1.0))
        plane_axes = ["X", "Y"]

    sec = BRepAlgoAPI_Section(topo_shape, pln, False)
    sec.Approximation(True)
    sec.Build()
    if not sec.IsDone():
        raise RuntimeError(f"BRepAlgoAPI_Section failed on {norm_rel} at {ax}={c}")

    sec_shape = sec.Shape()
    exp = TopExp_Explorer(sec_shape, TopAbs_EDGE)

    edges_info: list[dict[str, Any]] = []
    all_pts_3d: list[tuple[float, float, float]] = []
    while exp.More():
        edge = _as_edge(exp.Current())
        exp.Next()
        try:
            curve = BRepAdaptor_Curve(edge)
            t0 = curve.FirstParameter()
            t1 = curve.LastParameter()
            if not (math.isfinite(t0) and math.isfinite(t1)):
                continue
            p0 = curve.Value(t0)
            pm = curve.Value(0.5 * (t0 + t1))
            p1 = curve.Value(t1)
            pts = [
                (float(p0.X()), float(p0.Y()), float(p0.Z())),
                (float(pm.X()), float(pm.Y()), float(pm.Z())),
                (float(p1.X()), float(p1.Y()), float(p1.Z())),
            ]
            lprops = GProp_GProps()
            BRepGProp.LinearProperties_s(edge, lprops)
            length = max(0.0, float(lprops.Mass()))
            edges_info.append({
                "p0": pts[0],
                "pm": pts[1],
                "p1": pts[2],
                "length": length,
            })
            all_pts_3d.extend(pts)
        except Exception:
            continue

    n_edges = len(edges_info)
    if n_edges == 0:
        payload = {
            "asset": norm_rel,
            "axis": ax,
            "coord_mm": _round_float(c, 2),
            "plane_axes": plane_axes,
            "n_edges": 0,
            "n_components": 0,
            "n_closed_loops": 0,
            "total_length_mm": 0.0,
            "section_bbox_mm": None,
            "span_2d_mm": [0.0, 0.0],
            "components": [],
        }
        packed, _ = sanitize_and_pack_payload(
            payload,
            max_bytes=MAX_INSPECT_PAYLOAD_BYTES,
            list_field="components",
            next_cursor=None,
            truncated=False,
        )
        return packed

    # Union-Find to group connected section edges into loops / polylines (tol=0.5 mm)
    parent = list(range(n_edges))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    tol = 0.5
    tol2 = tol * tol
    endpoint_buckets: defaultdict[tuple[int, int, int], list[tuple[int, tuple[float, float, float]]]] = defaultdict(list)

    def _bucket_key(pt: tuple[float, float, float]) -> tuple[int, int, int]:
        return (int(math.floor(pt[0] / tol)), int(math.floor(pt[1] / tol)), int(math.floor(pt[2] / tol)))

    for ei, einfo in enumerate(edges_info):
        for ep in (einfo["p0"], einfo["p1"]):
            bx, by, bz = _bucket_key(ep)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for other_ei, other_pt in endpoint_buckets.get((bx + dx, by + dy, bz + dz), ()):
                            dd = (
                                (ep[0] - other_pt[0]) ** 2
                                + (ep[1] - other_pt[1]) ** 2
                                + (ep[2] - other_pt[2]) ** 2
                            )
                            if dd <= tol2:
                                union(ei, other_ei)
            endpoint_buckets[(bx, by, bz)].append((ei, ep))

    comp_edges: defaultdict[int, list[int]] = defaultdict(list)
    for ei in range(n_edges):
        comp_edges[find(ei)].append(ei)

    components: list[dict[str, Any]] = []
    n_closed_loops = 0
    for edge_ids in comp_edges.values():
        comp_len = sum(edges_info[i]["length"] for i in edge_ids)
        # Check if every endpoint cluster in this component has even degree >= 2 (closed loop)
        deg_clusters: list[list[Any]] = []
        for i in edge_ids:
            for ep in (edges_info[i]["p0"], edges_info[i]["p1"]):
                matched_cluster = False
                for cl in deg_clusters:
                    ref = cl[0]
                    if (ep[0] - ref[0]) ** 2 + (ep[1] - ref[1]) ** 2 + (ep[2] - ref[2]) ** 2 <= tol2:
                        cl[1] += 1
                        matched_cluster = True
                        break
                if not matched_cluster:
                    deg_clusters.append([ep, 1])
        is_closed = bool(deg_clusters) and all(cl[1] >= 2 and cl[1] % 2 == 0 for cl in deg_clusters)
        if is_closed:
            n_closed_loops += 1

        pts_2d = []
        for i in edge_ids:
            pts_2d.append(_project_2d(edges_info[i]["p0"], ax))
            pts_2d.append(_project_2d(edges_info[i]["pm"], ax))
            pts_2d.append(_project_2d(edges_info[i]["p1"], ax))
        us = [p[0] for p in pts_2d]
        vs = [p[1] for p in pts_2d]
        u_min, u_max = min(us), max(us)
        v_min, v_max = min(vs), max(vs)

        # Pick 2 extremal points along dominant span axis for compact contour geometry
        if (u_max - u_min) >= (v_max - v_min):
            p_lo = min(pts_2d, key=lambda p: p[0])
            p_hi = max(pts_2d, key=lambda p: p[0])
        else:
            p_lo = min(pts_2d, key=lambda p: p[1])
            p_hi = max(pts_2d, key=lambda p: p[1])

        components.append({
            "closed": is_closed,
            "edges": len(edge_ids),
            "len": _round_float(comp_len, 1),
            "bb2d": [_round_float(u_min, 1), _round_float(v_min, 1), _round_float(u_max, 1), _round_float(v_max, 1)],
            "ext": [
                [_round_float(p_lo[0], 1), _round_float(p_lo[1], 1)],
                [_round_float(p_hi[0], 1), _round_float(p_hi[1], 1)],
            ],
        })

    components.sort(key=lambda item: (-item["len"], -item["edges"]))
    limit = max(1, int(max_loops))
    was_truncated = len(components) > limit
    kept_components = components[:limit]

    xs = [p[0] for p in all_pts_3d]
    ys = [p[1] for p in all_pts_3d]
    zs = [p[2] for p in all_pts_3d]
    sec_bb = [
        _round_float(min(xs), 2),
        _round_float(min(ys), 2),
        _round_float(min(zs), 2),
        _round_float(max(xs), 2),
        _round_float(max(ys), 2),
        _round_float(max(zs), 2),
    ]
    all_2d = [_project_2d(p, ax) for p in all_pts_3d]
    span_2d = [
        _round_float(max(p[0] for p in all_2d) - min(p[0] for p in all_2d), 2),
        _round_float(max(p[1] for p in all_2d) - min(p[1] for p in all_2d), 2),
    ]

    payload = {
        "asset": norm_rel,
        "axis": ax,
        "coord_mm": _round_float(c, 2),
        "plane_axes": plane_axes,
        "n_edges": n_edges,
        "n_components": len(components),
        "n_closed_loops": n_closed_loops,
        "total_length_mm": _round_float(sum(e["length"] for e in edges_info), 1),
        "section_bbox_mm": sec_bb,
        "span_2d_mm": span_2d,
        "components": kept_components,
    }
    packed, _ = sanitize_and_pack_payload(
        payload,
        max_bytes=MAX_INSPECT_PAYLOAD_BYTES,
        list_field="components",
        next_cursor=None,
        truncated=was_truncated,
        float_digits=2,
    )
    return packed


# ---------------------------------------------------------------------------
# Inspection Budget Reserve Guardrail (Anti-Inspection-Starvation)
# ---------------------------------------------------------------------------

@dataclass
class InspectionBudgetReserve:
    """Guardrail reserving token & round budget for coding/verification/submission.

    Prevents an agent from spending 100% of its budget on geometry inspection tools
    and running out of context/rounds before writing or submitting a solution.
    """

    total_token_budget: int = 240_000
    reserve_tokens: int = 32_768
    max_rounds: int = 12
    reserve_rounds: int = 2
    max_inspect_calls: int | None = None

    tokens_used: int = 0
    current_round: int = 0
    inspect_calls: int = 0
    blocked_inspect_calls: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.total_token_budget <= 0:
            raise ValueError("total_token_budget must be > 0")
        if self.reserve_tokens < 0 or self.reserve_tokens >= self.total_token_budget:
            raise ValueError("reserve_tokens must be in [0, total_token_budget)")
        if self.max_rounds <= 0:
            raise ValueError("max_rounds must be > 0")
        if self.reserve_rounds < 0 or self.reserve_rounds >= self.max_rounds:
            raise ValueError("reserve_rounds must be in [0, max_rounds)")

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.total_token_budget - self.tokens_used)

    @property
    def inspect_token_ceiling(self) -> int:
        return max(0, self.total_token_budget - self.reserve_tokens)

    @property
    def remaining_rounds(self) -> int:
        return max(0, self.max_rounds - self.current_round)

    @staticmethod
    def is_write_or_submit_tool(tool_name: str) -> bool:
        tl = str(tool_name).strip().lower()
        return (
            tl in _ALWAYS_ALLOWED_TOOLS
            or tl.startswith(("write_", "submit_", "verify_", "edit_"))
        )

    @staticmethod
    def is_inspection_tool(tool_name: str) -> bool:
        tl = str(tool_name).strip().lower()
        if InspectionBudgetReserve.is_write_or_submit_tool(tl):
            return False
        return tl.startswith(_INSPECTION_TOOL_PREFIXES)

    def record_usage(
        self,
        tokens: int = 0,
        *,
        advance_round: bool = False,
        tool_name: str | None = None,
    ) -> None:
        if tokens > 0:
            self.tokens_used += int(tokens)
        if advance_round:
            self.current_round += 1
        if tool_name and self.is_inspection_tool(tool_name):
            self.inspect_calls += 1
        self.events.append({
            "round": self.current_round,
            "tokens_used": self.tokens_used,
            "tool": tool_name,
        })

    def check_tool_allowed(
        self,
        tool_name: str,
        estimated_next_tokens: int = 0,
    ) -> dict[str, Any]:
        """Evaluate whether `tool_name` is permitted under the reserved budget policy.

        Always returns a clean, schema-guarded dict <= 1536 UTF-8 bytes.
        """
        tname = str(tool_name).strip()
        rem_tokens = self.remaining_tokens
        rem_rounds = self.remaining_rounds

        # Write, verify, and submit tools are ALWAYS allowed so submission is never starved.
        if self.is_write_or_submit_tool(tname):
            payload = {
                "allowed": True,
                "tool": tname,
                "reason": "write_or_submit_always_allowed",
                "remaining_tokens": rem_tokens,
                "reserve_tokens": self.reserve_tokens,
                "remaining_rounds": rem_rounds,
                "reserve_rounds": self.reserve_rounds,
                "inspect_calls": self.inspect_calls,
            }
            packed, _ = sanitize_and_pack_payload(payload, max_bytes=MAX_INSPECT_PAYLOAD_BYTES)
            return packed

        if self.is_inspection_tool(tname):
            trigger: str | None = None
            if rem_rounds <= self.reserve_rounds:
                trigger = "reserve_rounds"
            elif self.tokens_used + max(0, int(estimated_next_tokens)) > self.inspect_token_ceiling:
                trigger = "reserve_tokens"
            elif self.max_inspect_calls is not None and self.inspect_calls >= self.max_inspect_calls:
                trigger = "max_inspect_calls"

            if trigger is not None:
                self.blocked_inspect_calls += 1
                payload = {
                    "allowed": False,
                    "tool": tname,
                    "reason": "inspection_budget_reserved",
                    "trigger": trigger,
                    "remaining_tokens": rem_tokens,
                    "reserve_tokens": self.reserve_tokens,
                    "remaining_rounds": rem_rounds,
                    "reserve_rounds": self.reserve_rounds,
                    "inspect_calls": self.inspect_calls,
                    "guidance": (
                        "Inspection budget reserved for final implementation. "
                        "Stop inspecting and immediately call write_and_verify_solution or submit_final."
                    ),
                }
                packed, _ = sanitize_and_pack_payload(payload, max_bytes=MAX_INSPECT_PAYLOAD_BYTES)
                return packed

        payload = {
            "allowed": True,
            "tool": tname,
            "reason": "ok",
            "remaining_tokens": rem_tokens,
            "reserve_tokens": self.reserve_tokens,
            "remaining_rounds": rem_rounds,
            "reserve_rounds": self.reserve_rounds,
            "inspect_calls": self.inspect_calls,
        }
        packed, _ = sanitize_and_pack_payload(payload, max_bytes=MAX_INSPECT_PAYLOAD_BYTES)
        return packed


# ---------------------------------------------------------------------------
# Unified Dispatch Toolkit for LLM Tool-Calling Loops
# ---------------------------------------------------------------------------

class CompactInspectToolkit:
    """Unified, budget-aware dispatcher for all 4 compact geometry inspection tools."""

    def __init__(
        self,
        public_dir: Path | str,
        *,
        budget_reserve: InspectionBudgetReserve | None = None,
    ) -> None:
        self.public_dir = _check_public_dir_safe(public_dir)
        self.budget_reserve = budget_reserve

    def call_tool_dict(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        tname = str(tool_name).strip()
        if self.budget_reserve is not None:
            gate = self.budget_reserve.check_tool_allowed(
                tname,
                estimated_next_tokens=int(kwargs.pop("_estimated_tokens", 512)),
            )
            if not gate["allowed"]:
                return gate
        else:
            kwargs.pop("_estimated_tokens", None)

        dispatch = {
            "inspect_step_overview": inspect_step_overview,
            "query_faces_paginated": query_faces_paginated,
            "measure_clearance_between_assets": measure_clearance_between_assets,
            "inspect_section_slice": inspect_section_slice,
        }
        if tname not in dispatch:
            raise KeyError(f"Unknown inspection tool: {tname!r}")

        result = dispatch[tname](self.public_dir, **kwargs)
        if self.budget_reserve is not None:
            est_tokens = max(1, math.ceil(int(result["payload_bytes"]) / 4))
            self.budget_reserve.record_usage(est_tokens, tool_name=tname)
        return result

    def call_tool(self, tool_name: str, **kwargs: Any) -> str:
        """Execute a tool and return compact UTF-8 JSON guaranteed <= 1536 bytes."""
        data = self.call_tool_dict(tool_name, **kwargs)
        raw = dumps_compact(data)
        assert len(raw.encode("utf-8")) <= MAX_INSPECT_PAYLOAD_BYTES
        return raw


# ---------------------------------------------------------------------------
# Real BAIC B31 STEP Compression Benchmark
# ---------------------------------------------------------------------------

def _legacy_full_face_dump_bytes(resolved_path: Path) -> tuple[int, int]:
    """Measure the legacy uncompressed full-face dump size (bytes, n_faces) for a STEP file."""
    topo_shape = _load_occt_shape(resolved_path, use_cache=True)
    faces = _iter_indexed_faces(topo_shape)
    rows = []
    for idx, fshape in enumerate(faces):
        finfo = _extract_face_info(fshape, idx)
        # Reproduce verbose legacy stdout print per face (typical LLM inspection script)
        rows.append(
            f"Face #{idx:04d} | type={finfo['type']:<10s} | area={finfo['area']:10.2f} mm2 | "
            f"center=({finfo['c'][0]:.2f}, {finfo['c'][1]:.2f}, {finfo['c'][2]:.2f}) | "
            f"normal={finfo.get('n')} | bbox={finfo['bb']}"
        )
    raw = "\n".join(rows)
    return len(raw.encode("utf-8")), len(faces)


def run_b31_compression_benchmark(
    public_dir: Path | str,
    *,
    assets_subdir: str = "assets",
) -> dict[str, Any]:
    """Run real offline measurement across all 11 BAIC B31 STEP files."""
    clear_shape_cache()
    pub_root = _check_public_dir_safe(public_dir)
    assets_dir = (pub_root / assets_subdir).resolve()
    step_files = sorted(assets_dir.glob("*.step"))
    if not step_files:
        raise FileNotFoundError(f"No .step files found under {assets_subdir}/")

    per_asset_results: list[dict[str, Any]] = []
    all_payload_bytes: list[int] = []
    total_legacy_face_bytes = 0
    total_overview_bytes = 0
    total_query_p1_bytes = 0
    open_shell_count = 0
    closed_solid_count = 0

    for sf in step_files:
        rel = f"{assets_subdir}/{sf.name}"
        file_size = sf.stat().st_size

        t0 = time.perf_counter()
        ov = inspect_step_overview(pub_root, rel, use_cache=False)
        ov_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        t1 = time.perf_counter()
        qf = query_faces_paginated(pub_root, rel, page_size=5, use_cache=True)
        qf_ms = round((time.perf_counter() - t1) * 1000.0, 1)

        legacy_bytes, n_faces = _legacy_full_face_dump_bytes(sf)
        total_legacy_face_bytes += legacy_bytes
        total_overview_bytes += ov["payload_bytes"]
        total_query_p1_bytes += qf["payload_bytes"]
        all_payload_bytes.extend([ov["payload_bytes"], qf["payload_bytes"]])

        if ov["shell_type"] == "open_shell":
            open_shell_count += 1
        elif ov["shell_type"] == "closed_solid":
            closed_solid_count += 1

        per_asset_results.append({
            "asset": rel,
            "file_size_bytes": file_size,
            "n_faces": n_faces,
            "shell_type": ov["shell_type"],
            "is_watertight": ov["is_watertight"],
            "bbox_mm": ov["bbox_mm"],
            "area_mm2": ov["area_mm2"],
            "legacy_face_dump_bytes": legacy_bytes,
            "legacy_face_dump_est_tokens": round(legacy_bytes / 4.0, 1),
            "overview_bytes": ov["payload_bytes"],
            "overview_est_tokens": round(ov["payload_bytes"] / 4.0, 1),
            "overview_elapsed_ms": ov_ms,
            "query_page1_bytes": qf["payload_bytes"],
            "query_page1_returned": qf["returned"],
            "query_page1_truncated": qf["truncated"],
            "query_page1_elapsed_ms": qf_ms,
            "compression_ratio_overview_vs_dump": round(
                legacy_bytes / max(1, ov["payload_bytes"]), 2
            ),
        })

    # Real clearance measurements (including 0-thickness open shells vs closed solids & shell vs shell)
    clearance_pairs = [
        ("assets/Part_049.step", "assets/keepout_harness.step"),
        ("assets/Part_049.step", "assets/keepout_retractor.step"),
        ("assets/Part_135.step", "assets/keepout_harness.step"),
        ("assets/Part_049.step", "assets/Part_135.step"),
        ("assets/Part_002.step", "assets/Part_049.step"),
    ]
    clearance_results: list[dict[str, Any]] = []
    for a_rel, b_rel in clearance_pairs:
        if not (pub_root / a_rel).exists() or not (pub_root / b_rel).exists():
            continue
        t0 = time.perf_counter()
        cl = measure_clearance_between_assets(pub_root, a_rel, b_rel, use_cache=True)
        cl_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        all_payload_bytes.append(cl["payload_bytes"])
        clearance_results.append({
            "asset_a": a_rel,
            "asset_b": b_rel,
            "shell_type_a": cl["shell_type_a"],
            "shell_type_b": cl["shell_type_b"],
            "min_distance_mm": cl["min_distance_mm"],
            "clearance_state": cl["clearance_state"],
            "payload_bytes": cl["payload_bytes"],
            "elapsed_ms": cl_ms,
        })

    # Real section slice measurements on representative large open shells & solid keepout
    section_targets = [
        ("assets/Part_049.step", "Z", 200.0),
        ("assets/Part_135.step", "Z", 200.0),
        ("assets/keepout_harness.step", "Z", 166.0),
    ]
    section_results: list[dict[str, Any]] = []
    for rel, ax, coord in section_targets:
        if not (pub_root / rel).exists():
            continue
        t0 = time.perf_counter()
        sl = inspect_section_slice(pub_root, rel, axis=ax, coord_mm=coord, use_cache=True)
        sl_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        all_payload_bytes.append(sl["payload_bytes"])
        section_results.append({
            "asset": rel,
            "axis": ax,
            "coord_mm": coord,
            "n_edges": sl["n_edges"],
            "n_components": sl["n_components"],
            "n_closed_loops": sl["n_closed_loops"],
            "total_length_mm": sl["total_length_mm"],
            "payload_bytes": sl["payload_bytes"],
            "elapsed_ms": sl_ms,
        })

    # Round 4 typical 7-call x 4000-char stdout inspection baseline vs 7 compact tool calls
    r4_7call_legacy_bytes = 7 * 4000
    avg_compact_call_bytes = sum(all_payload_bytes) / max(1, len(all_payload_bytes))
    compact_7call_bytes = round(7 * avg_compact_call_bytes, 1)

    return {
        "n_assets": len(per_asset_results),
        "open_shell_count": open_shell_count,
        "closed_solid_count": closed_solid_count,
        "max_payload_bytes_limit": MAX_INSPECT_PAYLOAD_BYTES,
        "max_observed_payload_bytes": max(all_payload_bytes),
        "all_payloads_within_limit": all(b <= MAX_INSPECT_PAYLOAD_BYTES for b in all_payload_bytes),
        "total_legacy_face_dump_bytes": total_legacy_face_bytes,
        "total_legacy_face_dump_est_tokens": round(total_legacy_face_bytes / 4.0, 1),
        "total_compact_overview_bytes": total_overview_bytes,
        "total_compact_overview_est_tokens": round(total_overview_bytes / 4.0, 1),
        "total_compact_query_p1_bytes": total_query_p1_bytes,
        "compression_ratio_all_assets_overview_vs_face_dump": round(
            total_legacy_face_bytes / max(1, total_overview_bytes), 2
        ),
        "legacy_round4_7x4000_stdout_bytes": r4_7call_legacy_bytes,
        "compact_7call_expected_bytes": compact_7call_bytes,
        "compression_ratio_7call_vs_r4_stdout": round(
            r4_7call_legacy_bytes / max(1.0, compact_7call_bytes), 2
        ),
        "avg_compact_payload_bytes": round(avg_compact_call_bytes, 1),
        "per_asset": per_asset_results,
        "clearance_samples": clearance_results,
        "section_samples": section_results,
    }


__all__ = [
    "ALLOWED_GEOMETRY_EXTENSIONS",
    "CompactInspectToolkit",
    "FORBIDDEN_INSPECT_KEYS",
    "InspectSecurityError",
    "InspectionBudgetReserve",
    "MAX_INSPECT_PAYLOAD_BYTES",
    "assert_inspect_payload_clean",
    "clear_shape_cache",
    "dumps_compact",
    "inspect_section_slice",
    "inspect_step_overview",
    "measure_clearance_between_assets",
    "query_faces_paginated",
    "resolve_safe_public_asset",
    "run_b31_compression_benchmark",
    "sanitize_and_pack_payload",
    "strip_host_paths",
]
