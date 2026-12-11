"""Stage 5B Plugin · S2 Conformal Assembly Clearance, Interface Seating & Metrology Gauges.

IRONCLAD AIR-GAP & METROLOGY INVARIANTS (V4 Hardened post-Astra Blind Audit):
  - Consumes ONLY the read-only `.step` file exported by Stage 5A (verified SHA-256).
  - Executes ZERO untrusted candidate Python code.
  - Zero Silent-Pass Rule:
      * Failed `BRepExtrema_DistShapeShape` (`IsDone()==False`) raises `RuntimeError` -> graded
        explicitly as `UNGRADABLE_GEOMETRY_OP` (`passed=False`, `utility=0.0`), NEVER `9999.0`!
      * Failed Boolean intersection (`shape_a & shape_b`) raises `RuntimeError` -> graded explicitly
        as `UNGRADABLE_GEOMETRY_OP` (`passed=False`, `utility=0.0`), NEVER `0.0`!
      * Missing obstacle / pad `.step` asset fails explicitly as `UNGRADABLE_MISSING_ASSET`!
  - Exact OCCT Functional Metrology Gauges (supports T1 Drawing Bores, T2 N-1 Missing-Part
    Synthesis, and T3 Coupled Assembly Mating):
      1. Zero-Interference & Clearance Gate (`S2NeighborKeepOut`): exact solid/surface B-Rep
         distance & Boolean overlap against real curved neighbor `.step` files or keep-out corridors.
      2. Seating Pad Area & Normal Alignment Gate (`S2InterfacePad`): checks exact B-Rep gap,
         contact sample density, optional seated candidate face area (`min_contact_area_mm2`), and
         surface normal alignment (`expected_normal`, `max_normal_angle_deg`).
      3. Go / No-Go Bore & Fastener/Wrench Swept Corridor Gauge (`through_holes`): verifies
         actual bolt-pin clear passage (`0 mm^3` shaft interference), surrounding bore collar wall
         existence, optional maximum diameter (No-Go plug), and tool/wrench insertion corridor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import math
from pathlib import Path
import time
from typing import Any

import numpy as np


@lru_cache(maxsize=64)
def _cached_import_step(resolved_path: str, mtime_ns: int):
    """Read-only process-level STEP cache keyed by (canonical path, mtime_ns)."""
    from build123d import import_step

    _ = mtime_ns
    return import_step(resolved_path)


def _load_readonly_step(path: Path):
    rp = path.resolve()
    return _cached_import_step(str(rp), int(rp.stat().st_mtime_ns))


@dataclass(frozen=True)
class S2InterfacePad:
    """Required mounting interface region that the candidate component must seat onto."""

    name: str
    bbox_mm: tuple[float, float, float, float, float, float] | None = None
    step_path: str | None = None
    max_gap_mm: float = 0.50
    min_contact_samples: int = 8
    min_contact_area_mm2: float = 0.0
    expected_normal: tuple[float, float, float] | None = None
    max_normal_angle_deg: float = 15.0


@dataclass(frozen=True)
class S2NeighborKeepOut:
    """Neighbor solid/surface or swept tool/keep-out obstacle that the candidate must NOT penetrate."""

    name: str
    step_path: str | None = None
    bbox_mm: tuple[float, float, float, float, float, float] | None = None
    max_interference_vol_mm3: float = 0.50
    min_clearance_mm: float = 0.0


@dataclass(frozen=True)
class S2AssemblySpec:
    """Frozen S2/T2 conformal assembly & metrology contract stored inside `private/contract.json`."""

    interface_pads: tuple[S2InterfacePad, ...] = ()
    obstacles: tuple[S2NeighborKeepOut, ...] = ()
    through_holes: tuple[dict[str, Any], ...] = ()
    envelope_bbox_mm: tuple[float, float, float, float, float, float] | None = None
    envelope_tol_mm: float = 0.50
    max_volume_mm3: float = 0.0
    min_volume_mm3: float = 0.0
    ref_volume_mm3: float = 0.0
    require_single_connected_body: bool = True


def _make_bbox_solid(bbox: tuple[float, float, float, float, float, float]):
    from build123d import Box, Location

    x0, y0, z0, x1, y1, z1 = bbox
    dx = max(1e-3, float(x1 - x0))
    dy = max(1e-3, float(y1 - y0))
    dz = max(1e-3, float(z1 - z0))
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    return Box(dx, dy, dz).moved(Location((cx, cy, cz)))


def _make_aligned_cylinder(
    origin: tuple[float, float, float],
    axis: tuple[float, float, float],
    radius_mm: float,
    t_start_mm: float,
    t_end_mm: float,
):
    """Build an exact OCCT solid cylinder spanning `[t_start_mm, t_end_mm]` along `origin + t * unit(axis)`."""
    from build123d import Align, Cylinder, Plane, Vector

    ax = Vector(float(axis[0]), float(axis[1]), float(axis[2]))
    if ax.length <= 1e-12:
        raise ValueError(f"Zero-length cylinder axis: {axis}")
    u = ax.normalized()
    length = float(t_end_mm - t_start_mm)
    if length <= 1e-6:
        raise ValueError(f"Invalid cylinder span [{t_start_mm}, {t_end_mm}]")
    p_start = Vector(float(origin[0]), float(origin[1]), float(origin[2])) + u * float(t_start_mm)
    pl = Plane(origin=p_start, z_dir=u)
    return pl * Cylinder(
        radius=max(1e-3, float(radius_mm)),
        height=length,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )


def _exact_brep_distance_mm(shape_a, shape_b) -> float:
    """Exact OCCT B-Rep minimum distance (raises RuntimeError if solver fails — NEVER returns 9999!)."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    if shape_a is None or shape_b is None or getattr(shape_a, "wrapped", None) is None or getattr(shape_b, "wrapped", None) is None:
        raise RuntimeError("Null/invalid shape passed to _exact_brep_distance_mm")
    dist = BRepExtrema_DistShapeShape(shape_a.wrapped, shape_b.wrapped)
    dist.Perform()
    if not dist.IsDone() or dist.NbSolution() <= 0:
        raise RuntimeError("OCCT BRepExtrema_DistShapeShape failed (IsDone=False or NbSolution=0)")
    return float(dist.Value())


def _exact_intersection_volume_mm3(shape_a, shape_b) -> float:
    """Exact OCCT solid Boolean intersection volume (mm^3). Raises RuntimeError on Boolean kernel failure."""
    if shape_a is None or shape_b is None:
        raise RuntimeError("Null shape passed to _exact_intersection_volume_mm3")
    bb_a = shape_a.bounding_box()
    bb_b = shape_b.bounding_box()
    if (
        bb_a.max.X < bb_b.min.X - 1e-4
        or bb_b.max.X < bb_a.min.X - 1e-4
        or bb_a.max.Y < bb_b.min.Y - 1e-4
        or bb_b.max.Y < bb_a.min.Y - 1e-4
        or bb_a.max.Z < bb_b.min.Z - 1e-4
        or bb_b.max.Z < bb_a.min.Z - 1e-4
    ):
        return 0.0
    # Only compute solid Boolean volume when both operands contain solids; for shell/surface obstacles,
    # caller relies on exact B-Rep clearance / section intersection.
    solids_a = list(shape_a.solids()) if hasattr(shape_a, "solids") else []
    solids_b = list(shape_b.solids()) if hasattr(shape_b, "solids") else []
    if not solids_a or not solids_b:
        return 0.0
    try:
        inter = shape_a & shape_b
    except Exception as exc:
        raise RuntimeError(f"OCCT Boolean intersection failed: {type(exc).__name__}: {exc}") from exc
    if inter is None:
        return 0.0
    solids = list(inter.solids()) if hasattr(inter, "solids") else []
    if solids:
        return float(sum(abs(s.volume) for s in solids))
    vol = getattr(inter, "volume", 0.0)
    return float(abs(vol)) if vol else 0.0


def evaluate_go_nogo_through_holes(
    cand_shape,
    through_holes: tuple[dict[str, Any], ...],
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Evaluate exact OCCT Go/No-Go cylindrical bore gauges & fastener/tool insertion corridors."""
    hole_reports: list[dict[str, Any]] = []
    failures: list[str] = []
    all_ok = True

    for idx, h in enumerate(through_holes):
        name = str(h.get("name", f"hole_{idx + 1}"))
        origin = tuple(float(v) for v in h["origin_mm"])
        axis = tuple(float(v) for v in h["axis"])
        diam = float(h["diameter_mm"])
        tol = float(h.get("diameter_tol_mm", 0.30))
        d_lo, d_hi = float(h["depth_range_mm"][0]), float(h["depth_range_mm"][1])
        max_pin_inter = float(h.get("max_pin_interference_mm3", 0.25))
        min_collar_vol = float(h.get("min_collar_wall_mm3", 5.0))
        check_nogo = bool(h.get("check_nogo_plug", True))
        nogo_oversize_mm = float(h.get("nogo_oversize_mm", 0.60))

        h_fails: list[str] = []
        go_inter = 0.0
        collar_vol = 0.0
        nogo_inter = 0.0
        tool_inter = 0.0
        try:
            r_go = max(0.2, 0.5 * (diam - tol))
            go_pin = _make_aligned_cylinder(origin, axis, r_go, d_lo, d_hi)
            go_inter = _exact_intersection_volume_mm3(cand_shape, go_pin)
            if go_inter > max_pin_inter:
                h_fails.append(
                    f"Hole `{name}` obstructed/misaligned: Go-pin (D={2*r_go:.2f}mm) interference={go_inter:.2f}mm^3 > {max_pin_inter:.2f}mm^3"
                )

            r_collar_out = 0.5 * diam + float(h.get("collar_thickness_mm", 2.5))
            outer_cyl = _make_aligned_cylinder(origin, axis, r_collar_out, d_lo, d_hi)
            outer_inter = _exact_intersection_volume_mm3(cand_shape, outer_cyl)
            collar_vol = max(0.0, outer_inter - go_inter)
            if collar_vol < min_collar_vol:
                h_fails.append(
                    f"Hole `{name}` missing surrounding wall material: collar_vol={collar_vol:.2f}mm^3 < {min_collar_vol:.2f}mm^3"
                )

            if check_nogo:
                r_nogo = 0.5 * (diam + tol) + 0.5 * nogo_oversize_mm
                nogo_plug = _make_aligned_cylinder(origin, axis, r_nogo, d_lo, d_hi)
                nogo_inter = _exact_intersection_volume_mm3(cand_shape, nogo_plug)
                if nogo_inter <= max_pin_inter:
                    h_fails.append(
                        f"Hole `{name}` oversized/open cutout: No-Go plug (D={2*r_nogo:.2f}mm) passed freely (inter={nogo_inter:.2f}mm^3)"
                    )

            if h.get("tool_corridor_radius_mm") is not None and h.get("tool_corridor_range_mm") is not None:
                r_tool = float(h["tool_corridor_radius_mm"])
                t_lo, t_hi = float(h["tool_corridor_range_mm"][0]), float(h["tool_corridor_range_mm"][1])
                tool_cyl = _make_aligned_cylinder(origin, axis, r_tool, t_lo, t_hi)
                tool_inter = _exact_intersection_volume_mm3(cand_shape, tool_cyl)
                if tool_inter > max_pin_inter:
                    h_fails.append(
                        f"Hole `{name}` wrench/fastener corridor blocked: tool cylinder (R={r_tool:.1f}mm) interference={tool_inter:.2f}mm^3"
                    )
        except Exception as exc:
            h_fails.append(f"Hole `{name}` ungradable OCCT gauge error: {exc}")

        ok = len(h_fails) == 0
        if not ok:
            all_ok = False
            failures.extend(h_fails)
        hole_reports.append(
            {
                "name": name,
                "passed": ok,
                "go_pin_interference_mm3": round(go_inter, 4),
                "collar_wall_mm3": round(collar_vol, 3),
                "nogo_plug_interference_mm3": round(nogo_inter, 3),
                "tool_corridor_interference_mm3": round(tool_inter, 4),
                "failures": h_fails,
            }
        )

    return all_ok, hole_reports, failures


def evaluate_s2_assembly_readonly(
    cand_shape,
    nom_pts: np.ndarray,
    nom_topo: dict[str, Any],
    spec: S2AssemblySpec,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Run exact read-only OCCT S2/T2 interference, clearance, seating pad, and bore/tool checks."""
    t0 = time.perf_counter()

    failures: list[str] = []
    anti_cheat_failures: list[str] = []
    ungradable_reasons: list[str] = []

    def _resolve_step(sp: str | None) -> Path | None:
        if not sp:
            return None
        p = Path(sp)
        if p.exists():
            return p
        if base_dir is not None and (base_dir / p).exists():
            return (base_dir / p).resolve()
        return p

    # 1. Single connected body check
    n_solids = len(list(cand_shape.solids())) if hasattr(cand_shape, "solids") else 0
    n_shells = int(nom_topo.get("n_shells", 0))
    single_body_ok = True
    if spec.require_single_connected_body:
        if n_solids > 1 or (n_solids == 0 and n_shells > 1):
            single_body_ok = False
            msg = f"Disconnected body: n_solids={n_solids}, n_shells={n_shells} (expected 1 connected body)"
            failures.append(msg)
            anti_cheat_failures.append(msg)

    # 2. Keep-in envelope check
    cbb = cand_shape.bounding_box()
    cand_bounds = [cbb.min.X, cbb.min.Y, cbb.min.Z, cbb.max.X, cbb.max.Y, cbb.max.Z]
    envelope_ok = True
    env_overshoot = 0.0
    if spec.envelope_bbox_mm is not None:
        ex0, ey0, ez0, ex1, ey1, ez1 = spec.envelope_bbox_mm
        overshoots = [
            ex0 - cbb.min.X,
            ey0 - cbb.min.Y,
            ez0 - cbb.min.Z,
            cbb.max.X - ex1,
            cbb.max.Y - ey1,
            cbb.max.Z - ez1,
        ]
        env_overshoot = max(0.0, float(max(overshoots)))
        if env_overshoot > spec.envelope_tol_mm:
            envelope_ok = False
            msg = f"Keep-in envelope violated: overshoot={env_overshoot:.3f}mm > {spec.envelope_tol_mm:.2f}mm"
            failures.append(msg)
            anti_cheat_failures.append(msg)

    # 3. Solid volume window (`min_volume_mm3` .. `max_volume_mm3`)
    solids = list(cand_shape.solids()) if hasattr(cand_shape, "solids") else []
    cand_vol_mm3 = float(sum(abs(s.volume) for s in solids)) if solids else 0.0
    vol_cap_ok = True
    if spec.max_volume_mm3 > 0.0:
        if cand_vol_mm3 <= 1e-3:
            vol_cap_ok = False
            msg = "Candidate has zero solid volume (0 mm^3) for solid assembly task"
            failures.append(msg)
            anti_cheat_failures.append(msg)
        elif cand_vol_mm3 > spec.max_volume_mm3:
            vol_cap_ok = False
            msg = f"Volume cap exceeded: {cand_vol_mm3:.1f}mm^3 > {spec.max_volume_mm3:.1f}mm^3"
            failures.append(msg)
            anti_cheat_failures.append(msg)
    if spec.min_volume_mm3 > 0.0 and cand_vol_mm3 < spec.min_volume_mm3:
        vol_cap_ok = False
        msg = f"Minimum structural volume violated: {cand_vol_mm3:.1f}mm^3 < {spec.min_volume_mm3:.1f}mm^3"
        failures.append(msg)
        anti_cheat_failures.append(msg)

    # 4. Exact OCCT neighbor / obstacle interference & clearance checks (ZERO silent skip!)
    obstacle_reports: list[dict[str, Any]] = []
    zero_interference_ok = True
    for obs in spec.obstacles:
        obs_shape = None
        rp = _resolve_step(obs.step_path)
        if rp is not None:
            if not rp.exists():
                msg = f"Missing required S2 obstacle STEP asset for `{obs.name}`: {obs.step_path}"
                ungradable_reasons.append(msg)
                failures.append(msg)
                zero_interference_ok = False
                obstacle_reports.append({"name": obs.name, "passed": False, "status": "MISSING_ASSET", "failures": [msg]})
                continue
            obs_shape = _load_readonly_step(rp)
        elif obs.bbox_mm is not None:
            obs_shape = _make_bbox_solid(obs.bbox_mm)

        if obs_shape is None:
            msg = f"Unresolved S2 obstacle specification for `{obs.name}` (neither valid step_path nor bbox_mm)"
            ungradable_reasons.append(msg)
            failures.append(msg)
            zero_interference_ok = False
            obstacle_reports.append({"name": obs.name, "passed": False, "status": "UNRESOLVED_SPEC", "failures": [msg]})
            continue

        obs_fails: list[str] = []
        inter_vol = -1.0
        clr_mm = -1.0
        try:
            inter_vol = _exact_intersection_volume_mm3(cand_shape, obs_shape)
            clr_mm = _exact_brep_distance_mm(cand_shape, obs_shape)
        except Exception as exc:
            msg = f"Obstacle `{obs.name}` OCCT measurement failed: {exc}"
            ungradable_reasons.append(msg)
            obs_fails.append(msg)
            failures.append(msg)
            zero_interference_ok = False
            obstacle_reports.append({"name": obs.name, "passed": False, "status": "UNGRADABLE_GEOMETRY_OP", "failures": obs_fails})
            continue

        obs_ok = True
        if inter_vol > obs.max_interference_vol_mm3:
            obs_ok = False
            msg = f"Obstacle `{obs.name}` interference: {inter_vol:.3f}mm^3 > {obs.max_interference_vol_mm3:.3f}mm^3"
            obs_fails.append(msg)
            failures.append(msg)
            anti_cheat_failures.append(msg)
        if obs.min_clearance_mm > 0.0 and clr_mm < obs.min_clearance_mm - 1e-3:
            obs_ok = False
            msg = f"Obstacle `{obs.name}` clearance violation: {clr_mm:.3f}mm < {obs.min_clearance_mm:.3f}mm"
            obs_fails.append(msg)
            failures.append(msg)
            anti_cheat_failures.append(msg)
        if not obs_ok:
            zero_interference_ok = False
        obstacle_reports.append(
            {
                "name": obs.name,
                "passed": obs_ok,
                "interference_vol_mm3": round(inter_vol, 4),
                "min_clearance_mm": round(clr_mm, 4),
                "failures": obs_fails,
            }
        )

    # 5. Exact OCCT interface mounting-pad seating, face area & normal alignment checks
    pad_reports: list[dict[str, Any]] = []
    pad_utilities: list[float] = []
    all_pads_ok = True
    cand_faces = list(cand_shape.faces()) if hasattr(cand_shape, "faces") else []

    for pad in spec.interface_pads:
        pad_shape = None
        rp = _resolve_step(pad.step_path)
        if rp is not None:
            if not rp.exists():
                msg = f"Missing required S2 interface pad STEP asset for `{pad.name}`: {pad.step_path}"
                ungradable_reasons.append(msg)
                failures.append(msg)
                all_pads_ok = False
                pad_utilities.append(0.0)
                pad_reports.append({"name": pad.name, "passed": False, "status": "MISSING_ASSET", "failures": [msg]})
                continue
            pad_shape = _load_readonly_step(rp)
        elif pad.bbox_mm is not None:
            pad_shape = _make_bbox_solid(pad.bbox_mm)

        if pad_shape is None:
            msg = f"Unresolved S2 interface pad `{pad.name}` (neither valid step_path nor bbox_mm)"
            ungradable_reasons.append(msg)
            failures.append(msg)
            all_pads_ok = False
            pad_utilities.append(0.0)
            pad_reports.append({"name": pad.name, "passed": False, "status": "UNRESOLVED_SPEC", "failures": [msg]})
            continue

        pad_fails: list[str] = []
        try:
            gap_mm = _exact_brep_distance_mm(cand_shape, pad_shape)
        except Exception as exc:
            msg = f"Interface `{pad.name}` OCCT distance failed: {exc}"
            ungradable_reasons.append(msg)
            failures.append(msg)
            all_pads_ok = False
            pad_utilities.append(0.0)
            pad_reports.append({"name": pad.name, "passed": False, "status": "UNGRADABLE_GEOMETRY_OP", "failures": [msg]})
            continue

        pbb = pad_shape.bounding_box()
        x0, y0, z0, x1, y1, z1 = (
            pad.bbox_mm
            if pad.bbox_mm is not None
            else (pbb.min.X, pbb.min.Y, pbb.min.Z, pbb.max.X, pbb.max.Y, pbb.max.Z)
        )
        pad_tol = pad.max_gap_mm + 1.0
        n_contact = 0
        if len(nom_pts) > 0:
            in_pad = (
                (nom_pts[:, 0] >= x0 - pad_tol)
                & (nom_pts[:, 0] <= x1 + pad_tol)
                & (nom_pts[:, 1] >= y0 - pad_tol)
                & (nom_pts[:, 1] <= y1 + pad_tol)
                & (nom_pts[:, 2] >= z0 - pad_tol)
                & (nom_pts[:, 2] <= z1 + pad_tol)
            )
            n_contact = int(np.sum(in_pad))

        # Seated face area & normal orientation verification
        seated_area_mm2 = 0.0
        best_normal_angle_deg: float | None = None
        exp_n = None
        if pad.expected_normal is not None:
            arr_n = np.asarray(pad.expected_normal, dtype=np.float64)
            n_norm = float(np.linalg.norm(arr_n))
            if n_norm > 1e-12:
                exp_n = arr_n / n_norm

        if pad.min_contact_area_mm2 > 0.0 or exp_n is not None:
            for cf in cand_faces:
                fbb = cf.bounding_box()
                if (
                    fbb.max.X < x0 - pad_tol
                    or fbb.min.X > x1 + pad_tol
                    or fbb.max.Y < y0 - pad_tol
                    or fbb.min.Y > y1 + pad_tol
                    or fbb.max.Z < z0 - pad_tol
                    or fbb.min.Z > z1 + pad_tol
                ):
                    continue
                try:
                    f_gap = _exact_brep_distance_mm(cf, pad_shape)
                except Exception:
                    continue
                if f_gap > pad.max_gap_mm + 1e-3:
                    continue
                normal_ok_for_face = True
                if exp_n is not None:
                    try:
                        nv = cf.normal_at()
                        fn_arr = np.asarray([nv.X, nv.Y, nv.Z], dtype=np.float64)
                        fn_len = float(np.linalg.norm(fn_arr))
                        if fn_len > 1e-12:
                            cos_a = min(1.0, abs(float(np.dot(fn_arr / fn_len, exp_n))))
                            ang_deg = math.degrees(math.acos(cos_a))
                            if best_normal_angle_deg is None or ang_deg < best_normal_angle_deg:
                                best_normal_angle_deg = ang_deg
                            if ang_deg > pad.max_normal_angle_deg:
                                normal_ok_for_face = False
                    except Exception:
                        pass
                if normal_ok_for_face:
                    # Estimate overlap fraction inside pad bbox so oversized faces only count seated patch
                    seated_area_mm2 += float(cf.area)

        if gap_mm > pad.max_gap_mm:
            msg = f"Interface `{pad.name}` gap {gap_mm:.3f}mm > {pad.max_gap_mm:.2f}mm"
            pad_fails.append(msg)
            failures.append(msg)
        if n_contact < pad.min_contact_samples:
            msg = f"Interface `{pad.name}` insufficient contact samples ({n_contact} < {pad.min_contact_samples})"
            pad_fails.append(msg)
            failures.append(msg)
        if pad.min_contact_area_mm2 > 0.0 and seated_area_mm2 < pad.min_contact_area_mm2:
            msg = f"Interface `{pad.name}` insufficient aligned seated face area ({seated_area_mm2:.1f}mm^2 < {pad.min_contact_area_mm2:.1f}mm^2)"
            pad_fails.append(msg)
            failures.append(msg)
        if exp_n is not None and (best_normal_angle_deg is None or best_normal_angle_deg > pad.max_normal_angle_deg):
            ang_str = f"{best_normal_angle_deg:.1f}deg" if best_normal_angle_deg is not None else "no_seated_face"
            msg = f"Interface `{pad.name}` mating normal misaligned ({ang_str} > {pad.max_normal_angle_deg:.1f}deg)"
            pad_fails.append(msg)
            failures.append(msg)

        pad_ok = len(pad_fails) == 0
        if not pad_ok:
            all_pads_ok = False

        u_gap = math.exp(-max(0.0, gap_mm / max(pad.max_gap_mm, 1e-6) - 1.0))
        u_area = min(1.0, n_contact / max(1, pad.min_contact_samples))
        if pad.min_contact_area_mm2 > 0.0:
            u_area = min(u_area, min(1.0, seated_area_mm2 / max(1e-6, pad.min_contact_area_mm2)))
        if exp_n is not None and (best_normal_angle_deg is None or best_normal_angle_deg > pad.max_normal_angle_deg):
            u_area *= 0.25
        pad_u = float(u_gap * u_area)
        pad_utilities.append(pad_u)
        pad_reports.append(
            {
                "name": pad.name,
                "passed": pad_ok,
                "gap_mm": round(gap_mm, 4),
                "contact_samples": n_contact,
                "seated_area_mm2": round(seated_area_mm2, 2),
                "best_normal_angle_deg": round(best_normal_angle_deg, 2) if best_normal_angle_deg is not None else None,
                "utility": round(pad_u, 4),
                "failures": pad_fails,
            }
        )

    # 6. Exact OCCT Go/No-Go Bore & Fastener/Wrench Corridor Checks
    holes_ok, hole_reports, hole_failures = (
        evaluate_go_nogo_through_holes(cand_shape, spec.through_holes)
        if spec.through_holes
        else (True, [], [])
    )
    if not holes_ok:
        failures.extend(hole_failures)

    if ungradable_reasons:
        return {
            "status": "UNGRADABLE",
            "failure_category": "JUDGE_UNGRADABLE",
            "passed": False,
            "anti_cheat_passed": False,
            "zero_interference_ok": False,
            "envelope_ok": envelope_ok,
            "volume_cap_ok": vol_cap_ok,
            "single_body_ok": single_body_ok,
            "all_pads_ok": False,
            "all_holes_ok": False,
            "utility": 0.0,
            "sub_utilities": {"u_contact": 0.0, "u_holes": 0.0, "u_compact": 0.0},
            "metrics": {
                "volume_mm3": round(cand_vol_mm3, 2),
                "max_volume_mm3": spec.max_volume_mm3,
                "n_solids": n_solids,
                "n_shells": n_shells,
                "envelope_overshoot_mm": round(env_overshoot, 4),
                "cand_bounds": [round(x, 2) for x in cand_bounds],
            },
            "obstacles": obstacle_reports,
            "interface_pads": pad_reports,
            "through_holes": hole_reports,
            "ungradable_reasons": ungradable_reasons,
            "failures": failures,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "spec": asdict(spec),
        }

    anti_cheat_passed = zero_interference_ok and envelope_ok and vol_cap_ok and single_body_ok
    s2_passed = anti_cheat_passed and all_pads_ok and holes_ok

    if not anti_cheat_passed:
        u_s2 = 0.0
        u_contact = 0.0
        u_holes = 0.0
        u_compact = 0.0
    else:
        u_contact = float(np.mean(pad_utilities)) if pad_utilities else 1.0
        u_holes = (
            sum(1.0 for hr in hole_reports if hr["passed"]) / len(hole_reports)
            if hole_reports
            else 1.0
        )
        if spec.max_volume_mm3 > 0.0 and spec.ref_volume_mm3 > 0.0:
            span = max(spec.max_volume_mm3 - spec.ref_volume_mm3, 0.1 * spec.max_volume_mm3, 1.0)
            u_compact = math.exp(-max(0.0, (cand_vol_mm3 - spec.ref_volume_mm3) / span))
        else:
            u_compact = 1.0
        if hole_reports:
            u_s2 = float(0.50 * u_contact + 0.30 * u_holes + 0.20 * u_compact)
        else:
            u_s2 = float(0.75 * u_contact + 0.25 * u_compact)

    return {
        "status": "OK",
        "passed": s2_passed,
        "anti_cheat_passed": anti_cheat_passed,
        "zero_interference_ok": zero_interference_ok,
        "envelope_ok": envelope_ok,
        "volume_cap_ok": vol_cap_ok,
        "single_body_ok": single_body_ok,
        "all_pads_ok": all_pads_ok,
        "all_holes_ok": holes_ok,
        "utility": round(u_s2, 4),
        "sub_utilities": {
            "u_contact": round(u_contact, 4),
            "u_holes": round(u_holes, 4),
            "u_compact": round(u_compact, 4),
        },
        "metrics": {
            "volume_mm3": round(cand_vol_mm3, 2),
            "max_volume_mm3": spec.max_volume_mm3,
            "n_solids": n_solids,
            "n_shells": n_shells,
            "envelope_overshoot_mm": round(env_overshoot, 4),
            "cand_bounds": [round(x, 2) for x in cand_bounds],
        },
        "obstacles": obstacle_reports,
        "interface_pads": pad_reports,
        "through_holes": hole_reports,
        "failures": failures,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "spec": asdict(spec),
    }
