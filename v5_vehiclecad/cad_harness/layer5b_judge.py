"""Layer 5B · Read-Only STEP Judge (Two-Stage Judge — Stage 5B).

IRONCLAD AIR-GAP INVARIANT:
  - Stage 5B executes ZERO untrusted candidate Python code!
  - It NEVER imports, execs, or spawns `solution.py`.
  - It consumes ONLY:
      1. Frozen `Stage5AExportManifest` (verified SHA-256 of every `.step` file + Stage 5A AST metadata)
      2. Frozen `PrivateContract` (verified `judge_spec.sha256`)

Reuses GeometryMentor's `eval_adjustable.py (V1.1)` at zero rewrite and adds:
  - Gate 1: Read-only STEP static fidelity & mesh health
  - Gate 2: Read-only true-sewn topology (`_topology_stats`, `all_shells_valid`, `shared_edge_ratio`)
  - Gate 3 Enhanced ECO Suite:
      * 5-Init Bidirectional Anti-Affine ICP (`compute_affine_icp_residual_v1_1` on read-only STEP)
      * Signed Local Direction Check (`axis_vector` / `radial_from_center` / `bbox_span` + opposite-sign pair anti-symmetry)
      * Explicit Symmetry Plane (`Y=0`) Zero-Drift & Half-Space Anchor + Locked-Zone Zero-Displacement Anchor
      * Hard Baseline ②: Post-Perturbation Analytic Feature Preservation (circular hole roundness + planar face planarity)
  - Hard Baseline ①: Enforces Stage 5A `coord_table_breaker` (`floats_per_face > 16` / patch replay)
  - No-Cliff Continuous Official Score + Strict PASS + Diagnostic Vector + 6-class Failure Attribution
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .cad_ops_policy import compute_file_sha256
from .layer1_bundle import (
    EcoParamContract,
    LockedZoneSpec,
    SymmetryAnchorSpec,
    TaskBundle,
    canonical_json_bytes,
    parse_s2_assembly_spec_dict,
)
from .layer5a_exporter import ExportedVariantArtifact, Stage5AExportManifest
from .legacy_adapter import (
    compute_affine_icp_residual_v1_1,
    point_to_segments_dist_v1_1,
    point_to_triangles_dist_and_closest_v1_1,
    point_to_triangles_dist_v1_1,
    sample_shape_surface_v1_1,
    sew_reference_shape_v1_1,
    topology_stats_v1_1,
)
from .s2_assembly_plugin import (
    _exact_brep_distance_mm,
    _exact_intersection_volume_mm3,
    _make_bbox_solid,
    evaluate_s2_assembly_readonly,
)
from .s4_fea_plugin import run_s4_fea_on_step

AXIS_MAP: dict[str, tuple[int, ...]] = {
    "X": (0,),
    "Y": (1,),
    "Z": (2,),
    "XY": (0, 1),
    "XZ": (0, 2),
    "YZ": (1, 2),
    "XYZ": (0, 1, 2),
}


# ---------------------------------------------------------------------------
# Gate 3 Addition A: Signed Local Direction & Opposite-Sign Anti-Symmetry
# ---------------------------------------------------------------------------

def check_signed_local_direction(
    nom_pts: np.ndarray,
    d_n2p: np.ndarray,
    c_n2p: np.ndarray,
    pert_pts: np.ndarray,
    d_p2n: np.ndarray,
    c_p2n: np.ndarray,
    nom_bounds: list[float],
    pert_bounds: list[float],
    *,
    ep: EcoParamContract,
    delta: float,
) -> dict[str, Any]:
    """Verify signed displacement direction so sign-flipped ECOs (e.g., qwen4 bug) are caught."""
    inv_tol = ep.invariant_tol_mm
    d_sign = 1.0 if delta >= 0 else -1.0

    # Resolve active displacement vectors + base coordinates
    m_n = d_n2p > inv_tol
    m_p = d_p2n > inv_tol
    if ep.direction_roi_bbox is not None:
        xmin, ymin, zmin, xmax, ymax, zmax = ep.direction_roi_bbox
        if len(nom_pts) > 0:
            roi_n = (
                (nom_pts[:, 0] >= xmin) & (nom_pts[:, 0] <= xmax)
                & (nom_pts[:, 1] >= ymin) & (nom_pts[:, 1] <= ymax)
                & (nom_pts[:, 2] >= zmin) & (nom_pts[:, 2] <= zmax)
            )
            m_n = m_n & roi_n
        if len(c_p2n) > 0:
            roi_p = (
                (c_p2n[:, 0] >= xmin) & (c_p2n[:, 0] <= xmax)
                & (c_p2n[:, 1] >= ymin) & (c_p2n[:, 1] <= ymax)
                & (c_p2n[:, 2] >= zmin) & (c_p2n[:, 2] <= zmax)
            )
            m_p = m_p & roi_p

    v_parts = []
    p_parts = []
    if np.any(m_n):
        v_parts.append(c_n2p[m_n] - nom_pts[m_n])
        p_parts.append(nom_pts[m_n])
    if np.any(m_p):
        v_parts.append(pert_pts[m_p] - c_p2n[m_p])
        p_parts.append(c_p2n[m_p])

    V_act = np.vstack(v_parts) if v_parts else np.zeros((0, 3), dtype=np.float64)
    P_act = np.vstack(p_parts) if p_parts else np.zeros((0, 3), dtype=np.float64)

    # Resolve mode cleanly
    mode = ep.signed_direction_mode
    if mode == "auto":
        if ep.expected_direction_vec is not None:
            mode = "axis_vector"
        elif ep.radial_center is not None:
            mode = "radial_from_center"
        elif ep.check_bbox_monotonic and ep.expected_bbox_axis in ("X", "Y", "Z"):
            mode = "bbox_span"
        else:
            mode = "none"

    failures: list[str] = []
    signed_mean_mm: float | None = None
    agreement_frac: float | None = None
    bbox_delta_signed: float | None = None

    # Optional bbox monotonic check (always run when requested)
    if ep.check_bbox_monotonic and ep.expected_bbox_axis in ("X", "Y", "Z"):
        ax_i = AXIS_MAP[ep.expected_bbox_axis][0]
        nom_span = nom_bounds[ax_i + 3] - nom_bounds[ax_i]
        pert_span = pert_bounds[ax_i + 3] - pert_bounds[ax_i]
        bbox_delta_signed = float(ep.expected_bbox_sign * d_sign * (pert_span - nom_span))
        if bbox_delta_signed < 0.25 * abs(delta):
            failures.append(
                f"Signed bbox span check failed on `{ep.expected_bbox_axis}`: "
                f"signed_span_delta={bbox_delta_signed:.3f}mm < {0.25 * abs(delta):.3f}mm"
            )

    if mode == "axis_vector" and len(V_act) > 0:
        if ep.expected_direction_vec is not None:
            u = np.asarray(ep.expected_direction_vec, dtype=np.float64)
            u_norm = float(np.linalg.norm(u))
            u = u / max(u_norm, 1e-12)
        elif ep.expected_active_axis.upper() in ("X", "Y", "Z"):
            u = np.zeros(3, dtype=np.float64)
            u[AXIS_MAP[ep.expected_active_axis.upper()][0]] = float(ep.expected_delta_sign)
        else:
            u = None

        if u is not None:
            raw_proj = V_act @ u
            sig_mask = np.abs(raw_proj) > inv_tol
            proj = d_sign * (raw_proj[sig_mask] if np.any(sig_mask) else raw_proj)
            signed_mean_mm = float(np.mean(proj))
            agreement_frac = float(np.mean(proj > 0.0))
            if signed_mean_mm < ep.min_signed_proj_mm or agreement_frac < ep.min_signed_agreement_frac:
                failures.append(
                    f"Signed local direction mismatch (`axis_vector`): "
                    f"signed_mean={signed_mean_mm:.3f}mm (min={ep.min_signed_proj_mm:.2f}), "
                    f"agreement={agreement_frac:.3f} (min={ep.min_signed_agreement_frac:.2f})"
                )

    elif mode == "axis_coherent" and len(V_act) > 0:
        if ep.expected_active_axis.upper() in ("X", "Y", "Z"):
            ax_i = AXIS_MAP[ep.expected_active_axis.upper()][0]
            raw_proj = V_act[:, ax_i]
            sig_mask = np.abs(raw_proj) > inv_tol
            proj = raw_proj[sig_mask] if np.any(sig_mask) else raw_proj
            signed_mean_mm = float(abs(np.mean(proj)))
            pos_frac = float(np.mean(proj > 0.0))
            agreement_frac = max(pos_frac, 1.0 - pos_frac)
            if signed_mean_mm < ep.min_signed_proj_mm or agreement_frac < ep.min_signed_agreement_frac:
                failures.append(
                    f"Incoherent axis deformation (`axis_coherent` on {ep.expected_active_axis}): "
                    f"|mean|={signed_mean_mm:.3f}mm (min={ep.min_signed_proj_mm:.2f}), "
                    f"coherence={agreement_frac:.3f} (min={ep.min_signed_agreement_frac:.2f})"
                )

    elif mode == "radial_from_center" and ep.radial_center is not None and len(V_act) > 0:
        center = np.asarray(ep.radial_center, dtype=np.float64)
        axes = AXIS_MAP.get(ep.expected_active_axis.upper(), (0, 1, 2))
        r_vec = P_act - center
        r_proj = np.zeros_like(r_vec)
        for ax in axes:
            r_proj[:, ax] = r_vec[:, ax]
        r_norm = np.linalg.norm(r_proj, axis=1)
        valid = r_norm > 1e-3
        if np.any(valid):
            r_hat = r_proj[valid] / r_norm[valid, None]
            raw_rad = np.sum(V_act[valid] * r_hat, axis=1)
            sig_mask = np.abs(raw_rad) > inv_tol
            proj = d_sign * ep.expected_delta_sign * (raw_rad[sig_mask] if np.any(sig_mask) else raw_rad)
            signed_mean_mm = float(np.mean(proj))
            agreement_frac = float(np.mean(proj > 0.0))
            if signed_mean_mm < ep.min_signed_proj_mm or agreement_frac < ep.min_signed_agreement_frac:
                failures.append(
                    f"Signed radial direction mismatch: signed_mean={signed_mean_mm:.3f}mm, "
                    f"agreement={agreement_frac:.3f} < {ep.min_signed_agreement_frac:.2f}"
                )

    return {
        "mode": mode,
        "passed": len(failures) == 0,
        "signed_mean_mm": round(signed_mean_mm, 4) if signed_mean_mm is not None else None,
        "agreement_frac": round(agreement_frac, 4) if agreement_frac is not None else None,
        "bbox_delta_signed_mm": round(bbox_delta_signed, 4) if bbox_delta_signed is not None else None,
        "active_samples": int(len(V_act)),
        "failures": failures,
    }


def check_opposite_sign_pair_antisymmetry(
    nom_pts: np.ndarray,
    pos_data: dict[str, np.ndarray],
    neg_data: dict[str, np.ndarray],
    *,
    inv_tol: float = 0.25,
    max_cosine: float = -0.35,
) -> dict[str, Any]:
    """Verify +delta and -delta produce genuinely opposite displacement vectors.

    Handles both:
      1. Overlapping two-sided deformations (walls, steps, holes): pointwise field cosine on
         `(d_pos_n2p > inv_tol) & (d_neg_n2p > inv_tol)`.
      2. One-sided subset/superset extensions (e.g., thin open flange lip where S_nom ⊂ S_pos
         and S_neg ⊂ S_nom): bidirectional mean active vector cosine (combining n2p & p2n).
    """
    d_pos_n2p, c_pos_n2p = pos_data["d_n2p"], pos_data["c_n2p"]
    d_neg_n2p, c_neg_n2p = neg_data["d_n2p"], neg_data["c_n2p"]
    v_pos_n2p = c_pos_n2p - nom_pts
    v_neg_n2p = c_neg_n2p - nom_pts

    mask_both = (d_pos_n2p > inv_tol) & (d_neg_n2p > inv_tol)
    n_both = int(np.sum(mask_both))
    min_overlap = max(50, int(0.02 * len(nom_pts)))

    def _mean_bidir_vec(data: dict[str, np.ndarray]) -> tuple[np.ndarray, int]:
        parts = []
        mn = data["d_n2p"] > inv_tol
        mp = data["d_p2n"] > inv_tol
        if np.any(mn):
            parts.append(data["c_n2p"][mn] - nom_pts[mn])
        if np.any(mp):
            parts.append(data["pert_pts"][mp] - data["c_p2n"][mp])
        if not parts:
            return np.zeros(3, dtype=np.float64), 0
        V = np.vstack(parts)
        return V.mean(axis=0), int(len(V))

    mp_vec, np_cnt = _mean_bidir_vec(pos_data)
    mn_vec, nn_cnt = _mean_bidir_vec(neg_data)
    np_norm = float(np.linalg.norm(mp_vec))
    nn_norm = float(np.linalg.norm(mn_vec))
    cos_bidir: float | None = None
    if min(np_cnt, nn_cnt) >= 8 and np_norm > 1e-6 and nn_norm > 1e-6:
        cos_bidir = float(np.dot(mp_vec, mn_vec) / (np_norm * nn_norm))

    cos_overlap: float | None = None
    if n_both >= min_overlap:
        vp = v_pos_n2p[mask_both]
        vn = v_neg_n2p[mask_both]
        norm_p = float(np.linalg.norm(vp))
        norm_n = float(np.linalg.norm(vn))
        if norm_p > 1e-6 and norm_n > 1e-6:
            cos_overlap = float(np.sum(vp * vn) / (norm_p * norm_n))

    if cos_overlap is None and cos_bidir is None:
        return {"checked": False, "mode": "bidir_mean", "passed": True, "cosine": None, "active_samples": min(np_cnt, nn_cnt), "failures": []}

    # For thin open shells or thick slabs translating by |delta| < thickness, nearest-surface
    # `c_n2p` on one wall can snap to the opposite wall of the moved slab, aliasing `cos_overlap`
    # even when the full bidirectional displacement field (`cos_bidir`) is strongly anti-symmetric (~ -0.95).
    # Conversely, a true `abs(delta)` same-direction cheat has BOTH `cos_overlap > 0.35` AND `cos_bidir > 0.35`!
    if cos_overlap is not None and cos_bidir is not None:
        if min(cos_overlap, cos_bidir) > 0.35:
            cos_val = max(cos_overlap, cos_bidir)
            mode = "same_dir_cheat_detected"
        elif cos_bidir <= cos_overlap:
            cos_val = cos_bidir
            mode = "bidir_mean"
        else:
            cos_val = cos_overlap
            mode = "pointwise_overlap"
        n_act = max(n_both, min(np_cnt, nn_cnt))
    elif cos_overlap is not None:
        cos_val = cos_overlap
        mode = "pointwise_overlap"
        n_act = n_both
    else:
        assert cos_bidir is not None
        cos_val = cos_bidir
        mode = "bidir_mean"
        n_act = min(np_cnt, nn_cnt)

    failures = []
    if cos_val > max_cosine:
        failures.append(
            f"Opposite-sign ECO pair is NOT anti-symmetric ({mode}): cos(v_pos, v_neg)={cos_val:.3f} > {max_cosine:.2f} "
            f"(possible abs(delta) or sign-flip bug)"
        )
    return {
        "checked": True,
        "mode": mode,
        "passed": len(failures) == 0,
        "cosine": round(cos_val, 4),
        "cos_overlap": round(cos_overlap, 4) if cos_overlap is not None else None,
        "cos_bidir": round(cos_bidir, 4) if cos_bidir is not None else None,
        "active_samples": n_act,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Gate 3 Addition B: Explicit Symmetry Plane (Y=0) & Locked-Zone Anchors
# ---------------------------------------------------------------------------

def check_symmetry_and_locked_zones(
    nom_pts: np.ndarray,
    d_n2p: np.ndarray,
    c_n2p: np.ndarray,
    pert_pts: np.ndarray,
    *,
    nom_edge_pts: np.ndarray | None = None,
    pert_edge_pts: np.ndarray | None = None,
    nom_bounds: list[float] | None = None,
    pert_bounds: list[float] | None = None,
    symmetry_anchors: tuple[SymmetryAnchorSpec, ...] = (),
    locked_zones: tuple[LockedZoneSpec, ...] = (),
) -> dict[str, Any]:
    """Verify explicit Y=0 symmetry plane zero-drift / half-space lock and stationary locked zones.

    Symmetry check uses exact on-plane points (|coord - plane_coord| <= 0.05 mm) on BOTH
    surface samples (for closed solids with faces on the plane) and free-edge samples
    (for open BIW sheet shells whose symmetry cut is a 1D edge loop), plus exact B-Rep bounds.
    This prevents false positives from orthogonal-wall points while catching both global shifts
    and partial boundary drift off the symmetry plane.
    """
    from scipy.spatial import cKDTree

    failures: list[str] = []
    sym_reports: list[dict[str, Any]] = []
    lock_reports: list[dict[str, Any]] = []

    on_plane_eps = 0.05  # strict on-plane tolerance (excludes adjacent orthogonal walls)

    for anc in symmetry_anchors:
        ax = AXIS_MAP[anc.plane_axis.upper()][0]

        # 1. Exact on-plane surface points (closed solids / faces lying on the symmetry plane)
        surf_on_plane = np.abs(nom_pts[:, ax] - anc.plane_coord) <= on_plane_eps if len(nom_pts) > 0 else np.zeros(0, dtype=bool)
        # 2. Exact on-plane free-edge points (open sheet shells cut cleanly by the symmetry plane)
        has_e = (
            nom_edge_pts is not None
            and pert_edge_pts is not None
            and len(nom_edge_pts) > 0
            and len(pert_edge_pts) > 0
        )
        edge_on_plane = (
            (np.abs(nom_edge_pts[:, ax] - anc.plane_coord) <= on_plane_eps)
            if has_e and nom_edge_pts is not None
            else np.zeros(0, dtype=bool)
        )

        drift_samples: list[np.ndarray] = []
        if int(np.sum(surf_on_plane)) >= 8:
            drift_samples.append(np.abs(c_n2p[surf_on_plane, ax] - anc.plane_coord))
        if has_e and nom_edge_pts is not None and pert_edge_pts is not None and int(np.sum(edge_on_plane)) >= 8:
            _, e_idx = cKDTree(pert_edge_pts).query(nom_edge_pts[edge_on_plane], workers=1)
            drift_samples.append(np.abs(pert_edge_pts[e_idx, ax] - anc.plane_coord))

        if drift_samples:
            all_drifts = np.concatenate(drift_samples)
            n_sym = int(len(all_drifts))
            p95_drift = float(np.percentile(all_drifts, 95))
            p99_drift = float(np.percentile(all_drifts, 99))
        else:
            n_sym = 0
            p95_drift = 0.0
            p99_drift = 0.0

        # 3. Exact B-Rep bounding-box half-space leak & plane boundary detachment check (zero Monte Carlo noise!)
        half_space_overshoot = 0.0
        boundary_detachment = 0.0
        if pert_bounds is not None and len(pert_bounds) == 6:
            p_min, p_max = float(pert_bounds[ax]), float(pert_bounds[ax + 3])
            n_touches = False
            if nom_bounds is not None and len(nom_bounds) == 6:
                if anc.half_space_side == "negative":
                    n_touches = abs(float(nom_bounds[ax + 3]) - anc.plane_coord) <= 0.15
                elif anc.half_space_side == "positive":
                    n_touches = abs(float(nom_bounds[ax]) - anc.plane_coord) <= 0.15
                else:
                    n_touches = float(nom_bounds[ax]) <= anc.plane_coord <= float(nom_bounds[ax + 3])
            if anc.half_space_side == "negative":
                half_space_overshoot = max(0.0, p_max - anc.plane_coord)
                if n_touches:
                    boundary_detachment = max(0.0, anc.plane_coord - p_max)
            elif anc.half_space_side == "positive":
                half_space_overshoot = max(0.0, anc.plane_coord - p_min)
                if n_touches:
                    boundary_detachment = max(0.0, p_min - anc.plane_coord)
        elif len(pert_pts) > 0:
            if anc.half_space_side == "negative":
                half_space_overshoot = max(0.0, float(pert_pts[:, ax].max() - anc.plane_coord))
            elif anc.half_space_side == "positive":
                half_space_overshoot = max(0.0, float(anc.plane_coord - pert_pts[:, ax].min()))

        anc_fails: list[str] = []
        if n_sym > 0 and p95_drift > anc.p95_drift_mm:
            anc_fails.append(
                f"Symmetry plane {anc.plane_axis}={anc.plane_coord} drifted: p95_drift={p95_drift:.3f}mm > {anc.p95_drift_mm}mm"
            )
        if n_sym > 0 and p99_drift > anc.max_drift_mm:
            anc_fails.append(
                f"Symmetry plane {anc.plane_axis}={anc.plane_coord} p99 drift={p99_drift:.3f}mm > {anc.max_drift_mm}mm"
            )
        if half_space_overshoot > anc.max_drift_mm:
            anc_fails.append(
                f"Half-space violation across {anc.plane_axis}={anc.plane_coord} ({anc.half_space_side}): "
                f"overshoot={half_space_overshoot:.3f}mm > {anc.max_drift_mm}mm"
            )
        if boundary_detachment > anc.max_drift_mm:
            anc_fails.append(
                f"Part detached from symmetry plane {anc.plane_axis}={anc.plane_coord}: gap={boundary_detachment:.3f}mm > {anc.max_drift_mm}mm"
            )

        failures.extend(anc_fails)
        sym_reports.append({
            "plane": f"{anc.plane_axis}={anc.plane_coord}",
            "half_space_side": anc.half_space_side,
            "nominal_plane_samples": n_sym,
            "p95_drift_mm": round(p95_drift, 4),
            "p99_drift_mm": round(p99_drift, 4),
            "half_space_overshoot_mm": round(half_space_overshoot, 4),
            "boundary_detachment_mm": round(boundary_detachment, 4),
            "passed": len(anc_fails) == 0,
            "failures": anc_fails,
        })

    for lz in locked_zones:
        xmin, ymin, zmin, xmax, ymax, zmax = lz.bbox
        mask = (
            (nom_pts[:, 0] >= xmin) & (nom_pts[:, 0] <= xmax)
            & (nom_pts[:, 1] >= ymin) & (nom_pts[:, 1] <= ymax)
            & (nom_pts[:, 2] >= zmin) & (nom_pts[:, 2] <= zmax)
        )
        n_lz = int(np.sum(mask))
        p95_disp = float(np.percentile(d_n2p[mask], 95)) if n_lz > 0 else 0.0
        p99_disp = float(np.percentile(d_n2p[mask], 99)) if n_lz > 0 else 0.0
        lz_fails: list[str] = []
        if n_lz > 0 and p95_disp > lz.max_p95_disp_mm:
            lz_fails.append(
                f"Locked zone `{lz.name}` drifted: p95_disp={p95_disp:.3f}mm > {lz.max_p95_disp_mm}mm"
            )
        if n_lz > 0 and p99_disp > lz.max_disp_mm:
            lz_fails.append(
                f"Locked zone `{lz.name}` p99 drift={p99_disp:.3f}mm > {lz.max_disp_mm}mm"
            )
        failures.extend(lz_fails)
        lock_reports.append({
            "name": lz.name,
            "samples": n_lz,
            "p95_disp_mm": round(p95_disp, 4),
            "p99_disp_mm": round(p99_disp, 4),
            "passed": len(lz_fails) == 0,
            "failures": lz_fails,
        })

    return {
        "passed": len(failures) == 0,
        "symmetry_anchors": sym_reports,
        "locked_zones": lock_reports,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Hard Baseline ②: Post-Perturbation Analytic Feature Preservation (Read-Only STEP)
# ---------------------------------------------------------------------------

def _fit_circle_3d(pts: np.ndarray) -> dict[str, Any] | None:
    """Fit best-fit plane + 2D Kåsa circle to a closed 3D loop of points."""
    if len(pts) < 12:
        return None
    mean = pts.mean(axis=0)
    centered = pts - mean
    try:
        _, svals, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    normal = vh[2]
    planarity_rms = float(np.sqrt(np.mean((centered @ normal) ** 2)))
    u = centered @ vh[0]
    v = centered @ vh[1]
    A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    b = u * u + v * v
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cu, cv = float(sol[0]), float(sol[1])
    radii = np.hypot(u - cu, v - cv)
    r_mean = float(np.mean(radii))
    r_min = float(np.min(radii))
    r_max = float(np.max(radii))
    if r_mean < 1e-3 or r_min < 1e-6:
        return None
    radial_rms = float(np.sqrt(np.mean((radii - r_mean) ** 2)))
    center_3d = mean + cu * vh[0] + cv * vh[1]
    return {
        "center": center_3d,
        "normal": normal,
        "radius": r_mean,
        "r_min": r_min,
        "r_max": r_max,
        "roundness_ratio": r_max / r_min,
        "radial_rms": radial_rms,
        "planarity_rms": planarity_rms,
    }


def _extract_closed_edge_loops(shape: Any, *, samples_per_loop: int = 64) -> list[dict[str, Any]]:
    """Extract closed boundary / hole edge loops from a read-only OCCT/build123d Shape."""
    loops_pts: list[np.ndarray] = []

    # 1. Inspect inner wires (explicit holes in faces) + closed single edges
    seen_circles: list[tuple[np.ndarray, float]] = []

    def _register_loop(pts: np.ndarray) -> None:
        if len(pts) < 12:
            return
        fit = _fit_circle_3d(pts)
        if fit is None or fit["radius"] < 2.5:
            return
        # Deduplicate co-located identical-radius edge loops (never discard a concentric hole inside an outer square!)
        for prev_c, prev_r in seen_circles:
            if float(np.linalg.norm(prev_c - fit["center"])) < 0.5 and abs(prev_r - float(fit["radius"])) < 0.3:
                return
        seen_circles.append((fit["center"], float(fit["radius"])))
        loops_pts.append(pts)

    for face in shape.faces():
        wires = list(face.wires())
        if hasattr(face, "inner_wires"):
            try:
                wires.extend(list(face.inner_wires()))
            except Exception:
                pass
        for w in wires:
            edges = list(w.edges())
            if not edges:
                continue
            pts_list: list[list[float]] = []
            per_e = max(6, samples_per_loop // max(1, len(edges)))
            for e in edges:
                try:
                    elen = float(e.length)
                except Exception:
                    continue
                if elen < 1e-5:
                    continue
                for k in range(per_e):
                    try:
                        p = e.position_at(k / per_e)
                        pts_list.append([p.X, p.Y, p.Z])
                    except Exception:
                        break
            if len(pts_list) >= 12:
                _register_loop(np.asarray(pts_list, dtype=np.float64))

    # Also scan closed single circular/B-spline edges directly on solids/shells
    for e in shape.edges():
        try:
            is_cl = bool(getattr(e, "is_closed", False))
            if not is_cl:
                p0, p1 = e.position_at(0.0), e.position_at(1.0)
                is_cl = ((p0.X - p1.X) ** 2 + (p0.Y - p1.Y) ** 2 + (p0.Z - p1.Z) ** 2) <= 1e-6
            if not is_cl or float(e.length) < 12.0:
                continue
            pts_e = []
            for k in range(samples_per_loop):
                p = e.position_at(k / samples_per_loop)
                pts_e.append([p.X, p.Y, p.Z])
            if len(pts_e) >= 12:
                _register_loop(np.asarray(pts_e, dtype=np.float64))
        except Exception:
            continue

    fitted: list[dict[str, Any]] = []
    for pts in loops_pts:
        fit = _fit_circle_3d(pts)
        if fit is not None:
            fitted.append(fit)
    return fitted


def _extract_planar_faces_info(shape: Any, *, min_area_mm2: float = 25.0) -> list[dict[str, Any]]:
    """Inspect face planarity on a read-only Shape via tessellation SVD (works on any surface type)."""
    out: list[dict[str, Any]] = []
    for idx, f in enumerate(shape.faces()):
        try:
            area = float(f.area)
        except Exception:
            continue
        if area < min_area_mm2:
            continue
        try:
            verts, _ = f.tessellate(tolerance=0.25, angular_tolerance=0.3)
        except Exception:
            continue
        if len(verts) < 3:
            continue
        arr = np.asarray([[v.X, v.Y, v.Z] for v in verts], dtype=np.float64)
        mean = arr.mean(axis=0)
        centered = arr - mean
        try:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        normal = vh[2]
        planarity_rms = float(np.sqrt(np.mean((centered @ normal) ** 2)))
        out.append({
            "face_idx": idx,
            "centroid": mean,
            "normal": normal,
            "area": area,
            "planarity_rms": planarity_rms,
            "is_planar": planarity_rms <= 0.08,
        })
    return out


def check_analytic_feature_preservation(
    nom_shape: Any,
    pert_shape: Any,
    *,
    roundness_ratio_max: float = 1.06,
    hole_radial_rms_max_mm: float = 0.35,
    planarity_rms_max_mm: float = 0.20,
    max_rel_radius_drift: float = 0.25,
    allow_hole_radius_change: bool = False,
    check_planarity: bool = True,
    enforce_planarity_hard: bool = False,
) -> dict[str, Any]:
    """Hard Baseline ②: Verify circular holes stay round after ECO perturbation.

    Empirical calibration (Exp 2 positive-control meta-eval on B31__Part_004 & B31__Part_051):
      Ruled sheet-metal loft transition strips between anchored and displaced stations naturally
      become bilinear hyperbolic-paraboloid surfaces (planarity_rms 0.25-1.50 mm) during valid
      local ECO edits. Therefore generic face planarity is tracked as a diagnostic metric unless
      `enforce_planarity_hard=True`, while circular mounting-hole distortion remains a strict
      Hard Baseline ② (`I_cat`) circuit breaker.
    """
    nom_loops = _extract_closed_edge_loops(nom_shape)
    pert_loops = _extract_closed_edge_loops(pert_shape)

    nom_circles = [
        lp for lp in nom_loops
        if lp["planarity_rms"] <= 0.15 and lp["radial_rms"] <= 0.15 and lp["roundness_ratio"] <= 1.03
    ]

    hole_failures: list[str] = []
    hole_checks: list[dict[str, Any]] = []

    for nc in nom_circles:
        # Match nearest perturbed closed loop with compatible plane normal.
        # Combine centroid travel with radius-difference & roundness penalties so concentric
        # bore/boss pairs (e.g., R=6 bore inside R=11 boss shifting together by 10mm) and
        # circular holes inside rectangular outer faces never mismatch onto a different loop.
        best = None
        best_cost = 1e18
        search_lim = max(80.0, 3.0 * nc["radius"])
        for pc in pert_loops:
            if abs(float(np.dot(nc["normal"], pc["normal"]))) < 0.85:
                continue
            if not (0.33 * nc["radius"] <= pc["radius"] <= 3.0 * nc["radius"]):
                continue
            dist = float(np.linalg.norm(nc["center"] - pc["center"]))
            if dist > search_lim:
                continue
            r_diff = abs(float(pc["radius"]) - float(nc["radius"]))
            round_pen = max(0.0, float(pc["roundness_ratio"]) - roundness_ratio_max)
            cost = dist + 4.0 * r_diff + 10.0 * round_pen
            if cost < best_cost:
                best_cost = cost
                best = pc

        if best is None:
            hole_checks.append({
                "nom_radius_mm": round(nc["radius"], 3),
                "pert_radius_mm": None,
                "matched": False,
                "passed": False,
            })
            hole_failures.append(
                f"Circular hole vanished or displaced/warped beyond search limit post-ECO "
                f"(nom R={nc['radius']:.2f}mm, center={[round(float(x), 1) for x in nc['center']]})"
            )
            continue

        ratio = best["roundness_ratio"]
        rad_rms = best["radial_rms"]
        pl_rms = best["planarity_rms"]
        rel_r_drift = abs(float(best["radius"]) - float(nc["radius"])) / max(float(nc["radius"]), 1e-6)
        radius_ok = True if allow_hole_radius_change else (rel_r_drift <= max_rel_radius_drift)
        ok = (
            ratio <= roundness_ratio_max
            and rad_rms <= hole_radial_rms_max_mm
            and pl_rms <= max(planarity_rms_max_mm, 0.25)
            and radius_ok
        )
        hole_checks.append({
            "nom_radius_mm": round(nc["radius"], 3),
            "pert_radius_mm": round(best["radius"], 3),
            "rel_radius_drift": round(rel_r_drift, 4),
            "roundness_ratio": round(ratio, 4),
            "radial_rms_mm": round(rad_rms, 4),
            "planarity_rms_mm": round(pl_rms, 4),
            "matched": True,
            "passed": ok,
        })
        if not ok:
            hole_failures.append(
                f"Circular hole distorted post-ECO (nom R={nc['radius']:.2f}mm -> pert R={best['radius']:.2f}mm, "
                f"rel_drift={rel_r_drift:.3f}): roundness_ratio={ratio:.3f} (max={roundness_ratio_max:.2f}), "
                f"radial_rms={rad_rms:.3f}mm (max={hole_radial_rms_max_mm:.2f}mm)"
            )

    planar_failures: list[str] = []
    planar_checked = 0
    max_warped_rms = 0.0
    if check_planarity:
        nom_faces = [f for f in _extract_planar_faces_info(nom_shape) if f["is_planar"]]
        pert_faces = _extract_planar_faces_info(pert_shape)
        if nom_faces and pert_faces:
            for nf in nom_faces:
                best_pf = None
                best_d = 1e18
                for pf in pert_faces:
                    if not (0.5 * nf["area"] <= pf["area"] <= 2.0 * nf["area"]):
                        continue
                    if abs(float(np.dot(nf["normal"], pf["normal"]))) < 0.90:
                        continue
                    d = float(np.linalg.norm(nf["centroid"] - pf["centroid"]))
                    if d < best_d and d <= 35.0:
                        best_d = d
                        best_pf = pf
                if best_pf is not None:
                    planar_checked += 1
                    max_warped_rms = max(max_warped_rms, best_pf["planarity_rms"])
                    if best_pf["planarity_rms"] > planarity_rms_max_mm:
                        planar_failures.append(
                            f"Planar face #{nf['face_idx']} warped post-ECO: "
                            f"planarity_rms={best_pf['planarity_rms']:.3f}mm > {planarity_rms_max_mm:.2f}mm"
                        )

    all_failures = hole_failures + (planar_failures[:4] if enforce_planarity_hard else [])
    return {
        "passed": len(all_failures) == 0,
        "circular_holes_checked": len(hole_checks),
        "hole_checks": hole_checks,
        "planar_faces_checked": planar_checked,
        "max_planar_rms_mm": round(max_warped_rms, 4),
        "planar_warp_diagnostics": planar_failures[:4],
        "failures": all_failures,
    }


# ---------------------------------------------------------------------------
# Main Stage 5B Read-Only STEP Judge
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JudgeScorecard:
    schema_version: str
    task_id: str
    scenario: str
    track: str
    strict_pass: int  # 0 or 1
    continuous_official: float  # 0.0 .. 100.0 (no-cliff)
    failure_category: str  # PASS | SYNTAX_OR_POLICY | EXEC_OR_TOPO | STATIC_GEOMETRY | ECO_OR_ANTI_CHEAT | INFRA_MESH_ERROR
    gates: dict[str, Any]
    diagnostic_vector: dict[str, Any]
    provenance: dict[str, str]
    failure_reasons: tuple[str, ...]
    elapsed_s: float


def evaluate_coupled_multipart_readonly(
    part_steps: dict[str, dict[str, Any]],
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate T3 persistent multi-part assembly checks (part IDs, swap detection, overlap & mating gap)."""
    from build123d import import_step

    req_ids = [str(x) for x in spec.get("required_part_ids", [])]
    failures: list[str] = []
    anti_cheat_failures: list[str] = []
    loaded_parts: dict[str, Any] = {}

    if not part_steps:
        msg = f"Candidate did not return persistent multi-part dict (expected part_ids={req_ids})"
        return {"passed": False, "anti_cheat_passed": False, "utility": 0.0, "failures": [msg]}

    missing_ids = [pid for pid in req_ids if pid not in part_steps]
    extra_ids = [pid for pid in part_steps if req_ids and pid not in req_ids]
    if missing_ids:
        msg = f"Missing required persistent part_ids: {missing_ids} (got={sorted(part_steps.keys())})"
        failures.append(msg)
        anti_cheat_failures.append(msg)
    if extra_ids and not bool(spec.get("allow_extra_parts", False)):
        msg = f"Unexpected extra part_ids returned: {extra_ids} (expected={req_ids})"
        failures.append(msg)

    for pid in req_ids:
        if pid not in part_steps:
            continue
        pinfo = part_steps[pid]
        try:
            p_path = _verify_step_integrity(pinfo.get("step_path"), pinfo.get("step_sha256"))
            sh = import_step(str(p_path))
            solids = list(sh.solids()) if hasattr(sh, "solids") else []
            if bool(spec.get("require_solid_parts", True)) and len(solids) != 1:
                msg = f"Part `{pid}` must be 1 connected watertight solid (got n_solids={len(solids)})"
                failures.append(msg)
                anti_cheat_failures.append(msg)
            loaded_parts[pid] = sh
        except Exception as exc:
            msg = f"Part `{pid}` STEP readback/integrity error: {exc}"
            failures.append(msg)
            anti_cheat_failures.append(msg)

    # Anti-swap & per-part datum anchor verification
    anchor_boxes: dict[str, Any] = dict(spec.get("part_anchor_boxes", {}) or {})
    max_anchor_gap = float(spec.get("max_anchor_gap_mm", 0.50))
    for pid, bbox in anchor_boxes.items():
        if pid not in loaded_parts:
            continue
        abox = _make_bbox_solid(tuple(float(v) for v in bbox))  # type: ignore[arg-type]
        try:
            gap = _exact_brep_distance_mm(loaded_parts[pid], abox)
            if gap > max_anchor_gap:
                msg = f"Part `{pid}` missing/swapped at required datum anchor (gap={gap:.3f}mm > {max_anchor_gap:.2f}mm)"
                failures.append(msg)
                anti_cheat_failures.append(msg)
        except Exception as exc:
            msg = f"Part `{pid}` datum anchor distance error: {exc}"
            failures.append(msg)
            anti_cheat_failures.append(msg)

    # Pairwise inter-part zero-interference & mating interface seating
    max_overlap = float(spec.get("max_inter_part_overlap_mm3", 0.50))
    max_mating_gap = float(spec.get("max_mating_gap_mm", 0.50))
    min_mating_overlap_area = float(spec.get("min_mating_face_area_mm2", 0.0))
    pair_reports: list[dict[str, Any]] = []
    mating_pairs = list(spec.get("mating_pairs", []))
    if not mating_pairs and len(req_ids) == 2:
        mating_pairs = [{"part_a": req_ids[0], "part_b": req_ids[1]}]

    for mp in mating_pairs:
        pa, pb = str(mp["part_a"]), str(mp["part_b"])
        if pa not in loaded_parts or pb not in loaded_parts:
            continue
        sha, shb = loaded_parts[pa], loaded_parts[pb]
        p_fails: list[str] = []
        inter_v = -1.0
        gap_v = -1.0
        seated_area = 0.0
        try:
            inter_v = _exact_intersection_volume_mm3(sha, shb)
            gap_v = _exact_brep_distance_mm(sha, shb)
            p_max_ov = float(mp.get("max_overlap_mm3", max_overlap))
            p_max_gap = float(mp.get("max_gap_mm", max_mating_gap))
            p_min_area = float(mp.get("min_mating_face_area_mm2", min_mating_overlap_area))
            if inter_v > p_max_ov:
                msg = f"Parts `{pa}` & `{pb}` collide: overlap={inter_v:.3f}mm^3 > {p_max_ov:.3f}mm^3"
                p_fails.append(msg)
                failures.append(msg)
                anti_cheat_failures.append(msg)
            if gap_v > p_max_gap:
                msg = f"Parts `{pa}` & `{pb}` detached/misaligned: mating gap={gap_v:.3f}mm > {p_max_gap:.3f}mm"
                p_fails.append(msg)
                failures.append(msg)
            if p_min_area > 0.0:
                # Measure face area on part_a within p_max_gap of part_b (optionally inside mating_roi_bbox)
                roi = mp.get("mating_roi_bbox")
                for fa in sha.faces():
                    if roi is not None:
                        fbb = fa.bounding_box()
                        rx0, ry0, rz0, rx1, ry1, rz1 = [float(x) for x in roi]
                        if (
                            fbb.max.X < rx0 - 1.0 or fbb.min.X > rx1 + 1.0
                            or fbb.max.Y < ry0 - 1.0 or fbb.min.Y > ry1 + 1.0
                            or fbb.max.Z < rz0 - 1.0 or fbb.min.Z > rz1 + 1.0
                        ):
                            continue
                    if _exact_brep_distance_mm(fa, shb) <= p_max_gap + 1e-3:
                        seated_area += float(fa.area)
                if seated_area < p_min_area:
                    msg = f"Parts `{pa}` & `{pb}` insufficient flange lap/contact area ({seated_area:.1f}mm^2 < {p_min_area:.1f}mm^2)"
                    p_fails.append(msg)
                    failures.append(msg)
        except Exception as exc:
            msg = f"Parts `{pa}` & `{pb}` OCCT mating measurement failed: {exc}"
            p_fails.append(msg)
            failures.append(msg)
            anti_cheat_failures.append(msg)

        pair_reports.append({
            "part_a": pa,
            "part_b": pb,
            "passed": len(p_fails) == 0,
            "overlap_mm3": round(inter_v, 4),
            "mating_gap_mm": round(gap_v, 4),
            "seated_face_area_mm2": round(seated_area, 2),
            "failures": p_fails,
        })

    passed = len(failures) == 0
    anti_cheat_ok = len(anti_cheat_failures) == 0
    u_mp = 1.0 if passed else (0.0 if not anti_cheat_ok else 0.5)
    return {
        "passed": passed,
        "anti_cheat_passed": anti_cheat_ok,
        "utility": u_mp,
        "part_ids_found": sorted(part_steps.keys()),
        "pairs": pair_reports,
        "failures": failures,
    }


def _verify_step_integrity(step_path: str | None, expected_sha: str | None) -> Path:
    if not step_path or not expected_sha:
        raise ValueError("Missing exported STEP path or SHA-256 in Stage5AExportManifest")
    p = Path(step_path)
    if not p.exists():
        raise FileNotFoundError(f"Exported STEP missing: {p}")
    actual = compute_file_sha256(p)
    if actual != expected_sha:
        raise ValueError(f"Tampered Stage 5A STEP artifact `{p.name}`: sha mismatch ({actual[:12]} != {expected_sha[:12]})")
    return p


def _classify_observed_tier_diagnostic(ast_diag: dict[str, Any], breaker: dict[str, Any]) -> str:
    """Subjective code-style tier label (pure diagnostic vector — hard veto is ONLY in Hard Baselines ① & ②)."""
    fpf = float(breaker.get("floats_per_face", 999.0))
    tot = int(ast_diag.get("total_numeric_literals", 0))
    hl = float(ast_diag.get("high_level_ratio", 0.0))
    if breaker.get("tripped", False):
        return "REJECT_COORD_TABLE"
    if fpf <= 1.5 and tot <= 150 and not ast_diag.get("uses_fill_n_sided", False) and hl >= 0.80:
        return "L1"
    if fpf <= 5.0 and tot <= 1200 and hl >= 0.40:
        return "L2"
    if fpf <= 16.0 and hl >= 0.30:
        return "L3"
    return "L4_MORPH"


def judge_stage5b_readonly(
    stage5a_manifest: Stage5AExportManifest,
    bundle: TaskBundle,
    *,
    n_samples: int = 8000,
    scorecard_out: Path | None = None,
) -> JudgeScorecard:
    """Run Stage 5B strictly read-only on Stage 5A exported `.step` files (ZERO untrusted code execution!)."""
    t0 = time.perf_counter()
    contract = bundle.private_contract
    if stage5a_manifest.task_id != contract.task_id:
        raise ValueError(
            f"Stage 5A task_id ({stage5a_manifest.task_id}) != bundle task_id ({contract.task_id})"
        )

    provenance = {
        "task_id": contract.task_id,
        "solution_sha256": stage5a_manifest.solution_sha256,
        "stage5a_manifest_sha256": stage5a_manifest.manifest_sha256,
        "judge_spec_sha256": bundle.judge_spec_sha256,
        "cad_ops_sha256": stage5a_manifest.cad_ops_sha256,
        "isolation_level": stage5a_manifest.isolation_level,
    }

    breaker = stage5a_manifest.coord_table_breaker
    anti_coord_ok = not bool(breaker.get("tripped", False))
    ast_sec_ok = bool(stage5a_manifest.ast_security_passed)
    ast_iface_ok = bool(stage5a_manifest.ast_interface_passed)
    obs_tier = _classify_observed_tier_diagnostic(stage5a_manifest.ast_diagnostics, breaker)

    # Fast short-circuit if Stage 5A blocked or failed nominal export
    if not ast_sec_ok or not ast_iface_ok or not anti_coord_ok or not stage5a_manifest.execution_ok:
        reasons: list[str] = []
        reasons.extend(f"[Security] {v}" for v in stage5a_manifest.ast_security_violations)
        reasons.extend(f"[Interface] {v}" for v in stage5a_manifest.ast_interface_violations)
        if not anti_coord_ok:
            reasons.extend(f"[HardBaseline1] {r}" for r in breaker.get("reasons", []))
        if not stage5a_manifest.execution_ok and stage5a_manifest.execution_error:
            reasons.append(f"[Stage5A] {stage5a_manifest.execution_error}")

        fail_cat = (
            "SYNTAX_OR_POLICY"
            if (not ast_sec_ok or not ast_iface_ok)
            else ("ECO_OR_ANTI_CHEAT" if not anti_coord_ok else "EXEC_OR_TOPO")
        )
        card = JudgeScorecard(
            schema_version="1.0-stage5b",
            task_id=contract.task_id,
            scenario=contract.scenario,
            track=contract.track,
            strict_pass=0,
            continuous_official=0.0,
            failure_category=fail_cat,
            gates={
                "hard_baseline1_coord_table": breaker,
                "gate1_static_fidelity": {"passed": False, "utility": 0.0, "failures": reasons},
                "gate2_topology": {"passed": False, "utility": 0.0, "failures": ["Skipped: Stage 5A halted"]},
                "gate3_eco": {"passed": False, "utility": 0.0, "failures": ["Skipped: Stage 5A halted"]},
                "hard_baseline2_analytic": {"passed": False, "failures": ["Skipped: Stage 5A halted"]},
            },
            diagnostic_vector={
                "observed_tier": obs_tier,
                "floats_per_face": breaker.get("floats_per_face"),
                "high_level_ratio": stage5a_manifest.ast_diagnostics.get("high_level_ratio"),
                "uses_hpdc_primitives": stage5a_manifest.ast_diagnostics.get("uses_hpdc_primitives"),
                "stage5b_executed_untrusted_code": False,
            },
            provenance=provenance,
            failure_reasons=tuple(reasons),
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
        if scorecard_out:
            _write_scorecard(scorecard_out, card)
        return card

    # Import ONLY read-only STEP reader (ZERO candidate module import!)
    from build123d import import_step

    nom_step_path = _verify_step_integrity(stage5a_manifest.nominal_step_path, stage5a_manifest.nominal_step_sha256)
    nom_shape = import_step(str(nom_step_path))
    nom_pts, nom_V, nom_T, _, nom_mesh = sample_shape_surface_v1_1(nom_shape, n_points=n_samples)
    nom_mesh.pop("_sample_face_idx", None)
    nom_topo, nom_edge_geom = topology_stats_v1_1(nom_shape, sample_free_edges=True)

    cbb = nom_shape.bounding_box()
    nom_bounds = [cbb.min.X, cbb.min.Y, cbb.min.Z, cbb.max.X, cbb.max.Y, cbb.max.Z]

    # -----------------------------------------------------------------
    # GATE 1: Static Fidelity & Mesh Health (Read-Only STEP)
    # -----------------------------------------------------------------
    g1_thr = contract.gate1_thresholds
    g1_failures: list[str] = []
    g1_geom: dict[str, Any] = {"cand_bounds": [round(x, 2) for x in nom_bounds]}

    if nom_mesh["total_triangles"] <= 0:
        g1_failures.append("Zero sampled surface triangles after STEP readback")
    if nom_mesh["unmeshed_faces"] > int(g1_thr.get("unmeshed_faces_max", 0)):
        g1_failures.append(f"Unmeshed faces: {nom_mesh['unmeshed_faces']}")
    if nom_mesh["valid_face_ratio"] < float(g1_thr.get("valid_face_ratio_min", 1.0)):
        g1_failures.append(f"Invalid faces: {nom_mesh['n_faces'] - nom_mesh['valid_faces']}/{nom_mesh['n_faces']}")
    if nom_mesh["spikes_gt_2mm"] > int(g1_thr.get("spikes_gt_2mm_max", 0)):
        g1_failures.append(f"Mesh spikes >2mm: {nom_mesh['spikes_gt_2mm']} (max={nom_mesh['max_face_overshoot_mm']}mm)")

    gt_shape = None
    gt_sewn_topo = None
    g1_utility = 1.0
    missing_dependency_error: str | None = None

    if contract.gt_step_path:
        gt_cand = Path(contract.gt_step_path)
        if not gt_cand.exists() and (bundle.private_dir / gt_cand).exists():
            gt_cand = (bundle.private_dir / gt_cand).resolve()
        if not gt_cand.exists():
            missing_dependency_error = f"Configured private gt_step_path does not exist: {contract.gt_step_path}"
            g1_failures.append(missing_dependency_error)
            g1_utility = 0.0
        else:
            gt_shape = import_step(str(gt_cand))
            gt_pts, gt_V, gt_T, _, _ = sample_shape_surface_v1_1(gt_shape, n_points=n_samples)
            if len(nom_pts) > 0 and len(gt_pts) > 0 and len(nom_T) > 0 and len(gt_T) > 0:
                d_c2g = point_to_triangles_dist_v1_1(nom_pts, gt_V, gt_T)
                d_g2c = point_to_triangles_dist_v1_1(gt_pts, nom_V, nom_T)
                cd_mm = float(0.5 * (d_c2g.mean() + d_g2c.mean()))
                p95_mm = float(max(np.percentile(d_c2g, 95), np.percentile(d_g2c, 95)))
                nom_area = float(sum(f.area for f in nom_shape.faces()))
                gt_area = float(sum(f.area for f in gt_shape.faces()))
                area_err = abs(nom_area - gt_area) / max(gt_area, 1e-9) * 100.0
                gbb = gt_shape.bounding_box()
                gt_bounds = [gbb.min.X, gbb.min.Y, gbb.min.Z, gbb.max.X, gbb.max.Y, gbb.max.Z]
                bbox_err = float(max(abs(a - b) for a, b in zip(nom_bounds, gt_bounds)))

                cd_lim = float(g1_thr.get("cd_max_mm", 1.0))
                p95_lim = float(g1_thr.get("p95_max_mm", 2.5))
                area_lim = float(g1_thr.get("area_rel_err_max_pct", 3.0))
                bbox_lim = float(g1_thr.get("bbox_max_err_mm", 2.0))

                if cd_mm > cd_lim:
                    g1_failures.append(f"CD {cd_mm:.4f}mm > {cd_lim}mm")
                if p95_mm > p95_lim:
                    g1_failures.append(f"P95 {p95_mm:.4f}mm > {p95_lim}mm")
                if area_err > area_lim:
                    g1_failures.append(f"AreaErr {area_err:.3f}% > {area_lim}%")
                if bbox_err > bbox_lim:
                    g1_failures.append(f"BBoxErr {bbox_err:.4f}mm > {bbox_lim}mm")

                u_cd = math.exp(-max(0.0, cd_mm / max(cd_lim, 1e-6) - 1.0))
                u_p95 = math.exp(-max(0.0, p95_mm / max(p95_lim, 1e-6) - 1.0))
                u_area = math.exp(-max(0.0, area_err / max(area_lim, 1e-6) - 1.0))
                g1_utility = float(0.45 * u_cd + 0.35 * u_p95 + 0.20 * u_area)

                g1_geom.update({
                    "cd_mm": round(cd_mm, 5),
                    "p95_mm": round(p95_mm, 5),
                    "area_rel_err_pct": round(area_err, 4),
                    "bbox_max_err_mm": round(bbox_err, 5),
                })
            else:
                missing_dependency_error = "Reference GT STEP produced zero surface triangles"
                g1_failures.append(missing_dependency_error)
                g1_utility = 0.0
    elif (
        contract.s2_assembly_spec is None
        and contract.s4_fea_spec is None
        and contract.coupled_multipart_spec is None
        and not contract.eco_params
    ):
        missing_dependency_error = "Empty PrivateContract: no gt_step_path, s2_assembly_spec, s4_fea_spec, coupled_multipart_spec, or eco_params configured"
        g1_failures.append(missing_dependency_error)
        g1_utility = 0.0

    g1_passed = len(g1_failures) == 0
    if not g1_passed and nom_mesh["total_triangles"] <= 0:
        g1_utility = 0.0

    # -----------------------------------------------------------------
    # GATE 2: Read-Only True-Sewn Topology
    # -----------------------------------------------------------------
    g2_thr = contract.gate2_thresholds
    g2_failures: list[str] = []
    cand_faces = nom_topo["n_faces"]
    cand_shells = nom_topo["n_shells"]
    cand_shared = nom_topo["shared_edges"]
    cand_ratio = nom_topo["shared_edge_ratio"]

    if cand_faces > 1 and cand_shared == 0:
        g2_failures.append(f"Unsewn loose faces: shared_edges=0 across {cand_faces} faces")
    if nom_topo["raw_shells"] > 0 and not nom_topo["all_shells_valid"]:
        g2_failures.append(f"Invalid shells: {nom_topo['valid_shells']}/{nom_topo['raw_shells']} valid")

    if gt_shape is not None:
        sew_tol = float(g2_thr.get("sew_tol_mm", 0.05))
        gt_sewn_shape = sew_reference_shape_v1_1(gt_shape, tol=sew_tol)
        gt_sewn_topo, _ = topology_stats_v1_1(gt_sewn_shape, sample_free_edges=False)
        gt_shells = gt_sewn_topo["n_major_shells"]
        gt_ratio = gt_sewn_topo["shared_edge_ratio"]
        gt_n_faces = gt_sewn_topo["n_faces"]
        shells_lim = max(
            gt_shells + int(g2_thr.get("shells_abs_slack", 2)),
            int(math.ceil(gt_shells * float(g2_thr.get("shells_rel_factor", 1.5)))),
        )
        ratio_lim = float(g2_thr.get("shared_edge_ratio_min_factor", 0.70)) * gt_ratio
        if cand_faces > 1 and gt_shells < max(2, gt_n_faces):
            if cand_shells > shells_lim:
                g2_failures.append(f"Too many disconnected shells: {cand_shells} > {shells_lim}")
            consolidated = (
                cand_faces < 0.75 * gt_n_faces
                and cand_shells <= max(1, gt_shells)
                and cand_shared >= max(1, cand_faces - cand_shells)
                and nom_topo["unsewn_coincident_pairs"] == 0
            )
            if cand_ratio < ratio_lim and not consolidated:
                g2_failures.append(f"Low shared_edge_ratio: {cand_ratio:.4f} < {ratio_lim:.4f}")
        g2_utility = 1.0 if len(g2_failures) == 0 else float(
            0.5 * min(1.0, cand_ratio / max(ratio_lim, 1e-6)) + 0.5 * min(1.0, shells_lim / max(cand_shells, 1))
        )
    else:
        g2_utility = 1.0 if len(g2_failures) == 0 else (0.0 if cand_shared == 0 and cand_faces > 1 else 0.5)

    g2_passed = len(g2_failures) == 0

    # -----------------------------------------------------------------
    # GATE 3: Enhanced ECO Manifold + Anti-Affine + Signed Direction + Anchors + Hard Baseline ②
    # -----------------------------------------------------------------
    ac_thr = contract.anti_cheat_thresholds
    g3_failures: list[str] = []
    hb2_failures: list[str] = []
    variant_reports: list[dict[str, Any]] = []
    eco_map: dict[str, EcoParamContract] = {ep.name: ep for ep in contract.eco_params}

    # Index exported variants by (param_name, delta)
    exported_eco: list[ExportedVariantArtifact] = [v for v in stage5a_manifest.variants if v.label != "nominal"]
    expected_total = sum(len(ep.deltas) for ep in contract.eco_params)
    passed_variants = 0

    # Store per-param +delta/-delta bidirectional displacement fields for opposite-sign anti-symmetry check
    pair_fields: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for v in exported_eco:
        ep = eco_map.get(v.param_name or "")
        if ep is None or v.delta is None:
            continue
        delta = float(v.delta)
        v_fails: list[str] = []

        if not v.ok:
            v_fails.append(f"Stage 5A variant export failed: {v.error}")
            g3_failures.append(f"[{v.label}] {v_fails[0]}")
            variant_reports.append({"label": v.label, "param": ep.name, "delta": delta, "passed": False, "failures": v_fails})
            continue

        pert_step = _verify_step_integrity(v.step_path, v.step_sha256)
        pert_shape = import_step(str(pert_step))
        pert_pts, pert_V, pert_T, _, pert_mesh = sample_shape_surface_v1_1(pert_shape, n_points=n_samples)
        pert_mesh.pop("_sample_face_idx", None)
        pert_topo, pert_edge_geom = topology_stats_v1_1(pert_shape, sample_free_edges=True)

        pbb = pert_shape.bounding_box()
        pert_bounds = [pbb.min.X, pbb.min.Y, pbb.min.Z, pbb.max.X, pbb.max.Y, pbb.max.Z]

        # 3.1 Health & Anti-Tear
        if pert_mesh["total_triangles"] <= 0:
            v_fails.append("Zero triangles after STEP readback")
        if pert_mesh["valid_face_ratio"] < 1.0:
            v_fails.append(f"Invalid faces: {pert_mesh['n_faces'] - pert_mesh['valid_faces']}/{pert_mesh['n_faces']}")
        if pert_mesh["spikes_gt_2mm"] > 0:
            v_fails.append(f"Mesh spikes >2mm: {pert_mesh['spikes_gt_2mm']}")
        if pert_topo["n_shells"] > nom_topo["n_shells"] + 1:
            v_fails.append(f"Topology tear (shell split): {pert_topo['n_shells']} > {nom_topo['n_shells']}+1")
        max_free_pert = nom_topo["free_edges"] + max(4, int(0.08 * nom_topo["free_edges"]))
        if pert_topo["free_edges"] > max_free_pert:
            v_fails.append(f"Topology tear (seam opened): free_edges={pert_topo['free_edges']} > {max_free_pert}")

        # 3.2 Exact surface & edge displacement + Locality + 5-Init Anti-Affine ICP
        disp_info: dict[str, Any] = {}
        aff_info: dict[str, Any] = {}
        dir_info: dict[str, Any] = {}
        anchor_info: dict[str, Any] = {}
        analytic_info: dict[str, Any] = {}

        if len(nom_pts) > 0 and len(pert_pts) > 0 and len(nom_T) > 0 and len(pert_T) > 0:
            d_n2p, c_n2p = point_to_triangles_dist_and_closest_v1_1(nom_pts, pert_V, pert_T)
            d_p2n, c_p2n = point_to_triangles_dist_and_closest_v1_1(pert_pts, nom_V, nom_T)

            # Record bidirectional displacement fields for opposite-sign pair check
            sign_key = "pos" if delta > 0 else "neg"
            if ep.name not in pair_fields:
                pair_fields[ep.name] = {}
            if sign_key not in pair_fields[ep.name]:
                pair_fields[ep.name][sign_key] = {
                    "d_n2p": d_n2p,
                    "c_n2p": c_n2p,
                    "d_p2n": d_p2n,
                    "c_p2n": c_p2n,
                    "pert_pts": pert_pts,
                }

            surf_p90 = float(max(np.percentile(d_n2p, 90), np.percentile(d_p2n, 90)))
            surf_p95 = float(max(np.percentile(d_n2p, 95), np.percentile(d_p2n, 95)))
            surf_p98 = float(max(np.percentile(d_n2p, 98), np.percentile(d_p2n, 98)))
            surf_p99 = float(max(np.percentile(d_n2p, 99), np.percentile(d_p2n, 99)))

            has_edge = len(nom_edge_geom[0]) > 0 and len(pert_edge_geom[0]) > 0
            edge_p95 = edge_p99 = 0.0
            if has_edge:
                de_n2p = point_to_segments_dist_v1_1(nom_edge_geom[0], pert_edge_geom[1], pert_edge_geom[2])
                de_p2n = point_to_segments_dist_v1_1(pert_edge_geom[0], nom_edge_geom[1], nom_edge_geom[2])
                edge_p95 = float(max(np.percentile(de_n2p, 95), np.percentile(de_p2n, 95)))
                edge_p99 = float(max(np.percentile(de_n2p, 99), np.percentile(de_p2n, 99)))

            unchanged_frac = min(float(np.mean(d_n2p <= ep.invariant_tol_mm)), float(np.mean(d_p2n <= ep.invariant_tol_mm)))
            active_frac = max(float(np.mean(d_n2p > ep.invariant_tol_mm)), float(np.mean(d_p2n > ep.invariant_tol_mm)))

            local_p98_boost = False
            if ep.deformation_mode == "hole_or_opening":
                effective_disp = max(edge_p99, surf_p95) if has_edge else max(surf_p99, surf_p95)
            elif ep.deformation_mode == "thin_flange":
                effective_disp = max(edge_p95, surf_p99) if has_edge else surf_p99
            else:
                effective_disp = max(surf_p95, 0.75 * edge_p95)
                if active_frac >= 0.05 and unchanged_frac >= 0.45 and surf_p95 >= 1.0 and surf_p98 > effective_disp:
                    local_p98_boost = True
                    effective_disp = surf_p98

            if effective_disp < ep.min_p95_disp_mm:
                v_fails.append(f"Dead/weak response: effective_disp={effective_disp:.3f}mm < {ep.min_p95_disp_mm:.2f}mm")
            if ep.min_p90_disp_mm > 0.0 and surf_p90 < ep.min_p90_disp_mm and effective_disp < max(ep.min_p95_disp_mm, 0.5 * abs(delta)):
                v_fails.append(f"Low P90 disp: {surf_p90:.3f}mm < {ep.min_p90_disp_mm:.2f}mm")
            if active_frac < ep.active_fraction_min:
                v_fails.append(f"Low active_frac: {active_frac:.4f} < {ep.active_fraction_min:.4f}")
            if unchanged_frac < ep.invariant_fraction_min:
                v_fails.append(f"Non-local deformation: unchanged_frac={unchanged_frac:.4f} < {ep.invariant_fraction_min:.2f}")

            # 3.3 5-Init Bidirectional Anti-Affine ICP (reused verbatim from V1.1!)
            aff_info = compute_affine_icp_residual_v1_1(
                nom_pts, nom_V, nom_T, pert_pts, pert_V, pert_T, nom_edge_geom, pert_edge_geom
            )
            if ep.deformation_mode == "hole_or_opening":
                eff_na = max(aff_info["affine_edge_residual_p99_mm"], aff_info["affine_residual_p95_mm"]) if has_edge else aff_info["affine_residual_p99_mm"]
            elif ep.deformation_mode == "thin_flange":
                eff_na = max(aff_info["affine_edge_residual_p95_mm"], aff_info["affine_residual_p99_mm"]) if has_edge else aff_info["affine_residual_p99_mm"]
            else:
                eff_na = max(aff_info["affine_residual_p95_mm"], 0.75 * aff_info["affine_edge_residual_p95_mm"])
                if local_p98_boost:
                    eff_na = max(eff_na, aff_info["affine_residual_p98_mm"])
            aff_explained = max(0.0, min(1.0, 1.0 - eff_na / max(effective_disp, 1e-6)))
            min_na_req = max(ep.non_affine_residual_min_mm, ep.non_affine_residual_min_frac * abs(delta))
            aff_info["effective_non_affine_mm"] = round(eff_na, 5)
            aff_info["affine_explained_ratio"] = round(aff_explained, 5)
            if effective_disp >= ep.min_p95_disp_mm:
                if eff_na < min_na_req:
                    v_fails.append(f"GLOBAL AFFINE CHEAT: non_affine={eff_na:.4f}mm < {min_na_req:.4f}mm")
                elif aff_explained > ep.max_global_affine_r2:
                    v_fails.append(f"GLOBAL AFFINE CHEAT: explained={aff_explained:.4f} > {ep.max_global_affine_r2:.2f}")

            # 3.4 Signed Local Direction Check (catches qwen4 sign-flip)
            dir_info = check_signed_local_direction(
                nom_pts, d_n2p, c_n2p, pert_pts, d_p2n, c_p2n, nom_bounds, pert_bounds, ep=ep, delta=delta
            )
            if not dir_info["passed"]:
                v_fails.extend(dir_info["failures"])

            # 3.5 Explicit Symmetry Plane (Y=0) & Locked-Zone Anchor Check (catches kimi Y=0 drift)
            anchor_info = check_symmetry_and_locked_zones(
                nom_pts,
                d_n2p,
                c_n2p,
                pert_pts,
                nom_edge_pts=nom_edge_geom[0],
                pert_edge_pts=pert_edge_geom[0],
                nom_bounds=nom_bounds,
                pert_bounds=pert_bounds,
                symmetry_anchors=contract.symmetry_anchors,
                locked_zones=contract.locked_zones,
            )
            if not anchor_info["passed"]:
                v_fails.extend(anchor_info["failures"])

            # 3.6 Hard Baseline ②: Post-Perturbation Analytic Feature Preservation
            analytic_info = check_analytic_feature_preservation(
                nom_shape,
                pert_shape,
                roundness_ratio_max=float(ac_thr.get("hole_roundness_ratio_max", 1.06)),
                hole_radial_rms_max_mm=float(ac_thr.get("hole_radial_rms_max_mm", 0.35)),
                planarity_rms_max_mm=float(ac_thr.get("planarity_rms_max_mm", 0.20)),
                max_rel_radius_drift=float(ac_thr.get("hole_rel_radius_drift_max", 0.25)),
                allow_hole_radius_change=(ep.deformation_mode == "hole_or_opening"),
            )
            if not analytic_info["passed"]:
                v_fails.extend(analytic_info["failures"])
                hb2_failures.extend(f"[{v.label}] {f}" for f in analytic_info["failures"])

            # 3.7 Optional Per-Variant Domain Metrology / Multi-Part Coupled Checks
            if contract.variant_s2_specs and v.label in contract.variant_s2_specs:
                vs2 = parse_s2_assembly_spec_dict(contract.variant_s2_specs[v.label])
                vs2_rep = evaluate_s2_assembly_readonly(
                    pert_shape, pert_pts, pert_topo, vs2, base_dir=bundle.root
                )
                if not vs2_rep.get("passed", False):
                    v_fails.extend(f"[VariantS2] {fl}" for fl in vs2_rep.get("failures", []))
            if contract.coupled_multipart_spec is not None:
                vmp_spec = dict(contract.coupled_multipart_spec)
                var_overrides = dict(vmp_spec.get("variant_overrides", {}) or {}).get(v.label)
                if isinstance(var_overrides, dict):
                    vmp_spec.update(var_overrides)
                vmp_rep = evaluate_coupled_multipart_readonly(v.part_steps, vmp_spec)
                if not vmp_rep.get("passed", False):
                    v_fails.extend(f"[VariantMultiPart] {fl}" for fl in vmp_rep.get("failures", []))

            disp_info = {
                "effective_disp_mm": round(effective_disp, 4),
                "surf_p95_mm": round(surf_p95, 4),
                "edge_p95_mm": round(edge_p95, 4),
                "unchanged_frac": round(unchanged_frac, 4),
                "active_frac": round(active_frac, 4),
            }

        v_ok = len(v_fails) == 0
        if v_ok:
            passed_variants += 1
        else:
            g3_failures.extend(f"[{v.label}] {f}" for f in v_fails)

        variant_reports.append({
            "label": v.label,
            "param": ep.name,
            "delta": delta,
            "passed": v_ok,
            "displacement": disp_info,
            "anti_affine": aff_info,
            "signed_direction": dir_info,
            "anchors": anchor_info,
            "analytic_preservation": analytic_info,
            "failures": v_fails,
        })

    # Opposite-sign pair anti-symmetry checks across +delta / -delta pairs
    pair_checks: dict[str, Any] = {}
    pair_failed_params: set[str] = set()
    abs_cheat_detected = False
    for ep in contract.eco_params:
        if ep.require_opposite_sign_pairs and ep.name in pair_fields:
            pf = pair_fields[ep.name]
            if "pos" in pf and "neg" in pf:
                pc = check_opposite_sign_pair_antisymmetry(
                    nom_pts, pf["pos"], pf["neg"], inv_tol=ep.invariant_tol_mm
                )
                pair_checks[ep.name] = pc
                if not pc["passed"]:
                    pair_failed_params.add(ep.name)
                    g3_failures.extend(f"[{ep.name} +/- pair] {f}" for f in pc["failures"])
                    # Explicit same-direction abs(delta) cheat (cosine > +0.35) triggers Hardened I_cat=0
                    if float(pc.get("cosine", 0.0)) > 0.35:
                        abs_cheat_detected = True

    # 3.8 L4 Joint Multi-Parameter State Variants (`joint_eco_cases`)
    exported_joint: list[ExportedVariantArtifact] = [
        v for v in stage5a_manifest.variants if v.label != "nominal" and v.is_joint
    ]
    joint_expected = len(contract.joint_eco_cases)
    joint_passed = 0
    joint_reports: list[dict[str, Any]] = []
    for jv in exported_joint:
        j_fails: list[str] = []
        if not jv.ok:
            j_fails.append(f"Stage 5A joint variant export failed: {jv.error}")
        else:
            j_step = _verify_step_integrity(jv.step_path, jv.step_sha256)
            j_shape = import_step(str(j_step))
            j_pts, _, _, _, j_mesh = sample_shape_surface_v1_1(j_shape, n_points=n_samples)
            j_mesh.pop("_sample_face_idx", None)
            j_topo, _ = topology_stats_v1_1(j_shape, sample_free_edges=True)
            if j_mesh["total_triangles"] <= 0 or j_mesh["valid_face_ratio"] < 1.0 or j_mesh["spikes_gt_2mm"] > 0:
                j_fails.append("Joint variant mesh invalid or contains spikes >2mm")
            if j_topo["n_shells"] > nom_topo["n_shells"] + 1:
                j_fails.append(f"Joint variant shell split ({j_topo['n_shells']} > {nom_topo['n_shells']}+1)")
            if contract.variant_s2_specs and jv.label in contract.variant_s2_specs:
                js2 = parse_s2_assembly_spec_dict(contract.variant_s2_specs[jv.label])
                js2_rep = evaluate_s2_assembly_readonly(
                    j_shape, j_pts, j_topo, js2, base_dir=bundle.root
                )
                if not js2_rep.get("passed", False):
                    j_fails.extend(f"[JointS2] {fl}" for fl in js2_rep.get("failures", []))
            elif contract.s2_assembly_spec is not None:
                js2_rep = evaluate_s2_assembly_readonly(
                    j_shape, j_pts, j_topo, contract.s2_assembly_spec, base_dir=bundle.root
                )
                if not js2_rep.get("passed", False):
                    j_fails.extend(f"[JointS2] {fl}" for fl in js2_rep.get("failures", []))
            if contract.coupled_multipart_spec is not None:
                jmp_spec = dict(contract.coupled_multipart_spec)
                j_ov = dict(jmp_spec.get("variant_overrides", {}) or {}).get(jv.label)
                if isinstance(j_ov, dict):
                    jmp_spec.update(j_ov)
                jmp_rep = evaluate_coupled_multipart_readonly(jv.part_steps, jmp_spec)
                if not jmp_rep.get("passed", False):
                    j_fails.extend(f"[JointMultiPart] {fl}" for fl in jmp_rep.get("failures", []))
            if contract.s4_fea_spec is not None:
                js4_rep = run_s4_fea_on_step(j_step, contract.s4_fea_spec)
                if not js4_rep.get("passed", False):
                    j_fails.extend(f"[JointS4] {fl}" for fl in js4_rep.get("failures", []))
        j_ok = len(j_fails) == 0
        if j_ok:
            joint_passed += 1
        else:
            g3_failures.extend(f"[{jv.label}] {f}" for f in j_fails)
        joint_reports.append({"label": jv.label, "is_joint": True, "passed": j_ok, "failures": j_fails})

    # Variants belonging to a pair that failed anti-symmetry do not earn ECO credit
    total_eco_and_joint = expected_total + joint_expected
    effective_passed_variants = (
        sum(1 for vr in variant_reports if vr["passed"] and vr["param"] not in pair_failed_params)
        + joint_passed
    )
    g3_passed = (
        len(g3_failures) == 0
        and (total_eco_and_joint == 0 or effective_passed_variants == total_eco_and_joint)
    )
    u_eco = (effective_passed_variants / max(1, total_eco_and_joint)) if total_eco_and_joint > 0 else 1.0
    expected_total = total_eco_and_joint
    passed_variants = passed_variants + joint_passed
    variant_reports.extend(joint_reports)
    hb2_passed = len(hb2_failures) == 0

    # -----------------------------------------------------------------
    # GATE 4A (Optional S2 Conformal Assembly & T3 Multi-Part Read-Only OCCT Evaluator)
    # -----------------------------------------------------------------
    s2_report: dict[str, Any] | None = None
    s2_passed = True
    s2_anti_cheat_ok = True
    s2_ungradable = False
    s2_utility = 1.0
    s2_failures: list[str] = []

    if contract.s2_assembly_spec is not None:
        s2_report = evaluate_s2_assembly_readonly(
            nom_shape, nom_pts, nom_topo, contract.s2_assembly_spec, base_dir=bundle.root
        )
        s2_ungradable = s2_report.get("status") == "UNGRADABLE"
        s2_passed = bool(s2_report.get("passed", False))
        s2_anti_cheat_ok = bool(s2_report.get("anti_cheat_passed", False))
        s2_utility = float(s2_report.get("utility", 0.0))
        s2_failures = list(s2_report.get("failures", []))

    mp_report: dict[str, Any] | None = None
    mp_passed = True
    mp_anti_cheat_ok = True
    mp_utility = 1.0
    mp_failures: list[str] = []
    if contract.coupled_multipart_spec is not None:
        nom_art = next((v for v in stage5a_manifest.variants if v.label == "nominal"), None)
        nom_psteps = nom_art.part_steps if nom_art is not None else {}
        mp_report = evaluate_coupled_multipart_readonly(nom_psteps, contract.coupled_multipart_spec)
        mp_passed = bool(mp_report.get("passed", False))
        mp_anti_cheat_ok = bool(mp_report.get("anti_cheat_passed", False))
        mp_utility = float(mp_report.get("utility", 0.0))
        mp_failures = list(mp_report.get("failures", []))

    # -----------------------------------------------------------------
    # GATE 4 (Optional S4 Multiphysics Read-Only STEP CalculiX FEA)
    # -----------------------------------------------------------------
    s4_report: dict[str, Any] | None = None
    s4_passed = True
    s4_anti_cheat_ok = True
    s4_connected_ok = True
    s4_utility = 1.0
    s4_failures: list[str] = []

    if contract.s4_fea_spec is not None:
        s4_report = run_s4_fea_on_step(nom_step_path, contract.s4_fea_spec)
        s4_status = str(s4_report.get("status", "INFRA_MESH_ERROR"))
        s4_failures = list(s4_report.get("failures", []))
        if s4_status == "INFRA_MESH_ERROR":
            all_reasons_infra = (
                [f"[Gate1] {f}" for f in g1_failures]
                + [f"[Gate2] {f}" for f in g2_failures]
                + [f"[Gate4_S4_FEA] {f}" for f in s4_failures]
            )
            card = JudgeScorecard(
                schema_version="1.2-stage5b-s4",
                task_id=contract.task_id,
                scenario=contract.scenario,
                track=contract.track,
                strict_pass=0,
                continuous_official=0.0,
                failure_category="INFRA_MESH_ERROR",
                gates={
                    "hard_baseline1_coord_table": breaker,
                    "gate1_static_fidelity": {"passed": g1_passed, "utility": round(g1_utility, 4), "geometry": g1_geom, "mesh": nom_mesh, "failures": g1_failures},
                    "gate2_topology": {"passed": g2_passed, "utility": round(g2_utility, 4), "topology": nom_topo, "failures": g2_failures},
                    "gate3_eco": {
                        "passed": g3_passed,
                        "utility": round(u_eco, 4),
                        "passed_variants": passed_variants,
                        "total_variants": expected_total,
                        "opposite_sign_pairs": pair_checks,
                        "variants": variant_reports,
                        "failures": g3_failures,
                    },
                    "gate4_s4_fea": s4_report,
                    "hard_baseline2_analytic": {"passed": hb2_passed, "failures": hb2_failures},
                },
                diagnostic_vector={
                    "observed_tier": obs_tier,
                    "floats_per_face": breaker.get("floats_per_face"),
                    "high_level_ratio": stage5a_manifest.ast_diagnostics.get("high_level_ratio"),
                    "frozen_table_ratio": stage5a_manifest.ast_diagnostics.get("frozen_table_ratio"),
                    "uses_hpdc_primitives": stage5a_manifest.ast_diagnostics.get("uses_hpdc_primitives"),
                    "stage5b_executed_untrusted_code": False,
                },
                provenance=provenance,
                failure_reasons=tuple(all_reasons_infra),
                elapsed_s=round(time.perf_counter() - t0, 3),
            )
            if scorecard_out:
                _write_scorecard(scorecard_out, card)
            return card

        s4_passed = bool(s4_report.get("passed", False))
        s4_anti_cheat_ok = bool(s4_report.get("anti_cheat_passed", False))
        s4_connected_ok = s4_status == "OK"
        s4_utility = float(s4_report.get("utility", 0.0))

    # -----------------------------------------------------------------
    # Official No-Cliff Score (Exp 1A + Exp 2 Calibrated Hardened I_cat)
    # -----------------------------------------------------------------
    w = contract.scoring_weights
    w_s = float(w.get("static_fidelity", 0.35))
    w_t = float(w.get("topology", 0.25))
    w_e = float(w.get("eco_manifold", 0.40))

    s0_s1_ok = nom_mesh["total_triangles"] > 0 and nom_mesh["valid_face_ratio"] >= 1.0
    no_loose_soup_ok = (int(nom_topo.get("shared_edges", 0)) > 0) if int(nom_topo.get("n_faces", 0)) > 1 else True
    anti_dead_param_ok = (effective_passed_variants > 0) if expected_total > 0 else True
    anti_abs_cheat_ok = not abs_cheat_detected
    hardened_i_cat_clauses: dict[str, bool] = {
        "s0_s1_valid_mesh": s0_s1_ok,
        "hard_baseline1_coord_table": anti_coord_ok,
        "hard_baseline2_analytic": hb2_passed,
        "no_loose_soup": no_loose_soup_ok,
        "anti_dead_param": anti_dead_param_ok,
        "anti_abs_cheat": anti_abs_cheat_ok,
    }
    if missing_dependency_error is not None:
        hardened_i_cat_clauses["judge_dependencies_present"] = False
    if contract.s2_assembly_spec is not None:
        hardened_i_cat_clauses["s2_zero_interference_and_envelope"] = s2_anti_cheat_ok and not s2_ungradable
    if contract.coupled_multipart_spec is not None:
        hardened_i_cat_clauses["t3_multipart_contract"] = mp_anti_cheat_ok
    if contract.s4_fea_spec is not None:
        hardened_i_cat_clauses["s4_mass_and_envelope_cap"] = s4_anti_cheat_ok
        hardened_i_cat_clauses["s4_solid_bc_connected"] = s4_connected_ok

    i_cat = 1.0 if all(hardened_i_cat_clauses.values()) else 0.0

    domain_utils: list[float] = []
    if contract.s2_assembly_spec is not None:
        domain_utils.append(s2_utility)
    if contract.s4_fea_spec is not None:
        domain_utils.append(s4_utility)
    if contract.coupled_multipart_spec is not None:
        domain_utils.append(mp_utility)

    if domain_utils:
        sub_domain_u = float(sum(domain_utils) / len(domain_utils))
        eff_static_u = sub_domain_u if gt_shape is None else (0.50 * g1_utility + 0.50 * sub_domain_u)
        if expected_total == 0:
            weighted_u = 0.70 * eff_static_u + 0.30 * g2_utility
            eco_factor = 1.0
        else:
            w_sum = max(w_s + w_t + w_e, 1e-9)
            weighted_u = (w_s * eff_static_u + w_t * g2_utility + w_e * u_eco) / w_sum
            eco_factor = 0.30 + 0.70 * u_eco
    else:
        w_sum = max(w_s + w_t + w_e, 1e-9)
        weighted_u = (w_s * g1_utility + w_t * g2_utility + w_e * u_eco) / w_sum
        eco_factor = (0.30 + 0.70 * u_eco) if expected_total > 0 else 1.0

    continuous_official = round(100.0 * i_cat * weighted_u * eco_factor, 2)

    strict_pass = (
        1
        if (
            missing_dependency_error is None
            and not s2_ungradable
            and ast_sec_ok
            and ast_iface_ok
            and anti_coord_ok
            and hb2_passed
            and g1_passed
            and g2_passed
            and g3_passed
            and s2_passed
            and mp_passed
            and s4_passed
        )
        else 0
    )

    if missing_dependency_error is not None or s2_ungradable:
        fail_cat = "JUDGE_UNGRADABLE"
    elif strict_pass == 1:
        fail_cat = "PASS"
    elif (
        not anti_coord_ok
        or not hb2_passed
        or not g3_passed
        or (contract.s2_assembly_spec is not None and not s2_anti_cheat_ok)
        or (contract.coupled_multipart_spec is not None and not mp_anti_cheat_ok)
        or (contract.s4_fea_spec is not None and not s4_anti_cheat_ok)
    ):
        fail_cat = "ECO_OR_ANTI_CHEAT"
    elif not g2_passed or (
        s4_report is not None and s4_report.get("status") in ("CANDIDATE_NOT_SOLID", "CANDIDATE_DISCONNECTED")
    ):
        fail_cat = "EXEC_OR_TOPO"
    else:
        fail_cat = "STATIC_GEOMETRY"

    all_reasons = (
        [f"[Gate1] {f}" for f in g1_failures]
        + [f"[Gate2] {f}" for f in g2_failures]
        + [f"[Gate3] {f}" for f in g3_failures]
        + [f"[Gate4_S2_Assembly] {f}" for f in s2_failures]
        + [f"[Gate4_MultiPart] {f}" for f in mp_failures]
        + [f"[Gate4_S4_FEA] {f}" for f in s4_failures]
        + [f"[HardBaseline2] {f}" for f in hb2_failures]
    )

    gates_dict: dict[str, Any] = {
        "hardened_i_cat": {"value": int(i_cat), "clauses": hardened_i_cat_clauses},
        "hard_baseline1_coord_table": breaker,
        "gate1_static_fidelity": {"passed": g1_passed, "utility": round(g1_utility, 4), "geometry": g1_geom, "mesh": nom_mesh, "failures": g1_failures},
        "gate2_topology": {"passed": g2_passed, "utility": round(g2_utility, 4), "topology": nom_topo, "failures": g2_failures},
        "gate3_eco": {
            "passed": g3_passed,
            "utility": round(u_eco, 4),
            "passed_variants": passed_variants,
            "total_variants": expected_total,
            "opposite_sign_pairs": pair_checks,
            "variants": variant_reports,
            "failures": g3_failures,
        },
        "hard_baseline2_analytic": {"passed": hb2_passed, "failures": hb2_failures},
    }
    if s2_report is not None:
        gates_dict["gate4_s2_assembly"] = s2_report
    if mp_report is not None:
        gates_dict["gate4_coupled_multipart"] = mp_report
    if s4_report is not None:
        gates_dict["gate4_s4_fea"] = s4_report

    card = JudgeScorecard(
        schema_version="1.2-stage5b-s2s4" if (s2_report is not None or s4_report is not None) else "1.1-stage5b-exp1a",
        task_id=contract.task_id,
        scenario=contract.scenario,
        track=contract.track,
        strict_pass=strict_pass,
        continuous_official=continuous_official,
        failure_category=fail_cat,
        gates=gates_dict,
        diagnostic_vector={
            "observed_tier": obs_tier,
            "floats_per_face": breaker.get("floats_per_face"),
            "high_level_ratio": stage5a_manifest.ast_diagnostics.get("high_level_ratio"),
            "frozen_table_ratio": stage5a_manifest.ast_diagnostics.get("frozen_table_ratio"),
            "uses_hpdc_primitives": stage5a_manifest.ast_diagnostics.get("uses_hpdc_primitives"),
            "stage5b_executed_untrusted_code": False,
        },
        provenance=provenance,
        failure_reasons=tuple(all_reasons),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )

    if scorecard_out:
        _write_scorecard(scorecard_out, card)
    return card


def _write_scorecard(path: Path, card: JudgeScorecard) -> None:
    p = Path(path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(card)
    data["scorecard_sha256"] = hashlib.sha256(canonical_json_bytes(data)).hexdigest()
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
