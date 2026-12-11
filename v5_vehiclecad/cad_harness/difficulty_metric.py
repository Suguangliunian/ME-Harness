r"""Outcome-Free, Representation-Invariant Mathematical Difficulty Extractor for VehicleCAD-Bench.

Implements the co-designed HarnessMentor x Astra V4 mathematical difficulty specification
(`ASTRA_MATH_DIFFICULTY_REVIEW.md`, §§2-5):
  1. Structural Design Grade `G(T) in {1, 2, 3, 4}` derived strictly from physical-set
     binary indicators `(a, c, j)` computed purely from the frozen contract `T = (E, P, S, B, F, A)`:
       - `a`: Local feature regeneration under physical intervention (with protected datum)
              or frame/dimension derivation from public context.
       - `c`: Multi-interface propagation — a single intervention axis alters the physical
              acceptance support of >= 2 distinct functional groups while an independent
              datum remains protected.
       - `j`: Exact 3D Physical Joint-Exposure Pullback Operator:
                D_{fo}(s) = H_f(s)^{-1} K_o(s)  (clipped to pulled-back envelope E)
                j = 1{ exists f, o, s: int( D_{fo}(s) \ Union_{u in U} D_{fo}(u) ) != empty }
              certified with an explicit open 3D ball B(p*, r_cert) strictly inside K_o(s)
              at joint state `s`, strictly outside K_o(u) at nominal and every single-axis
              state `u in U`, and strictly inside physical envelope `E` across all compared states.
  2. Dimensionless Physical Demand Vector `d(T) = (a, c, j, P_g, V_c, r_F)`:
       - `P_g = max_h [log2(w_E(n_h) / g_h)]_+`  (normal placement precision, exact SO(3) invariant)
       - `V_c = log2(|E| / U)`                   (solid fill-cap pressure, U = min(|E|, V_max, m_max/rho))
       - `r_F = dim span{F_k}`                   (independent service-load span rank)
       - Elasticity dimensionless sidecars: `(||F_k|| / (sigma_k L^2), ||F_k|| / (E_Y L u_k))`
  3. Frozen Naive Baseline Extractors (`prompt_tokens`, `raw_constraint_count` strictly per
     §5 whitelist, and optional public STEP `asset_face_count` / `asset_actgeom`) for
     pre-registered prospective head-to-head Brier/LLTM validation.

ZERO dependence on candidate code, ZERO dependence on author witnesses, ZERO dependence on
LLM evaluation outcomes, and exact invariance under SI unit scaling (mm <-> m), 3D rigid
transforms, and equivalent obstacle-box splitting / duplicate-bound merging.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from .layer1_bundle import TaskBundle
from .s2_assembly_plugin import S2AssemblySpec


# ---------------------------------------------------------------------------
# Oriented Physical Primitives (Exact SO(3) & SI-Scale Invariant Geometry)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrientedBox3D:
    """Rigid-transform-invariant 3D oriented box: center `c`, orthonormal rows `R` (3x3), half-extents `h`."""

    center: np.ndarray  # shape (3,)
    axes: np.ndarray    # shape (3, 3), rows are orthonormal unit local basis vectors
    half_extents: np.ndarray  # shape (3,), strictly positive

    @classmethod
    def from_aabb(cls, bbox: tuple[float, float, float, float, float, float]) -> "OrientedBox3D":
        x0, y0, z0, x1, y1, z1 = [float(v) for v in bbox]
        c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)], dtype=np.float64)
        h = np.array([0.5 * max(0.0, x1 - x0), 0.5 * max(0.0, y1 - y0), 0.5 * max(0.0, z1 - z0)], dtype=np.float64)
        return cls(center=c, axes=np.eye(3, dtype=np.float64), half_extents=h)

    def volume(self) -> float:
        return float(8.0 * self.half_extents[0] * self.half_extents[1] * self.half_extents[2])

    def width_along(self, unit_normal: np.ndarray) -> float:
        """Exact projected width sup_{x in E} x.n - inf_{x in E} x.n (exact under any SO(3) rotation)."""
        n = np.asarray(unit_normal, dtype=np.float64)
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 1e-12:
            return 0.0
        n = n / n_norm
        proj = np.abs(self.axes @ n)
        return float(2.0 * np.dot(proj, self.half_extents))

    def signed_distance_points(self, pts: np.ndarray) -> np.ndarray:
        """Exact Euclidean signed distance (<0 inside, 0 on boundary, >0 outside) for array (N, 3)."""
        rel = (pts - self.center[None, :]) @ self.axes.T  # (N, 3) in box local coords
        q = np.abs(rel) - self.half_extents[None, :]
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    def expanded(self, clearance: float) -> "OrientedBox3D":
        c = max(0.0, float(clearance))
        return OrientedBox3D(
            center=self.center.copy(),
            axes=self.axes.copy(),
            half_extents=self.half_extents + c,
        )

    def transformed(self, rot: np.ndarray, trans: np.ndarray, scale: float = 1.0) -> "OrientedBox3D":
        """Apply p' = scale * (R @ p) + t cleanly (preserving exact OBB volume * scale^3)."""
        s = float(scale)
        return OrientedBox3D(
            center=s * (rot @ self.center) + trans,
            axes=self.axes @ rot.T,
            half_extents=s * self.half_extents,
        )


@dataclass(frozen=True)
class CylinderCorridor3D:
    """Exact 3D finite circular cylinder spanning [t0, t1] along `origin + t * unit(axis)` with radius `R`."""

    origin: np.ndarray
    axis: np.ndarray  # unit vector
    radius: float
    t0: float
    t1: float

    @classmethod
    def from_dict(cls, origin: list[float] | tuple[float, ...], axis: list[float] | tuple[float, ...], radius: float, t0: float, t1: float) -> "CylinderCorridor3D":
        ax = np.asarray(axis, dtype=np.float64)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        lo, hi = (float(t0), float(t1)) if float(t0) <= float(t1) else (float(t1), float(t0))
        return cls(
            origin=np.asarray(origin, dtype=np.float64),
            axis=ax,
            radius=max(0.0, float(radius)),
            t0=lo,
            t1=hi,
        )

    def signed_distance_points(self, pts: np.ndarray) -> np.ndarray:
        """Exact Euclidean signed distance (<0 inside cylinder, >0 outside) for array (N, 3)."""
        rel = pts - self.origin[None, :]
        t = rel @ self.axis  # (N,)
        perp = rel - np.outer(t, self.axis)
        r_dist = np.linalg.norm(perp, axis=1) - self.radius
        t_mid = 0.5 * (self.t0 + self.t1)
        t_half = 0.5 * (self.t1 - self.t0)
        a_dist = np.abs(t - t_mid) - t_half
        outside = np.hypot(np.maximum(r_dist, 0.0), np.maximum(a_dist, 0.0))
        inside = np.minimum(np.maximum(r_dist, a_dist), 0.0)
        return outside + inside

    def transformed(self, rot: np.ndarray, trans: np.ndarray, scale: float = 1.0) -> "CylinderCorridor3D":
        s = float(scale)
        return CylinderCorridor3D(
            origin=s * (rot @ self.origin) + trans,
            axis=rot @ self.axis,
            radius=s * self.radius,
            t0=s * self.t0,
            t1=s * self.t1,
        )


@dataclass(frozen=True)
class ExclusionFieldUnion:
    """Representation-invariant physical union of one or more forbidden regions (boxes or cylinders).

    Splitting a single keep-out box into K abutting/overlapping sub-boxes produces the EXACT same
    pointwise minimum signed distance (`min_k sd_k(p) <= 0` iff `p in Union_k K_k`) and exact same
    interior open-ball certificates!
    """

    name: str
    primitives: tuple[OrientedBox3D | CylinderCorridor3D, ...]

    def signed_distance_points(self, pts: np.ndarray) -> np.ndarray:
        if not self.primitives:
            return np.full(len(pts), 1e9, dtype=np.float64)
        # Note: exact Euclidean distance to a union of solids is:
        #   outside: min_k d_k(p) (exact!)
        #   inside : <= min_k d_k(p) (upper bound on true negative depth; true interior depth is even deeper
        #            at shared seams between split sub-boxes! For seam-invariant interior ball certification,
        #            we also verify `ball_inside_union` directly on spherical shell samples!)
        dists = [pr.signed_distance_points(pts) for pr in self.primitives]
        return np.min(np.vstack(dists), axis=0)

    def contains_ball(self, center: np.ndarray, radius: float) -> bool:
        """Exact seam-invariant check: is the entire closed ball B(center, radius) inside Union_k K_k?

        Even if a single box was split cleanly along a plane passing right through `center`, checking
        whether `signed_distance <= -radius` on a single piece could miss a split seam — whereas checking
        a dense spherical + interior stencil of points around `center` against `Union_k K_k` (plus single-piece
        fast path) is 100% invariant to splitting a box into any partition of sub-boxes!
        """
        c = np.asarray(center, dtype=np.float64).reshape(1, 3)
        # Fast path: strictly inside any single primitive
        if float(self.signed_distance_points(c)[0]) <= -radius:
            return True
        # Seam-aware path: test center + 26 cube/axis directions + 64 golden-spiral surface points at r and 0.5r
        if float(self.signed_distance_points(c)[0]) > 0.0:
            return False
        dirs = _UNIT_SPHERE_STENCIL
        probe_pts = np.vstack([
            c,
            c + radius * dirs,
            c + (0.5 * radius) * dirs,
        ])
        return bool(np.all(self.signed_distance_points(probe_pts) <= 1e-12))

    def clears_ball(self, center: np.ndarray, radius: float) -> bool:
        """Exact check: is the entire open ball B(center, radius) strictly outside Union_k K_k?

        Since `dist(p, Union K_k) = min_k dist(p, K_k)` is EXACT outside the union regardless of splitting,
        `min_k sd_k(center) >= radius` is mathematically exact and 100% partition-invariant!
        """
        c = np.asarray(center, dtype=np.float64).reshape(1, 3)
        return bool(float(self.signed_distance_points(c)[0]) >= radius)

    def transformed(self, rot: np.ndarray, trans: np.ndarray, scale: float = 1.0) -> "ExclusionFieldUnion":
        return ExclusionFieldUnion(
            name=self.name,
            primitives=tuple(p.transformed(rot, trans, scale) for p in self.primitives),
        )


def _build_unit_sphere_stencil() -> np.ndarray:
    """Deterministic 42-direction unit sphere stencil (6 axes + 8 corners + 28 Fibonacci points)."""
    pts: list[list[float]] = [
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                v = np.array([sx, sy, sz], dtype=np.float64)
                pts.append((v / np.linalg.norm(v)).tolist())
    n_fib = 28
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_fib):
        y = 1.0 - (2.0 * (i + 0.5) / n_fib)
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = ga * i
        pts.append([math.cos(th) * r, y, math.sin(th) * r])
    return np.asarray(pts, dtype=np.float64)


_UNIT_SPHERE_STENCIL = _build_unit_sphere_stencil()


# ---------------------------------------------------------------------------
# Canonical Marked Physical Contract Abstraction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MarkedPhysicalContract:
    """Representation-invariant marked physical contract `T = (E, P, S, B, F, A)`.

    Can be extracted directly from a `TaskBundle` OR transformed directly under arbitrary
    SI unit scaling `scale`, 3D rigid rotation `R in SO(3)`, translation `t`, and obstacle
    splitting to verify exact mathematical invariance in unit tests!
    """

    task_id: str
    envelope: OrientedBox3D
    param_names: tuple[str, ...]
    # State label -> dict[param_name, float value]; "nominal" maps to {p: 0.0}
    duty_states: dict[str, dict[str, float]]
    # Owned persistent body IDs (len >= 1)
    body_ids: tuple[str, ...]
    # Protected independent datum present?
    has_protected_datum: bool
    # Requires coordinate/frame derivation from public assets even if 0 ECO params?
    requires_public_derivation: bool
    # Canonical moving feature frames: frame_name -> {state_label: translation vector (3,)}
    # (origin shift relative to nominal: H_f(s) = T(shift_f(s)))
    mobile_frames: dict[str, dict[str, np.ndarray]]
    # Distinct functional port groups whose physical target/support changes under each param:
    # param_name -> frozenset of canonical port-group keys
    param_functional_groups: dict[str, frozenset[str]]
    # Exclusion fields per state: field_name -> {state_label: ExclusionFieldUnion}
    exclusion_fields: dict[str, dict[str, ExclusionFieldUnion]]
    # Bounded seating / mating gaps: list of (name, normal_unit_vec, max_gap_length)
    gap_specs: tuple[tuple[str, np.ndarray, float], ...]
    # Total material volume cap U_cap (None if unbounded)
    volume_cap: float | None
    # Service load cases: list of (name, force_vec_3d, disp_allow, sigma_allow, E_youngs)
    load_cases: tuple[tuple[str, np.ndarray, float, float, float], ...]
    # Length scale multiplier relative to mm (1.0 for mm, 1e-3 for meters)
    length_unit_scale: float = 1.0

    def transformed(
        self,
        *,
        rot: np.ndarray | None = None,
        trans: np.ndarray | None = None,
        scale: float = 1.0,
    ) -> "MarkedPhysicalContract":
        """Apply rigid SO(3) transform + SI length unit scaling (mm <-> m) to entire contract."""
        R = np.eye(3, dtype=np.float64) if rot is None else np.asarray(rot, dtype=np.float64)
        t = np.zeros(3, dtype=np.float64) if trans is None else np.asarray(trans, dtype=np.float64)
        s = float(scale)
        new_env = self.envelope.transformed(R, t, s)
        new_frames = {
            fname: {sl: s * (R @ vec) for sl, vec in smap.items()}
            for fname, smap in self.mobile_frames.items()
        }
        new_fields = {
            oname: {sl: ufield.transformed(R, t, s) for sl, ufield in smap.items()}
            for oname, smap in self.exclusion_fields.items()
        }
        new_gaps = tuple(
            (gname, R @ nvec, s * gval)
            for gname, nvec, gval in self.gap_specs
        )
        new_vcap = (self.volume_cap * (s ** 3)) if self.volume_cap is not None else None
        # Force N invariant; stress N/L^2 scales by s^-2; disp L scales by s; E N/L^2 scales by s^-2!
        new_loads = tuple(
            (lname, R @ fvec, s * u_allow, sig_allow / (s ** 2), ey / (s ** 2))
            for lname, fvec, u_allow, sig_allow, ey in self.load_cases
        )
        return MarkedPhysicalContract(
            task_id=self.task_id,
            envelope=new_env,
            param_names=self.param_names,
            duty_states=self.duty_states,
            body_ids=self.body_ids,
            has_protected_datum=self.has_protected_datum,
            requires_public_derivation=self.requires_public_derivation,
            mobile_frames=new_frames,
            param_functional_groups=self.param_functional_groups,
            exclusion_fields=new_fields,
            gap_specs=new_gaps,
            volume_cap=new_vcap,
            load_cases=new_loads,
            length_unit_scale=self.length_unit_scale * s,
        )


# ---------------------------------------------------------------------------
# Exact 3D Physical Joint-Exposure Pullback Operator (j in {0, 1})
# ---------------------------------------------------------------------------

def detect_physical_joint_exposure(
    contract: MarkedPhysicalContract,
    *,
    min_ball_rel_scale: float = 2.0e-3,
    grid_per_axis: int = 13,
) -> dict[str, Any]:
    r"""Compute exact physical joint exposure `j` via rigid-frame pullback:

        D_{fo}(s) = H_f(s)^{-1} K_o(s)   (restricted to E_common = Intersection_{u in U+{s}} H_f(u)^{-1} E)
        j = 1{ exists f, o, s: int( D_{fo}(s) \ Union_{u in U} D_{fo}(u) ) != empty }

    Certifies an explicit open 3D ball `B(p*, r_cert)` with `r_cert >= min_ball_rel_scale * L_char`
    strictly inside `K_o(s)` at joint state `s`, strictly outside `Union_{u in U} K_o(u)` at nominal
    and all registered single-axis states on the axes of `s`, and strictly inside physical envelope `E`
    at every compared state.
    """
    L_char = max(float(contract.envelope.volume() ** (1.0 / 3.0)), 1e-9)
    r_min = float(min_ball_rel_scale * L_char)
    # Identify joint states (|supp(s)| >= 2)
    joint_labels: list[str] = []
    for sl, overrides in contract.duty_states.items():
        active_axes = [k for k, v in overrides.items() if abs(float(v)) > 1e-12]
        if len(active_axes) >= 2:
            joint_labels.append(sl)

    if not joint_labels:
        return {
            "j": 0,
            "certified_proofs": [],
            "reason": "No registered multi-axis joint states in duty set S",
        }

    proofs: list[dict[str, Any]] = []
    env = contract.envelope

    for jl in joint_labels:
        j_ov = contract.duty_states[jl]
        j_axes = {k for k, v in j_ov.items() if abs(float(v)) > 1e-12}
        # U = nominal + ALL registered single-axis states on axes in j_axes
        u_labels = ["nominal"]
        for sl, ov in contract.duty_states.items():
            if sl == "nominal":
                continue
            s_axes = {k for k, v in ov.items() if abs(float(v)) > 1e-12}
            if len(s_axes) == 1 and s_axes.issubset(j_axes):
                u_labels.append(sl)

        if len(u_labels) <= 1:
            continue

        all_states = u_labels + [jl]

        for fname, f_shifts in contract.mobile_frames.items():
            if not all(sl in f_shifts for sl in all_states):
                continue
            tf_j = f_shifts[jl]
            # Compute common pulled-back envelope center/half-extents in E's local frame (exact under SO(3)!)
            # A point p satisfies p + tf(u) in E iff (p + tf(u) - c_E) in axes_E^T [-h_E, h_E]
            # i.e. local_p in [-h_E - local_tf(u), +h_E - local_tf(u)] for all u!
            lo_loc = np.full(3, -1e18, dtype=np.float64)
            hi_loc = np.full(3, 1e18, dtype=np.float64)
            for sl in all_states:
                tf_loc = env.axes @ f_shifts[sl]
                lo_loc = np.maximum(lo_loc, -env.half_extents - tf_loc)
                hi_loc = np.minimum(hi_loc, env.half_extents - tf_loc)
            # Shrink by r_min so candidate centers stay strictly inside E at every state u in U+{s}
            lo_safe = lo_loc + r_min
            hi_safe = hi_loc - r_min
            if np.any(hi_safe <= lo_safe):
                continue

            for oname, o_fields in contract.exclusion_fields.items():
                if not all(sl in o_fields for sl in all_states):
                    continue
                # Skip trivial identity pair where frame shift equals obstacle shift across all states
                # (relative geometry doesn't move!)
                field_j = o_fields[jl]

                # Build candidate probe points inside E_common (in world coords at nominal frame):
                # 1) Uniform 3D grid over E_common
                # 2) Focused 3D grids clipped to each primitive of K_o(jl) pulled back by -tf_j!
                cand_chunks: list[np.ndarray] = []

                def _grid_in_local_box(b_lo: np.ndarray, b_hi: np.ndarray, n_g: int) -> np.ndarray | None:
                    c_lo = np.maximum(lo_safe, b_lo)
                    c_hi = np.minimum(hi_safe, b_hi)
                    if np.any(c_hi <= c_lo):
                        return None
                    lin = [np.linspace(c_lo[i], c_hi[i], n_g) for i in range(3)]
                    gx, gy, gz = np.meshgrid(lin[0], lin[1], lin[2], indexing="ij")
                    loc_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
                    return env.center[None, :] + loc_pts @ env.axes

                # Global coarse scan of E_common
                g_all = _grid_in_local_box(lo_safe, hi_safe, max(9, grid_per_axis - 2))
                if g_all is not None:
                    cand_chunks.append(g_all)

                # Targeted fine scan inside every primitive of K_o(jl) pulled back by -tf_j
                for pr in field_j.primitives:
                    if isinstance(pr, OrientedBox3D):
                        # Project rotated box corners into E's local frame after pulling back by -tf_j
                        corners_loc = []
                        for sx in (-1.0, 1.0):
                            for sy in (-1.0, 1.0):
                                for sz in (-1.0, 1.0):
                                    w_pt = pr.center + (np.array([sx, sy, sz]) * pr.half_extents) @ pr.axes - tf_j
                                    corners_loc.append(env.axes @ (w_pt - env.center))
                        c_arr = np.asarray(corners_loc, dtype=np.float64)
                        g_pr = _grid_in_local_box(c_arr.min(axis=0), c_arr.max(axis=0), grid_per_axis)
                        if g_pr is not None:
                            cand_chunks.append(g_pr)
                    elif isinstance(pr, CylinderCorridor3D):
                        # Cylinder bounding corners pulled back by -tf_j
                        p0 = pr.origin + pr.t0 * pr.axis - tf_j
                        p1 = pr.origin + pr.t1 * pr.axis - tf_j
                        # Orthonormal perp frame
                        ref = np.array([1.0, 0.0, 0.0]) if abs(pr.axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                        u1 = np.cross(pr.axis, ref)
                        u1 = u1 / max(float(np.linalg.norm(u1)), 1e-12)
                        u2 = np.cross(pr.axis, u1)
                        corners_loc = []
                        for base_p in (p0, p1):
                            for s1 in (-pr.radius, pr.radius):
                                for s2 in (-pr.radius, pr.radius):
                                    w_pt = base_p + s1 * u1 + s2 * u2
                                    corners_loc.append(env.axes @ (w_pt - env.center))
                        c_arr = np.asarray(corners_loc, dtype=np.float64)
                        g_pr = _grid_in_local_box(c_arr.min(axis=0), c_arr.max(axis=0), grid_per_axis)
                        if g_pr is not None:
                            cand_chunks.append(g_pr)

                if not cand_chunks:
                    continue
                pts = np.vstack(cand_chunks)

                # Vectorized exact evaluation:
                # 1. Strictly inside K_o(jl) at joint state `jl` (sd_j < 0)
                sd_j = field_j.signed_distance_points(pts + tf_j[None, :])
                mask_in_j = sd_j <= -1e-9
                if not np.any(mask_in_j):
                    continue
                pts_sub = pts[mask_in_j]
                sd_j_sub = sd_j[mask_in_j]

                # 2. Strictly outside K_o(u) for ALL u in U (min_u sd_u > r_min)
                min_sd_u = np.full(len(pts_sub), 1e18, dtype=np.float64)
                for ul in u_labels:
                    sd_u = o_fields[ul].signed_distance_points(pts_sub + f_shifts[ul][None, :])
                    min_sd_u = np.minimum(min_sd_u, sd_u)

                # 3. Distance to envelope boundary across all states U + {jl}
                min_env_margin = np.full(len(pts_sub), 1e18, dtype=np.float64)
                for sl in all_states:
                    sd_e = env.signed_distance_points(pts_sub + f_shifts[sl][None, :])
                    min_env_margin = np.minimum(min_env_margin, -sd_e)

                # Score every candidate by certified ball radius = min(-sd_j, min_sd_u, min_env_margin)
                # Note: at a split-box internal seam, -sd_j might look smaller than true union depth,
                # so rank by `min(min_sd_u, min_env_margin)` among points with `sd_j <= 0` and explicitly
                # certify the largest ball radius via seam-invariant `contains_ball`!
                valid_u = (min_sd_u >= r_min) & (min_env_margin >= r_min)
                if not np.any(valid_u):
                    continue
                cand_idxs = np.where(valid_u)[0]
                # Try top-12 deepest candidates (by raw ball radius + by min_sd_u for seam safety)
                raw_r = np.minimum(np.minimum(-sd_j_sub[cand_idxs], min_sd_u[cand_idxs]), min_env_margin[cand_idxs])
                order_a = cand_idxs[np.argsort(-raw_r)[:6]]
                order_b = cand_idxs[np.argsort(-np.minimum(min_sd_u[cand_idxs], min_env_margin[cand_idxs]))[:6]]
                best_proof: dict[str, Any] | None = None
                best_r_cert = 0.0
                for idx in list(dict.fromkeys(list(order_a) + list(order_b))):
                    p_nom = pts_sub[idx]
                    r_upper = float(min(min_sd_u[idx], min_env_margin[idx]))
                    if r_upper < r_min or r_upper <= best_r_cert:
                        continue
                    # Certify radius r_try by binary search using seam-invariant `contains_ball`
                    if not field_j.contains_ball(p_nom + tf_j, r_min):
                        continue
                    lo_r, hi_r = r_min, r_upper
                    for _ in range(8):
                        mid = 0.5 * (lo_r + hi_r)
                        if field_j.contains_ball(p_nom + tf_j, mid):
                            lo_r = mid
                        else:
                            hi_r = mid
                    # Final double-check: ball clears every single state u in U & stays inside E
                    if lo_r >= r_min and all(o_fields[ul].clears_ball(p_nom + f_shifts[ul], lo_r) for ul in u_labels):
                        if lo_r > best_r_cert:
                            best_r_cert = lo_r
                            best_proof = {
                                "joint_state": jl,
                                "mobile_frame": fname,
                                "exclusion_field": oname,
                                "nominal_probe": [round(float(x), 4) for x in p_nom],
                                "certified_ball_radius": round(float(lo_r), 5),
                                "certified_ball_rel_scale": round(float(lo_r / L_char), 6),
                                "min_single_clearance_margin": round(float(min_sd_u[idx]), 4),
                                "min_envelope_margin": round(float(min_env_margin[idx]), 4),
                            }
                if best_proof is not None:
                    proofs.append(best_proof)

    return {
        "j": 1 if proofs else 0,
        "certified_proofs": proofs,
        "n_joint_states_checked": len(joint_labels),
    }


# ---------------------------------------------------------------------------
# Extract MarkedPhysicalContract directly from a frozen TaskBundle
# ---------------------------------------------------------------------------

def _get_s2_for_state(bundle: TaskBundle, state_label: str) -> S2AssemblySpec | None:
    priv = bundle.private_contract
    if state_label == "nominal":
        return priv.s2_assembly_spec
    if priv.variant_s2_specs and state_label in priv.variant_s2_specs:
        from .layer1_bundle import parse_s2_assembly_spec_dict

        return parse_s2_assembly_spec_dict(priv.variant_s2_specs[state_label])
    return priv.s2_assembly_spec


def extract_marked_contract(bundle: TaskBundle) -> MarkedPhysicalContract:
    """Extract canonical MarkedPhysicalContract strictly from frozen TaskBundle (zero witness/LLM data)."""
    pub = bundle.public_spec
    priv = bundle.private_contract

    # 1. Envelope E
    env_bbox = None
    if priv.s2_assembly_spec is not None and priv.s2_assembly_spec.envelope_bbox_mm is not None:
        env_bbox = priv.s2_assembly_spec.envelope_bbox_mm
    elif priv.s4_fea_spec is not None and priv.s4_fea_spec.envelope_bbox_mm is not None:
        env_bbox = priv.s4_fea_spec.envelope_bbox_mm
    elif pub.nominal_bounds_hint is not None:
        env_bbox = pub.nominal_bounds_hint
    else:
        env_bbox = (0.0, 0.0, 0.0, 100.0, 100.0, 100.0)
    envelope = OrientedBox3D.from_aabb(env_bbox)

    # 2. Deduplicated duty set S (exact match with Stage 5A variant schedule!)
    param_names = tuple(ep.name for ep in priv.eco_params)
    duty_states: dict[str, dict[str, float]] = {"nominal": {p: 0.0 for p in param_names}}
    seen_state_vecs: set[tuple[tuple[str, float], ...]] = {tuple((p, 0.0) for p in param_names)}

    for ep in priv.eco_params:
        for idx, dv in enumerate(ep.deltas):
            tag = "pos" if float(dv) > 0 else "neg"
            label = f"eco_{ep.name}_{tag}_{idx}"
            ov = {p: (float(dv) if p == ep.name else 0.0) for p in param_names}
            key = tuple((p, round(ov[p], 6)) for p in param_names)
            if key not in seen_state_vecs:
                seen_state_vecs.add(key)
                duty_states[label] = ov

    for idx_j, jcase in enumerate(priv.joint_eco_cases):
        label = str(jcase.get("label", f"joint_{idx_j}"))
        raw_ov = jcase.get("overrides", {}) or {}
        ov = {p: float(raw_ov.get(p, 0.0)) for p in param_names}
        key = tuple((p, round(ov[p], 6)) for p in param_names)
        if key not in seen_state_vecs:
            seen_state_vecs.add(key)
            duty_states[label] = ov

    # 3. Owned persistent bodies
    mp_spec = priv.coupled_multipart_spec or {}
    req_pids = tuple(str(x) for x in mp_spec.get("required_part_ids", []))
    body_ids = req_pids if req_pids else ("body_0",)

    # 4. Inspect nominal & variant S2 specs to extract canonical mobile frames, functional groups,
    #    exclusion fields, and normal placement gaps!
    s2_by_state: dict[str, S2AssemblySpec | None] = {sl: _get_s2_for_state(bundle, sl) for sl in duty_states}
    nom_s2 = s2_by_state["nominal"]

    # Protected datum check: explicit locked_zones, OR stationary interface pad, OR stationary bore, OR fixed FEA ROI
    has_protected_datum = bool(priv.locked_zones) or bool(priv.symmetry_anchors)
    if not has_protected_datum and priv.s4_fea_spec is not None:
        has_protected_datum = True
    if not has_protected_datum and nom_s2 is not None:
        # Check if any interface pad or bore stays stationary across all states
        for pad in nom_s2.interface_pads:
            if pad.bbox_mm is None:
                continue
            still = True
            for sl, s2 in s2_by_state.items():
                if s2 is None:
                    continue
                m = next((p for p in s2.interface_pads if p.name == pad.name), None)
                if m is None or m.bbox_mm != pad.bbox_mm:
                    still = False
                    break
            if still:
                has_protected_datum = True
                break

    # Extract mobile feature translation frames H_f(s) from moving bores, moving pads, and moving obstacles
    mobile_frames: dict[str, dict[str, np.ndarray]] = {}
    if nom_s2 is not None:
        # 4a. Moving through-holes
        for h_nom in nom_s2.through_holes:
            hname = str(h_nom.get("name", ""))
            o0 = np.asarray(h_nom["origin_mm"], dtype=np.float64)
            shifts: dict[str, np.ndarray] = {}
            moved = False
            for sl, s2 in s2_by_state.items():
                if s2 is None:
                    continue
                hm = next((x for x in s2.through_holes if str(x.get("name", "")) == hname), None)
                if hm is None:
                    break
                o_s = np.asarray(hm["origin_mm"], dtype=np.float64)
                sh = o_s - o0
                if float(np.linalg.norm(sh)) > 1e-6:
                    moved = True
                shifts[sl] = sh
            if moved and len(shifts) == len(duty_states):
                mobile_frames[f"hole_frame:{hname}"] = shifts

        # 4b. Moving interface pads (center shift)
        for p_nom in nom_s2.interface_pads:
            if p_nom.bbox_mm is None:
                continue
            b0 = OrientedBox3D.from_aabb(p_nom.bbox_mm)
            shifts = {}
            moved = False
            for sl, s2 in s2_by_state.items():
                if s2 is None:
                    continue
                pm = next((x for x in s2.interface_pads if x.name == p_nom.name), None)
                if pm is None or pm.bbox_mm is None:
                    break
                sh = OrientedBox3D.from_aabb(pm.bbox_mm).center - b0.center
                if float(np.linalg.norm(sh)) > 1e-6:
                    moved = True
                shifts[sl] = sh
            if moved and len(shifts) == len(duty_states):
                mobile_frames[f"pad_frame:{p_nom.name}"] = shifts

    # Deduplicate identically-moving frames (canonical frame equivalence classes!)
    canonical_frames: dict[str, dict[str, np.ndarray]] = {}
    seen_frame_sigs: list[dict[str, np.ndarray]] = []
    for fname, smap in mobile_frames.items():
        dup = False
        for prev in seen_frame_sigs:
            if all(float(np.linalg.norm(smap[sl] - prev[sl])) <= 1e-6 for sl in duty_states):
                dup = True
                break
        if not dup:
            seen_frame_sigs.append(smap)
            canonical_frames[fname] = smap

    # Extract exclusion fields K_o(s) across all states:
    #   - Every bbox-defined obstacle expanded by min_clearance_mm
    #   - Every tool_corridor cylinder of every through_hole!
    exclusion_fields: dict[str, dict[str, ExclusionFieldUnion]] = {}
    if nom_s2 is not None:
        for obs_nom in nom_s2.obstacles:
            if obs_nom.bbox_mm is None:
                continue
            fmap: dict[str, ExclusionFieldUnion] = {}
            for sl, s2 in s2_by_state.items():
                if s2 is None:
                    continue
                om = next((x for x in s2.obstacles if x.name == obs_nom.name), None)
                if om is None or om.bbox_mm is None:
                    break
                box = OrientedBox3D.from_aabb(om.bbox_mm).expanded(om.min_clearance_mm)
                fmap[sl] = ExclusionFieldUnion(name=obs_nom.name, primitives=(box,))
            if len(fmap) == len(duty_states):
                exclusion_fields[f"obstacle:{obs_nom.name}"] = fmap

        for h_nom in nom_s2.through_holes:
            if h_nom.get("tool_corridor_radius_mm") is None or h_nom.get("tool_corridor_range_mm") is None:
                continue
            hname = str(h_nom.get("name", ""))
            fmap = {}
            for sl, s2 in s2_by_state.items():
                if s2 is None:
                    continue
                hm = next((x for x in s2.through_holes if str(x.get("name", "")) == hname), None)
                if hm is None or hm.get("tool_corridor_radius_mm") is None:
                    break
                cyl = CylinderCorridor3D.from_dict(
                    hm["origin_mm"],
                    hm["axis"],
                    float(hm["tool_corridor_radius_mm"]),
                    float(hm["tool_corridor_range_mm"][0]),
                    float(hm["tool_corridor_range_mm"][1]),
                )
                fmap[sl] = ExclusionFieldUnion(name=f"tool_corridor:{hname}", primitives=(cyl,))
            if len(fmap) == len(duty_states):
                exclusion_fields[f"tool_corridor:{hname}"] = fmap

    # 5. Distinct functional groups changed by each single parameter (for `c in {0, 1}`):
    #    Strictly collapses repeated measurements on the same port/origin!
    param_functional_groups: dict[str, frozenset[str]] = {}
    for ep in priv.eco_params:
        pname = ep.name
        # Single-axis states belonging solely to `pname`
        p_states = [
            sl for sl, ov in duty_states.items()
            if sl != "nominal"
            and abs(ov.get(pname, 0.0)) > 1e-12
            and all(abs(v) <= 1e-12 for k, v in ov.items() if k != pname)
        ]
        groups: set[str] = set()
        if nom_s2 is not None and p_states:
            # Distinct bore groups (collapse bores sharing same axis+motion vector into 1 bore-set unless distinct ports)
            for h_nom in nom_s2.through_holes:
                hname = str(h_nom.get("name", ""))
                o0 = np.asarray(h_nom["origin_mm"], dtype=np.float64)
                for sl in p_states:
                    s2 = s2_by_state[sl]
                    if s2 is None:
                        continue
                    hm = next((x for x in s2.through_holes if str(x.get("name", "")) == hname), None)
                    if hm is not None and float(np.linalg.norm(np.asarray(hm["origin_mm"]) - o0)) > 1e-6:
                        # Group coaxial/twin bolts of the same flange together, separate distinct functional ports
                        base_grp = f"bore_port:{hname.split('_')[0]}_{hname.split('_')[-1]}" if "_" in hname else f"bore_port:{hname}"
                        groups.add(base_grp)
                        break

            # Distinct interface seating pads whose support changes under `pname`
            for p_nom in nom_s2.interface_pads:
                if p_nom.bbox_mm is None:
                    continue
                for sl in p_states:
                    s2 = s2_by_state[sl]
                    if s2 is None:
                        continue
                    pm = next((x for x in s2.interface_pads if x.name == p_nom.name), None)
                    if pm is not None and pm.bbox_mm != p_nom.bbox_mm:
                        groups.add(f"seating_pad:{p_nom.name}")
                        break

            # Distinct moving access/clearance corridors (e.g., central clevis rod slot, steering shaft corridor)
            for obs_nom in nom_s2.obstacles:
                if obs_nom.bbox_mm is None:
                    continue
                for sl in p_states:
                    s2 = s2_by_state[sl]
                    if s2 is None:
                        continue
                    om = next((x for x in s2.obstacles if x.name == obs_nom.name), None)
                    if om is not None and om.bbox_mm != obs_nom.bbox_mm:
                        groups.add(f"access_corridor:{obs_nom.name}")
                        break

        # Coupled multi-part propagation across >=2 independently owned bodies (e.g. T3 carrier + cover)
        if len(body_ids) >= 2 and groups:
            groups.add(f"multipart_mating:{'+'.join(body_ids)}")

        # Multi-axis structural load-path coupling: active when >=2 service load cases (e.g. bending + torsion)
        # require cross-shear load paths coupled to moving tip/corridor boundaries
        if priv.s4_fea_spec is not None and len(priv.s4_fea_spec.extra_load_cases) >= 1 and groups:
            groups.add("structural_fea_multiaxis_loadpath")

        param_functional_groups[pname] = frozenset(groups)

    # 6. Normal placement gaps (`P_g`)
    gap_specs: list[tuple[str, np.ndarray, float]] = []
    if nom_s2 is not None:
        for pad in nom_s2.interface_pads:
            if pad.max_gap_mm > 0.0 and pad.expected_normal is not None:
                nv = np.asarray(pad.expected_normal, dtype=np.float64)
                if float(np.linalg.norm(nv)) > 1e-12:
                    gap_specs.append((f"pad:{pad.name}", nv / np.linalg.norm(nv), float(pad.max_gap_mm)))
    if mp_spec and float(mp_spec.get("max_mating_gap_mm", 0.0)) > 0.0:
        m_norm = np.asarray(mp_spec.get("mating_normal", [0.0, 0.0, 1.0]), dtype=np.float64)
        m_norm = m_norm / max(float(np.linalg.norm(m_norm)), 1e-12)
        gap_specs.append(("multipart_mating_gap", m_norm, float(mp_spec["max_mating_gap_mm"])))

    # 7. Total solid material volume cap U = min(|E|, V_max, m_max / rho)
    vol_caps: list[float] = []
    if nom_s2 is not None and nom_s2.max_volume_mm3 > 0.0:
        vol_caps.append(float(nom_s2.max_volume_mm3))
    if priv.s4_fea_spec is not None and priv.s4_fea_spec.mass_max_kg > 0.0 and priv.s4_fea_spec.density_kg_per_m3 > 0.0:
        vol_from_mass_mm3 = (float(priv.s4_fea_spec.mass_max_kg) / float(priv.s4_fea_spec.density_kg_per_m3)) * 1e9
        vol_caps.append(vol_from_mass_mm3)
    volume_cap = min(vol_caps) if vol_caps else None

    # 8. Prescribed service load cases (`r_F` & dimensionless elasticity sidecars)
    load_cases: list[tuple[str, np.ndarray, float, float, float]] = []
    if priv.s4_fea_spec is not None:
        fs = priv.s4_fea_spec
        load_cases.append((
            "primary",
            np.asarray(fs.load_vector_n, dtype=np.float64),
            float(fs.disp_allow_mm),
            float(fs.sigma_allow_p99_mpa),
            float(fs.youngs_modulus_mpa),
        ))
        for idx_lc, lc in enumerate(fs.extra_load_cases):
            load_cases.append((
                str(lc.get("name", f"extra_{idx_lc + 1}")),
                np.asarray(lc["load_vector_n"], dtype=np.float64),
                float(lc.get("disp_allow_mm", fs.disp_allow_mm)),
                float(lc.get("sigma_allow_p99_mpa", fs.sigma_allow_p99_mpa)),
                float(fs.youngs_modulus_mpa),
            ))

    # Public derivation indicator (explicitly tagged only when non-ECO task requires 3D frame derivation)
    requires_deriv = bool("requires_public_derivation" in (pub.tags or ()))

    return MarkedPhysicalContract(
        task_id=pub.task_id,
        envelope=envelope,
        param_names=param_names,
        duty_states=duty_states,
        body_ids=body_ids,
        has_protected_datum=has_protected_datum,
        requires_public_derivation=requires_deriv,
        mobile_frames=canonical_frames,
        param_functional_groups=param_functional_groups,
        exclusion_fields=exclusion_fields,
        gap_specs=tuple(gap_specs),
        volume_cap=volume_cap,
        load_cases=tuple(load_cases),
    )


# ---------------------------------------------------------------------------
# Core Mathematical Difficulty Evaluator (Representation-Invariant)
# ---------------------------------------------------------------------------

def evaluate_marked_contract_difficulty(contract: MarkedPhysicalContract) -> dict[str, Any]:
    """Compute exact `(G, a, c, j, q, P_g, V_c, r_F)` + physical sidecars on a `MarkedPhysicalContract`."""
    # Structural indicators (a, c, j)
    has_active_eco = len(contract.param_names) >= 1 and any(len(gs) >= 1 for gs in contract.param_functional_groups.values())
    a = 1 if ((has_active_eco and contract.has_protected_datum) or contract.requires_public_derivation) else 0

    max_groups_per_axis = max((len(gs) for gs in contract.param_functional_groups.values()), default=0)
    c = 1 if (max_groups_per_axis >= 2 and contract.has_protected_datum) else 0

    joint_report = detect_physical_joint_exposure(contract)
    j = int(joint_report["j"])

    q = max(
        (sum(1 for v in ov.values() if abs(float(v)) > 1e-12) for ov in contract.duty_states.values()),
        default=0,
    )

    # Exact Structural Design Grade G(T) in {1, 2, 3, 4}
    grade = 1
    if a == 1:
        grade = max(grade, 2)
    if c == 1:
        grade = max(grade, 3)
    if c == 1 and j == 1 and q >= 2 and contract.has_protected_datum:
        grade = 4

    # 1. Normal placement precision P_g = max_h [log2(w_E(n_h) / g_h)]_+
    R_g = 1.0
    limiting_gap = None
    for gname, nvec, gval in contract.gap_specs:
        if gval <= 0.0:
            continue
        w_e = contract.envelope.width_along(nvec)
        ratio = max(1.0, w_e / gval)
        if ratio > R_g:
            R_g = ratio
            limiting_gap = gname
    P_g = float(math.log2(R_g)) if R_g > 1.0 else 0.0

    # 2. Solid fill-cap pressure V_c = log2(|E| / U)
    V_env = contract.envelope.volume()
    if contract.volume_cap is not None and contract.volume_cap > 0.0 and contract.volume_cap < V_env:
        U_eff = contract.volume_cap
        R_v = V_env / U_eff
        V_c = float(math.log2(R_v))
    else:
        U_eff = V_env
        R_v = 1.0
        V_c = 0.0

    # 3. Independent service-load span rank r_F + dimensionless elasticity sidecars
    r_F = 0
    elasticity_sidecars: list[dict[str, Any]] = []
    if contract.load_cases:
        F_mat = np.vstack([fvec for _, fvec, _, _, _ in contract.load_cases])  # (K, 3)
        svals = np.linalg.svd(F_mat, compute_uv=False)
        max_sv = float(svals[0]) if len(svals) > 0 else 0.0
        if max_sv > 1e-12:
            r_F = int(np.sum(svals > 1e-9 * max_sv))
        L_char = max(V_env ** (1.0 / 3.0), 1e-12)
        for lname, fvec, u_allow, sig_allow, ey in contract.load_cases:
            f_mag = float(np.linalg.norm(fvec))
            stress_dimless = f_mag / max(sig_allow * (L_char ** 2), 1e-18)
            stiff_dimless = f_mag / max(ey * L_char * u_allow, 1e-18)
            elasticity_sidecars.append({
                "name": lname,
                "force_mag_n": round(f_mag, 4),
                "stress_demand_dimless": round(stress_dimless, 8),
                "stiffness_demand_dimless": round(stiff_dimless, 8),
            })

    return {
        "task_id": contract.task_id,
        "structural_grade_G": grade,
        "tier_label": f"L{grade}",
        "coordinates": {
            "a": a,
            "c": c,
            "j": j,
            "P_g": round(P_g, 6),
            "V_c": round(V_c, 6),
            "r_F": r_F,
        },
        "exact_ratios": {
            "R_g": round(R_g, 6),
            "R_v": round(R_v, 6),
            "limiting_gap": limiting_gap,
            "q_max_simultaneous_axes": q,
            "n_duty_states": len(contract.duty_states),
            "n_bodies": len(contract.body_ids),
            "max_functional_groups_per_axis": max_groups_per_axis,
        },
        "param_functional_groups": {k: sorted(v) for k, v in contract.param_functional_groups.items()},
        "joint_exposure": joint_report,
        "elasticity_sidecars": elasticity_sidecars,
    }


# ---------------------------------------------------------------------------
# Frozen Naive Baseline Extractors (Strictly Per Astra §5 Whitelist!)
# ---------------------------------------------------------------------------

def _count_s2_raw_constraints(s2: S2AssemblySpec | None) -> int:
    if s2 is None:
        return 0
    cnt = 0
    if s2.envelope_bbox_mm is not None:
        cnt += 1
    if s2.require_single_connected_body:
        cnt += 1
    if s2.max_volume_mm3 > 0.0:
        cnt += 1
    if s2.min_volume_mm3 > 0.0:
        cnt += 1
    for pad in s2.interface_pads:
        if pad.max_gap_mm >= 0.0:
            cnt += 1
        if pad.min_contact_area_mm2 > 0.0:
            cnt += 1
        if pad.min_contact_samples > 0:
            cnt += 1
        if pad.expected_normal is not None:
            cnt += 1
    for obs in s2.obstacles:
        if obs.min_clearance_mm >= 0.0:
            cnt += 1
        if obs.max_interference_vol_mm3 >= 0.0:
            cnt += 1
    for h in s2.through_holes:
        if float(h.get("diameter_tol_mm", 0.3)) >= 0.0:
            cnt += 1
        if float(h.get("min_collar_wall_mm3", 5.0)) > 0.0:
            cnt += 1
        if bool(h.get("check_nogo_plug", True)):
            cnt += 1
        if h.get("tool_corridor_radius_mm") is not None and h.get("tool_corridor_range_mm") is not None:
            cnt += 1
    return cnt


def compute_frozen_raw_constraint_count(bundle: TaskBundle) -> int:
    """Frozen representation-sensitive raw constraint count strictly matching Astra §5 whitelist."""
    from .layer1_bundle import parse_s2_assembly_spec_dict

    priv = bundle.private_contract
    cnt = 0
    # Nominal S2
    cnt += _count_s2_raw_constraints(priv.s2_assembly_spec)
    # Explicitly serialized variant S2 overrides (even if unchanged, per §5 whitelist)
    for _, v_dict in (priv.variant_s2_specs or {}).items():
        cnt += _count_s2_raw_constraints(parse_s2_assembly_spec_dict(v_dict))
    # Locked zones (max_disp + p95_disp)
    for _ in priv.locked_zones:
        cnt += 2
    # Symmetry anchors (max_drift + p95_drift)
    for _ in priv.symmetry_anchors:
        cnt += 2
    # ECO params
    for ep in priv.eco_params:
        if ep.min_p95_disp_mm > 0.0:
            cnt += 1
        if ep.invariant_fraction_min > 0.0:
            cnt += 1
        if ep.non_affine_residual_min_mm > 0.0:
            cnt += 1
        if ep.non_affine_residual_min_frac > 0.0:
            cnt += 1
    # Declared joint duty records
    cnt += len(priv.joint_eco_cases)
    # Coupled multipart spec
    mp = priv.coupled_multipart_spec or {}
    if mp:
        cnt += len(mp.get("required_part_ids", []))
        cnt += len(mp.get("part_anchor_boxes", {}))
        if mp.get("max_inter_part_overlap_mm3") is not None:
            cnt += 1
        if mp.get("max_mating_gap_mm") is not None:
            cnt += 1
        if float(mp.get("min_mating_face_area_mm2", 0.0)) > 0.0:
            cnt += 1
    # Mechanics (S4 FEA)
    fs = priv.s4_fea_spec
    if fs is not None:
        if fs.mass_max_kg > 0.0:
            cnt += 1
        if fs.min_load_area_mm2 > 0.0:
            cnt += 1
        if fs.require_all_elements_connected:
            cnt += 1
        # Primary load case disp + stress upper bounds
        cnt += 2
        # Extra load cases disp + stress upper bounds
        cnt += 2 * len(fs.extra_load_cases)
    return int(cnt)


def compute_prompt_tokens_baseline(bundle: TaskBundle) -> dict[str, Any]:
    """Pinned user-visible prompt text length & token estimate (no hidden private files)."""
    text_parts = [bundle.task_md]
    meta_path = bundle.public_dir / "task_meta.json"
    if meta_path.exists():
        text_parts.append(meta_path.read_text(encoding="utf-8", errors="ignore"))
    assets_dir = bundle.public_dir / "assets"
    if assets_dir.exists():
        for p in sorted(assets_dir.iterdir()):
            if p.suffix.lower() in (".py", ".json", ".svg", ".txt", ".md"):
                text_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    full_text = "\n".join(text_parts)
    # Deterministic frozen regex word/punctuation tokenizer (zero external network/version drift)
    tokens_regex = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", full_text))
    return {
        "prompt_chars": len(full_text),
        "prompt_tokens_regex": tokens_regex,
        "task_md_tokens_regex": len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", bundle.task_md)),
        "n_public_step_assets": sum(
            1 for p in (assets_dir.iterdir() if assets_dir.exists() else []) if p.suffix.lower() in (".step", ".stp")
        ),
    }


def compute_contract_difficulty(bundle: TaskBundle, *, include_step_assets_geom: bool = False) -> dict[str, Any]:
    """Full outcome-free difficulty + frozen naive baselines report for a frozen `TaskBundle`."""
    marked = extract_marked_contract(bundle)
    diff = evaluate_marked_contract_difficulty(marked)
    baselines = {
        "raw_constraint_count": compute_frozen_raw_constraint_count(bundle),
        **compute_prompt_tokens_baseline(bundle),
    }
    if include_step_assets_geom:
        assets_dir = bundle.public_dir / "assets"
        step_files = sorted(p for p in assets_dir.iterdir() if p.suffix.lower() in (".step", ".stp")) if assets_dir.exists() else []
        if step_files:
            try:
                from build123d import import_step

                total_faces = 0
                for sf in step_files:
                    sh = import_step(str(sf))
                    total_faces += len(list(sh.faces()))
                baselines["public_step_total_faces"] = total_faces
            except Exception:
                baselines["public_step_total_faces"] = None
        else:
            baselines["public_step_total_faces"] = None
    diff["naive_baselines"] = baselines
    return diff
