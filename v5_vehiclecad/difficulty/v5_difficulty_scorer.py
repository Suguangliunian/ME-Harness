r"""Outcome-Free, Representation-Invariant V5 Mathematical Difficulty Ruler for VehicleCAD-Bench.

Implements the V5 cross-family prospective mathematical difficulty framework (<= 3 orthogonal
dimensionless axes + zero-outcome-fitted composite index + Astra §2 structural grade):

  1. `D_struct(T)` — Structural Coupling & Change-Propagation Complexity (>= 0, dimensionless):
       - Exact Astra §2 binary structural coordinates `(a, c, j)` and ordinal grade `G(T) in {1,2,3,4}`.
       - Sound 3-state 3D rigid-pullback joint-exposure operator `detect_physical_joint_exposure` over
         `OrientedBox3D` / `CylinderCorridor3D` / `ExclusionFieldUnion` returning explicit status
         `CERTIFIED_J1`, `CERTIFIED_J0_NO_JOINT_STATE`, or `UNRESOLVED_AT_RESOLUTION` at declared
         resolution `resolution_rel_scale`, using exact single-primitive convex SDF containment,
         zero-gap absolute-tolerance abutting-OBB coalescing, and strictly sound convex-corner
         octree ball containment proofs.
       - Active-only physical intervention rank `d_int` (inactive parameters filtered out),
         deduplicated affected functional groups `g_tot`, max simultaneous physical axes `q`,
         persistent multi-body ownership `|B|`, and non-shared locked datums `n_nsl`.

  2. `D_tight(T)` — Geometric & Physical Feasible-Region Tightness (>= 0, dimensionless):
       - Normal placement precision: `P_g = max_h [log2(w_E(n_h) / g_h)]_+` via exact OBB width.
       - Solid fill / mass ceiling: `V_c = log2(|E| / U)`, `U = min(|E|, V_max, m_max / rho)`.
       - Non-collinear multi-load structural mechanics tightness: span rank `r_F = dim span{F_k}`
         with zero-magic-constant Euler-Bernoulli dimensionless linear/wall demand fractions
         `eta_sigma = (||F_k|| / (sigma_k U^{2/3}))^{1/2}` and
         `eta_u = (||F_k|| / (E_Y U^{1/3} u_k))^{1/3}`.
       - Optional prescribed mandatory-feature clearance squeeze `C_clr` using exact 3D GJK
         distance with certified primal upper bound `U` and dual separating-plane lower bound `L`
         (propagating `CERTIFIED_EXACT` vs `UNRESOLVED_AT_RESOLUTION` up to the score report,
         returning exact `0.0` on intersecting solids, and strictly `0.0` sensitivity to remote
         obstacles outside `E` after clearance expansion).

  3. `D_deriv(T)` — Public-to-Implicit Geometric Extraction & Spatial Derivation Complexity (>= 0):
       - Graph-connected-component eigendecomposition normal deduplication + world-axis-free
         global-minimum oblique datum count (100% list-permutation invariant AND 100% SO(3)
         invariant, using linear angular tolerance `sin(theta) <= 1e-4`).
       - Section-only implicit features, curved non-parallel neighbor STEP interfaces, synthesis
         mode (with representation-invariant intrinsic topological class), and implicit cross-body
         interfaces — suppressed when coordinate equations are leaked in the brief.
       - 0% prompt token/text dependence, 0% B-Rep face-count dependence.

  4. `D_v5(T) = D_struct(T) + D_tight(T) + D_deriv(T)` — Zero-outcome-fitted theoretical prior total.

Per-dataset provenance & private-field dependency is disclosed explicitly on EVERY scored record:
  - Exp 2 / Exp 4 historical datasets: `provenance_tier='curated_historical_public_annotation'`,
    `private_field_dependency='none_verified_by_perturbation'` (no private thresholds read;
    curated public family topology/HPDC coding without independent blind annotation).
  - V4 16-task legacy pilot: `provenance_tier='v4_frozen_contract_with_private_judge_bounds'`,
    `private_field_dependency='legacy_v4_private_nominal_gaps_and_eco_states'` (explicitly
    disclosing dependence on legacy V4 private nominal gaps & frozen ECO states).
  - V5 `task_spec_contract.json`: `provenance_tier='public_contract_spec'`,
    `contract_geometry_status='authored_contract_demonstration'`, `private_field_dependency='none'`.

ZERO model-outcome leakage, ZERO witness-solution dependence, ZERO OCCT/cad_harness runtime
coupling for scoring (pure Python standard library + NumPy; optional live public-token
verification uses build123d venv).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

# Default repository paths (strictly prior contract / metadata ONLY)
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
EXTERNAL_DATA_ROOT = Path(os.environ.get("V5_EXTERNAL_DATA_DIR", _REPO_ROOT / "_external_data"))
DEFAULT_V5_CONTRACT_JSON = _REPO_ROOT / "spec" / "task_spec_contract.json"
DEFAULT_V4_16FEATURES_JSON = (
    EXTERNAL_DATA_ROOT
    / "work"
    / "cad_harness_stage0"
    / "v4_difficulty_pilot"
    / "pilot_partial_37"
    / "difficulty_features_16tasks.json"
)
DEFAULT_MANIFEST_24_JSON = EXTERNAL_DATA_ROOT / "work" / "cad_harness_stage0" / "manifest_24_registry.json"
DEFAULT_MANIFEST_24_RAW_JSON = EXTERNAL_DATA_ROOT / "work" / "adjustable_cad_bench_v1" / "manifest_24.json"
DEFAULT_ECO_SPECS_JSON = EXTERNAL_DATA_ROOT / "work" / "adjustable_cad_bench_v1" / "canonical_eco_specs.json"
DEFAULT_EXP2_RESULTS_JSON = (
    EXTERNAL_DATA_ROOT / "work" / "cad_harness_stage0" / "exp2_difficulty" / "exp2_difficulty_results.json"
)
DEFAULT_BUILD123D_PYTHON = Path(os.environ.get("CAD_HARNESS_PYTHON", sys.executable))

# Public benchmark nominal datum drift tolerance (mm) for legacy S1/S3 contracts
PUBLIC_BENCHMARK_DATUM_TOL_MM = 0.25

# Frozen regex tokenizer matching cad_harness/difficulty_metric.py:1051-1068
_FROZEN_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

# Strictly allowed prior-only geometric columns when reading exp2_difficulty_results.json -> part_level_s1_table.
_EXP2_ALLOWED_PRIOR_GEOM_KEYS = frozenset({"part_key", "D1_faces", "D2_actgeom", "D3_v2_corr_coupling"})

# Required V5 contract family IDs and tier labels for strict source-contract validation (P0-3)
REQUIRED_V5_FAMILY_IDS: tuple[str, ...] = (
    "V5_T1_DRAWING_PARAM_ECO",
    "V5_T2_SUBASSEMBLY_SYNTHESIS",
    "V5_T3_MULTIPART_COUPLED_ECO",
    "V5_T4_PACKAGED_MULTILOAD_FEA",
)
REQUIRED_V5_TIERS: tuple[str, ...] = ("L1", "L2", "L3", "L4")

# ---------------------------------------------------------------------------
# P0-1: Dual-Key `(study, task_id)` Verified Constructor-Reconstructed Public
# Input Token & SHA-256 Registry (29/29 exact: 14 Exp 4 + 15 Exp 2, ZERO disk writes)
# ---------------------------------------------------------------------------

_SHARED_EXP2_TOKENS: dict[str, dict[str, Any]] = {
    "S1_B31__Part_004": {
        "task_md_tokens": 1777,
        "meta_tokens": 486,
        "asset_tokens": 1612,
        "prompt_tokens": 3875,
        "public_content_sha256": "c8842939365b4963a1e0e92885cd703388b4f2df7434d26eb622c8864e343724",
    },
    "S1_B31__Part_028": {
        "task_md_tokens": 1714,
        "meta_tokens": 482,
        "asset_tokens": 1529,
        "prompt_tokens": 3725,
        "public_content_sha256": "9fa281fe9ece8f7005d7e8a528c7f36e5c1b9f08c3ca7cbd49d76192f24236ce",
    },
    "S1_B31__Part_049": {
        "task_md_tokens": 1842,
        "meta_tokens": 454,
        "asset_tokens": 1732,
        "prompt_tokens": 4028,
        "public_content_sha256": "6c0e09d3548d2e55bce90f583126509d12a9ffa9e998d820699926303c6361e4",
    },
    "S1_B31__Part_051": {
        "task_md_tokens": 2274,
        "meta_tokens": 470,
        "asset_tokens": 2180,
        "prompt_tokens": 4924,
        "public_content_sha256": "404fcc5a5968da8874f32156da42f349dae84189847de3bbcf45fffa81ca1438",
    },
    "S1_B31__Part_130": {
        "task_md_tokens": 1949,
        "meta_tokens": 456,
        "asset_tokens": 1835,
        "prompt_tokens": 4240,
        "public_content_sha256": "ca32013b5e548c4ca867d3508cf2c62aaf315cae2902c601922e64f41fd8c23b",
    },
    "S1_B31__Part_147": {
        "task_md_tokens": 1797,
        "meta_tokens": 421,
        "asset_tokens": 1675,
        "prompt_tokens": 3893,
        "public_content_sha256": "3742669eb46968d56c3a682c4cf68bc677b2625a72cfed59e43bc8f590c6fa95",
    },
    "S1_C71KB__G_130": {
        "task_md_tokens": 1842,
        "meta_tokens": 454,
        "asset_tokens": 1732,
        "prompt_tokens": 4028,
        "public_content_sha256": "deffe75c0b7e53cfd9733cde60039b0523472fd230e471bf2dbe27f8d04bd95b",
    },
    "S1_C71KB__G_187": {
        "task_md_tokens": 2360,
        "meta_tokens": 458,
        "asset_tokens": 2272,
        "prompt_tokens": 5090,
        "public_content_sha256": "917af04ac737e0ba8a2eb95f1506738e4696c779d671d42d16ff2bc4ab917dd6",
    },
    "S1_C71KB__G_190": {
        "task_md_tokens": 2136,
        "meta_tokens": 455,
        "asset_tokens": 2035,
        "prompt_tokens": 4626,
        "public_content_sha256": "92717aff0080f1b083b0ae6d87af520c45b7e02dfb8e71d904049c31f6d9db12",
    },
    "S1_C71KB__G_205": {
        "task_md_tokens": 1709,
        "meta_tokens": 488,
        "asset_tokens": 1529,
        "prompt_tokens": 3726,
        "public_content_sha256": "86ffc56d5e74ab456ed1d0d3e0c658df632adeb4edfc0e275c549a86124034c9",
    },
    "S1_C71KB__G_5": {
        "task_md_tokens": 2634,
        "meta_tokens": 487,
        "asset_tokens": 2991,
        "prompt_tokens": 6112,
        "public_content_sha256": "5194bb0c12d80565142b7a0e74121e642d47b6715b920cebc959e853b35e3675",
    },
    "S1_C71KB__G_89": {
        "task_md_tokens": 2509,
        "meta_tokens": 459,
        "asset_tokens": 2938,
        "prompt_tokens": 5906,
        "public_content_sha256": "efbb71e4e2f35a3be0e292df770ed552b93ef8f294fac05d1e8337bff865d79b",
    },
    "S3_B31__Part_004": {
        "task_md_tokens": 460,
        "meta_tokens": 492,
        "asset_tokens": 2146,
        "prompt_tokens": 3098,
        "public_content_sha256": "50b9279511c4b54197af796111e8454e6cebc9476ad6e941d9c88bc3f8483f29",
    },
    "S3_B31__Part_051": {
        "task_md_tokens": 436,
        "meta_tokens": 476,
        "asset_tokens": 14333,
        "prompt_tokens": 15245,
        "public_content_sha256": "1d0dedbfc825f16ce20b7f82e786a685e026f8655431498cab7fcbd583acc9f8",
    },
    "S3_C71KB__G_5": {
        "task_md_tokens": 470,
        "meta_tokens": 493,
        "asset_tokens": 1345,
        "prompt_tokens": 2308,
        "public_content_sha256": "e295e5fa5af4e5f5fbc3a83fc8521b51d70d80a5372942408e55b5253b79bd66",
    },
}

_EXP4_ONLY_OR_DIFFERING_TOKENS: dict[str, dict[str, Any]] = {
    # Exp 4 assigns stratum Low to C71KB__G_5 (Exp 2 assigned Medium) and Medium to C71KB__G_130 (Exp 2 assigned High)
    "S1_C71KB__G_5": {
        "task_md_tokens": 2634,
        "meta_tokens": 487,
        "asset_tokens": 2991,
        "prompt_tokens": 6112,
        "public_content_sha256": "a825a256f2c34d044ac4fd400062309e28c449ade9a874b4a8eabb7c03f03fcc",
    },
    "S1_C71KB__G_130": {
        "task_md_tokens": 1842,
        "meta_tokens": 454,
        "asset_tokens": 1732,
        "prompt_tokens": 4028,
        "public_content_sha256": "e3a4b371e6cd790cc4d61da71d22b71702aa3c603d2b9846f44ceecdc0fa8ebd",
    },
    "S2_COOLANT_BRIDGE_BRACKET": {
        "task_md_tokens": 510,
        "meta_tokens": 171,
        "asset_tokens": 0,
        "prompt_tokens": 681,
        "public_content_sha256": "c4ab1c8845f9582abc93ad44334dc3f464cdac0aeef97028270d5270427d3f78",
    },
    "S3_ADV_C71KB__G_86": {
        "task_md_tokens": 402,
        "meta_tokens": 474,
        "asset_tokens": 24599,
        "prompt_tokens": 25475,
        "public_content_sha256": "ec7de625364d8bfd81301b3a1af81a9f046defc961cfb3c507d5623872c89c74",
    },
    "S3_ADV_C71KB__G_87": {
        "task_md_tokens": 406,
        "meta_tokens": 478,
        "asset_tokens": 18824,
        "prompt_tokens": 19708,
        "public_content_sha256": "2f03d6821c5353d77418e43ecf6e8541d2db62da00877f4fb2f049a92f6b2054",
    },
    "S4_AL_BATTERY_LUG": {
        "task_md_tokens": 626,
        "meta_tokens": 182,
        "asset_tokens": 0,
        "prompt_tokens": 808,
        "public_content_sha256": "76fe020d4b9e7742b206f8d4379defc4831cdd8ac1b57a70676ea485e1d4d3e7",
    },
    "S4_STEEL_CANTILEVER_BRACKET": {
        "task_md_tokens": 536,
        "meta_tokens": 179,
        "asset_tokens": 0,
        "prompt_tokens": 715,
        "public_content_sha256": "3658eadda11fdf7d4e1bba73c371ef3dcdda81674fc394df662dde22d04a1f57",
    },
}

_EXP4_TASK_ID_LIST: tuple[str, ...] = (
    "S1_B31__Part_028",
    "S1_C71KB__G_5",
    "S1_B31__Part_004",
    "S1_C71KB__G_130",
    "S1_B31__Part_130",
    "S1_C71KB__G_187",
    "S2_COOLANT_BRIDGE_BRACKET",
    "S3_C71KB__G_5",
    "S3_B31__Part_004",
    "S3_B31__Part_051",
    "S4_STEEL_CANTILEVER_BRACKET",
    "S4_AL_BATTERY_LUG",
    "S3_ADV_C71KB__G_87",
    "S3_ADV_C71KB__G_86",
)

# Canonical 29-entry dual-key registry: (study, task_id) -> token counts & exact SHA-256
CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS_BY_STUDY: dict[tuple[str, str], dict[str, Any]] = {
    **{("exp2", tid): dict(rec) for tid, rec in _SHARED_EXP2_TOKENS.items()},
    **{
        ("exp4", tid): dict(
            _EXP4_ONLY_OR_DIFFERING_TOKENS[tid]
            if tid in _EXP4_ONLY_OR_DIFFERING_TOKENS
            else _SHARED_EXP2_TOKENS[tid]
        )
        for tid in _EXP4_TASK_ID_LIST
    },
}

# Backward-compatible 20-entry unique-task alias (Exp 4 entries for Exp 4 tasks, Exp 2 for Exp 2-only tasks)
CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS: dict[str, dict[str, Any]] = {
    **{tid: dict(rec) for tid, rec in _SHARED_EXP2_TOKENS.items()},
    **{tid: dict(rec) for tid, rec in _EXP4_ONLY_OR_DIFFERING_TOKENS.items()},
}


# ---------------------------------------------------------------------------
# Oriented 3D Physical Primitives (Exact SO(3) & SI-Scale Invariant Geometry)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrientedBox3D:
    """Rigid-transform-invariant 3D oriented box: center `c`, orthonormal rows `axes` (3x3), `half_extents`."""

    center: np.ndarray        # shape (3,)
    axes: np.ndarray          # shape (3, 3), rows are orthonormal unit basis vectors
    half_extents: np.ndarray  # shape (3,), non-negative

    @classmethod
    def from_aabb(cls, bbox: tuple[float, float, float, float, float, float]) -> "OrientedBox3D":
        x0, y0, z0, x1, y1, z1 = [float(v) for v in bbox]
        c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)], dtype=np.float64)
        h = np.array(
            [0.5 * max(0.0, x1 - x0), 0.5 * max(0.0, y1 - y0), 0.5 * max(0.0, z1 - z0)],
            dtype=np.float64,
        )
        return cls(center=c, axes=np.eye(3, dtype=np.float64), half_extents=h)

    def volume(self) -> float:
        return float(8.0 * self.half_extents[0] * self.half_extents[1] * self.half_extents[2])

    def width_along(self, unit_normal: np.ndarray) -> float:
        """Exact projected width sup_{x in E} x.n - inf_{x in E} x.n (exact under SO(3))."""
        n = np.asarray(unit_normal, dtype=np.float64)
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 1e-15:
            return 0.0
        n = n / n_norm
        proj = np.abs(self.axes @ n)
        return float(2.0 * np.dot(proj, self.half_extents))

    def support(self, direction: np.ndarray) -> np.ndarray:
        """Exact analytical Minkowski support point argmax_{x in OBB} x . direction."""
        d = np.asarray(direction, dtype=np.float64)
        proj = self.axes @ d
        signs = np.where(proj >= 0.0, 1.0, -1.0)
        return self.center + (signs * self.half_extents) @ self.axes

    def signed_distance_points(self, pts: np.ndarray) -> np.ndarray:
        """Exact Euclidean signed distance (<0 inside, 0 on boundary, >0 outside) for array (N, 3)."""
        pts_arr = np.asarray(pts, dtype=np.float64)
        rel = (pts_arr - self.center[None, :]) @ self.axes.T
        q = np.abs(rel) - self.half_extents[None, :]
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    def project_point(self, pt: np.ndarray) -> np.ndarray:
        """Exact Euclidean projection of a single 3D point onto this closed OBB."""
        rel_loc = self.axes @ (np.asarray(pt, dtype=np.float64) - self.center)
        clamped = np.clip(rel_loc, -self.half_extents, self.half_extents)
        return self.center + clamped @ self.axes

    def expanded(self, clearance: float) -> "OrientedBox3D":
        c = max(0.0, float(clearance))
        return OrientedBox3D(
            center=self.center.copy(),
            axes=self.axes.copy(),
            half_extents=self.half_extents + c,
        )

    def split_along_local_axis(self, axis_idx: int, n_parts: int = 2) -> tuple["OrientedBox3D", ...]:
        """Partition this OBB into `n_parts` abutting seam-sharing sub-OBBs along local axis `axis_idx`."""
        k = max(1, int(n_parts))
        if k == 1:
            return (self,)
        out: list[OrientedBox3D] = []
        total_len = 2.0 * float(self.half_extents[axis_idx])
        sub_h_val = 0.5 * total_len / k
        u_dir = self.axes[axis_idx]
        for i in range(k):
            offset = -float(self.half_extents[axis_idx]) + (2 * i + 1) * sub_h_val
            new_h = self.half_extents.copy()
            new_h[axis_idx] = sub_h_val
            out.append(
                OrientedBox3D(
                    center=self.center + offset * u_dir,
                    axes=self.axes.copy(),
                    half_extents=new_h,
                )
            )
        return tuple(out)

    def corners_world(self) -> np.ndarray:
        """Return all 8 corners in world coordinates, shape (8, 3)."""
        return self.center[None, :] + (_UNIT_CUBE_CORNERS * self.half_extents[None, :]) @ self.axes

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
    """Exact 3D finite circular cylinder spanning [t0, t1] along `origin + t * unit(axis)` with `radius`."""

    origin: np.ndarray
    axis: np.ndarray  # unit vector
    radius: float
    t0: float
    t1: float

    @classmethod
    def from_params(
        cls,
        origin: list[float] | tuple[float, ...],
        axis: list[float] | tuple[float, ...],
        radius: float,
        t0: float,
        t1: float,
    ) -> "CylinderCorridor3D":
        ax = np.asarray(axis, dtype=np.float64)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-15)
        lo, hi = (float(t0), float(t1)) if float(t0) <= float(t1) else (float(t1), float(t0))
        return cls(
            origin=np.asarray(origin, dtype=np.float64),
            axis=ax,
            radius=max(0.0, float(radius)),
            t0=lo,
            t1=hi,
        )

    def center_point(self) -> np.ndarray:
        return self.origin + (0.5 * (self.t0 + self.t1)) * self.axis

    def support(self, direction: np.ndarray) -> np.ndarray:
        """Exact analytical Minkowski support point argmax_{x in Cylinder} x . direction."""
        d = np.asarray(direction, dtype=np.float64)
        d_ax = float(np.dot(d, self.axis))
        t_sel = self.t1 if d_ax >= 0.0 else self.t0
        d_perp = d - d_ax * self.axis
        p_norm = float(np.linalg.norm(d_perp))
        if p_norm > 1e-15 and self.radius > 0.0:
            radial = (self.radius / p_norm) * d_perp
        else:
            radial = np.zeros(3, dtype=np.float64)
        return self.origin + t_sel * self.axis + radial

    def signed_distance_points(self, pts: np.ndarray) -> np.ndarray:
        """Exact Euclidean signed distance (<0 inside cylinder, >0 outside) for array (N, 3)."""
        pts_arr = np.asarray(pts, dtype=np.float64)
        rel = pts_arr - self.origin[None, :]
        t = rel @ self.axis
        perp = rel - np.outer(t, self.axis)
        r_dist = np.linalg.norm(perp, axis=1) - self.radius
        t_mid = 0.5 * (self.t0 + self.t1)
        t_half = 0.5 * (self.t1 - self.t0)
        a_dist = np.abs(t - t_mid) - t_half
        outside = np.hypot(np.maximum(r_dist, 0.0), np.maximum(a_dist, 0.0))
        inside = np.minimum(np.maximum(r_dist, a_dist), 0.0)
        return outside + inside

    def project_point(self, pt: np.ndarray) -> np.ndarray:
        """Exact Euclidean projection of a single 3D point onto this closed finite cylinder."""
        rel = np.asarray(pt, dtype=np.float64) - self.origin
        t = float(np.dot(rel, self.axis))
        perp = rel - t * self.axis
        r_norm = float(np.linalg.norm(perp))
        if r_norm > self.radius and r_norm > 1e-15:
            perp = perp * (self.radius / r_norm)
        t_clamped = float(np.clip(t, self.t0, self.t1))
        return self.origin + t_clamped * self.axis + perp

    def transformed(self, rot: np.ndarray, trans: np.ndarray, scale: float = 1.0) -> "CylinderCorridor3D":
        s = float(scale)
        return CylinderCorridor3D(
            origin=s * (rot @ self.origin) + trans,
            axis=rot @ self.axis,
            radius=s * self.radius,
            t0=s * self.t0,
            t1=s * self.t1,
        )


# ---------------------------------------------------------------------------
# P0-4.2: Zero-Gap Absolute-Tolerance Abutting OBB Coalescing
# ---------------------------------------------------------------------------

def _try_coalesce_two_obbs(a: OrientedBox3D, b: OrientedBox3D) -> OrientedBox3D | None:
    """Exact geometric union of two co-oriented abutting/overlapping OBBs matching along 2 axes.

    Hardened against Round 2 Astra counterexamples:
      - Rotation alignment <= 1e-12 AND max corner rotation drift <= 1e-12 (rejects -0.00004 rad tilt!).
      - Transverse center & half-extent match <= 1e-12 ABSOLUTE (never scaled by box extent!).
      - Strictly ZERO positive seam gap: `b_lo[diff] <= a_hi[diff]` and `a_lo[diff] <= b_hi[diff]`
        (zero positive gap tolerance — rejects even 1e-5 gap on 1e7-wide boxes!).
    """
    raw_dots = a.axes @ b.axes.T
    dots = np.abs(raw_dots)
    perm: list[int] = []
    signs: list[float] = []
    for i in range(3):
        j = int(np.argmax(dots[i]))
        if dots[i, j] < 1.0 - 1e-12:
            return None
        perm.append(j)
        signs.append(1.0 if raw_dots[i, j] >= 0.0 else -1.0)
    if len(set(perm)) != 3:
        return None

    # Check actual max corner drift caused by tiny rotation discrepancy (catches large-extent tilt!)
    b_aligned_axes = np.vstack([signs[i] * b.axes[perm[i]] for i in range(3)])
    max_ext = max(float(np.max(a.half_extents)), float(np.max(b.half_extents)), 1.0)
    if float(np.max(np.abs(a.axes - b_aligned_axes))) * max_ext > 1e-12:
        return None

    b_h_in_a = np.array([b.half_extents[perm[i]] for i in range(3)], dtype=np.float64)
    rel_c = a.axes @ (b.center - a.center)
    a_lo = -a.half_extents
    a_hi = a.half_extents
    b_lo = rel_c - b_h_in_a
    b_hi = rel_c + b_h_in_a

    abs_tol = 1e-12  # STRICTLY ABSOLUTE, never scaled by box extent!
    matching_axes = [
        i for i in range(3)
        if abs(a_lo[i] - b_lo[i]) <= abs_tol and abs(a_hi[i] - b_hi[i]) <= abs_tol
    ]
    if len(matching_axes) == 3:
        return a
    if len(matching_axes) != 2:
        return None

    diff_axis = next(i for i in range(3) if i not in matching_axes)
    # STRICTLY ZERO POSITIVE SEAM GAP:
    if b_lo[diff_axis] > a_hi[diff_axis] or a_lo[diff_axis] > b_hi[diff_axis]:
        return None

    new_lo = np.minimum(a_lo, b_lo)
    new_hi = np.maximum(a_hi, b_hi)
    new_c_loc = 0.5 * (new_lo + new_hi)
    new_h = 0.5 * (new_hi - new_lo)
    return OrientedBox3D(
        center=a.center + new_c_loc @ a.axes,
        axes=a.axes.copy(),
        half_extents=new_h,
    )


def _coalesce_abutting_primitives(
    primitives: tuple[OrientedBox3D | CylinderCorridor3D, ...],
) -> tuple[OrientedBox3D | CylinderCorridor3D, ...]:
    """Iteratively coalesce exact zero-gap abutting co-oriented OBBs into minimal exact union."""
    obbs: list[OrientedBox3D] = [p for p in primitives if isinstance(p, OrientedBox3D)]
    others: list[OrientedBox3D | CylinderCorridor3D] = [p for p in primitives if not isinstance(p, OrientedBox3D)]
    if len(obbs) <= 1:
        return primitives
    changed = True
    while changed:
        changed = False
        n = len(obbs)
        for i in range(n):
            for j in range(i + 1, n):
                merged = _try_coalesce_two_obbs(obbs[i], obbs[j])
                if merged is not None:
                    obbs = [obbs[k] for k in range(n) if k not in (i, j)] + [merged]
                    changed = True
                    break
            if changed:
                break
    return tuple(obbs) + tuple(others)


# ---------------------------------------------------------------------------
# P0-4.1: Exact 3D GJK Distance with Certified Primal Upper Bound U & Dual Lower Bound L
# ---------------------------------------------------------------------------

def _obb_overlap_sat(a: OrientedBox3D, b: OrientedBox3D) -> bool:
    """Exact 15-axis Separating Axis Theorem test: True iff closed OBBs `a` and `b` intersect."""
    t_vec = b.center - a.center
    scale = max(float(np.max(a.half_extents)), float(np.max(b.half_extents)), 1e-15)
    eps = 1e-12 * scale

    axes_to_test: list[np.ndarray] = [
        a.axes[0], a.axes[1], a.axes[2],
        b.axes[0], b.axes[1], b.axes[2],
    ]
    for i in range(3):
        for j in range(3):
            cp = np.cross(a.axes[i], b.axes[j])
            cn = float(np.linalg.norm(cp))
            if cn > 1e-12:
                axes_to_test.append(cp / cn)

    for axis in axes_to_test:
        dist_proj = abs(float(np.dot(t_vec, axis)))
        r_a = float(np.dot(np.abs(a.axes @ axis), a.half_extents))
        r_b = float(np.dot(np.abs(b.axes @ axis), b.half_extents))
        if dist_proj > r_a + r_b + eps:
            return False
    return True


def _closest_point_origin_segment(
    w0: np.ndarray, w1: np.ndarray
) -> tuple[np.ndarray, list[int], list[float]]:
    ab = w1 - w0
    denom = float(np.dot(ab, ab))
    if denom <= 1e-30:
        return w0, [0], [1.0]
    t = -float(np.dot(w0, ab)) / denom
    if t <= 0.0:
        return w0, [0], [1.0]
    if t >= 1.0:
        return w1, [1], [1.0]
    return (1.0 - t) * w0 + t * w1, [0, 1], [1.0 - t, t]


def _closest_point_origin_triangle(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, list[int], list[float]]:
    """Exact Voronoi-region closest point to the origin on 3D triangle (a, b, c) (Ericson §5.1.5)."""
    ab = b - a
    ac = c - a
    ao = -a

    d1 = float(np.dot(ab, ao))
    d2 = float(np.dot(ac, ao))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, [0], [1.0]

    bo = -b
    d3 = float(np.dot(ab, bo))
    d4 = float(np.dot(ac, bo))
    if d3 >= 0.0 and d4 <= d3:
        return b, [1], [1.0]

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        if denom > 1e-30:
            v = d1 / denom
            return a + v * ab, [0, 1], [1.0 - v, v]

    co = -c
    d5 = float(np.dot(ab, co))
    d6 = float(np.dot(ac, co))
    if d6 >= 0.0 and d5 <= d6:
        return c, [2], [1.0]

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        if denom > 1e-30:
            w = d2 / denom
            return a + w * ac, [0, 2], [1.0 - w, w]

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        if denom > 1e-30:
            w = (d4 - d3) / denom
            return b + w * (c - b), [1, 2], [1.0 - w, w]

    denom = va + vb + vc
    if denom <= 1e-30:
        # Degenerate collinear triangle: test all 3 edges and take closest
        best_v, best_idx, best_lam = _closest_point_origin_segment(a, b)
        best_d2 = float(np.dot(best_v, best_v))
        for (p_idx, q_idx, wp, wq) in ((0, 2, a, c), (1, 2, b, c)):
            cand_v, cand_loc, cand_lam = _closest_point_origin_segment(wp, wq)
            cand_d2 = float(np.dot(cand_v, cand_v))
            if cand_d2 < best_d2:
                best_d2 = cand_d2
                best_v = cand_v
                best_idx = [p_idx if ci == 0 else q_idx for ci in cand_loc]
                best_lam = cand_lam
        return best_v, best_idx, best_lam

    inv_d = 1.0 / denom
    v = vb * inv_d
    w = vc * inv_d
    u = 1.0 - v - w
    return u * a + v * b + w * c, [0, 1, 2], [u, v, w]


def _closest_point_origin_simplex(
    simplex: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[bool, np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[float]]:
    """Exact closest point to origin on a 1..4-vertex 3D simplex in Minkowski difference A - B.

    Returns `(origin_inside, v_closest, reduced_simplex, barycentric_weights)`.
    """
    k = len(simplex)
    if k == 1:
        return False, simplex[0][0], simplex, [1.0]
    if k == 2:
        v, idxs, lams = _closest_point_origin_segment(simplex[0][0], simplex[1][0])
        return False, v, [simplex[i] for i in idxs], lams
    if k == 3:
        v, idxs, lams = _closest_point_origin_triangle(simplex[0][0], simplex[1][0], simplex[2][0])
        return False, v, [simplex[i] for i in idxs], lams

    # k == 4: tetrahedron (w0, w1, w2, w3)
    ws = [s[0] for s in simplex]
    faces = ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0))
    vol6 = abs(float(np.dot(ws[1] - ws[0], np.cross(ws[2] - ws[0], ws[3] - ws[0]))))
    max_edge = max(
        float(np.linalg.norm(ws[i] - ws[j])) for i in range(4) for j in range(i + 1, 4)
    )
    non_degenerate = vol6 > 1e-18 * (max(max_edge, 1.0) ** 3)

    if non_degenerate:
        origin_in_all = True
        for i, j, m, opp in faces:
            n = np.cross(ws[j] - ws[i], ws[m] - ws[i])
            if float(np.dot(n, ws[opp] - ws[i])) > 0.0:
                n = -n  # Orient strictly outward away from `opp`
            n_norm = float(np.linalg.norm(n))
            if float(np.dot(n, -ws[i])) > 1e-14 * n_norm * max(max_edge, 1.0):
                origin_in_all = False
                break
        if origin_in_all:
            return True, np.zeros(3, dtype=np.float64), simplex, [0.25, 0.25, 0.25, 0.25]

    # Origin outside (or degenerate): closest point MUST lie on one of the 4 triangular faces
    best_v: np.ndarray | None = None
    best_d2 = float("inf")
    best_simp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    best_lams: list[float] = []
    for i, j, m, _ in faces:
        cv, loc_idxs, lams = _closest_point_origin_triangle(ws[i], ws[j], ws[m])
        d2 = float(np.dot(cv, cv))
        if d2 < best_d2:
            best_d2 = d2
            best_v = cv
            face_map = (i, j, m)
            best_simp = [simplex[face_map[ci]] for ci in loc_idxs]
            best_lams = lams
    assert best_v is not None
    return False, best_v, best_simp, best_lams


def exact_convex_primitive_distance_certified(
    a: OrientedBox3D | CylinderCorridor3D,
    b: OrientedBox3D | CylinderCorridor3D,
    *,
    rel_tol: float = 1e-9,
    max_iter: int = 128,
) -> tuple[float, str, float, float]:
    """Exact 3D GJK distance with certified primal upper bound U and dual lower bound L (P0-4.1).

    Returns `(distance, status, primal_upper_U, dual_lower_L)` where `status` is:
      - `"CERTIFIED_EXACT"`: either exact intersection (`U == 0.0`) or `U - L <= rel_tol * max(1, U)`.
      - `"UNRESOLVED_AT_RESOLUTION"`: primal-dual gap did not close within tolerance (never silently
        returns an uncertified upper bound!).
    """
    if isinstance(a, OrientedBox3D) and isinstance(b, OrientedBox3D):
        if _obb_overlap_sat(a, b):
            return 0.0, "CERTIFIED_EXACT", 0.0, 0.0

    c_a = a.center if isinstance(a, OrientedBox3D) else a.center_point()
    c_b = b.center if isinstance(b, OrientedBox3D) else b.center_point()
    if float(b.signed_distance_points(c_a.reshape(1, 3))[0]) <= 0.0:
        return 0.0, "CERTIFIED_EXACT", 0.0, 0.0
    if float(a.signed_distance_points(c_b.reshape(1, 3))[0]) <= 0.0:
        return 0.0, "CERTIFIED_EXACT", 0.0, 0.0

    def _prim_scale(pr: OrientedBox3D | CylinderCorridor3D) -> float:
        if isinstance(pr, OrientedBox3D):
            return float(np.max(pr.half_extents))
        return max(float(pr.radius), 0.5 * float(pr.t1 - pr.t0))

    scale_ref = max(_prim_scale(a), _prim_scale(b), float(np.linalg.norm(c_a - c_b)))
    if scale_ref <= 0.0:
        return 0.0, "CERTIFIED_EXACT", 0.0, 0.0
    zero_tol = 1e-12 * scale_ref
    polish_tol = 1e-14

    d0 = c_b - c_a
    if float(np.linalg.norm(d0)) <= 1e-15 * scale_ref:
        d0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a0 = a.support(d0)
    b0 = b.support(-d0)
    w0 = a0 - b0
    simplex: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(w0, a0, b0)]

    U_best = float(np.linalg.norm(w0))
    L_best = 0.0
    p_a_best = a0
    p_b_best = b0

    def _polish_primal_dual(
        pa_init: np.ndarray, pb_init: np.ndarray, u_cur: float, l_cur: float
    ) -> tuple[float, float]:
        pa = pa_init.copy()
        pb = pb_init.copy()
        u_b = u_cur
        l_b = l_cur
        for _ in range(32):
            pb = b.project_point(pa)
            pa = a.project_point(pb)
            v_p = pa - pb
            u_p = float(np.linalg.norm(v_p))
            if u_p < u_b:
                u_b = u_p
            if u_b <= zero_tol:
                return 0.0, 0.0
            d_u = -v_p / u_p
            w_p = a.support(d_u) - b.support(-d_u)
            l_p = max(0.0, float(np.dot(w_p, v_p)) / u_p)
            if l_p > l_b:
                l_b = l_p
            if u_b - l_b <= polish_tol * max(scale_ref, u_b):
                break
        return u_b, l_b

    for _ in range(max_iter):
        origin_in, _, active_simp, lams = _closest_point_origin_simplex(simplex)
        if origin_in:
            return 0.0, "CERTIFIED_EXACT", 0.0, 0.0

        # Exact feasible primal witness points p_A in A, p_B in B
        p_a = sum(lam * s[1] for lam, s in zip(lams, active_simp))
        p_b = sum(lam * s[2] for lam, s in zip(lams, active_simp))
        v = p_a - p_b
        U = float(np.linalg.norm(v))
        if U < U_best:
            U_best = U
            p_a_best = p_a
            p_b_best = p_b
        if U_best <= zero_tol:
            return 0.0, "CERTIFIED_EXACT", 0.0, 0.0

        # Minkowski support along d = -v / U
        d_unit = -v / U
        a_new = a.support(d_unit)
        b_new = b.support(-d_unit)
        w_new = a_new - b_new

        # Exact dual separating-plane lower bound:
        # For any x in A - B, ||x|| >= x . (v / U) >= min_{z in A-B} z . (v / U) = w_new . (v / U)
        L_step = max(0.0, float(np.dot(w_new, v)) / U)
        if L_step > L_best:
            L_best = L_step

        if U_best - L_best <= polish_tol * max(scale_ref, U_best):
            return float(U_best), "CERTIFIED_EXACT", float(U_best), float(L_best)

        if U_best - L_best <= 1e-5 * max(scale_ref, U_best):
            U_best, L_best = _polish_primal_dual(p_a_best, p_b_best, U_best, L_best)
            if U_best <= zero_tol:
                return 0.0, "CERTIFIED_EXACT", 0.0, 0.0
            if U_best - L_best <= polish_tol * max(scale_ref, U_best):
                return float(U_best), "CERTIFIED_EXACT", float(U_best), float(L_best)

        # Duplicate support vertex check
        if any(float(np.linalg.norm(w_new - s[0])) <= 1e-13 * scale_ref for s in active_simp):
            U_best, L_best = _polish_primal_dual(p_a_best, p_b_best, U_best, L_best)
            if U_best <= zero_tol:
                return 0.0, "CERTIFIED_EXACT", 0.0, 0.0
            if U_best - L_best <= rel_tol * max(scale_ref, U_best):
                return float(U_best), "CERTIFIED_EXACT", float(U_best), float(L_best)
            return float(U_best), "UNRESOLVED_AT_RESOLUTION", float(U_best), float(L_best)

        simplex = active_simp + [(w_new, a_new, b_new)]

    U_best, L_best = _polish_primal_dual(p_a_best, p_b_best, U_best, L_best)
    if U_best <= zero_tol:
        return 0.0, "CERTIFIED_EXACT", 0.0, 0.0
    if U_best - L_best <= rel_tol * max(scale_ref, U_best):
        return float(U_best), "CERTIFIED_EXACT", float(U_best), float(L_best)
    return float(U_best), "UNRESOLVED_AT_RESOLUTION", float(U_best), float(L_best)


def exact_convex_primitive_distance(
    a: OrientedBox3D | CylinderCorridor3D,
    b: OrientedBox3D | CylinderCorridor3D,
) -> float:
    """Convenience wrapper returning the certified exact 3D GJK Euclidean distance."""
    dist, status, _, _ = exact_convex_primitive_distance_certified(a, b)
    if status != "CERTIFIED_EXACT":
        raise RuntimeError(f"GJK distance unresolved at tolerance: U={dist}")
    return dist


_UNIT_CUBE_CORNERS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
_OCTANT_OFFSETS = 0.5 * _UNIT_CUBE_CORNERS


@dataclass(frozen=True)
class ExclusionFieldUnion:
    """Sound, representation-invariant union of convex forbidden regions (OBBs and/or cylinders).

    Soundness guarantees (P0-4.2):
      - Center check on ORIGINAL uncoalesced primitives: if `min_k sd_k(center) > 0.0`, immediately False!
      - Single convex primitive containment `B(c, r) subseteq K` is exact: `sd_K(c) <= -r`.
      - Multi-primitive containment uses zero-gap absolute-tolerance abutting-OBB coalescing, then a
        strictly SOUND convex-corner octree cover proof where a sub-cube C is certified covered ONLY
        iff ALL 8 corners satisfy `K_i.signed_distance(corner) <= 0.0` for a SINGLE convex `K_i`.
    """

    name: str
    primitives: tuple[OrientedBox3D | CylinderCorridor3D, ...]

    def signed_distance_points(self, pts: np.ndarray) -> np.ndarray:
        pts_arr = np.asarray(pts, dtype=np.float64)
        if not self.primitives:
            return np.full(len(pts_arr), 1e18, dtype=np.float64)
        dists = [pr.signed_distance_points(pts_arr) for pr in self.primitives]
        return np.min(np.vstack(dists), axis=0)

    def coalesced_primitives(self) -> tuple[OrientedBox3D | CylinderCorridor3D, ...]:
        return _coalesce_abutting_primitives(self.primitives)

    def contains_ball(
        self,
        center: np.ndarray,
        radius: float,
        frame_axes: np.ndarray | None = None,
        *,
        max_octree_depth: int = 7,
    ) -> bool:
        """Strictly SOUND check: is closed ball B(center, radius) inside Union_k K_k?

        Returns True ONLY when mathematically proven:
          0. Center itself MUST lie in the ORIGINAL uncoalesced union (`min_k sd_k(center) <= 0.0`).
          1. Fast path on single coalesced convex primitives: `sd_i(center) <= -radius`.
          2. Strictly sound convex-corner octree cover of B(center, radius): every ball-intersecting
             sub-cube C is certified ONLY if ALL 8 corners of C satisfy `K_i.signed_distance <= 0.0`
             for a SINGLE convex primitive `K_i`. Unresolved leaves conservatively return False!
        """
        c = np.asarray(center, dtype=np.float64).reshape(3)
        r = float(radius)
        if r < 0.0 or not self.primitives:
            return False

        # 0. Center MUST be inside the ORIGINAL uncoalesced union (never certify outside center!)
        c_row = c.reshape(1, 3)
        if float(self.signed_distance_points(c_row)[0]) > 0.0:
            return False

        # 1. Exact convex check on single coalesced primitives (zero-gap absolute-tolerance coalescing)
        prims = self.coalesced_primitives()
        for pr in prims:
            if float(pr.signed_distance_points(c_row)[0]) <= -r:
                return True

        if len(prims) == 1:
            return False

        # 2. Strictly sound convex-corner octree cover on ORIGINAL primitives (ZERO positive gap slack!)
        orig_prims = self.primitives
        axes = np.eye(3, dtype=np.float64) if frame_axes is None else np.asarray(frame_axes, dtype=np.float64)
        sqrt3 = math.sqrt(3.0)
        stack: list[tuple[np.ndarray, float, int]] = [(c, r, 0)]
        max_nodes = 4096
        visited = 0

        while stack:
            visited += 1
            if visited > max_nodes:
                return False
            q_center, h, depth = stack.pop()
            dist_to_c = float(np.linalg.norm(q_center - c))
            # Prune strictly outside closed ball B(c, r)
            if dist_to_c - sqrt3 * h > r:
                continue

            # Immediate disproof if cube center lies inside B(c, r) and strictly outside union
            if dist_to_c <= r:
                q_row = q_center.reshape(1, 3)
                if min(float(pr.signed_distance_points(q_row)[0]) for pr in orig_prims) > 0.0:
                    return False

            # Strict convex-corner cover certificate: ALL 8 corners in a SINGLE convex primitive with sd <= 0.0
            corners = q_center[None, :] + (h * _UNIT_CUBE_CORNERS) @ axes
            covered = False
            for pr in orig_prims:
                if float(np.max(pr.signed_distance_points(corners))) <= 0.0:
                    covered = True
                    break
            if covered:
                continue

            if depth >= max_octree_depth:
                return False

            child_h = 0.5 * h
            child_offsets = (h * _OCTANT_OFFSETS) @ axes
            for off in child_offsets:
                stack.append((q_center + off, child_h, depth + 1))

        return True

    def max_exact_single_primitive_ball_radius(self, center: np.ndarray) -> float:
        """Exact maximum ball radius contained in ANY single coalesced convex primitive at `center`."""
        c_row = np.asarray(center, dtype=np.float64).reshape(1, 3)
        if float(self.signed_distance_points(c_row)[0]) > 0.0:
            return 0.0
        prims = self.coalesced_primitives()
        if not prims:
            return 0.0
        min_sd = min(float(pr.signed_distance_points(c_row)[0]) for pr in prims)
        return max(0.0, -min_sd)

    def clears_ball(self, center: np.ndarray, radius: float) -> bool:
        """Exact partition-invariant check: is open ball B(center, radius) strictly outside Union_k K_k?"""
        c = np.asarray(center, dtype=np.float64).reshape(1, 3)
        r = float(radius)
        return bool(float(self.signed_distance_points(c)[0]) >= r - 1e-12 * max(r, 1e-15))

    def intersects_box(self, box: OrientedBox3D, margin: float = 0.0) -> bool:
        """Certified GJK check whether any primitive lies within distance `<= margin` of `box`."""
        tol = max(0.0, float(margin)) + 1e-12 * max(float(np.max(box.half_extents)), 1e-15)
        for pr in self.primitives:
            dist, status, _, low_b = exact_convex_primitive_distance_certified(box, pr)
            if status != "CERTIFIED_EXACT":
                if low_b <= tol:
                    return True
            elif dist <= tol:
                return True
        return False

    def transformed(self, rot: np.ndarray, trans: np.ndarray, scale: float = 1.0) -> "ExclusionFieldUnion":
        return ExclusionFieldUnion(
            name=self.name,
            primitives=tuple(p.transformed(rot, trans, scale) for p in self.primitives),
        )


# ---------------------------------------------------------------------------
# Physical Specification Records (SI & SO(3) Covariant)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GapSpec:
    """Bounded normal placement / mating gap specification (exact SO(3) & SI covariant)."""

    name: str
    normal: np.ndarray  # unit vector (3,)
    max_gap: float      # strictly positive length in contract length units

    def transformed(self, rot: np.ndarray, scale: float = 1.0) -> "GapSpec":
        n = rot @ np.asarray(self.normal, dtype=np.float64)
        n_norm = float(np.linalg.norm(n))
        n = n / n_norm if n_norm > 1e-15 else n
        return GapSpec(name=self.name, normal=n, max_gap=float(self.max_gap) * float(scale))


@dataclass(frozen=True)
class LoadCaseSpec:
    """Service load case in consistent contract units: force (F), disp (L), stress & E (F/L^2)."""

    name: str
    force_vec: np.ndarray  # shape (3,) in contract force units (e.g. N)
    disp_allow: float      # allowable displacement in contract length units (e.g. mm)
    sigma_allow: float     # allowable stress in F / L^2 (e.g. MPa = N/mm^2)
    youngs_modulus: float  # Young's modulus in F / L^2 (e.g. MPa = N/mm^2)

    def transformed(self, rot: np.ndarray, length_scale: float = 1.0, force_scale: float = 1.0) -> "LoadCaseSpec":
        s_l = float(length_scale)
        s_f = float(force_scale)
        stress_scale = s_f / (s_l ** 2)
        return LoadCaseSpec(
            name=self.name,
            force_vec=s_f * (rot @ np.asarray(self.force_vec, dtype=np.float64)),
            disp_allow=float(self.disp_allow) * s_l,
            sigma_allow=float(self.sigma_allow) * stress_scale,
            youngs_modulus=float(self.youngs_modulus) * stress_scale,
        )


@dataclass(frozen=True)
class PrescribedClearancePair:
    """Mandatory prescribed feature vs obstacle pair for exact dimensionless clearance squeeze."""

    name: str
    feature_frame: str
    feature_primitive: OrientedBox3D | CylinderCorridor3D
    obstacle_by_state: dict[str, ExclusionFieldUnion]
    required_clearance: float

    def transformed(self, rot: np.ndarray, trans: np.ndarray, scale: float = 1.0) -> "PrescribedClearancePair":
        return PrescribedClearancePair(
            name=self.name,
            feature_frame=self.feature_frame,
            feature_primitive=self.feature_primitive.transformed(rot, trans, scale),
            obstacle_by_state={k: v.transformed(rot, trans, scale) for k, v in self.obstacle_by_state.items()},
            required_clearance=float(self.required_clearance) * float(scale),
        )


# ---------------------------------------------------------------------------
# Frozen Canonical V5 Task Contract (100% Prior, Representation-Invariant)
# ---------------------------------------------------------------------------

VALID_RECONSTRUCTION_MODES = frozenset(
    {
        "explicit_parametric_known",
        "editable_parent_refactor",
        "free_synthesis_hinted",
        "free_synthesis_unhinted",
        "sparse_slice_from_scratch",
    }
)


@dataclass(frozen=True)
class V5TaskContract:
    """Frozen prior physical & information-supply contract for cross-family V5 difficulty scoring."""

    task_id: str
    envelope: OrientedBox3D
    param_names: tuple[str, ...] = ()
    duty_states: dict[str, dict[str, float]] = field(default_factory=lambda: {"nominal": {}})
    physical_axis_names: tuple[str, ...] = ()
    param_to_physical_matrix: tuple[tuple[float, ...], ...] | None = None
    body_ids: tuple[str, ...] = ("body_0",)
    non_shared_locked_datums: tuple[str, ...] = ()
    has_protected_datum: bool = True
    mobile_frames: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    axis_functional_groups: dict[str, frozenset[str]] = field(default_factory=dict)
    exclusion_fields: dict[str, dict[str, ExclusionFieldUnion]] = field(default_factory=dict)
    gap_specs: tuple[GapSpec, ...] = ()
    volume_cap: float | None = None
    mass_cap: float | None = None
    density: float | None = None
    load_cases: tuple[LoadCaseSpec, ...] = ()
    prescribed_clearances: tuple[PrescribedClearancePair, ...] = ()
    datum_normals: tuple[np.ndarray, ...] = ()
    non_ortho_datum_count: int = 0
    hidden_section_feature_count: int = 0
    curved_contact_interface_count: int = 0
    curved_clearance_neighbor_count: int = 0
    reconstruction_mode: str = "explicit_parametric_known"
    topo_feature_class: int = 0
    implicit_xpart_interface_count: int = 0
    leaked_coordinate_equations: bool = False
    # Explicit per-dataset provenance & private-field dependency metadata (P0-2)
    provenance_tier: str = "public_contract_spec"
    private_field_dependency: str = "none"
    contract_geometry_status: str = "direct_contract_geometry"
    # Optional metadata fields (STRICTLY unused by difficulty formula)
    prompt_text_metadata: str = ""
    brep_face_count_metadata: int | None = None
    frozen_j_override: int | None = None
    frozen_a_override: int | None = None
    frozen_c_override: int | None = None

    def transformed(
        self,
        *,
        rot: np.ndarray | None = None,
        trans: np.ndarray | None = None,
        length_scale: float = 1.0,
        force_scale: float = 1.0,
        mass_scale: float = 1.0,
    ) -> "V5TaskContract":
        """Apply arbitrary SO(3) rigid transform + independent SI (length, force, mass) unit scaling."""
        R = np.eye(3, dtype=np.float64) if rot is None else np.asarray(rot, dtype=np.float64)
        t = np.zeros(3, dtype=np.float64) if trans is None else np.asarray(trans, dtype=np.float64)
        s_l = float(length_scale)
        s_f = float(force_scale)
        s_m = float(mass_scale)

        new_env = self.envelope.transformed(R, t, s_l)
        new_frames = {
            fname: {sl: s_l * (R @ np.asarray(vec, dtype=np.float64)) for sl, vec in smap.items()}
            for fname, smap in self.mobile_frames.items()
        }
        new_fields = {
            oname: {sl: ufield.transformed(R, t, s_l) for sl, ufield in smap.items()}
            for oname, smap in self.exclusion_fields.items()
        }
        new_gaps = tuple(g.transformed(R, s_l) for g in self.gap_specs)
        new_vcap = (float(self.volume_cap) * (s_l ** 3)) if self.volume_cap is not None else None
        new_mcap = (float(self.mass_cap) * s_m) if self.mass_cap is not None else None
        new_rho = (float(self.density) * s_m / (s_l ** 3)) if self.density is not None else None
        new_loads = tuple(lc.transformed(R, s_l, s_f) for lc in self.load_cases)
        new_clr = tuple(pc.transformed(R, t, s_l) for pc in self.prescribed_clearances)
        new_dnorms = tuple(R @ np.asarray(n, dtype=np.float64) for n in self.datum_normals)

        return V5TaskContract(
            task_id=self.task_id,
            envelope=new_env,
            param_names=self.param_names,
            duty_states={sl: dict(ov) for sl, ov in self.duty_states.items()},
            physical_axis_names=self.physical_axis_names,
            param_to_physical_matrix=self.param_to_physical_matrix,
            body_ids=self.body_ids,
            non_shared_locked_datums=self.non_shared_locked_datums,
            has_protected_datum=self.has_protected_datum,
            mobile_frames=new_frames,
            axis_functional_groups=dict(self.axis_functional_groups),
            exclusion_fields=new_fields,
            gap_specs=new_gaps,
            volume_cap=new_vcap,
            mass_cap=new_mcap,
            density=new_rho,
            load_cases=new_loads,
            prescribed_clearances=new_clr,
            datum_normals=new_dnorms,
            non_ortho_datum_count=self.non_ortho_datum_count,
            hidden_section_feature_count=self.hidden_section_feature_count,
            curved_contact_interface_count=self.curved_contact_interface_count,
            curved_clearance_neighbor_count=self.curved_clearance_neighbor_count,
            reconstruction_mode=self.reconstruction_mode,
            topo_feature_class=self.topo_feature_class,
            implicit_xpart_interface_count=self.implicit_xpart_interface_count,
            leaked_coordinate_equations=self.leaked_coordinate_equations,
            provenance_tier=self.provenance_tier,
            private_field_dependency=self.private_field_dependency,
            contract_geometry_status=self.contract_geometry_status,
            prompt_text_metadata=self.prompt_text_metadata,
            brep_face_count_metadata=self.brep_face_count_metadata,
            frozen_j_override=self.frozen_j_override,
            frozen_a_override=self.frozen_a_override,
            frozen_c_override=self.frozen_c_override,
        )

    def reparameterized(
        self,
        *,
        new_param_names: tuple[str, ...],
        transform_matrix: np.ndarray,
    ) -> "V5TaskContract":
        """Apply an invertible linear reparameterization `p' = A @ p` with renamed parameter labels."""
        k = len(self.param_names)
        if len(new_param_names) != k:
            raise ValueError(f"Expected {k} new parameter names, got {len(new_param_names)}")
        if k == 0:
            return self
        A = np.asarray(transform_matrix, dtype=np.float64)
        if A.shape != (k, k):
            raise ValueError(f"transform_matrix must have shape ({k}, {k}), got {A.shape}")
        A_inv = np.linalg.inv(A)
        phys_names = self.physical_axis_names if self.physical_axis_names else self.param_names
        if self.param_to_physical_matrix is None:
            M_old = np.eye(len(phys_names), k, dtype=np.float64)
        else:
            M_old = np.asarray(self.param_to_physical_matrix, dtype=np.float64)
        M_new = M_old @ A_inv

        new_duty: dict[str, dict[str, float]] = {}
        for sl, ov in self.duty_states.items():
            p_old = np.array([float(ov.get(pn, 0.0)) for pn in self.param_names], dtype=np.float64)
            p_new = A @ p_old
            new_duty[sl] = {new_param_names[i]: float(p_new[i]) for i in range(k)}

        return V5TaskContract(
            task_id=self.task_id,
            envelope=self.envelope,
            param_names=tuple(new_param_names),
            duty_states=new_duty,
            physical_axis_names=phys_names,
            param_to_physical_matrix=tuple(tuple(float(x) for x in row) for row in M_new),
            body_ids=self.body_ids,
            non_shared_locked_datums=self.non_shared_locked_datums,
            has_protected_datum=self.has_protected_datum,
            mobile_frames=self.mobile_frames,
            axis_functional_groups=dict(self.axis_functional_groups),
            exclusion_fields=self.exclusion_fields,
            gap_specs=self.gap_specs,
            volume_cap=self.volume_cap,
            mass_cap=self.mass_cap,
            density=self.density,
            load_cases=self.load_cases,
            prescribed_clearances=self.prescribed_clearances,
            datum_normals=self.datum_normals,
            non_ortho_datum_count=self.non_ortho_datum_count,
            hidden_section_feature_count=self.hidden_section_feature_count,
            curved_contact_interface_count=self.curved_contact_interface_count,
            curved_clearance_neighbor_count=self.curved_clearance_neighbor_count,
            reconstruction_mode=self.reconstruction_mode,
            topo_feature_class=self.topo_feature_class,
            implicit_xpart_interface_count=self.implicit_xpart_interface_count,
            leaked_coordinate_equations=self.leaked_coordinate_equations,
            provenance_tier=self.provenance_tier,
            private_field_dependency=self.private_field_dependency,
            contract_geometry_status=self.contract_geometry_status,
            prompt_text_metadata=self.prompt_text_metadata,
            brep_face_count_metadata=self.brep_face_count_metadata,
            frozen_j_override=self.frozen_j_override,
            frozen_a_override=self.frozen_a_override,
            frozen_c_override=self.frozen_c_override,
        )


# ---------------------------------------------------------------------------
# Physical Pullback & Graph-Connected-Component SO(3)-Invariant Oblique Counter
# ---------------------------------------------------------------------------

def _pullback_duty_states(contract: V5TaskContract) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    """Map every duty state to canonical physical intervention coordinates `phi_phys(s)`."""
    phys_names = contract.physical_axis_names if contract.physical_axis_names else contract.param_names
    n_phys = len(phys_names)
    n_par = len(contract.param_names)
    if n_phys == 0 or n_par == 0:
        return phys_names, {sl: np.zeros(n_phys, dtype=np.float64) for sl in contract.duty_states}
    if contract.param_to_physical_matrix is None:
        M = np.eye(n_phys, n_par, dtype=np.float64)
    else:
        M = np.asarray(contract.param_to_physical_matrix, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for sl, ov in contract.duty_states.items():
        p_vec = np.array([float(ov.get(pn, 0.0)) for pn in contract.param_names], dtype=np.float64)
        out[sl] = M @ p_vec
    return phys_names, out


def _active_axis_indices(phi_vec: np.ndarray, tol: float = 1e-9) -> set[int]:
    return {i for i, v in enumerate(phi_vec) if abs(float(v)) > tol}


def _count_non_orthogonal_datums(contract: V5TaskContract) -> int:
    """Zero-world-axis, list-permutation-invariant AND SO(3)-invariant oblique datum counter (P0-4.3).

    Algorithm:
      1. Normalize all non-zero datum normals to unit vectors.
      2. Build undirected similarity graph with edge (i, j) iff `|n_i . n_j| >= 1.0 - 1e-6`.
      3. Find connected components; for each component C, compute the principal unit eigenvector of
         `S_C = sum_{n in C} (n outer n)` (100% order-independent, sign-independent, SO(3)-equivariant).
      4. If <= 1 canonical unit normal remains, return 0.
      5. Generate candidate orthonormal frames EXCLUSIVELY from ordered pairs `(u_i, u_j)` of
         non-collinear canonical normals via Gram-Schmidt (`e1 = u_i`, `e2 = unit(u_j - (u_j.e1)e1)`,
         `e3 = e1 x e2`) — ZERO world-axis fallbacks!
      6. A normal `n` is aligned with frame `F = {e1, e2, e3}` iff its smallest angular sine to an
         axis satisfies `min_k sqrt(max(0, 1 - (n . e_k)^2)) <= 1e-4` (linear angular tolerance
         `1e-4 rad`, consistent with `|n . e_j| <= 1e-4` orthogonality — fixes Astra's 0.008 rad case!).
      7. Return the GLOBAL MINIMUM count of unaligned (oblique) normals across all candidate frames.
    """
    if not contract.datum_normals:
        return max(0, int(contract.non_ortho_datum_count))

    raw_units: list[np.ndarray] = []
    for raw_n in contract.datum_normals:
        v = np.asarray(raw_n, dtype=np.float64)
        nv = float(np.linalg.norm(v))
        if nv > 1e-15:
            raw_units.append(v / nv)

    n_raw = len(raw_units)
    if n_raw <= 1:
        return 0

    # Connected components of undirected collinearity graph (|n_i . n_j| >= 1 - 1e-6)
    U_raw = np.vstack(raw_units)  # (n_raw, 3)
    sim = np.abs(U_raw @ U_raw.T) >= (1.0 - 1e-6)
    visited = [False] * n_raw
    unique_norms: list[np.ndarray] = []

    for start in range(n_raw):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = [start]
        visited[start] = True
        while queue:
            cur = queue.pop()
            comp.append(cur)
            for nxt in range(n_raw):
                if not visited[nxt] and sim[cur, nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
        # Canonical SO(3)-equivariant & permutation-invariant undirected representative:
        # principal eigenvector of symmetric scatter matrix S_C = sum_{n in C} n n^T
        C_vecs = U_raw[comp]
        S_mat = C_vecs.T @ C_vecs
        eigvals, eigvecs = np.linalg.eigh(S_mat)
        rep = eigvecs[:, int(np.argmax(eigvals))]
        rep = rep / max(float(np.linalg.norm(rep)), 1e-15)
        unique_norms.append(rep)

    m = len(unique_norms)
    if m <= 1:
        return 0

    N_mat = np.vstack(unique_norms)  # (m, 3)
    sin_tol = 1e-4  # Linear angular tolerance (~0.0057 deg); consistent with |n . e_j| <= 1e-4
    best_oblique = m

    # Generate candidate frames EXCLUSIVELY from ordered pairs (u_i, u_j) in N_mat (ZERO world-axis fallback!)
    for i in range(m):
        e1 = N_mat[i]
        for j in range(m):
            if i == j:
                continue
            proj = float(np.dot(N_mat[j], e1))
            v2 = N_mat[j] - proj * e1
            v2_norm = float(np.linalg.norm(v2))
            if v2_norm <= 1e-9:
                continue
            e2 = v2 / v2_norm
            e3 = np.cross(e1, e2)
            e3_norm = float(np.linalg.norm(e3))
            if e3_norm <= 1e-9:
                continue
            e3 = e3 / e3_norm

            F = np.vstack([e1, e2, e3])  # (3, 3)
            dots = np.abs(N_mat @ F.T)   # (m, 3)
            max_dot = np.clip(np.max(dots, axis=1), 0.0, 1.0)
            min_sin = np.sqrt(np.maximum(0.0, 1.0 - max_dot * max_dot))
            oblique_cnt = int(np.sum(min_sin > sin_tol))
            if oblique_cnt < best_oblique:
                best_oblique = oblique_cnt

    return best_oblique


# ---------------------------------------------------------------------------
# Sound 3-State 3D Physical Joint-Exposure Pullback Operator
# ---------------------------------------------------------------------------

def detect_physical_joint_exposure(
    contract: V5TaskContract,
    *,
    resolution_rel_scale: float = 1.0e-4,
    grid_per_axis: int = 13,
) -> dict[str, Any]:
    r"""Sound 3-state physical joint exposure detector via rigid-frame pullback:

        D_{fo}(s) = H_f(s)^{-1} K_o(s)   (clipped to common pulled-back envelope E_common)
        j = 1{ exists f, o, s: int( D_{fo}(s) \ Union_{u in U} D_{fo}(u) ) != empty }
    """
    V_env = contract.envelope.volume()
    L_char = max(float(V_env ** (1.0 / 3.0)), 1e-15)
    r_min = float(resolution_rel_scale * L_char)
    seam_tol = 1e-9 * L_char

    _, phi_by_state = _pullback_duty_states(contract)
    joint_labels: list[str] = [
        sl for sl, phi in phi_by_state.items() if len(_active_axis_indices(phi)) >= 2
    ]

    if not joint_labels:
        return {
            "j": 0,
            "certification_status": "CERTIFIED_J0_NO_JOINT_STATE",
            "unresolved_at_resolution": False,
            "resolution_rel_scale": float(resolution_rel_scale),
            "resolution_radius": float(r_min),
            "certified_proofs": [],
            "n_joint_states_checked": 0,
            "reason": "No registered multi-axis joint states in duty set S",
        }

    proofs: list[dict[str, Any]] = []
    env = contract.envelope

    for jl in joint_labels:
        j_axes = _active_axis_indices(phi_by_state[jl])
        u_labels = [sl for sl, phi in phi_by_state.items() if len(_active_axis_indices(phi)) == 0]
        if not u_labels:
            continue
        for sl, phi in phi_by_state.items():
            s_axes = _active_axis_indices(phi)
            if len(s_axes) == 1 and s_axes.issubset(j_axes):
                u_labels.append(sl)

        if len(u_labels) <= 1:
            continue

        all_states = u_labels + [jl]
        frame_items: list[tuple[str, dict[str, np.ndarray]]] = list(contract.mobile_frames.items())
        if not frame_items:
            frame_items = [("static_frame", {sl: np.zeros(3, dtype=np.float64) for sl in all_states})]

        for fname, f_shifts in frame_items:
            if not all(sl in f_shifts for sl in all_states):
                continue
            tf_j = np.asarray(f_shifts[jl], dtype=np.float64)

            lo_loc = np.full(3, -1e30, dtype=np.float64)
            hi_loc = np.full(3, 1e30, dtype=np.float64)
            for sl in all_states:
                tf_loc = env.axes @ np.asarray(f_shifts[sl], dtype=np.float64)
                lo_loc = np.maximum(lo_loc, -env.half_extents - tf_loc)
                hi_loc = np.minimum(hi_loc, env.half_extents - tf_loc)
            lo_safe = lo_loc + r_min
            hi_safe = hi_loc - r_min
            if np.any(hi_safe <= lo_safe):
                continue

            for oname, o_fields in contract.exclusion_fields.items():
                if not all(sl in o_fields for sl in all_states):
                    continue
                field_j = o_fields[jl]
                if not field_j.intersects_box(env, margin=0.0):
                    continue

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

                g_all = _grid_in_local_box(lo_safe, hi_safe, max(9, grid_per_axis - 2))
                if g_all is not None:
                    cand_chunks.append(g_all)

                prims_j = field_j.coalesced_primitives()
                union_lo = np.full(3, 1e30, dtype=np.float64)
                union_hi = np.full(3, -1e30, dtype=np.float64)
                direct_centers: list[np.ndarray] = []

                for pr in prims_j:
                    if isinstance(pr, OrientedBox3D):
                        direct_centers.append(pr.center - tf_j)
                        lin_loc = np.linspace(-0.75, 0.75, 5)
                        gx, gy, gz = np.meshgrid(lin_loc, lin_loc, lin_loc, indexing="ij")
                        loc_sub = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * pr.half_extents[None, :]
                        cand_chunks.append((pr.center - tf_j)[None, :] + loc_sub @ pr.axes)

                        corners_w = pr.corners_world() - tf_j[None, :]
                        corners_loc = (corners_w - env.center[None, :]) @ env.axes.T
                        union_lo = np.minimum(union_lo, corners_loc.min(axis=0))
                        union_hi = np.maximum(union_hi, corners_loc.max(axis=0))
                        g_pr = _grid_in_local_box(corners_loc.min(axis=0), corners_loc.max(axis=0), grid_per_axis)
                        if g_pr is not None:
                            cand_chunks.append(g_pr)
                    elif isinstance(pr, CylinderCorridor3D):
                        direct_centers.append(pr.center_point() - tf_j)
                        p0 = pr.origin + pr.t0 * pr.axis - tf_j
                        p1 = pr.origin + pr.t1 * pr.axis - tf_j
                        ref = env.axes[0] if abs(float(np.dot(pr.axis, env.axes[0]))) < 0.9 else env.axes[1]
                        u1 = np.cross(pr.axis, ref)
                        u1 = u1 / max(float(np.linalg.norm(u1)), 1e-15)
                        u2 = np.cross(pr.axis, u1)
                        corners_w = np.asarray(
                            [
                                base_p + s1 * u1 + s2 * u2
                                for base_p in (p0, p1)
                                for s1 in (-pr.radius, pr.radius)
                                for s2 in (-pr.radius, pr.radius)
                            ],
                            dtype=np.float64,
                        )
                        corners_loc = (corners_w - env.center[None, :]) @ env.axes.T
                        union_lo = np.minimum(union_lo, corners_loc.min(axis=0))
                        union_hi = np.maximum(union_hi, corners_loc.max(axis=0))
                        g_pr = _grid_in_local_box(corners_loc.min(axis=0), corners_loc.max(axis=0), grid_per_axis)
                        if g_pr is not None:
                            cand_chunks.append(g_pr)

                if direct_centers:
                    cand_chunks.append(np.asarray(direct_centers, dtype=np.float64))
                if np.all(union_hi > union_lo):
                    g_union = _grid_in_local_box(union_lo, union_hi, grid_per_axis)
                    if g_union is not None:
                        cand_chunks.append(g_union)

                if not cand_chunks:
                    continue
                pts = np.vstack(cand_chunks)

                sd_j = field_j.signed_distance_points(pts + tf_j[None, :])
                mask_in_j = sd_j <= seam_tol
                if not np.any(mask_in_j):
                    continue
                pts_sub = pts[mask_in_j]
                sd_j_sub = sd_j[mask_in_j]

                min_sd_u = np.full(len(pts_sub), 1e30, dtype=np.float64)
                for ul in u_labels:
                    sd_u = o_fields[ul].signed_distance_points(
                        pts_sub + np.asarray(f_shifts[ul], dtype=np.float64)[None, :]
                    )
                    min_sd_u = np.minimum(min_sd_u, sd_u)

                min_env_margin = np.full(len(pts_sub), 1e30, dtype=np.float64)
                for sl in all_states:
                    sd_e = env.signed_distance_points(
                        pts_sub + np.asarray(f_shifts[sl], dtype=np.float64)[None, :]
                    )
                    min_env_margin = np.minimum(min_env_margin, -sd_e)

                valid_u = (min_sd_u >= r_min) & (min_env_margin >= r_min)
                if not np.any(valid_u):
                    continue
                cand_idxs = np.where(valid_u)[0]

                exact_single_r = np.maximum(0.0, -sd_j_sub[cand_idxs])
                raw_r = np.minimum(
                    np.minimum(exact_single_r, min_sd_u[cand_idxs]),
                    min_env_margin[cand_idxs],
                )
                order_a = cand_idxs[np.argsort(-raw_r)[:8]]
                order_b = cand_idxs[
                    np.argsort(-np.minimum(min_sd_u[cand_idxs], min_env_margin[cand_idxs]))[:8]
                ]

                best_proof: dict[str, Any] | None = None
                best_r_cert = 0.0
                for idx in list(dict.fromkeys(list(order_a) + list(order_b))):
                    p_nom = pts_sub[idx]
                    p_j = p_nom + tf_j
                    r_upper = float(min(min_sd_u[idx], min_env_margin[idx]))
                    if r_upper < r_min or r_upper <= best_r_cert:
                        continue

                    r_single = min(r_upper, field_j.max_exact_single_primitive_ball_radius(p_j))
                    if len(prims_j) == 1:
                        r_cert = r_single
                    else:
                        if r_single >= r_upper - 1e-12 * L_char:
                            r_cert = r_single
                        else:
                            lo_r = max(r_single, 0.0)
                            if lo_r < r_min and not field_j.contains_ball(p_j, r_min, frame_axes=env.axes):
                                continue
                            lo_r = max(lo_r, r_min)
                            hi_r = r_upper
                            for _ in range(12):
                                mid = 0.5 * (lo_r + hi_r)
                                if field_j.contains_ball(p_j, mid, frame_axes=env.axes):
                                    lo_r = mid
                                else:
                                    hi_r = mid
                            r_cert = lo_r

                    if (
                        r_cert >= r_min
                        and field_j.contains_ball(p_j, r_cert, frame_axes=env.axes)
                        and all(
                            o_fields[ul].clears_ball(p_nom + np.asarray(f_shifts[ul], dtype=np.float64), r_cert)
                            for ul in u_labels
                        )
                    ):
                        if r_cert > best_r_cert:
                            best_r_cert = r_cert
                            best_proof = {
                                "joint_state": jl,
                                "mobile_frame": fname,
                                "exclusion_field": oname,
                                "nominal_probe": [round(float(x), 6) for x in p_nom],
                                "certified_ball_radius": round(float(r_cert), 6),
                                "certified_ball_rel_scale": round(float(r_cert / L_char), 6),
                                "min_single_clearance_margin_rel": round(float(min_sd_u[idx] / L_char), 6),
                                "min_envelope_margin_rel": round(float(min_env_margin[idx] / L_char), 6),
                            }
                if best_proof is not None:
                    proofs.append(best_proof)

    if proofs:
        return {
            "j": 1,
            "certification_status": "CERTIFIED_J1",
            "unresolved_at_resolution": False,
            "resolution_rel_scale": float(resolution_rel_scale),
            "resolution_radius": float(r_min),
            "certified_proofs": proofs,
            "n_joint_states_checked": len(joint_labels),
        }

    return {
        "j": 0,
        "certification_status": "UNRESOLVED_AT_RESOLUTION",
        "unresolved_at_resolution": True,
        "resolution_rel_scale": float(resolution_rel_scale),
        "resolution_radius": float(r_min),
        "certified_proofs": [],
        "n_joint_states_checked": len(joint_labels),
        "reason": f"No joint-only open ball of radius >= {r_min:.6g} certified at resolution {resolution_rel_scale:g}",
    }


# ---------------------------------------------------------------------------
# Prescribed Mandatory-Feature Clearance Squeeze (Certified 3D GJK Distance)
# ---------------------------------------------------------------------------

def _distance_primitive_to_union_certified(
    prim: OrientedBox3D | CylinderCorridor3D,
    shift: np.ndarray,
    union: ExclusionFieldUnion,
    frame_axes: np.ndarray | None = None,
) -> tuple[float, str]:
    """Certified exact GJK distance from transported mandatory feature to obstacle union."""
    if not union.primitives:
        return 1e18, "CERTIFIED_EXACT"
    sh = np.asarray(shift, dtype=np.float64)
    shifted_prim = prim.transformed(np.eye(3, dtype=np.float64), sh, 1.0)
    best_d = float("inf")
    any_unresolved = False
    for obs_pr in union.primitives:
        d_val, status, _, _ = exact_convex_primitive_distance_certified(shifted_prim, obs_pr)
        if status != "CERTIFIED_EXACT":
            any_unresolved = True
        if d_val < best_d:
            best_d = d_val
        if best_d == 0.0 and status == "CERTIFIED_EXACT":
            return 0.0, "CERTIFIED_EXACT"
    return float(best_d), ("UNRESOLVED_AT_RESOLUTION" if any_unresolved else "CERTIFIED_EXACT")


def _distance_primitive_to_union(
    prim: OrientedBox3D | CylinderCorridor3D,
    shift: np.ndarray,
    union: ExclusionFieldUnion,
    frame_axes: np.ndarray | None = None,
) -> float:
    d, _ = _distance_primitive_to_union_certified(prim, shift, union, frame_axes)
    return d


def _compute_prescribed_clearance_squeeze(contract: V5TaskContract) -> tuple[float, float, str]:
    """Compute dimensionless clearance squeeze `C_clr`, `rho_clr_max`, and GJK certification status."""
    if not contract.prescribed_clearances:
        return 0.0, 0.0, "CERTIFIED_EXACT"
    env = contract.envelope
    state_labels = list(contract.duty_states.keys()) or ["nominal"]
    rho_max = 0.0
    overall_status = "CERTIFIED_EXACT"

    for pair in contract.prescribed_clearances:
        c_req = float(pair.required_clearance)
        if c_req <= 0.0:
            continue
        for sl in state_labels:
            if pair.feature_frame == "static":
                shift = np.zeros(3, dtype=np.float64)
            else:
                fmap = contract.mobile_frames.get(pair.feature_frame)
                if fmap is None or sl not in fmap:
                    continue
                shift = np.asarray(fmap[sl], dtype=np.float64)
            obs = pair.obstacle_by_state.get(sl) or pair.obstacle_by_state.get("static")
            if obs is None:
                continue
            if not obs.intersects_box(env, margin=c_req):
                continue
            dist_fo, st = _distance_primitive_to_union_certified(pair.feature_primitive, shift, obs, env.axes)
            if st != "CERTIFIED_EXACT":
                overall_status = "UNRESOLVED_AT_RESOLUTION"
            rho = c_req / max(dist_fo, c_req / 16.0)
            if rho > rho_max:
                rho_max = rho

    c_clr = float(math.log2(1.0 + rho_max)) if rho_max > 0.0 else 0.0
    return c_clr, float(rho_max), overall_status


# ---------------------------------------------------------------------------
# Core V5 Difficulty Scorer (`score_contract`)
# ---------------------------------------------------------------------------

def score_contract(contract: V5TaskContract) -> dict[str, Any]:
    """Score a `V5TaskContract` strictly prior to any model run, returning `(D_struct, D_tight, D_deriv, D_v5, G)`."""
    if contract.reconstruction_mode not in VALID_RECONSTRUCTION_MODES:
        raise ValueError(
            f"Unknown reconstruction_mode={contract.reconstruction_mode!r}; "
            f"must be one of {sorted(VALID_RECONSTRUCTION_MODES)}"
        )

    V_env = contract.envelope.volume()
    if V_env <= 0.0 or not math.isfinite(V_env):
        raise ValueError(f"Envelope volume must be finite and strictly positive, got {V_env}")
    L_env = float(V_env ** (1.0 / 3.0))

    # =========================================================================
    # AXIS 1: D_struct (Structural Coupling & Change-Propagation Complexity)
    # =========================================================================
    phys_names, phi_by_state = _pullback_duty_states(contract)

    active_axes_union: set[int] = set()
    q_max = 0
    for phi in phi_by_state.values():
        act = _active_axis_indices(phi)
        active_axes_union |= act
        if len(act) > q_max:
            q_max = len(act)

    effective_axis_groups: dict[str, frozenset[str]] = {}
    for idx, pname in enumerate(phys_names):
        if idx in active_axes_union:
            effective_axis_groups[pname] = frozenset(contract.axis_functional_groups.get(pname, frozenset()))

    active_functional_axes = [pname for pname, gs in effective_axis_groups.items() if len(gs) >= 1]
    d_int = len(active_functional_axes)
    all_affected_groups: set[str] = set()
    for gs in effective_axis_groups.values():
        all_affected_groups |= set(gs)
    g_tot = len(all_affected_groups)
    g_max = max((len(gs) for gs in effective_axis_groups.values()), default=0)

    if contract.frozen_a_override is not None:
        a = int(contract.frozen_a_override)
    else:
        a = 1 if (d_int >= 1 and contract.has_protected_datum) else 0

    if contract.frozen_c_override is not None:
        c = int(contract.frozen_c_override)
    else:
        c = 1 if (g_max >= 2 and contract.has_protected_datum) else 0

    if contract.frozen_j_override is not None:
        j = int(contract.frozen_j_override)
        joint_report: dict[str, Any] = {
            "j": j,
            "certification_status": "FROZEN_HISTORICAL_RECORD",
            "unresolved_at_resolution": False,
            "certified_proofs": [],
            "source": "frozen_contract_record",
        }
    else:
        joint_report = detect_physical_joint_exposure(contract)
        j = int(joint_report["j"])

    G = 1
    if a == 1:
        G = max(G, 2)
    if c == 1:
        G = max(G, 3)
    if c == 1 and j == 1 and q_max >= 2 and contract.has_protected_datum:
        G = 4

    structural_bits = float(a + c + j)
    propagation_term = float(
        0.5 * math.log2(1.0 + d_int)
        + 0.5 * math.log2(1.0 + g_tot)
        + 0.5 * math.log2(1.0 + max(0, q_max - 1))
    )
    n_bodies = max(1, len(set(contract.body_ids)))
    n_nsl = len(set(contract.non_shared_locked_datums)) if n_bodies >= 2 else 0
    body_ownership_term = float(math.log2(float(n_bodies)) + 0.5 * math.log2(1.0 + n_nsl))

    D_struct = float(structural_bits + propagation_term + body_ownership_term)

    # =========================================================================
    # AXIS 2: D_tight (Geometric & Physical Feasible-Region Tightness)
    # =========================================================================
    R_g = 1.0
    limiting_gap: str | None = None
    for gs in contract.gap_specs:
        if gs.max_gap <= 0.0:
            continue
        w_e = contract.envelope.width_along(gs.normal)
        ratio = max(1.0, w_e / float(gs.max_gap))
        if ratio > R_g:
            R_g = ratio
            limiting_gap = gs.name
    P_g = float(math.log2(R_g)) if R_g > 1.0 else 0.0
    placement_precision_term = float(math.log2(1.0 + P_g))

    vol_caps: list[float] = []
    if contract.volume_cap is not None and float(contract.volume_cap) > 0.0:
        vol_caps.append(float(contract.volume_cap))
    if (
        contract.mass_cap is not None
        and float(contract.mass_cap) > 0.0
        and contract.density is not None
        and float(contract.density) > 0.0
    ):
        vol_caps.append(float(contract.mass_cap) / float(contract.density))

    U_eff = min([V_env] + vol_caps) if vol_caps else V_env
    R_v = float(V_env / U_eff) if U_eff < V_env else 1.0
    V_c = float(math.log2(R_v)) if R_v > 1.0 else 0.0
    volume_cap_term = V_c

    r_F = 0
    pi_sigma_max = 0.0
    pi_u_max = 0.0
    eta_sigma_max = 0.0
    eta_u_max = 0.0
    elasticity_sidecars: list[dict[str, Any]] = []
    if contract.load_cases:
        F_mat = np.vstack([np.asarray(lc.force_vec, dtype=np.float64) for lc in contract.load_cases])
        svals = np.linalg.svd(F_mat, compute_uv=False)
        max_sv = float(svals[0]) if len(svals) > 0 else 0.0
        if max_sv > 1e-15:
            r_F = int(np.sum(svals > 1e-9 * max_sv))
        L_mat = float(U_eff ** (1.0 / 3.0))
        for lc in contract.load_cases:
            f_mag = float(np.linalg.norm(lc.force_vec))
            pi_sig = f_mag / max(float(lc.sigma_allow) * (L_env ** 2), 1e-30)
            pi_u = f_mag / max(float(lc.youngs_modulus) * L_env * float(lc.disp_allow), 1e-30)
            pi_sig_mat = f_mag / max(float(lc.sigma_allow) * (L_mat ** 2), 1e-30)
            pi_u_mat = f_mag / max(float(lc.youngs_modulus) * L_mat * float(lc.disp_allow), 1e-30)
            eta_sig = math.sqrt(max(0.0, pi_sig_mat))
            eta_u = max(0.0, pi_u_mat) ** (1.0 / 3.0)

            pi_sigma_max = max(pi_sigma_max, pi_sig)
            pi_u_max = max(pi_u_max, pi_u)
            eta_sigma_max = max(eta_sigma_max, eta_sig)
            eta_u_max = max(eta_u_max, eta_u)
            elasticity_sidecars.append(
                {
                    "name": lc.name,
                    "pi_sigma": round(pi_sig, 8),
                    "pi_u": round(pi_u, 8),
                    "eta_sigma_mat": round(eta_sig, 8),
                    "eta_u_mat": round(eta_u, 8),
                }
            )

    if r_F > 0:
        mechanics_term = float(
            math.log2(1.0 + r_F)
            + math.log2(1.0 + eta_sigma_max)
            + math.log2(1.0 + eta_u_max)
        )
    else:
        mechanics_term = 0.0

    clearance_squeeze_term, rho_clr_max, clearance_status = _compute_prescribed_clearance_squeeze(contract)
    D_tight = float(placement_precision_term + volume_cap_term + mechanics_term + clearance_squeeze_term)

    # =========================================================================
    # AXIS 3: D_deriv (Public-to-Implicit Geometric Extraction & Spatial Derivation)
    # =========================================================================
    raw_k_oblique = _count_non_orthogonal_datums(contract)
    raw_k_hidden = max(0, int(contract.hidden_section_feature_count))
    k_curved_contact = max(0, int(contract.curved_contact_interface_count))
    k_curved_clr = max(0, int(contract.curved_clearance_neighbor_count))
    k_topo = max(0, int(contract.topo_feature_class))
    k_xpart = max(0, int(contract.implicit_xpart_interface_count))

    if contract.leaked_coordinate_equations:
        k_oblique_eff = 0.0
        k_hidden_eff = 0.0
        k_curved_eff = 0.25 * float(k_curved_clr)
    else:
        k_oblique_eff = float(raw_k_oblique)
        k_hidden_eff = float(raw_k_hidden)
        k_curved_eff = float(k_curved_contact) + 0.5 * float(k_curved_clr)

    oblique_term = float(math.log2(1.0 + k_oblique_eff))
    hidden_feature_term = float(math.log2(1.0 + k_hidden_eff))
    curved_iface_term = float(math.log2(1.0 + k_curved_eff))

    mode = contract.reconstruction_mode
    if mode == "explicit_parametric_known":
        synthesis_term = 0.0
    elif mode == "editable_parent_refactor":
        synthesis_term = float(0.5 * math.log2(1.0 + k_topo))
    elif mode == "free_synthesis_hinted":
        synthesis_term = float(0.5 * math.log2(2.0 + k_topo))
    elif mode == "free_synthesis_unhinted":
        multiload_bonus = 1 if r_F >= 2 else 0
        synthesis_term = float(math.log2(2.0 + k_topo + multiload_bonus))
    elif mode == "sparse_slice_from_scratch":
        synthesis_term = float(2.0 + math.log2(1.0 + k_topo))
    else:
        raise AssertionError(f"Unhandled mode: {mode}")

    implicit_xpart_term = float(0.5 * math.log2(1.0 + k_xpart))
    D_deriv = float(
        oblique_term
        + hidden_feature_term
        + curved_iface_term
        + synthesis_term
        + implicit_xpart_term
    )

    D_v5 = float(D_struct + D_tight + D_deriv)
    D_v5_l2 = float(math.sqrt(D_struct ** 2 + D_tight ** 2 + D_deriv ** 2))

    # Propagate any unresolved geometry status cleanly to top level!
    geometry_unresolved = bool(
        joint_report.get("unresolved_at_resolution", False) or (clearance_status != "CERTIFIED_EXACT")
    )

    return {
        "task_id": contract.task_id,
        "D_struct": D_struct,
        "D_tight": D_tight,
        "D_deriv": D_deriv,
        "D_v5": D_v5,
        "G": G,
        "tier_label": f"L{G}",
        "provenance_tier": contract.provenance_tier,
        "private_field_dependency": contract.private_field_dependency,
        "contract_geometry_status": contract.contract_geometry_status,
        "geometry_certification_status": "UNRESOLVED_AT_RESOLUTION" if geometry_unresolved else "CERTIFIED",
        "coordinates": {
            "a": a,
            "c": c,
            "j": j,
            "P_g": P_g,
            "V_c": V_c,
            "r_F": r_F,
            "q": q_max,
            "d_int": d_int,
            "g_tot": g_tot,
            "g_max": g_max,
            "n_bodies": n_bodies,
            "n_nonshared_locked_datums": n_nsl,
            "k_oblique": k_oblique_eff,
            "k_hidden_feat": k_hidden_eff,
            "k_curved_iface": k_curved_eff,
            "k_topo_features": k_topo,
            "k_implicit_xpart": k_xpart,
            "reconstruction_mode": mode,
            "leaked_coordinate_equations": bool(contract.leaked_coordinate_equations),
        },
        "submetrics": {
            "structural_bits": structural_bits,
            "propagation_term": propagation_term,
            "body_ownership_term": body_ownership_term,
            "placement_precision_term": placement_precision_term,
            "volume_cap_term": volume_cap_term,
            "mechanics_term": mechanics_term,
            "clearance_squeeze_term": clearance_squeeze_term,
            "clearance_certification_status": clearance_status,
            "oblique_term": oblique_term,
            "hidden_feature_term": hidden_feature_term,
            "curved_iface_term": curved_iface_term,
            "synthesis_term": synthesis_term,
            "implicit_xpart_term": implicit_xpart_term,
            "R_g": R_g,
            "R_v": R_v,
            "limiting_gap": limiting_gap,
            "pi_sigma_max": pi_sigma_max,
            "pi_u_max": pi_u_max,
            "eta_sigma_max": eta_sigma_max,
            "eta_u_max": eta_u_max,
            "rho_clearance_max": rho_clr_max,
            "elasticity_sidecars": elasticity_sidecars,
            "joint_exposure": joint_report,
            "D_v5_l2_norm": D_v5_l2,
        },
    }


# ---------------------------------------------------------------------------
# Strict V5 Source-Contract Value & Callout Validator (P0-3 Hardened)
# ---------------------------------------------------------------------------

def _oblique_normal_xz(angle_deg: float) -> np.ndarray:
    rad = math.radians(float(angle_deg))
    return np.array([-math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)


def _require_non_empty_str(val: Any, context: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{context} must be a non-empty string (got {val!r}).")
    return val.strip()


def _validate_v5_contract_document(spec_doc: Any) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Strictly validate `task_spec_contract.json` values, types, and required callouts (P0-3).

    Rejects JSON `null`, empty strings, missing families/tiers, missing T1 oblique+ECO callouts,
    empty `eco_parameters`, and empty `gauge_and_load_requirements` BEFORE constructing any ladder/exemplar!
    """
    if not isinstance(spec_doc, dict) or not spec_doc:
        raise ValueError("V5 contract document must be a non-empty JSON object.")

    families_raw = spec_doc.get("task_families")
    if not isinstance(families_raw, list) or not families_raw:
        raise ValueError("V5 contract document missing non-empty `task_families` list.")

    fam_by_id: dict[str, dict[str, Any]] = {}
    for fam in families_raw:
        if not isinstance(fam, dict) or not isinstance(fam.get("family_id"), str) or not fam["family_id"].strip():
            raise ValueError("Each entry in `task_families` must be a dict with non-empty string `family_id`.")
        fid = fam["family_id"].strip()
        entry_l1 = fam.get("entry_threshold_l1")
        if not isinstance(entry_l1, dict):
            raise ValueError(f"Family {fid!r} missing `entry_threshold_l1` dict.")
        gate_text = _require_non_empty_str(entry_l1.get("minimum_3d_gate"), f"Family {fid!r}.entry_threshold_l1.minimum_3d_gate")

        ladder = fam.get("ladder_progression")
        if not isinstance(ladder, dict):
            raise ValueError(f"Family {fid!r} missing `ladder_progression` dict.")
        l1_text = ""
        for tier in REQUIRED_V5_TIERS:
            t_txt = _require_non_empty_str(ladder.get(tier), f"Family {fid!r}.ladder_progression[{tier!r}]")
            if tier == "L1":
                l1_text = t_txt

        # Verify V5_T1 explicit oblique-datum + ECO callouts in both minimum_3d_gate and L1 ladder text!
        if fid == "V5_T1_DRAWING_PARAM_ECO":
            for label, txt in (("minimum_3d_gate", gate_text), ("ladder_progression['L1']", l1_text)):
                low = txt.lower()
                has_oblique = any(k in low for k in ("斜", "非正交", "oblique", "non_ortho", "non-ortho"))
                has_eco = "eco" in low
                if not (has_oblique and has_eco):
                    raise ValueError(
                        f"V5_T1 {label} must explicitly specify both oblique/non-orthogonal datum and ECO (got {txt!r})."
                    )
        fam_by_id[fid] = fam

    missing_fams = [fid for fid in REQUIRED_V5_FAMILY_IDS if fid not in fam_by_id]
    if missing_fams:
        raise ValueError(f"V5 contract document missing required task_families: {missing_fams}")

    samples_raw = spec_doc.get("sample_specs")
    if not isinstance(samples_raw, list) or not samples_raw:
        raise ValueError("V5 contract document missing non-empty `sample_specs` list.")

    samples_by_fam: dict[str, list[dict[str, Any]]] = {fid: [] for fid in REQUIRED_V5_FAMILY_IDS}
    for sample in samples_raw:
        if not isinstance(sample, dict):
            raise ValueError("Each entry in `sample_specs` must be a dict.")
        sid = _require_non_empty_str(sample.get("sample_id"), "sample_specs[].sample_id")
        sfid = _require_non_empty_str(sample.get("family_id"), f"sample {sid!r}.family_id")
        if sfid not in fam_by_id:
            raise ValueError(f"Sample spec {sid!r} references unknown family_id {sfid!r}.")
        _require_non_empty_str(sample.get("target_tier"), f"sample {sid!r}.target_tier")
        _require_non_empty_str(sample.get("track"), f"sample {sid!r}.track")

        baic_parts = sample.get("baic_parts")
        if not isinstance(baic_parts, list) or not baic_parts:
            raise ValueError(f"Sample spec {sid!r} must have non-empty `baic_parts` list.")

        eco_params = sample.get("eco_parameters")
        if not isinstance(eco_params, list) or not eco_params:
            raise ValueError(f"Sample spec {sid!r} must have non-empty `eco_parameters` list.")
        for ep in eco_params:
            if not isinstance(ep, dict):
                raise ValueError(f"Sample spec {sid!r} has non-dict entry in `eco_parameters`.")
            _require_non_empty_str(ep.get("name"), f"sample {sid!r}.eco_parameters[].name")
            for bk in ("min_delta", "max_delta"):
                bv = ep.get(bk)
                if not isinstance(bv, (int, float)) or not math.isfinite(float(bv)):
                    raise ValueError(f"Sample spec {sid!r} eco_param {ep['name']!r} missing finite numeric `{bk}`.")

        reqs = sample.get("gauge_and_load_requirements")
        if not isinstance(reqs, dict) or not any(v is not None for v in reqs.values()):
            raise ValueError(f"Sample spec {sid!r} must have non-empty `gauge_and_load_requirements` dict.")

        samples_by_fam[sfid].append(sample)

    for fid in REQUIRED_V5_FAMILY_IDS:
        if not samples_by_fam[fid]:
            raise ValueError(f"V5 contract document missing exemplar in `sample_specs` for family {fid!r}.")

    return fam_by_id, samples_by_fam


def _build_v5_t1_ladder_contracts(
    fam_spec: dict[str, Any] | None = None,
    exemplar: dict[str, Any] | None = None,
) -> list[tuple[str, str, V5TaskContract]]:
    """Build V5_T1 L1..L4 contracts strictly from validated exemplar fields (ZERO fabricated drivers!)."""
    if exemplar is not None:
        reqs = exemplar.get("gauge_and_load_requirements")
        eco_list = exemplar.get("eco_parameters")
        if not isinstance(reqs, dict) or not isinstance(eco_list, list) or not eco_list:
            raise ValueError("V5_T1 exemplar missing required `gauge_and_load_requirements` or `eco_parameters`.")
        ang_raw = reqs.get("oblique_datum_angle_deg")
        ret_raw = reqs.get("retention_max_drift_mm")
        if not isinstance(ang_raw, (int, float)) or float(ang_raw) <= 0.0:
            raise ValueError(f"V5_T1 exemplar missing positive `oblique_datum_angle_deg` (got {ang_raw!r}).")
        if not isinstance(ret_raw, (int, float)) or float(ret_raw) <= 0.0:
            raise ValueError(f"V5_T1 exemplar missing positive `retention_max_drift_mm` (got {ret_raw!r}).")
        oblique_deg = float(ang_raw)
        ret_drift = float(ret_raw)
        p_flange = next((e for e in eco_list if "flange" in str(e.get("name", ""))), None)
        p_pitch = next((e for e in eco_list if "pitch" in str(e.get("name", ""))), None)
        if p_flange is None or p_pitch is None:
            raise ValueError("V5_T1 exemplar must declare both a flange ECO parameter and an oblique pitch ECO parameter.")
        flange_name = str(p_flange["name"])
        flange_hi = float(p_flange["max_delta"])
        flange_lo = float(p_flange["min_delta"])
        pitch_name = str(p_pitch["name"])
        pitch_hi = float(p_pitch["max_delta"])
        pitch_lo = float(p_pitch["min_delta"])
    else:
        # Direct unit-test helper invocation without JSON doc
        oblique_deg, ret_drift = 22.5, 0.15
        flange_name, flange_hi, flange_lo = "flange_thickness_delta_mm", 2.0, -1.5
        pitch_name, pitch_hi, pitch_lo = "oblique_bore_pitch_delta_mm", 8.0, -6.0

    env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 120.0, 64.0, 64.0))
    n_datum_a = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_datum_b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    n_oblique_c = _oblique_normal_xz(oblique_deg)
    n_oblique_d = _oblique_normal_xz(-oblique_deg)
    gap_a = GapSpec("datum_A_base", n_datum_a, 0.25)
    gap_ret = GapSpec("datum_AB_retention", n_datum_a, ret_drift)

    duty_l1 = {
        "nominal": {flange_name: 0.0},
        "eco_flange_pos": {flange_name: flange_hi},
        "eco_flange_neg": {flange_name: flange_lo},
    }
    c_l1 = V5TaskContract(
        task_id="V5_T1_L1_OBLIQUE_SOLID",
        envelope=env,
        param_names=(flange_name,),
        duty_states=duty_l1,
        has_protected_datum=True,
        axis_functional_groups={flange_name: frozenset({"base_flange_thickness"})},
        gap_specs=(gap_a,),
        datum_normals=(n_datum_a, n_datum_b, n_oblique_c),
        hidden_section_feature_count=0,
        reconstruction_mode="explicit_parametric_known",
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l2 = {
        "nominal": {pitch_name: 0.0},
        "eco_pitch_pos": {pitch_name: pitch_hi},
        "eco_pitch_neg": {pitch_name: pitch_lo},
    }
    c_l2 = V5TaskContract(
        task_id="V5_T1_L2_LOCAL_OBLIQUE_SECTION",
        envelope=env,
        param_names=(pitch_name,),
        duty_states=duty_l2,
        has_protected_datum=True,
        axis_functional_groups={pitch_name: frozenset({"oblique_bore_group"})},
        gap_specs=(gap_a, gap_ret),
        datum_normals=(n_datum_a, n_datum_b, n_oblique_c),
        hidden_section_feature_count=1,
        reconstruction_mode="explicit_parametric_known",
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    c_l3 = V5TaskContract(
        task_id="V5_T1_L3_PROPAGATED_OBLIQUE",
        envelope=env,
        param_names=(pitch_name,),
        duty_states=duty_l2,
        has_protected_datum=True,
        axis_functional_groups={
            pitch_name: frozenset({"oblique_bore_group", "section_relief_pocket_wall"})
        },
        gap_specs=(gap_a, gap_ret),
        volume_cap=165000.0,
        datum_normals=(n_datum_a, n_datum_b, n_oblique_c),
        hidden_section_feature_count=1,
        reconstruction_mode="explicit_parametric_known",
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l4 = {
        "nominal": {pitch_name: 0.0, "bridge_z_delta_mm": 0.0},
        "eco_pitch_pos": {pitch_name: pitch_hi, "bridge_z_delta_mm": 0.0},
        "eco_pitch_neg": {pitch_name: pitch_lo, "bridge_z_delta_mm": 0.0},
        "eco_z_pos": {pitch_name: 0.0, "bridge_z_delta_mm": 6.0},
        "eco_z_neg": {pitch_name: 0.0, "bridge_z_delta_mm": -5.0},
        "joint_max_reach": {pitch_name: pitch_hi, "bridge_z_delta_mm": 6.0},
    }
    rad = math.radians(oblique_deg)
    mobile_l4 = {
        "oblique_bore_frame": {
            sl: np.array(
                [
                    ov[pitch_name] * math.cos(rad),
                    0.0,
                    ov[pitch_name] * math.sin(rad) + ov["bridge_z_delta_mm"],
                ],
                dtype=np.float64,
            )
            for sl, ov in duty_l4.items()
        }
    }
    keepout_box = OrientedBox3D.from_aabb((102.0, 0.0, 54.0, 130.0, 64.0, 80.0)).expanded(1.5)
    excl_l4 = {
        "overhead_interface_keepout": {
            sl: ExclusionFieldUnion("overhead_interface_keepout", (keepout_box,))
            for sl in duty_l4
        }
    }
    c_l4 = V5TaskContract(
        task_id="V5_T1_L4_JOINT_OBLIQUE_BRIDGE",
        envelope=env,
        param_names=(pitch_name, "bridge_z_delta_mm"),
        duty_states=duty_l4,
        has_protected_datum=True,
        mobile_frames=mobile_l4,
        axis_functional_groups={
            pitch_name: frozenset({"oblique_bore_group", "section_relief_pocket_wall"}),
            "bridge_z_delta_mm": frozenset({"oblique_bore_group", "secondary_bridge_interface"}),
        },
        exclusion_fields=excl_l4,
        gap_specs=(gap_a, gap_ret),
        volume_cap=165000.0,
        datum_normals=(n_datum_a, n_datum_b, n_oblique_c, n_oblique_d),
        hidden_section_feature_count=1,
        reconstruction_mode="explicit_parametric_known",
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )
    return [
        ("V5_T1_DRAWING_PARAM_ECO", "L1", c_l1),
        ("V5_T1_DRAWING_PARAM_ECO", "L2", c_l2),
        ("V5_T1_DRAWING_PARAM_ECO", "L3", c_l3),
        ("V5_T1_DRAWING_PARAM_ECO", "L4", c_l4),
    ]


def _build_v5_t2_ladder_contracts(
    fam_spec: dict[str, Any] | None = None,
    exemplar: dict[str, Any] | None = None,
) -> list[tuple[str, str, V5TaskContract]]:
    """Build V5_T2 L1..L4 contracts anchored to the validated V5 T2 curved BAIC exemplar."""
    reqs = (exemplar or {}).get("gauge_and_load_requirements", {})
    eco_list = (exemplar or {}).get("eco_parameters", [])
    clr_min = float(reqs.get("neighbor_clearance_min_mm", 0.25))
    vol_hi = float(reqs.get("volume_range_mm3", [32000.0, 220000.0])[1])
    w_rad = float(reqs.get("wrench_corridor_radius_mm", 8.0))
    p_x = next((e for e in eco_list if "dx" in str(e.get("name", ""))), None)
    p_z = next((e for e in eco_list if "dz" in str(e.get("name", ""))), None)
    px_name = str(p_x["name"]) if p_x else "roof_bolt_dx_mm"
    px_hi = float(p_x["max_delta"]) if p_x else 10.0
    px_lo = float(p_x["min_delta"]) if p_x else -8.0
    pz_name = str(p_z["name"]) if p_z else "bpillar_bolt_dz_mm"
    pz_hi = float(p_z["max_delta"]) if p_z else 8.0
    pz_lo = float(p_z["min_delta"]) if p_z else -10.0

    env = OrientedBox3D.from_aabb((1535.0, -750.0, 1265.0, 1715.0, -665.0, 1400.0))
    gap_curved = GapSpec("curved_flange_contact_gap", np.array([0.0, 1.0, 0.0]), clr_min)

    c_l1 = V5TaskContract(
        task_id="V5_T2_L1_CURVED_SEATING",
        envelope=env,
        param_names=(),
        duty_states={"nominal": {}},
        has_protected_datum=True,
        gap_specs=(gap_curved,),
        curved_contact_interface_count=1,
        curved_clearance_neighbor_count=0,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=1,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l2 = {
        "nominal": {pz_name: 0.0},
        "eco_z_pos": {pz_name: pz_hi},
        "eco_z_neg": {pz_name: pz_lo},
    }
    c_l2 = V5TaskContract(
        task_id="V5_T2_L2_LOCAL_POSE_AVOIDANCE",
        envelope=env,
        param_names=(pz_name,),
        duty_states=duty_l2,
        has_protected_datum=True,
        axis_functional_groups={pz_name: frozenset({"bpillar_bolt_corridor"})},
        gap_specs=(gap_curved,),
        curved_contact_interface_count=1,
        curved_clearance_neighbor_count=1,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=1,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    c_l3 = V5TaskContract(
        task_id="V5_T2_L3_MULTIFLANGE_WRENCH_SWEEP",
        envelope=env,
        param_names=(pz_name,),
        duty_states=duty_l2,
        has_protected_datum=True,
        axis_functional_groups={
            pz_name: frozenset({"bpillar_bolt_corridor", "bpillar_curved_flange"})
        },
        gap_specs=(gap_curved,),
        volume_cap=vol_hi,
        curved_contact_interface_count=2,
        curved_clearance_neighbor_count=1,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=2,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l4 = {
        "nominal": {px_name: 0.0, pz_name: 0.0},
        "eco_x_pos": {px_name: px_hi, pz_name: 0.0},
        "eco_x_neg": {px_name: px_lo, pz_name: 0.0},
        "eco_z_pos": {px_name: 0.0, pz_name: pz_hi},
        "eco_z_neg": {px_name: 0.0, pz_name: pz_lo},
        "joint_squeeze": {px_name: px_hi, pz_name: pz_hi},
    }
    mobile_l4 = {
        "roof_bolt_frame": {
            sl: np.array([ov[px_name], 0.0, 0.0], dtype=np.float64)
            for sl, ov in duty_l4.items()
        }
    }
    excl_l4 = {
        "bpillar_wrench_corridor": {
            sl: ExclusionFieldUnion(
                "bpillar_wrench_corridor",
                (
                    CylinderCorridor3D.from_params(
                        origin=[1565.0, -745.0, 1345.0 + ov[pz_name]],
                        axis=[0.0, 1.0, 0.0],
                        radius=w_rad,
                        t0=0.0,
                        t1=40.0,
                    ),
                ),
            )
            for sl, ov in duty_l4.items()
        }
    }
    c_l4 = V5TaskContract(
        task_id="V5_T2_L4_DUAL_CURVED_JOINT_SQUEEZE",
        envelope=env,
        param_names=(px_name, pz_name),
        duty_states=duty_l4,
        has_protected_datum=True,
        mobile_frames=mobile_l4,
        axis_functional_groups={
            px_name: frozenset({"roof_bolt_corridor", "roof_rail_inclined_flange"}),
            pz_name: frozenset({"bpillar_bolt_corridor", "bpillar_curved_flange"}),
        },
        exclusion_fields=excl_l4,
        gap_specs=(gap_curved,),
        volume_cap=vol_hi,
        curved_contact_interface_count=2,
        curved_clearance_neighbor_count=1,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=2,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )
    return [
        ("V5_T2_SUBASSEMBLY_SYNTHESIS", "L1", c_l1),
        ("V5_T2_SUBASSEMBLY_SYNTHESIS", "L2", c_l2),
        ("V5_T2_SUBASSEMBLY_SYNTHESIS", "L3", c_l3),
        ("V5_T2_SUBASSEMBLY_SYNTHESIS", "L4", c_l4),
    ]


def _build_v5_t3_ladder_contracts(
    fam_spec: dict[str, Any] | None = None,
    exemplar: dict[str, Any] | None = None,
) -> list[tuple[str, str, V5TaskContract]]:
    """Build V5_T3 L1..L4 contracts anchored to the validated V5 T3 dual-parent exemplar."""
    reqs = (exemplar or {}).get("gauge_and_load_requirements", {})
    baic_parts = (exemplar or {}).get("baic_parts", [])
    target_ids = tuple(str(bp["part_id"]) for bp in baic_parts if bp.get("role") == "target_part")
    bodies = target_ids if len(target_ids) >= 2 else ("VCB_B31__Part_147", "VCB_B31__Part_045")
    locked = reqs.get("locked_datums", [])
    ns_parsed = tuple(str(ld["datum_id"]) for ld in locked if str(ld.get("owner_part", "")) != "shared_both")
    non_shared = ns_parsed if len(ns_parsed) >= 2 else ("FRONT_WINDSHIELD_HEADER_FLANGE", "REAR_ROOF_BOW_MOUNT_TABS")
    lap_gap = float(reqs.get("lap_max_gap_mm", 0.30))

    env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 320.0, 180.0, 80.0))
    n_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    n_rot_crown = _oblique_normal_xz(15.0)
    gap_lap = GapSpec("flange_lap_gap", n_z, lap_gap)
    gap_lock = GapSpec("locked_datum_drift", n_y, 0.25)

    c_l1 = V5TaskContract(
        task_id="V5_T3_L1_DUAL_SOLID_NONSHARED_LOCK",
        envelope=env,
        param_names=(),
        duty_states={"nominal": {}},
        body_ids=bodies,
        non_shared_locked_datums=non_shared,
        has_protected_datum=True,
        gap_specs=(gap_lap, gap_lock),
        datum_normals=(n_z, n_y),
        reconstruction_mode="editable_parent_refactor",
        topo_feature_class=2,
        implicit_xpart_interface_count=1,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l2 = {
        "nominal": {"ditch_depth_delta_mm": 0.0},
        "eco_d_pos": {"ditch_depth_delta_mm": 6.0},
        "eco_d_neg": {"ditch_depth_delta_mm": -4.0},
    }
    c_l2 = V5TaskContract(
        task_id="V5_T3_L2_ROTATED_SEAM_FLUSH",
        envelope=env,
        param_names=("ditch_depth_delta_mm",),
        duty_states=duty_l2,
        body_ids=bodies,
        non_shared_locked_datums=non_shared,
        has_protected_datum=True,
        axis_functional_groups={"ditch_depth_delta_mm": frozenset({"seam_lap_zone"})},
        gap_specs=(gap_lap, gap_lock),
        datum_normals=(n_z, n_y, n_rot_crown),
        reconstruction_mode="editable_parent_refactor",
        topo_feature_class=2,
        implicit_xpart_interface_count=1,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l3 = {
        "nominal": {"sunroof_front_shift_dx_mm": 0.0},
        "eco_x_pos": {"sunroof_front_shift_dx_mm": 20.0},
        "eco_x_neg": {"sunroof_front_shift_dx_mm": -15.0},
    }
    c_l3 = V5TaskContract(
        task_id="V5_T3_L3_COUPLED_LAP_REDISTRIB",
        envelope=env,
        param_names=("sunroof_front_shift_dx_mm",),
        duty_states=duty_l3,
        body_ids=bodies,
        non_shared_locked_datums=non_shared,
        has_protected_datum=True,
        axis_functional_groups={
            "sunroof_front_shift_dx_mm": frozenset(
                {"seam_lap_zone", "cross_part_coaxial_bore", "multipart_mating_pair"}
            )
        },
        gap_specs=(gap_lap, gap_lock),
        datum_normals=(n_z, n_y, n_rot_crown),
        curved_clearance_neighbor_count=1,
        reconstruction_mode="editable_parent_refactor",
        topo_feature_class=2,
        implicit_xpart_interface_count=2,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l4 = {
        "nominal": {"sunroof_front_shift_dx_mm": 0.0, "sunroof_width_delta_mm": 0.0},
        "eco_x_pos": {"sunroof_front_shift_dx_mm": 20.0, "sunroof_width_delta_mm": 0.0},
        "eco_x_neg": {"sunroof_front_shift_dx_mm": -15.0, "sunroof_width_delta_mm": 0.0},
        "eco_y_pos": {"sunroof_front_shift_dx_mm": 0.0, "sunroof_width_delta_mm": 16.0},
        "eco_y_neg": {"sunroof_front_shift_dx_mm": 0.0, "sunroof_width_delta_mm": -12.0},
        "joint_corner_squeeze": {"sunroof_front_shift_dx_mm": 20.0, "sunroof_width_delta_mm": 16.0},
    }
    mobile_l4 = {
        "coupled_coaxial_corner": {
            sl: np.array([ov["sunroof_front_shift_dx_mm"], ov["sunroof_width_delta_mm"], 0.0], dtype=np.float64)
            for sl, ov in duty_l4.items()
        }
    }
    cantrail_keepout = OrientedBox3D.from_aabb((286.0, 152.0, 10.0, 330.0, 190.0, 75.0)).expanded(1.5)
    excl_l4 = {
        "cantrail_neighbor_Part_067": {
            sl: ExclusionFieldUnion("cantrail_neighbor_Part_067", (cantrail_keepout,))
            for sl in duty_l4
        }
    }
    c_l4 = V5TaskContract(
        task_id="V5_T3_L4_DUAL_AXIS_COUPLED_JOINT",
        envelope=env,
        param_names=("sunroof_front_shift_dx_mm", "sunroof_width_delta_mm"),
        duty_states=duty_l4,
        body_ids=bodies,
        non_shared_locked_datums=non_shared,
        has_protected_datum=True,
        mobile_frames=mobile_l4,
        axis_functional_groups={
            "sunroof_front_shift_dx_mm": frozenset(
                {"seam_lap_zone", "cross_part_coaxial_bore", "multipart_mating_pair"}
            ),
            "sunroof_width_delta_mm": frozenset(
                {"seam_lap_zone", "cross_part_coaxial_bore", "multipart_mating_pair"}
            ),
        },
        exclusion_fields=excl_l4,
        gap_specs=(gap_lap, gap_lock),
        datum_normals=(n_z, n_y, n_rot_crown),
        curved_clearance_neighbor_count=1,
        reconstruction_mode="editable_parent_refactor",
        topo_feature_class=2,
        implicit_xpart_interface_count=3,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )
    return [
        ("V5_T3_MULTIPART_COUPLED_ECO", "L1", c_l1),
        ("V5_T3_MULTIPART_COUPLED_ECO", "L2", c_l2),
        ("V5_T3_MULTIPART_COUPLED_ECO", "L3", c_l3),
        ("V5_T3_MULTIPART_COUPLED_ECO", "L4", c_l4),
    ]


def _build_v5_t4_ladder_contracts(
    fam_spec: dict[str, Any] | None = None,
    exemplar: dict[str, Any] | None = None,
) -> list[tuple[str, str, V5TaskContract]]:
    """Build V5_T4 L1..L4 contracts anchored to the validated V5 T4-Main exemplar."""
    reqs = (exemplar or {}).get("gauge_and_load_requirements", {})
    mat = reqs.get("material", {})
    E_mpa = float(mat.get("E_mpa", 69000.0))
    rho_al = float(mat.get("rho_kg_m3", 2700.0)) * 1e-9
    mcap = float(reqs.get("mass_cap_kg", 0.62))
    clr_min = float(reqs.get("corridor_clearance_min_mm", 2.0))
    raw_lcs = reqs.get("load_cases", [])
    if len(raw_lcs) >= 2:
        lcs = tuple(
            LoadCaseSpec(
                name=str(lc["case_id"]),
                force_vec=np.asarray(lc["force_n"], dtype=np.float64),
                disp_allow=float(lc["max_disp_mm"]),
                sigma_allow=float(lc["p99_stress_cap_mpa"]),
                youngs_modulus=E_mpa,
            )
            for lc in raw_lcs
        )
    else:
        lcs = (
            LoadCaseSpec("LC1_vertical_braking_shear", np.array([700.0, 0.0, -2200.0]), 0.75, 165.0, E_mpa),
            LoadCaseSpec("LC2_lateral_cornering_torsion", np.array([0.0, 1400.0, -700.0]), 0.95, 165.0, E_mpa),
        )

    env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 130.0, 70.0, 80.0))
    gap_base = GapSpec("fixed_base_pad", np.array([0.0, 0.0, -1.0]), 0.25)

    c_l1 = V5TaskContract(
        task_id="V5_T4_L1_PACKAGED_DUALLOAD",
        envelope=env,
        param_names=(),
        duty_states={"nominal": {}},
        has_protected_datum=True,
        gap_specs=(gap_base,),
        mass_cap=mcap,
        density=rho_al,
        load_cases=lcs,
        curved_clearance_neighbor_count=1,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=1,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l2 = {
        "nominal": {"corridor_dz_mm": 0.0},
        "eco_z_pos": {"corridor_dz_mm": 8.0},
        "eco_z_neg": {"corridor_dz_mm": -6.0},
    }
    c_l2 = V5TaskContract(
        task_id="V5_T4_L2_LOCAL_RIB_AVOIDANCE",
        envelope=env,
        param_names=("corridor_dz_mm",),
        duty_states=duty_l2,
        has_protected_datum=True,
        axis_functional_groups={"corridor_dz_mm": frozenset({"service_corridor_clearance"})},
        gap_specs=(gap_base,),
        mass_cap=mcap,
        density=rho_al,
        load_cases=lcs,
        curved_clearance_neighbor_count=1,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=1,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    c_l3 = V5TaskContract(
        task_id="V5_T4_L3_MASS_STIFFNESS_COMPETITION",
        envelope=env,
        param_names=("corridor_dz_mm",),
        duty_states=duty_l2,
        has_protected_datum=True,
        axis_functional_groups={
            "corridor_dz_mm": frozenset({"service_corridor_clearance", "structural_fea_multiaxis_loadpath"})
        },
        gap_specs=(gap_base,),
        mass_cap=mcap,
        density=rho_al,
        load_cases=lcs,
        curved_contact_interface_count=1,
        curved_clearance_neighbor_count=1,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=2,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )

    duty_l4 = {
        "nominal": {"tip_reach_dx_mm": 0.0, "corridor_dz_mm": 0.0},
        "eco_x_pos": {"tip_reach_dx_mm": 10.0, "corridor_dz_mm": 0.0},
        "eco_x_neg": {"tip_reach_dx_mm": -8.0, "corridor_dz_mm": 0.0},
        "eco_z_pos": {"tip_reach_dx_mm": 0.0, "corridor_dz_mm": 8.0},
        "eco_z_neg": {"tip_reach_dx_mm": 0.0, "corridor_dz_mm": -6.0},
        "joint_reach_and_corridor": {"tip_reach_dx_mm": 10.0, "corridor_dz_mm": 8.0},
    }
    mobile_l4 = {
        "actuator_tip_frame": {
            sl: np.array([ov["tip_reach_dx_mm"], 0.0, 0.0], dtype=np.float64)
            for sl, ov in duty_l4.items()
        }
    }
    excl_l4 = {
        "moving_service_corridor": {
            sl: ExclusionFieldUnion(
                "moving_service_corridor",
                (
                    OrientedBox3D.from_aabb(
                        (34.0, 19.0, 18.0 + ov["corridor_dz_mm"], 94.0, 51.0, 52.0 + ov["corridor_dz_mm"])
                    ).expanded(clr_min),
                ),
            )
            for sl, ov in duty_l4.items()
        }
    }
    c_l4 = V5TaskContract(
        task_id="V5_T4_L4_JOINT_MASS_CORRIDOR_FEA",
        envelope=env,
        param_names=("tip_reach_dx_mm", "corridor_dz_mm"),
        duty_states=duty_l4,
        has_protected_datum=True,
        mobile_frames=mobile_l4,
        axis_functional_groups={
            "tip_reach_dx_mm": frozenset({"loaded_tip_roi", "structural_fea_multiaxis_loadpath"}),
            "corridor_dz_mm": frozenset({"service_corridor_clearance", "structural_fea_multiaxis_loadpath"}),
        },
        exclusion_fields=excl_l4,
        gap_specs=(gap_base,),
        mass_cap=mcap,
        density=rho_al,
        load_cases=lcs,
        curved_contact_interface_count=1,
        curved_clearance_neighbor_count=1,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=2,
        leaked_coordinate_equations=False,
        provenance_tier="public_contract_spec",
        private_field_dependency="none",
        contract_geometry_status="authored_contract_demonstration",
    )
    return [
        ("V5_T4_PACKAGED_MULTILOAD_FEA", "L1", c_l1),
        ("V5_T4_PACKAGED_MULTILOAD_FEA", "L2", c_l2),
        ("V5_T4_PACKAGED_MULTILOAD_FEA", "L3", c_l3),
        ("V5_T4_PACKAGED_MULTILOAD_FEA", "L4", c_l4),
    ]


def _build_v5_exemplar_contract(sample: dict[str, Any]) -> V5TaskContract:
    """Build exact prior `V5TaskContract` directly from a validated `sample_specs` entry."""
    sid = str(sample["sample_id"])
    fid = str(sample["family_id"])
    reqs = sample["gauge_and_load_requirements"]
    eco_params = sample["eco_parameters"]
    baic_parts = sample["baic_parts"]
    pnames = tuple(str(p["name"]) for p in eco_params)

    duty: dict[str, dict[str, float]] = {"nominal": {p: 0.0 for p in pnames}}
    for ep in eco_params:
        pn = str(ep["name"])
        for tag, key in (("pos", "max_delta"), ("neg", "min_delta")):
            dv = float(ep[key])
            if abs(dv) > 1e-12:
                duty[f"eco_{pn}_{tag}"] = {p: (dv if p == pn else 0.0) for p in pnames}

    if fid == "V5_T1_DRAWING_PARAM_ECO":
        env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 120.0, 64.0, 64.0))
        ang = float(reqs["oblique_datum_angle_deg"])
        ret = float(reqs["retention_max_drift_mm"])
        n_a = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        n_b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        n_c = _oblique_normal_xz(ang)
        groups = {
            "oblique_bore_pitch_delta_mm": frozenset({"oblique_coaxial_bore"}),
            "pocket_offset_delta_mm": frozenset({"section_AA_relief_pocket"}),
            "flange_thickness_delta_mm": frozenset({"base_flange_thickness"}),
        }
        return V5TaskContract(
            task_id=sid,
            envelope=env,
            param_names=pnames,
            duty_states=duty,
            has_protected_datum=True,
            axis_functional_groups={p: groups.get(p, frozenset({f"group:{p}"})) for p in pnames},
            gap_specs=(GapSpec("datum_AB_retention", n_a, ret),),
            datum_normals=(n_a, n_b, n_c),
            hidden_section_feature_count=1,
            reconstruction_mode="explicit_parametric_known",
            leaked_coordinate_equations=False,
            provenance_tier="public_contract_spec",
            private_field_dependency="none",
            contract_geometry_status="authored_contract_demonstration",
        )

    if fid == "V5_T2_SUBASSEMBLY_SYNTHESIS":
        env = OrientedBox3D.from_aabb((1535.0, -750.0, 1265.0, 1715.0, -665.0, 1400.0))
        duty["joint_max_squeeze"] = {str(ep["name"]): float(ep["max_delta"]) for ep in eco_params}
        mobile = {
            "roof_bolt_frame": {
                sl: np.array([ov.get("roof_bolt_dx_mm", 0.0), 0.0, 0.0], dtype=np.float64)
                for sl, ov in duty.items()
            }
        }
        w_rad = float(reqs["wrench_corridor_radius_mm"])
        excl = {
            "bpillar_wrench_corridor": {
                sl: ExclusionFieldUnion(
                    "bpillar_wrench_corridor",
                    (
                        CylinderCorridor3D.from_params(
                            origin=[1565.0, -745.0, 1345.0 + ov.get("bpillar_bolt_dz_mm", 0.0)],
                            axis=[0.0, 1.0, 0.0],
                            radius=w_rad,
                            t0=0.0,
                            t1=40.0,
                        ),
                    ),
                )
                for sl, ov in duty.items()
            }
        }
        vol_rng = reqs["volume_range_mm3"]
        n_contact = sum(1 for bp in baic_parts if bp.get("role") == "contact_neighbor")
        n_clr = sum(1 for bp in baic_parts if bp.get("role") == "clearance_neighbor")
        return V5TaskContract(
            task_id=sid,
            envelope=env,
            param_names=pnames,
            duty_states=duty,
            has_protected_datum=True,
            mobile_frames=mobile,
            axis_functional_groups={
                "roof_bolt_dx_mm": frozenset({"roof_bolt_corridor", "roof_rail_inclined_flange"}),
                "bpillar_bolt_dz_mm": frozenset({"bpillar_bolt_corridor", "bpillar_curved_flange"}),
            },
            exclusion_fields=excl,
            gap_specs=(GapSpec("curved_neighbor_contact", np.array([0.0, 1.0, 0.0]), float(reqs["neighbor_clearance_min_mm"])),),
            volume_cap=float(vol_rng[1]),
            curved_contact_interface_count=n_contact,
            curved_clearance_neighbor_count=n_clr,
            reconstruction_mode="free_synthesis_unhinted",
            topo_feature_class=2,
            leaked_coordinate_equations=False,
            provenance_tier="public_contract_spec",
            private_field_dependency="none",
            contract_geometry_status="authored_contract_demonstration",
        )

    if fid == "V5_T3_MULTIPART_COUPLED_ECO":
        target_parts = [bp for bp in baic_parts if bp.get("role") == "target_part"]
        target_ids = tuple(str(bp["part_id"]) for bp in target_parts)
        b_lo = np.min([bp["gt_bounds_mm"][:3] for bp in target_parts], axis=0)
        b_hi = np.max([bp["gt_bounds_mm"][3:] for bp in target_parts], axis=0)
        env = OrientedBox3D.from_aabb(tuple(float(x) for x in list(b_lo) + list(b_hi)))
        locked = reqs["locked_datums"]
        non_shared = tuple(
            str(ld["datum_id"]) for ld in locked if str(ld.get("owner_part", "")) != "shared_both"
        )
        n_clr = sum(1 for bp in baic_parts if bp.get("role") == "clearance_neighbor")
        return V5TaskContract(
            task_id=sid,
            envelope=env,
            param_names=pnames,
            duty_states=duty,
            body_ids=target_ids,
            non_shared_locked_datums=non_shared,
            has_protected_datum=True,
            axis_functional_groups={
                "sunroof_front_shift_dx_mm": frozenset({"lap_weld_flange", "coaxial_locating_bore", "multipart_mating"}),
                "sunroof_width_delta_mm": frozenset({"lap_weld_flange", "coaxial_locating_bore", "multipart_mating"}),
                "ditch_depth_delta_mm": frozenset({"roof_ditch_flange", "multipart_mating"}),
            },
            gap_specs=(
                GapSpec("lap_max_gap", np.array([0.0, 0.0, 1.0]), float(reqs["lap_max_gap_mm"])),
                GapSpec("y0_symmetry_lock", np.array([0.0, 1.0, 0.0]), 0.25),
            ),
            datum_normals=(np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), _oblique_normal_xz(15.0)),
            curved_clearance_neighbor_count=n_clr,
            reconstruction_mode="editable_parent_refactor",
            topo_feature_class=2,
            implicit_xpart_interface_count=2,
            leaked_coordinate_equations=False,
            provenance_tier="public_contract_spec",
            private_field_dependency="none",
            contract_geometry_status="authored_contract_demonstration",
        )

    if fid == "V5_T4_PACKAGED_MULTILOAD_FEA":
        mat = reqs["material"]
        E_mpa = float(mat["E_mpa"])
        rho = float(mat["rho_kg_m3"]) * 1e-9
        mcap = float(reqs["mass_cap_kg"])
        lcs = tuple(
            LoadCaseSpec(
                name=str(lc["case_id"]),
                force_vec=np.asarray(lc["force_n"], dtype=np.float64),
                disp_allow=float(lc["max_disp_mm"]),
                sigma_allow=float(lc["p99_stress_cap_mpa"]),
                youngs_modulus=E_mpa,
            )
            for lc in reqs["load_cases"]
        )
        track = str(sample["track"])
        if track == "advanced_hpdc":
            bp0 = baic_parts[0]
            env = OrientedBox3D.from_aabb(tuple(float(x) for x in bp0["gt_bounds_mm"]))
            return V5TaskContract(
                task_id=sid,
                envelope=env,
                param_names=pnames,
                duty_states=duty,
                has_protected_datum=True,
                axis_functional_groups={
                    "tower_height_delta_mm": frozenset({"strut_top_ring", "rib_network_loadpath"}),
                    "mount_ring_radius_delta_mm": frozenset({"strut_top_ring", "service_corridor_clearance"}),
                    "flange_width_delta_mm": frozenset({"perimeter_fixed_flange", "rib_network_loadpath"}),
                    "wall_draft_delta_mm": frozenset({"cast_wall_shell", "service_corridor_clearance"}),
                },
                gap_specs=(GapSpec("flange_seating_base", np.array([0.0, 0.0, 1.0]), 0.50),),
                mass_cap=mcap,
                density=rho,
                load_cases=lcs,
                curved_contact_interface_count=1,
                curved_clearance_neighbor_count=1,
                reconstruction_mode="free_synthesis_unhinted",
                topo_feature_class=4,
                leaked_coordinate_equations=False,
                provenance_tier="public_contract_spec",
                private_field_dependency="none",
                contract_geometry_status="authored_contract_demonstration",
            )
        env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 130.0, 70.0, 80.0))
        duty["joint_reach_and_corridor"] = {str(ep["name"]): float(ep["max_delta"]) for ep in eco_params}
        mobile = {
            "actuator_tip_frame": {
                sl: np.array([ov.get("tip_reach_dx_mm", 0.0), 0.0, 0.0], dtype=np.float64)
                for sl, ov in duty.items()
            }
        }
        clr_min = float(reqs["corridor_clearance_min_mm"])
        excl = {
            "moving_service_corridor": {
                sl: ExclusionFieldUnion(
                    "moving_service_corridor",
                    (
                        OrientedBox3D.from_aabb(
                            (34.0, 19.0, 18.0 + ov.get("corridor_dz_mm", 0.0), 94.0, 51.0, 52.0 + ov.get("corridor_dz_mm", 0.0))
                        ).expanded(clr_min),
                    ),
                )
                for sl, ov in duty.items()
            }
        }
        n_contact = sum(1 for bp in baic_parts if bp.get("role") == "contact_neighbor")
        n_clr = sum(1 for bp in baic_parts if bp.get("role") == "clearance_neighbor")
        return V5TaskContract(
            task_id=sid,
            envelope=env,
            param_names=pnames,
            duty_states=duty,
            has_protected_datum=True,
            mobile_frames=mobile,
            axis_functional_groups={
                "tip_reach_dx_mm": frozenset({"loaded_tip_roi", "structural_fea_multiaxis_loadpath"}),
                "corridor_dz_mm": frozenset({"service_corridor_clearance", "structural_fea_multiaxis_loadpath"}),
            },
            exclusion_fields=excl,
            gap_specs=(GapSpec("fixed_base_pad", np.array([0.0, 0.0, -1.0]), 0.25),),
            mass_cap=mcap,
            density=rho,
            load_cases=lcs,
            curved_contact_interface_count=n_contact,
            curved_clearance_neighbor_count=n_clr,
            reconstruction_mode="free_synthesis_unhinted",
            topo_feature_class=2,
            leaked_coordinate_equations=False,
            provenance_tier="public_contract_spec",
            private_field_dependency="none",
            contract_geometry_status="authored_contract_demonstration",
        )

    raise ValueError(f"Unsupported family_id in sample_specs: {fid}")


# ---------------------------------------------------------------------------
# Public API #2: `score_v5_contract_suite` (Strictly Validated Source Contract)
# ---------------------------------------------------------------------------

def score_v5_contract_suite(contract_json_path: Path | str | None = None) -> dict[str, Any]:
    """Strictly validate `task_spec_contract.json` and score V5's 16-cell ladder, 5 exemplars, and V4_T1 vs V5_T1."""
    cpath = Path(contract_json_path) if contract_json_path is not None else DEFAULT_V5_CONTRACT_JSON
    spec_doc = json.loads(cpath.read_text(encoding="utf-8"))
    fam_by_id, samples_by_fam = _validate_v5_contract_document(spec_doc)

    t1_ex = samples_by_fam["V5_T1_DRAWING_PARAM_ECO"][0]
    t2_ex = samples_by_fam["V5_T2_SUBASSEMBLY_SYNTHESIS"][0]
    t3_ex = samples_by_fam["V5_T3_MULTIPART_COUPLED_ECO"][0]
    t4_main_ex = next(
        (s for s in samples_by_fam["V5_T4_PACKAGED_MULTILOAD_FEA"] if s.get("track") == "main"),
        samples_by_fam["V5_T4_PACKAGED_MULTILOAD_FEA"][0],
    )

    ladder_builders = [
        _build_v5_t1_ladder_contracts(fam_by_id["V5_T1_DRAWING_PARAM_ECO"], t1_ex),
        _build_v5_t2_ladder_contracts(fam_by_id["V5_T2_SUBASSEMBLY_SYNTHESIS"], t2_ex),
        _build_v5_t3_ladder_contracts(fam_by_id["V5_T3_MULTIPART_COUPLED_ECO"], t3_ex),
        _build_v5_t4_ladder_contracts(fam_by_id["V5_T4_PACKAGED_MULTILOAD_FEA"], t4_main_ex),
    ]
    expected_g_map = {
        "V5_T1_DRAWING_PARAM_ECO": [2, 2, 3, 4],
        "V5_T2_SUBASSEMBLY_SYNTHESIS": [1, 2, 3, 4],
        "V5_T3_MULTIPART_COUPLED_ECO": [1, 2, 3, 4],
        "V5_T4_PACKAGED_MULTILOAD_FEA": [1, 2, 3, 4],
    }

    ladder_16: list[dict[str, Any]] = []
    monotonicity_by_family: dict[str, dict[str, Any]] = {}
    for fam_items in ladder_builders:
        fam_id = fam_items[0][0]
        fam_scores: list[dict[str, Any]] = []
        for _, target_tier, contract in fam_items:
            res = score_contract(contract)
            res["family_id"] = fam_id
            res["target_tier"] = target_tier
            res["track"] = "main"
            res["ladder_spec_text"] = str(fam_by_id[fam_id]["ladder_progression"][target_tier])
            ladder_16.append(res)
            fam_scores.append(res)
        d_vals = [r["D_v5"] for r in fam_scores]
        g_vals = [r["G"] for r in fam_scores]
        exp_g = expected_g_map[fam_id]
        monotonicity_by_family[fam_id] = {
            "strictly_increasing_D_v5": all(d_vals[i] < d_vals[i + 1] for i in range(len(d_vals) - 1)),
            "G_non_decreasing": all(g_vals[i] <= g_vals[i + 1] for i in range(len(g_vals) - 1)),
            "matches_expected_G_ladder": g_vals == exp_g,
            "expected_G_ladder": exp_g,
            "D_v5_ladder": [round(x, 6) for x in d_vals],
            "G_ladder": g_vals,
        }

    exemplars_5: list[dict[str, Any]] = []
    for sample in spec_doc["sample_specs"]:
        c_ex = _build_v5_exemplar_contract(sample)
        res_ex = score_contract(c_ex)
        res_ex["family_id"] = str(sample["family_id"])
        res_ex["declared_target_tier"] = str(sample["target_tier"])
        res_ex["track"] = str(sample["track"])
        res_ex["baic_part_ids"] = [str(bp["part_id"]) for bp in sample.get("baic_parts", [])]
        exemplars_5.append(res_ex)

    # The optional V4 diagnostic is independent of the self-contained V5 score.
    v4_t1_rows = (
        [r for r in score_v4_16tasks() if r["family"] == "T1"]
        if DEFAULT_V4_16FEATURES_JSON.exists()
        else []
    )
    v5_t1_rows = [r for r in ladder_16 if r["family_id"] == "V5_T1_DRAWING_PARAM_ECO"]
    diag_rows: list[dict[str, Any]] = []
    for r_old, r_new in zip(v4_t1_rows, v5_t1_rows):
        diag_rows.append(
            {
                "tier": r_new["target_tier"],
                "v4_task_id": r_old["task_id"],
                "v5_task_id": r_new["task_id"],
                "v4_D_struct": round(r_old["D_struct"], 6),
                "v5_D_struct": round(r_new["D_struct"], 6),
                "v4_D_tight": round(r_old["D_tight"], 6),
                "v5_D_tight": round(r_new["D_tight"], 6),
                "v4_D_deriv": round(r_old["D_deriv"], 6),
                "v5_D_deriv": round(r_new["D_deriv"], 6),
                "v4_D_v5": round(r_old["D_v5"], 6),
                "v5_D_v5": round(r_new["D_v5"], 6),
                "delta_D_deriv": round(r_new["D_deriv"] - r_old["D_deriv"], 6),
                "delta_D_v5": round(r_new["D_v5"] - r_old["D_v5"], 6),
                "v4_G": r_old["G"],
                "v5_G": r_new["G"],
            }
        )

    return {
        "spec_version": spec_doc.get("spec_version", "5.1.0"),
        "ladder_16": ladder_16,
        "exemplars_5": exemplars_5,
        "v4_t1_vs_v5_t1_diagnostic": diag_rows,
        "monotonicity_summary": {
            "all_families_strictly_increasing_D_v5": all(
                m["strictly_increasing_D_v5"] for m in monotonicity_by_family.values()
            ),
            "all_families_match_expected_G_ladder": all(
                m["matches_expected_G_ladder"] for m in monotonicity_by_family.values()
            ),
            "by_family": monotonicity_by_family,
        },
    }


# ---------------------------------------------------------------------------
# Public API #3: `score_v4_16tasks` (Explicitly Discloses V4 Private Bounds!)
# ---------------------------------------------------------------------------

_V4_LINEAGE_MAP = {
    "T1": "T1_clevis",
    "T2": "T2_B31_node",
    "T3": "T3_carrier_cover",
    "T4": "T4_mount",
}

_V4_ENVELOPE_BBOX = {
    "T1": (0.0, 0.0, 0.0, 108.0, 60.0, 60.0),
    "T2": (1535.0, -748.5, 130.5, 1715.0, -670.0, 262.0),
    "T3": (0.0, 0.0, 0.0, 106.0, 70.0, 48.0),
    "T4": (0.0, 0.0, 0.0, 130.0, 70.0, 80.0),
}


def score_v4_16tasks(features_json_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Score the 16 legacy V4 tasks with EXPLICIT disclosure of V4 private-judge-bound dependency (P0-2)."""
    fpath = Path(features_json_path) if features_json_path is not None else DEFAULT_V4_16FEATURES_JSON
    raw = json.loads(fpath.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    for item in raw.get("tasks", []):
        tid = str(item["task_id"])
        fam = str(item["family"])
        lineage_id = _V4_LINEAGE_MAP[fam]
        coords = item["coordinates"]
        ratios = item["exact_ratios"]
        nb = item.get("naive_baselines", {})

        env = OrientedBox3D.from_aabb(_V4_ENVELOPE_BBOX[fam])
        a_val = int(coords["a"])
        c_val = int(coords["c"])
        j_val = int(coords["j"])
        q_val = int(ratios.get("q_max_simultaneous_axes", 0))
        n_bodies = int(ratios.get("n_bodies", 1))
        R_g = float(ratios.get("R_g", 1.0))
        R_v = float(ratios.get("R_v", 1.0))

        pfg_raw = item.get("param_functional_groups", {}) or {}
        pnames = tuple(pfg_raw.keys())
        axis_groups = {k: frozenset(str(x) for x in v) for k, v in pfg_raw.items()}

        duty_states: dict[str, dict[str, float]] = {"nominal": {p: 0.0 for p in pnames}}
        for p in pnames:
            duty_states[f"eco_{p}_pos"] = {k: (1.0 if k == p else 0.0) for k in pnames}
            duty_states[f"eco_{p}_neg"] = {k: (-1.0 if k == p else 0.0) for k in pnames}
        if q_val >= 2 and len(pnames) >= 2:
            duty_states["joint_pos"] = {k: 1.0 for k in pnames[:q_val]}

        w_z = env.width_along(np.array([0.0, 0.0, 1.0]))
        gap_specs = (
            (GapSpec(str(ratios.get("limiting_gap", "limiting_gap")), np.array([0.0, 0.0, 1.0]), w_z / R_g),)
            if R_g > 1.0
            else ()
        )
        v_cap = (env.volume() / R_v) if R_v > 1.0 else None

        load_cases: list[LoadCaseSpec] = []
        if fam == "T4":
            el_sc = item.get("elasticity_sidecars", []) or []
            if len(el_sc) >= 1:
                load_cases.append(
                    LoadCaseSpec("primary", np.array([700.0, 0.0, -2200.0]), 0.75, 165.0, 69000.0)
                )
            if len(el_sc) >= 2:
                load_cases.append(
                    LoadCaseSpec("LC2_lateral_cornering_torsion", np.array([0.0, 1400.0, -700.0]), 0.95, 165.0, 69000.0)
                )

        non_shared_locks: tuple[str, ...] = ()
        prescribed_clrs: tuple[PrescribedClearancePair, ...] = ()
        mobile_frames: dict[str, dict[str, np.ndarray]] = {}
        if fam == "T1":
            recon_mode = "explicit_parametric_known"
            leaked_eq = True
            k_curved_contact = 0
            k_curved_clr = 0
            k_topo = 0
            k_xpart = 0
            if j_val == 1:
                duty_states = {
                    "nominal": {"pin_x_delta_mm": 0.0, "pin_z_delta_mm": 0.0},
                    "eco_pin_x_delta_mm_pos": {"pin_x_delta_mm": 8.0, "pin_z_delta_mm": 0.0},
                    "eco_pin_x_delta_mm_neg": {"pin_x_delta_mm": -6.0, "pin_z_delta_mm": 0.0},
                    "eco_pin_z_delta_mm_pos": {"pin_x_delta_mm": 0.0, "pin_z_delta_mm": 6.0},
                    "eco_pin_z_delta_mm_neg": {"pin_x_delta_mm": 0.0, "pin_z_delta_mm": -5.0},
                    "joint_pos": {"pin_x_delta_mm": 8.0, "pin_z_delta_mm": 6.0},
                }
                mobile_frames["pin_ear_frame"] = {
                    sl: np.array([ov["pin_x_delta_mm"], 0.0, ov["pin_z_delta_mm"]])
                    for sl, ov in duty_states.items()
                }
                ear_cyl = CylinderCorridor3D.from_params([78.0, 12.0, 40.0], [0.0, 1.0, 0.0], 11.5, 0.0, 36.0)
                tierod = ExclusionFieldUnion(
                    "overhead_steering_tierod_corridor",
                    (OrientedBox3D.from_aabb((95.5, 0.0, 55.5, 125.0, 60.0, 82.0)),),
                )
                prescribed_clrs = (
                    PrescribedClearancePair("t1_r11p5_ear_vs_tierod", "pin_ear_frame", ear_cyl, {"static": tierod}, 1.5),
                )
        elif fam == "T2":
            recon_mode = "free_synthesis_hinted"
            leaked_eq = True
            k_curved_contact = 0
            k_curved_clr = 1 if int(nb.get("n_public_step_assets", 0)) <= 9 else 2
            k_topo = 0
            k_xpart = 0
        elif fam == "T3":
            recon_mode = "editable_parent_refactor"
            leaked_eq = True
            k_curved_contact = 0
            k_curved_clr = 0
            k_topo = 0
            k_xpart = 1 if n_bodies >= 2 else 0
            non_shared_locks = ("carrier_lower_chassis_foot",) if n_bodies >= 2 else ()
            if j_val == 1:
                duty_states = {
                    "nominal": {"connector_dx_mm": 0.0, "connector_dy_mm": 0.0},
                    "eco_connector_dx_mm_pos": {"connector_dx_mm": 10.0, "connector_dy_mm": 0.0},
                    "eco_connector_dx_mm_neg": {"connector_dx_mm": -6.0, "connector_dy_mm": 0.0},
                    "eco_connector_dy_mm_pos": {"connector_dx_mm": 0.0, "connector_dy_mm": 8.0},
                    "eco_connector_dy_mm_neg": {"connector_dx_mm": 0.0, "connector_dy_mm": -5.0},
                    "joint_pos": {"connector_dx_mm": 10.0, "connector_dy_mm": 8.0},
                }
                mobile_frames["fr_ear_frame"] = {
                    sl: np.array([ov["connector_dx_mm"], ov["connector_dy_mm"], 0.0])
                    for sl, ov in duty_states.items()
                }
                ear_cyl = CylinderCorridor3D.from_params([86.0, 52.0, 18.0], [0.0, 0.0, 1.0], 8.5, 0.0, 12.0)
                duct = ExclusionFieldUnion(
                    "outboard_hv_harness_duct",
                    (OrientedBox3D.from_aabb((103.5, 67.5, 14.0, 125.0, 90.0, 50.0)),),
                )
                prescribed_clrs = (
                    PrescribedClearancePair("t3_r8p5_ear_vs_duct", "fr_ear_frame", ear_cyl, {"static": duct}, 1.5),
                )
        else:  # T4
            recon_mode = "free_synthesis_hinted"
            leaked_eq = True
            k_curved_contact = 0
            k_curved_clr = 0
            k_topo = 0
            k_xpart = 0

        body_ids = ("carrier", "cover") if n_bodies == 2 else tuple(f"body_{i}" for i in range(n_bodies))
        contract = V5TaskContract(
            task_id=tid,
            envelope=env,
            param_names=pnames,
            duty_states=duty_states,
            body_ids=body_ids,
            non_shared_locked_datums=non_shared_locks,
            has_protected_datum=True,
            mobile_frames=mobile_frames,
            axis_functional_groups=axis_groups,
            gap_specs=gap_specs,
            volume_cap=v_cap,
            load_cases=tuple(load_cases),
            prescribed_clearances=prescribed_clrs,
            curved_contact_interface_count=k_curved_contact,
            curved_clearance_neighbor_count=k_curved_clr,
            reconstruction_mode=recon_mode,
            topo_feature_class=k_topo,
            implicit_xpart_interface_count=k_xpart,
            leaked_coordinate_equations=leaked_eq,
            # P0-2 explicit disclosure: legacy V4 features depend on V4 private nominal gaps & ECO states!
            provenance_tier="v4_frozen_contract_with_private_judge_bounds",
            private_field_dependency="legacy_v4_private_nominal_gaps_and_eco_states",
            contract_geometry_status="frozen_v4_historical_record",
            frozen_a_override=a_val,
            frozen_c_override=c_val,
            frozen_j_override=j_val,
        )
        scored = score_contract(contract)
        pub_faces = nb.get("public_step_total_faces")
        pub_faces_clean = int(pub_faces) if pub_faces is not None else None
        scored["family"] = fam
        scored["lineage_id"] = lineage_id
        scored["expected_grade"] = int(item.get("expected_grade", scored["G"]))
        scored["baselines"] = {
            "public_step_faces": pub_faces_clean,
            "D1_faces": pub_faces_clean,
            "D3_v2": None,
            "prompt_tokens": int(nb["prompt_tokens_regex"]) if nb.get("prompt_tokens_regex") is not None else None,
            "prompt_token_source": "frozen_v4_bundle_public_tokens",
            "raw_constraint_count": int(nb["raw_constraint_count"]) if nb.get("raw_constraint_count") is not None else None,
        }
        rows.append(scored)

    return rows


# ---------------------------------------------------------------------------
# P0-1 Live Dual-Key `(study, task_id)` In-Memory Public Input Reconstructor
# ---------------------------------------------------------------------------

def _count_tokens_frozen(text: str) -> int:
    return len(_FROZEN_TOKEN_RE.findall(text))


def _reconstruct_historical_public_inputs_in_process(
    study_task_pairs: tuple[tuple[str, str], ...] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Run upstream build_exp2/4_bundles in memory (ZERO disk writes!) keyed by `(study, task_id)`."""
    exp2_dir = _REPO_ROOT / "work" / "cad_harness_stage0" / "exp2_difficulty"
    exp4_dir = _REPO_ROOT / "work" / "cad_harness_stage0" / "exp4_leaderboard"
    for p in (_REPO_ROOT, exp2_dir, exp4_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import build_exp2_bundles as b2  # type: ignore[import-not-found]
    import build_exp4_bundles as b4  # type: ignore[import-not-found]

    captured: dict[tuple[str, str], dict[str, Any]] = {}
    current_study = ["exp2"]

    def _fake_write_task_bundle(
        bundle_dir: Path,
        *,
        public_spec: Any,
        private_contract: Any,
        task_md: str,
        public_asset_files: dict[str, str | bytes] | None = None,
    ) -> Any:
        pub_dict = asdict(public_spec)
        if pub_dict.get("public_fea_spec") is None:
            pub_dict.pop("public_fea_spec", None)
        meta_text = json.dumps(pub_dict, indent=2, ensure_ascii=False) + "\n"
        text_parts = [task_md, meta_text]
        asset_tokens = 0
        if public_asset_files:
            for rel_name in sorted(public_asset_files.keys()):
                if Path(rel_name).suffix.lower() in (".py", ".json", ".svg", ".txt", ".md"):
                    payload = public_asset_files[rel_name]
                    txt = payload.decode("utf-8", errors="ignore") if isinstance(payload, bytes) else str(payload)
                    text_parts.append(txt)
                    asset_tokens += _count_tokens_frozen(txt)
        full_text = "\n".join(text_parts)
        tid = str(public_spec.task_id)
        captured[(current_study[0], tid)] = {
            "study": current_study[0],
            "task_id": tid,
            "task_md_tokens": _count_tokens_frozen(task_md),
            "meta_tokens": _count_tokens_frozen(meta_text),
            "asset_tokens": asset_tokens,
            "prompt_tokens": _count_tokens_frozen(full_text),
            "public_content_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
            "prompt_token_source": "constructor_reconstructed_public_tokens",
        }
        return SimpleNamespace(root=Path(bundle_dir), judge_spec_sha256="0" * 64)

    def _fake_verify_bundle_isolation(root: Path) -> list[str]:
        return []

    orig_b2_write, orig_b2_verify = b2.write_task_bundle, b2.verify_bundle_isolation
    orig_b4_write, orig_b4_verify = b4.write_task_bundle, b4.verify_bundle_isolation
    wanted = set(study_task_pairs) if study_task_pairs is not None else None

    try:
        b2.write_task_bundle = _fake_write_task_bundle
        b2.verify_bundle_isolation = _fake_verify_bundle_isolation
        b4.write_task_bundle = _fake_write_task_bundle
        b4.verify_bundle_isolation = _fake_verify_bundle_isolation

        by_key = {
            p["key"]: p
            for p in json.loads(DEFAULT_MANIFEST_24_RAW_JSON.read_text(encoding="utf-8"))["parts"]
        }
        dummy_out = _REPO_ROOT / "_in_memory_never_written"

        # --- Exp 2 (15 tasks using Exp 2 strata) ---
        current_study[0] = "exp2"
        for pk, stratum in b2.EXP2A_STRATIFIED_12:
            tid = f"S1_{pk}"
            if wanted is None or ("exp2", tid) in wanted:
                b2.build_exp2_s1_bundle(
                    by_key[pk], stratum, eco_spec_path=DEFAULT_ECO_SPECS_JSON, gt_step_dir=None, out_dir=dummy_out
                )
        for pk in b2.EXP2B_S3_CONTROLS:
            tid = f"S3_{pk}"
            if wanted is None or ("exp2", tid) in wanted:
                b2.build_exp2_s3_bundle(
                    by_key[pk], eco_spec_path=DEFAULT_ECO_SPECS_JSON, gt_step_dir=None, proto_dir=None, out_dir=dummy_out
                )

        # --- Exp 4 (14 tasks using Exp 4 strata: Low/Medium for G_5/G_130!) ---
        current_study[0] = "exp4"
        for pk, stratum in b4.EXP4_S1_STRATIFIED_6:
            tid = f"S1_{pk}"
            if wanted is None or ("exp4", tid) in wanted:
                b2.build_exp2_s1_bundle(
                    by_key[pk], stratum, eco_spec_path=DEFAULT_ECO_SPECS_JSON, gt_step_dir=None, out_dir=dummy_out
                )
        if wanted is None or ("exp4", "S2_COOLANT_BRIDGE_BRACKET") in wanted:
            b4.build_s2_coolant_bridge_bundle(dummy_out)
        for pk in b4.EXP4_S3_MAIN_3:
            tid = f"S3_{pk}"
            if wanted is None or ("exp4", tid) in wanted:
                b2.build_exp2_s3_bundle(
                    by_key[pk], eco_spec_path=DEFAULT_ECO_SPECS_JSON, gt_step_dir=None, proto_dir=None, out_dir=dummy_out
                )
        if wanted is None or ("exp4", "S4_STEEL_CANTILEVER_BRACKET") in wanted:
            b4.build_s4_steel_cantilever_bundle(dummy_out)
        if wanted is None or ("exp4", "S4_AL_BATTERY_LUG") in wanted:
            b4.build_s4_al_battery_lug_bundle(dummy_out)
        for pk in b4.EXP4_HPDC_ADV_2:
            tid = f"S3_ADV_{pk}"
            if wanted is None or ("exp4", tid) in wanted:
                b4.build_hpdc_adv_bundle(
                    by_key[pk],
                    eco_spec_path=DEFAULT_ECO_SPECS_JSON,
                    gt_step_dir=None,
                    hpdc_proto_dir=None,
                    out_dir=dummy_out,
                )
    finally:
        b2.write_task_bundle, b2.verify_bundle_isolation = orig_b2_write, orig_b2_verify
        b4.write_task_bundle, b4.verify_bundle_isolation = orig_b4_write, orig_b4_verify

    return captured


def reconstruct_historical_public_inputs_live(
    study_task_pairs: tuple[tuple[str, str], ...] | None = None,
    *,
    task_ids: tuple[str, ...] | None = None,
    study: str = "exp4",
    build123d_python: Path | str | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Live, read-only, zero-disk-write reconstruction keyed by `(study, task_id)` (29/29 exact).

    Accepts either `study_task_pairs=(('exp4', 'S1_C71KB__G_5'), ('exp2', 'S1_C71KB__G_5'), ...)`
    or convenience `task_ids=(...), study='exp4'`. If `study_task_pairs` and `task_ids` are both
    None, reconstructs all 29 study-task records (14 Exp 4 + 15 Exp 2).
    """
    pairs = study_task_pairs
    if pairs is None and task_ids is not None:
        pairs = tuple((study, tid) for tid in task_ids)

    try:
        import build123d  # noqa: F401
        return _reconstruct_historical_public_inputs_in_process(study_task_pairs=pairs)
    except ImportError:
        py_exe = Path(build123d_python) if build123d_python is not None else DEFAULT_BUILD123D_PYTHON
        if not py_exe.exists():
            raise RuntimeError(
                f"build123d not installed in current interpreter and fallback venv not found at {py_exe}"
            )
        cmd = [str(py_exe), "-X", "utf8", str(_THIS_FILE), "--reconstruct-public-tokens"]
        if pairs is not None:
            cmd.extend([f"{st}:{tid}" for st, tid in pairs])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=180)
        raw_map: dict[str, dict[str, Any]] = json.loads(proc.stdout)
        return {tuple(k.split(":", 1)): v for k, v in raw_map.items()}  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Public API #4: `score_exp4_and_exp2_tasks` (Dual-Key Tokens + Provenance)
# ---------------------------------------------------------------------------

EXP2_S1_12: tuple[tuple[str, str], ...] = (
    ("B31__Part_028", "Low"),
    ("B31__Part_051", "Low"),
    ("B31__Part_049", "Low"),
    ("C71KB__G_89", "Low"),
    ("B31__Part_004", "Medium"),
    ("B31__Part_147", "Medium"),
    ("C71KB__G_5", "Medium"),
    ("C71KB__G_205", "Medium"),
    ("B31__Part_130", "High"),
    ("C71KB__G_130", "High"),
    ("C71KB__G_190", "High"),
    ("C71KB__G_187", "High"),
)

EXP2_S3_3: tuple[str, ...] = (
    "C71KB__G_5",
    "B31__Part_004",
    "B31__Part_051",
)

EXP4_S1_6: tuple[tuple[str, str], ...] = (
    ("B31__Part_028", "Low"),
    ("C71KB__G_5", "Low"),
    ("B31__Part_004", "Medium"),
    ("C71KB__G_130", "Medium"),
    ("B31__Part_130", "High"),
    ("C71KB__G_187", "High"),
)

EXP4_S3_MAIN_3: tuple[str, ...] = (
    "C71KB__G_5",
    "B31__Part_004",
    "B31__Part_051",
)

EXP4_HPDC_ADV_2: tuple[str, ...] = (
    "C71KB__G_87",
    "C71KB__G_86",
)

_FAMILY_TOPO_CLASS: dict[str, int] = {
    "G_mid_beam_anchor": 0,
    "F_floor_panel": 1,
    "B_rail": 1,
    "D_pillar_branch": 2,
    "E_roof_opening": 2,
    "C_freeform_shell": 3,
    "A_outer_panel_holes": 4,
}


def _load_exp2_prior_geom_only(path: Path) -> dict[str, dict[str, float | None]]:
    """Read ONLY allowlisted prior geometric columns from part_level_s1_table (zero outcome access)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    table = raw.get("part_level_s1_table", [])
    out: dict[str, dict[str, float | None]] = {}
    for entry in table:
        clean = {k: entry.get(k) for k in _EXP2_ALLOWED_PRIOR_GEOM_KEYS if k in entry}
        pk = str(clean["part_key"])
        out[pk] = {
            "D1_faces": int(round(float(clean["D1_faces"]))) if clean.get("D1_faces") is not None else None,
            "D2_actgeom": float(clean["D2_actgeom"]) if clean.get("D2_actgeom") is not None else None,
            "D3_v2": float(clean["D3_v2_corr_coupling"]) if clean.get("D3_v2_corr_coupling") is not None else None,
        }
    return out


def _resolve_eco_params_for_raw_baseline_only(eco_doc: dict[str, Any], part_entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Used ONLY for the Astra §5 naive `raw_constraint_count` comparator — NEVER enters V5 difficulty scores."""
    pk = str(part_entry["part_key"])
    fam = str(part_entry["family"])
    if pk in eco_doc.get("parts", {}):
        return list(eco_doc["parts"][pk].get("eco_params", []))
    if fam in eco_doc.get("families", {}):
        return list(eco_doc["families"][fam].get("eco_params", []))
    return []


def _count_raw_constraints_part_eco(eco_params: list[dict[str, Any]], n_sym_anchors: int) -> int:
    cnt = 2 * n_sym_anchors
    for ep in eco_params:
        if float(ep.get("min_p95_disp_mm", 0.0)) > 0.0:
            cnt += 1
        if float(ep.get("invariant_fraction_min", 0.0)) > 0.0:
            cnt += 1
        if float(ep.get("non_affine_residual_min_mm", 0.0)) > 0.0:
            cnt += 1
        if float(ep.get("non_affine_residual_min_frac", 0.0)) > 0.0:
            cnt += 1
    return int(cnt)


def _public_token_baseline_fields(study: str, task_id: str) -> dict[str, Any]:
    rec = CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS_BY_STUDY[(study, task_id)]
    return {
        "prompt_tokens": int(rec["prompt_tokens"]),
        "task_md_tokens": int(rec["task_md_tokens"]),
        "meta_tokens": int(rec["meta_tokens"]),
        "asset_tokens": int(rec["asset_tokens"]),
        "public_content_sha256": str(rec["public_content_sha256"]),
        "prompt_token_source": "constructor_reconstructed_public_tokens",
    }


def _score_baic_part_task(
    *,
    task_id: str,
    dataset: str,
    scenario: str,
    part_entry: dict[str, Any],
    eco_params_for_raw_baseline: list[dict[str, Any]],
    prior_geom: dict[str, float | None] | None,
) -> dict[str, Any]:
    """Score a historical BAIC S1/S3/HPDC task strictly from PUBLIC manifest fields + frozen curated annotations."""
    pk = str(part_entry["part_key"])
    fam = str(part_entry["family"])
    track = str(part_entry["track"])
    is_hpdc = track == "advanced_hpdc" or str(part_entry.get("cad_ops_profile", "")) == "hpdc"

    bounds = tuple(float(x) for x in part_entry["gt_bounds"])
    env = OrientedBox3D.from_aabb(bounds)

    pnames = tuple(str(pn) for pn in part_entry.get("eco_param_names", []))
    duty_states: dict[str, dict[str, float]] = {"nominal": {p: 0.0 for p in pnames}}
    for pn in pnames:
        duty_states[f"eco_{pn}_pos"] = {p: (1.0 if p == pn else 0.0) for p in pnames}
        duty_states[f"eco_{pn}_neg"] = {p: (-1.0 if p == pn else 0.0) for p in pnames}

    axis_groups: dict[str, frozenset[str]] = {}
    for pn in pnames:
        if is_hpdc and pn in ("tower_height_delta_mm", "section_height_delta_mm", "section_width_delta_mm"):
            axis_groups[pn] = frozenset({f"shell_macro:{pn}", "internal_rib_network"})
        else:
            axis_groups[pn] = frozenset({f"local_feature:{pn}"})

    spans = [bounds[3] - bounds[0], bounds[4] - bounds[1], bounds[5] - bounds[2]]
    principal_idx = max(range(3), key=lambda i: spans[i])
    principal_vec = np.array(
        [1.0 if principal_idx == 0 else 0.0, 1.0 if principal_idx == 1 else 0.0, 1.0 if principal_idx == 2 else 0.0],
        dtype=np.float64,
    )
    gap_specs: list[GapSpec] = [
        GapSpec("public_datum_principal_tol", principal_vec, PUBLIC_BENCHMARK_DATUM_TOL_MM)
    ]
    has_y0 = bool(part_entry.get("has_y0_symmetry_anchor", False))
    if has_y0:
        gap_specs.append(
            GapSpec("public_y0_symmetry_plane", np.array([0.0, 1.0, 0.0], dtype=np.float64), PUBLIC_BENCHMARK_DATUM_TOL_MM)
        )

    base_topo = _FAMILY_TOPO_CLASS.get(fam, 1)
    k_topo = base_topo + (2 if is_hpdc and base_topo < 2 else (1 if is_hpdc else 0))
    recon_mode = "sparse_slice_from_scratch" if scenario == "S1" else "editable_parent_refactor"

    contract = V5TaskContract(
        task_id=task_id,
        envelope=env,
        param_names=pnames,
        duty_states=duty_states,
        has_protected_datum=True,
        axis_functional_groups=axis_groups,
        gap_specs=tuple(gap_specs),
        reconstruction_mode=recon_mode,
        topo_feature_class=k_topo,
        leaked_coordinate_equations=False,
        provenance_tier="curated_historical_public_annotation",
        private_field_dependency="none_verified_by_perturbation",
        contract_geometry_status="public_manifest_bbox_and_curated_family_annotation",
        brep_face_count_metadata=int(part_entry["gt_faces"]),
    )
    res = score_contract(contract)

    d1_faces = int(part_entry["gt_faces"])
    d3_v2 = None if is_hpdc else (prior_geom.get("D3_v2") if prior_geom else None)
    d2_actgeom = None if is_hpdc else (prior_geom.get("D2_actgeom") if prior_geom else None)
    n_sym = 1 if has_y0 else 0

    return {
        "task_id": task_id,
        "dataset": dataset,
        "scenario": scenario,
        "track": track,
        "lineage_id": pk,
        "part_family": fam,
        "D_struct": res["D_struct"],
        "D_tight": res["D_tight"],
        "D_deriv": res["D_deriv"],
        "D_v5": res["D_v5"],
        "G": res["G"],
        "tier_label": res["tier_label"],
        "provenance_tier": res["provenance_tier"],
        "private_field_dependency": res["private_field_dependency"],
        "contract_geometry_status": res["contract_geometry_status"],
        "coordinates": res["coordinates"],
        "submetrics": res["submetrics"],
        "baselines": {
            "D1_faces": d1_faces,
            "D2_actgeom": d2_actgeom,
            "D3_v2": d3_v2,
            **_public_token_baseline_fields(dataset, task_id),
            "raw_constraint_count": _count_raw_constraints_part_eco(eco_params_for_raw_baseline, n_sym),
        },
    }


def _score_exp4_semi_open_tasks() -> list[dict[str, Any]]:
    """Build and score Exp 4's 3 semi-open tasks (S2_COOLANT_BRIDGE, S4_STEEL, S4_AL) strictly from public specs."""
    out: list[dict[str, Any]] = []

    c_s2 = V5TaskContract(
        task_id="S2_COOLANT_BRIDGE_BRACKET",
        envelope=OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 140.0, 50.0, 75.0)),
        param_names=(),
        duty_states={"nominal": {}},
        has_protected_datum=True,
        gap_specs=(
            GapSpec("pad_left_chassis_rail", np.array([1.0, 0.0, 0.0]), 0.50),
            GapSpec("pad_right_chassis_rail", np.array([-1.0, 0.0, 0.0]), 0.50),
        ),
        volume_cap=180000.0,
        curved_contact_interface_count=0,
        curved_clearance_neighbor_count=0,
        reconstruction_mode="free_synthesis_hinted",
        topo_feature_class=0,
        leaked_coordinate_equations=True,
        provenance_tier="curated_historical_public_annotation",
        private_field_dependency="none_verified_by_perturbation",
        contract_geometry_status="public_brief_analytic_spec",
    )
    r_s2 = score_contract(c_s2)
    out.append(
        {
            "task_id": "S2_COOLANT_BRIDGE_BRACKET",
            "dataset": "exp4",
            "scenario": "S2",
            "track": "main",
            "lineage_id": "S2_COOLANT_BRIDGE_BRACKET",
            "part_family": "s2_conformal_bracket",
            "D_struct": r_s2["D_struct"],
            "D_tight": r_s2["D_tight"],
            "D_deriv": r_s2["D_deriv"],
            "D_v5": r_s2["D_v5"],
            "G": r_s2["G"],
            "tier_label": r_s2["tier_label"],
            "provenance_tier": r_s2["provenance_tier"],
            "private_field_dependency": r_s2["private_field_dependency"],
            "contract_geometry_status": r_s2["contract_geometry_status"],
            "coordinates": r_s2["coordinates"],
            "submetrics": r_s2["submetrics"],
            "baselines": {
                "D1_faces": None,
                "D2_actgeom": None,
                "D3_v2": None,
                **_public_token_baseline_fields("exp4", "S2_COOLANT_BRIDGE_BRACKET"),
                "raw_constraint_count": 9,
            },
        }
    )

    c_s4_steel = V5TaskContract(
        task_id="S4_STEEL_CANTILEVER_BRACKET",
        envelope=OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 120.0, 60.0, 80.0)),
        param_names=(),
        duty_states={"nominal": {}},
        has_protected_datum=True,
        gap_specs=(GapSpec("roi_fix_base_Z0", np.array([0.0, 0.0, -1.0]), 0.50),),
        mass_cap=2.00,
        density=7850.0e-9,
        load_cases=(LoadCaseSpec("primary", np.array([0.0, 0.0, -2000.0]), 0.60, 235.0, 210000.0),),
        reconstruction_mode="free_synthesis_hinted",
        topo_feature_class=0,
        leaked_coordinate_equations=True,
        provenance_tier="curated_historical_public_annotation",
        private_field_dependency="none_verified_by_perturbation",
        contract_geometry_status="public_brief_analytic_spec",
    )
    r_s4_steel = score_contract(c_s4_steel)
    out.append(
        {
            "task_id": "S4_STEEL_CANTILEVER_BRACKET",
            "dataset": "exp4",
            "scenario": "S4",
            "track": "main",
            "lineage_id": "S4_STEEL_CANTILEVER_BRACKET",
            "part_family": "s4_structural_bracket",
            "D_struct": r_s4_steel["D_struct"],
            "D_tight": r_s4_steel["D_tight"],
            "D_deriv": r_s4_steel["D_deriv"],
            "D_v5": r_s4_steel["D_v5"],
            "G": r_s4_steel["G"],
            "tier_label": r_s4_steel["tier_label"],
            "provenance_tier": r_s4_steel["provenance_tier"],
            "private_field_dependency": r_s4_steel["private_field_dependency"],
            "contract_geometry_status": r_s4_steel["contract_geometry_status"],
            "coordinates": r_s4_steel["coordinates"],
            "submetrics": r_s4_steel["submetrics"],
            "baselines": {
                "D1_faces": None,
                "D2_actgeom": None,
                "D3_v2": None,
                **_public_token_baseline_fields("exp4", "S4_STEEL_CANTILEVER_BRACKET"),
                "raw_constraint_count": 5,
            },
        }
    )

    c_s4_al = V5TaskContract(
        task_id="S4_AL_BATTERY_LUG",
        envelope=OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 140.0, 70.0, 90.0)),
        param_names=(),
        duty_states={"nominal": {}},
        has_protected_datum=True,
        gap_specs=(GapSpec("roi_fix_base_Z0", np.array([0.0, 0.0, -1.0]), 0.50),),
        mass_cap=0.90,
        density=2700.0e-9,
        load_cases=(LoadCaseSpec("primary", np.array([800.0, 0.0, -2200.0]), 0.90, 180.0, 69000.0),),
        reconstruction_mode="free_synthesis_hinted",
        topo_feature_class=0,
        leaked_coordinate_equations=True,
        provenance_tier="curated_historical_public_annotation",
        private_field_dependency="none_verified_by_perturbation",
        contract_geometry_status="public_brief_analytic_spec",
    )
    r_s4_al = score_contract(c_s4_al)
    out.append(
        {
            "task_id": "S4_AL_BATTERY_LUG",
            "dataset": "exp4",
            "scenario": "S4",
            "track": "main",
            "lineage_id": "S4_AL_BATTERY_LUG",
            "part_family": "s4_battery_lug",
            "D_struct": r_s4_al["D_struct"],
            "D_tight": r_s4_al["D_tight"],
            "D_deriv": r_s4_al["D_deriv"],
            "D_v5": r_s4_al["D_v5"],
            "G": r_s4_al["G"],
            "tier_label": r_s4_al["tier_label"],
            "provenance_tier": r_s4_al["provenance_tier"],
            "private_field_dependency": r_s4_al["private_field_dependency"],
            "contract_geometry_status": r_s4_al["contract_geometry_status"],
            "coordinates": r_s4_al["coordinates"],
            "submetrics": r_s4_al["submetrics"],
            "baselines": {
                "D1_faces": None,
                "D2_actgeom": None,
                "D3_v2": None,
                **_public_token_baseline_fields("exp4", "S4_AL_BATTERY_LUG"),
                "raw_constraint_count": 5,
            },
        }
    )
    return out


def score_exp4_and_exp2_tasks(
    manifest_path: Path | str | None = None,
    eco_specs_path: Path | str | None = None,
    exp2_prior_geom_path: Path | str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Prior scoring of all 14 Exp 4 tasks and 15 Exp 2 tasks (dual-key 29/29 tokens, zero outcome access)."""
    mpath = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_24_JSON
    epath = Path(eco_specs_path) if eco_specs_path is not None else DEFAULT_ECO_SPECS_JSON
    gpath = Path(exp2_prior_geom_path) if exp2_prior_geom_path is not None else DEFAULT_EXP2_RESULTS_JSON

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    by_key = {str(e["part_key"]): e for e in manifest.get("entries", [])}
    eco_doc = json.loads(epath.read_text(encoding="utf-8"))
    prior_geom_map = _load_exp2_prior_geom_only(gpath)

    exp2_tasks: list[dict[str, Any]] = []
    for pk, _ in EXP2_S1_12:
        entry = by_key[pk]
        eps = _resolve_eco_params_for_raw_baseline_only(eco_doc, entry)
        exp2_tasks.append(
            _score_baic_part_task(
                task_id=f"S1_{pk}",
                dataset="exp2",
                scenario="S1",
                part_entry=entry,
                eco_params_for_raw_baseline=eps,
                prior_geom=prior_geom_map.get(pk),
            )
        )
    for pk in EXP2_S3_3:
        entry = by_key[pk]
        eps = _resolve_eco_params_for_raw_baseline_only(eco_doc, entry)
        exp2_tasks.append(
            _score_baic_part_task(
                task_id=f"S3_{pk}",
                dataset="exp2",
                scenario="S3",
                part_entry=entry,
                eco_params_for_raw_baseline=eps,
                prior_geom=prior_geom_map.get(pk),
            )
        )

    exp4_tasks: list[dict[str, Any]] = []
    for pk, _ in EXP4_S1_6:
        entry = by_key[pk]
        eps = _resolve_eco_params_for_raw_baseline_only(eco_doc, entry)
        exp4_tasks.append(
            _score_baic_part_task(
                task_id=f"S1_{pk}",
                dataset="exp4",
                scenario="S1",
                part_entry=entry,
                eco_params_for_raw_baseline=eps,
                prior_geom=prior_geom_map.get(pk),
            )
        )

    semi_open = _score_exp4_semi_open_tasks()
    exp4_tasks.append(semi_open[0])

    for pk in EXP4_S3_MAIN_3:
        entry = by_key[pk]
        eps = _resolve_eco_params_for_raw_baseline_only(eco_doc, entry)
        exp4_tasks.append(
            _score_baic_part_task(
                task_id=f"S3_{pk}",
                dataset="exp4",
                scenario="S3",
                part_entry=entry,
                eco_params_for_raw_baseline=eps,
                prior_geom=prior_geom_map.get(pk),
            )
        )

    exp4_tasks.extend(semi_open[1:])

    for pk in EXP4_HPDC_ADV_2:
        entry = by_key[pk]
        eps = _resolve_eco_params_for_raw_baseline_only(eco_doc, entry)
        exp4_tasks.append(
            _score_baic_part_task(
                task_id=f"S3_ADV_{pk}",
                dataset="exp4",
                scenario="S3",
                part_entry=entry,
                eco_params_for_raw_baseline=eps,
                prior_geom=None,
            )
        )

    return {
        "exp4_tasks": exp4_tasks,
        "exp2_tasks": exp2_tasks,
    }


__all__ = [
    "CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS",
    "CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS_BY_STUDY",
    "PUBLIC_BENCHMARK_DATUM_TOL_MM",
    "OrientedBox3D",
    "CylinderCorridor3D",
    "ExclusionFieldUnion",
    "GapSpec",
    "LoadCaseSpec",
    "PrescribedClearancePair",
    "V5TaskContract",
    "exact_convex_primitive_distance_certified",
    "exact_convex_primitive_distance",
    "detect_physical_joint_exposure",
    "reconstruct_historical_public_inputs_live",
    "score_contract",
    "score_v5_contract_suite",
    "score_v4_16tasks",
    "score_exp4_and_exp2_tasks",
]


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--reconstruct-public-tokens":
        if len(sys.argv) > 2:
            req_pairs = tuple(tuple(arg.split(":", 1)) for arg in sys.argv[2:])  # type: ignore[misc]
        else:
            req_pairs = None
        out = _reconstruct_historical_public_inputs_in_process(study_task_pairs=req_pairs)
        serialized = {f"{st}:{tid}": val for (st, tid), val in out.items()}
        print(json.dumps(serialized, indent=2, sort_keys=True))
