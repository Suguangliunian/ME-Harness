"""Comprehensive Invariance, Monotonicity, Ladder, Integrity & Astra P0-1..P0-4 Regression Tests.

Covers all 7 original verification classes PLUS all Astra forensic audit regressions:
  1. SI unit scaling invariance (`mm <-> m`, `N <-> kN`, `kg <-> g`, compound scaling)
  2. Arbitrary SO(3) 3D rigid rotation & translation invariance (including oblique datums & joint pullback)
  3. Prompt rewriting, translation, and whitespace noise invariance (exact 0.0 delta on metadata)
  4. Equivalent physical contract invariance (abutting box splitting incl. through-probe seam,
     duplicate/looser gaps & loads, parameter renaming/scaling/GL(2) basis rotation, B-Rep faces 10->10,000)
  5. Monotonicity under tightening / hardening & exact zero sensitivity to physically remote obstacles
  6. V5 16-cell ladder fidelity (`V5_T1` real L1 scalar ECO -> `G=[2,2,3,4]`; `T2-T4` `G=[1,2,3,4]`;
     all 4 families strictly ascending in `D_v5`) + Old `V4_T1` vs New `V5_T1` diagnostic
  7. Cross-dataset integrity, strict `None` for missing baselines, determinism & zero outcome leakage
  8. Astra P0-1: Constructor-reconstructed public tokens (stored + LIVE build123d-venv replay on 4 anchors)
  9. Astra P0-2: Zero private-field leakage (10x private `invariant_tol_mm` perturbation -> 0.0 delta) + provenance tiers
 10. Astra P0-3: Strict V5 source-contract validation (`{}` & missing families/tiers raise `ValueError`)
 11. Astra P0-4: All 4 geometric/invariance counterexamples (two-box 0.01 gap, T2 L4 exact radius <= 3.783630,
     overlapping boxes [-1,1]^3 vs [0.21,0.29]^3 distance == 0.0, small-box 3-state joint exposure,
     all 6 permutations of (x, y, x+y), and nominal-only contract with unused parameter -> G=1).
"""
from __future__ import annotations

import ast
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import v5_difficulty_scorer as v5
from v5_difficulty_scorer import (
    CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS,
    CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS_BY_STUDY,
    CylinderCorridor3D,
    ExclusionFieldUnion,
    GapSpec,
    LoadCaseSpec,
    OrientedBox3D,
    PrescribedClearancePair,
    V5TaskContract,
    detect_physical_joint_exposure,
    exact_convex_primitive_distance,
    exact_convex_primitive_distance_certified,
    reconstruct_historical_public_inputs_live,
    score_contract,
    score_exp4_and_exp2_tasks,
    score_v4_16tasks,
    score_v5_contract_suite,
)

requires_historical_data = pytest.mark.skipif(
    not (
        v5.DEFAULT_MANIFEST_24_JSON.exists()
        and v5.DEFAULT_V4_16FEATURES_JSON.exists()
        and v5.DEFAULT_EXP2_RESULTS_JSON.exists()
    ),
    reason="Requires optional historical datasets via V5_EXTERNAL_DATA_DIR",
)


# ---------------------------------------------------------------------------
# Reusable Rich Reference Contract (Exercises ALL 3 Axes + Joint Exposure)
# ---------------------------------------------------------------------------

def _make_rich_l4_contract() -> V5TaskContract:
    """Rich multi-physics L4 contract exercising every sub-term of D_struct, D_tight, D_deriv, and j=1."""
    env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 130.0, 70.0, 80.0))
    duty = {
        "nominal": {"tip_reach_dx_mm": 0.0, "corridor_dz_mm": 0.0},
        "eco_x_pos": {"tip_reach_dx_mm": 10.0, "corridor_dz_mm": 0.0},
        "eco_x_neg": {"tip_reach_dx_mm": -8.0, "corridor_dz_mm": 0.0},
        "eco_z_pos": {"tip_reach_dx_mm": 0.0, "corridor_dz_mm": 8.0},
        "eco_z_neg": {"tip_reach_dx_mm": 0.0, "corridor_dz_mm": -6.0},
        "joint_max": {"tip_reach_dx_mm": 10.0, "corridor_dz_mm": 8.0},
    }
    mobile = {
        "actuator_tip_frame": {
            sl: np.array([ov["tip_reach_dx_mm"], 0.0, 0.0], dtype=np.float64)
            for sl, ov in duty.items()
        }
    }
    excl = {
        "moving_service_corridor": {
            sl: ExclusionFieldUnion(
                "moving_service_corridor",
                (
                    OrientedBox3D.from_aabb(
                        (34.0, 19.0, 18.0 + ov["corridor_dz_mm"], 94.0, 51.0, 52.0 + ov["corridor_dz_mm"])
                    ).expanded(2.0),
                ),
            )
            for sl, ov in duty.items()
        }
    }
    boss_cyl = CylinderCorridor3D.from_params([82.0, 35.0, 62.0], [0.0, 0.0, 1.0], 8.0, 0.0, 14.0)
    fwd_obs = ExclusionFieldUnion(
        "forward_keepout",
        (OrientedBox3D.from_aabb((102.0, 10.0, 58.0, 132.0, 60.0, 80.0)),),
    )
    clr_pair = PrescribedClearancePair(
        name="boss_vs_forward_keepout",
        feature_frame="actuator_tip_frame",
        feature_primitive=boss_cyl,
        obstacle_by_state={"static": fwd_obs},
        required_clearance=1.5,
    )
    rad = math.radians(22.5)
    n_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    n_oblique = np.array([-math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)

    return V5TaskContract(
        task_id="TEST_RICH_L4_MULTIPHYSICS",
        envelope=env,
        param_names=("tip_reach_dx_mm", "corridor_dz_mm"),
        duty_states=duty,
        body_ids=("carrier", "cover"),
        non_shared_locked_datums=("carrier_foot", "cover_rear_tab"),
        has_protected_datum=True,
        mobile_frames=mobile,
        axis_functional_groups={
            "tip_reach_dx_mm": frozenset({"loaded_tip_roi", "multiaxis_loadpath"}),
            "corridor_dz_mm": frozenset({"service_corridor", "multiaxis_loadpath"}),
        },
        exclusion_fields=excl,
        gap_specs=(
            GapSpec("base_pad", np.array([0.0, 0.0, -1.0]), 0.25),
            GapSpec("side_datum", np.array([0.0, 1.0, 0.0]), 0.50),
        ),
        volume_cap=260000.0,
        mass_cap=0.62,
        density=2700.0e-9,
        load_cases=(
            LoadCaseSpec("LC1", np.array([700.0, 0.0, -2200.0]), 0.75, 165.0, 69000.0),
            LoadCaseSpec("LC2", np.array([0.0, 1400.0, -700.0]), 0.95, 165.0, 69000.0),
        ),
        prescribed_clearances=(clr_pair,),
        datum_normals=(n_z, n_x, n_oblique),
        hidden_section_feature_count=1,
        curved_contact_interface_count=2,
        curved_clearance_neighbor_count=1,
        reconstruction_mode="free_synthesis_unhinted",
        topo_feature_class=2,
        implicit_xpart_interface_count=2,
        leaked_coordinate_equations=False,
        prompt_text_metadata="Original concise engineering brief.",
        brep_face_count_metadata=42,
    )


def _random_so3_matrix(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((3, 3))
    Q, R_qr = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R_qr)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    assert abs(np.linalg.det(Q) - 1.0) < 1e-12
    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-12)
    return Q


def _assert_scores_equal(a: dict[str, Any], b: dict[str, Any], tol: float = 1e-12) -> None:
    assert a["G"] == b["G"]
    assert a["coordinates"]["a"] == b["coordinates"]["a"]
    assert a["coordinates"]["c"] == b["coordinates"]["c"]
    assert a["coordinates"]["j"] == b["coordinates"]["j"]
    assert a["coordinates"]["r_F"] == b["coordinates"]["r_F"]
    for key in ("D_struct", "D_tight", "D_deriv", "D_v5"):
        assert abs(a[key] - b[key]) < tol, f"{key} drift: {a[key]} vs {b[key]}"


# ---------------------------------------------------------------------------
# 1. SI Unit Scaling Invariance (mm <-> m, N <-> kN, kg <-> g)
# ---------------------------------------------------------------------------

class TestSIUnitScalingInvariance:
    @pytest.mark.parametrize(
        "label,s_l,s_f,s_m",
        [
            ("mm_to_m", 1e-3, 1.0, 1.0),
            ("m_to_mm_up", 1e3, 1.0, 1.0),
            ("N_to_kN", 1.0, 1e-3, 1.0),
            ("kg_to_g", 1.0, 1.0, 1e3),
            ("compound_m_kN_g", 1e-3, 1e-3, 1e3),
            ("compound_cm_MN_t", 1e-1, 1e-6, 1e-3),
        ],
    )
    def test_si_unit_invariance(self, label: str, s_l: float, s_f: float, s_m: float) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)
        assert r_base["G"] == 4
        assert r_base["coordinates"]["j"] == 1

        scaled = base.transformed(length_scale=s_l, force_scale=s_f, mass_scale=s_m)
        r_scaled = score_contract(scaled)
        _assert_scores_equal(r_base, r_scaled, tol=1e-12)
        assert abs(r_base["coordinates"]["P_g"] - r_scaled["coordinates"]["P_g"]) < 1e-12
        assert abs(r_base["coordinates"]["V_c"] - r_scaled["coordinates"]["V_c"]) < 1e-12


# ---------------------------------------------------------------------------
# 2. SO(3) Arbitrary 3D Rigid Rotation & Translation Invariance
# ---------------------------------------------------------------------------

class TestSO3RigidTransformInvariance:
    @pytest.mark.parametrize("seed", [7, 42, 2026])
    def test_random_so3_rotation_and_translation(self, seed: int) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)

        R = _random_so3_matrix(seed)
        t = np.array([1543.25 * (seed % 3 + 1), -789.4, 312.75], dtype=np.float64)
        moved = base.transformed(rot=R, trans=t)
        r_moved = score_contract(moved)

        _assert_scores_equal(r_base, r_moved, tol=1e-12)
        assert r_base["coordinates"]["k_oblique"] == r_moved["coordinates"]["k_oblique"]
        assert abs(r_base["coordinates"]["P_g"] - r_moved["coordinates"]["P_g"]) < 1e-12
        assert abs(r_base["coordinates"]["V_c"] - r_moved["coordinates"]["V_c"]) < 1e-12

    def test_so3_with_cylinder_corridor_joint_exposure(self) -> None:
        t2_l4 = v5._build_v5_t2_ladder_contracts()[-1][2]
        r_base = score_contract(t2_l4)
        assert r_base["G"] == 4 and r_base["coordinates"]["j"] == 1

        R = _random_so3_matrix(99)
        t = np.array([-410.0, 920.5, -135.2], dtype=np.float64)
        r_rot = score_contract(t2_l4.transformed(rot=R, trans=t, length_scale=1e-3))
        _assert_scores_equal(r_base, r_rot, tol=1e-12)


# ---------------------------------------------------------------------------
# 3. Prompt Rewriting & Whitespace Noise Invariance (Exact 0.0 Error)
# ---------------------------------------------------------------------------

class TestPromptAndTextNoiseInvariance:
    def test_prompt_rewriting_translation_and_whitespace_zero_delta(self) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)

        variants = [
            "",
            "   \n\t\n   ",
            "A" * 50000,
            "中文工程图纸描述：非正交 22.5 度斜基准面与双工况多体耦合变体，附大量冗余修饰语与空白符。\n\n\t  " * 20,
        ]
        for txt in variants:
            mutated = replace(base, prompt_text_metadata=txt)
            r_mut = score_contract(mutated)
            assert r_mut["G"] == r_base["G"]
            for key in ("D_struct", "D_tight", "D_deriv", "D_v5"):
                assert r_mut[key] == r_base[key], f"Prompt text affected {key}!"


# ---------------------------------------------------------------------------
# 4. Equivalent Physical Contract Invariance
# ---------------------------------------------------------------------------

class TestEquivalentPhysicalContractInvariance:
    def test_obstacle_box_splitting_into_2_and_4_abutting_subboxes(self) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)
        assert r_base["coordinates"]["j"] == 1

        for n_splits in (2, 4):
            split_excl: dict[str, dict[str, ExclusionFieldUnion]] = {}
            for oname, smap in base.exclusion_fields.items():
                split_excl[oname] = {}
                for sl, ufield in smap.items():
                    new_prims: list[OrientedBox3D | CylinderCorridor3D] = []
                    for pr in ufield.primitives:
                        if isinstance(pr, OrientedBox3D):
                            if n_splits == 2:
                                new_prims.extend(pr.split_along_local_axis(0, 2))
                            else:
                                for half in pr.split_along_local_axis(0, 2):
                                    new_prims.extend(half.split_along_local_axis(2, 2))
                        else:
                            new_prims.append(pr)
                    split_excl[oname][sl] = ExclusionFieldUnion(ufield.name, tuple(new_prims))

            split_clrs: list[PrescribedClearancePair] = []
            for pc in base.prescribed_clearances:
                new_obs_map = {}
                for sl, uf in pc.obstacle_by_state.items():
                    prims = []
                    for pr in uf.primitives:
                        if isinstance(pr, OrientedBox3D):
                            prims.extend(pr.split_along_local_axis(1, n_splits))
                        else:
                            prims.append(pr)
                    new_obs_map[sl] = ExclusionFieldUnion(uf.name, tuple(prims))
                split_clrs.append(replace(pc, obstacle_by_state=new_obs_map))

            c_split = replace(base, exclusion_fields=split_excl, prescribed_clearances=tuple(split_clrs))
            r_split = score_contract(c_split)
            _assert_scores_equal(r_base, r_split, tol=1e-12)

    def test_duplicate_and_looser_redundant_gap_and_load_invariance(self) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)

        extra_gaps = base.gap_specs + (
            GapSpec("base_pad_dup", np.array([0.0, 0.0, 1.0]), 0.25),
            GapSpec("base_pad_looser", np.array([0.0, 0.0, -1.0]), 2.0),
        )
        extra_loads = base.load_cases + (
            base.load_cases[0],
            LoadCaseSpec("LC1_looser_collinear", np.array([350.0, 0.0, -1100.0]), 1.5, 250.0, 69000.0),
        )
        c_dup = replace(base, gap_specs=extra_gaps, load_cases=extra_loads)
        r_dup = score_contract(c_dup)
        _assert_scores_equal(r_base, r_dup, tol=1e-12)

    def test_parameter_renaming_rescaling_and_invertible_basis_rotation(self) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)

        A_scale = np.array([[3.5, 0.0], [0.0, -0.4]], dtype=np.float64)
        c_scaled = base.reparameterized(new_param_names=("alpha_1", "beta_2"), transform_matrix=A_scale)
        _assert_scores_equal(r_base, score_contract(c_scaled), tol=1e-12)

        A_rot_shear = np.array([[1.2, 0.8], [-0.7, 1.5]], dtype=np.float64)
        c_rot = base.reparameterized(new_param_names=("u_diag", "v_diag"), transform_matrix=A_rot_shear)
        _assert_scores_equal(r_base, score_contract(c_rot), tol=1e-12)

    def test_brep_face_splitting_10_to_10000_exact_invariance(self) -> None:
        base = _make_rich_l4_contract()
        r_10 = score_contract(replace(base, brep_face_count_metadata=10))
        r_10k = score_contract(replace(base, brep_face_count_metadata=10000))
        assert r_10["G"] == r_10k["G"]
        for key in ("D_struct", "D_tight", "D_deriv", "D_v5"):
            assert r_10[key] == r_10k[key]

    def test_split_plane_passing_directly_through_certified_probe_point(self) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)
        proofs = r_base["submetrics"]["joint_exposure"]["certified_proofs"]
        assert len(proofs) >= 1
        p_nom = np.asarray(proofs[0]["nominal_probe"], dtype=np.float64)
        tf_j = base.mobile_frames["actuator_tip_frame"]["joint_max"]
        p_j = p_nom + tf_j

        split_excl: dict[str, dict[str, ExclusionFieldUnion]] = {}
        for oname, smap in base.exclusion_fields.items():
            split_excl[oname] = {}
            for sl, uf in smap.items():
                pr = uf.primitives[0]
                assert isinstance(pr, OrientedBox3D)
                x0 = float(pr.center[0] - pr.half_extents[0])
                x1 = float(pr.center[0] + pr.half_extents[0])
                y0 = float(pr.center[1] - pr.half_extents[1])
                y1 = float(pr.center[1] + pr.half_extents[1])
                z0 = float(pr.center[2] - pr.half_extents[2])
                z1 = float(pr.center[2] + pr.half_extents[2])
                xm = float(np.clip(p_j[0], x0 + 1e-3, x1 - 1e-3))
                left_box = OrientedBox3D.from_aabb((x0, y0, z0, xm, y1, z1))
                right_box = OrientedBox3D.from_aabb((xm, y0, z0, x1, y1, z1))
                split_excl[oname][sl] = ExclusionFieldUnion(uf.name, (left_box, right_box))

        r_seam = score_contract(replace(base, exclusion_fields=split_excl))
        _assert_scores_equal(r_base, r_seam, tol=1e-12)

    def test_mass_and_volume_cap_never_double_counted(self) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)
        r_no_vcap = score_contract(replace(base, volume_cap=None))
        r_huge_vcap = score_contract(replace(base, volume_cap=500000.0))
        _assert_scores_equal(r_base, r_no_vcap, tol=1e-15)
        _assert_scores_equal(r_base, r_huge_vcap, tol=1e-15)

        r_unbounded = score_contract(replace(base, volume_cap=None, mass_cap=None))
        assert r_unbounded["coordinates"]["V_c"] == 0.0


# ---------------------------------------------------------------------------
# 5. Monotonicity Under Tightening/Hardening & Remote Obstacle Invariance
# ---------------------------------------------------------------------------

class TestMonotonicityAndRemoteObstacleInvariance:
    def test_tightening_gap_volume_stress_disp_increases_D_tight(self) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)

        tight_gap = replace(
            base,
            gap_specs=(GapSpec("base_pad", np.array([0.0, 0.0, -1.0]), 0.125), base.gap_specs[1]),
        )
        r_gap = score_contract(tight_gap)
        assert r_gap["D_tight"] > r_base["D_tight"]
        assert r_gap["D_v5"] > r_base["D_v5"]

        tight_mass = replace(base, mass_cap=0.45)
        r_mass = score_contract(tight_mass)
        assert r_mass["D_tight"] > r_base["D_tight"]
        assert r_mass["coordinates"]["V_c"] > r_base["coordinates"]["V_c"]

        tight_sig = replace(
            base,
            load_cases=tuple(replace(lc, sigma_allow=0.5 * lc.sigma_allow) for lc in base.load_cases),
        )
        r_sig = score_contract(tight_sig)
        assert r_sig["D_tight"] > r_base["D_tight"]
        assert r_sig["submetrics"]["eta_sigma_max"] > r_base["submetrics"]["eta_sigma_max"]

        tight_disp = replace(
            base,
            load_cases=tuple(replace(lc, disp_allow=0.5 * lc.disp_allow) for lc in base.load_cases),
        )
        r_disp = score_contract(tight_disp)
        assert r_disp["D_tight"] > r_base["D_tight"]
        assert r_disp["submetrics"]["eta_u_max"] > r_base["submetrics"]["eta_u_max"]

        tight_clr = replace(
            base,
            prescribed_clearances=(replace(base.prescribed_clearances[0], required_clearance=2.5),),
        )
        r_clr = score_contract(tight_clr)
        assert r_clr["D_tight"] > r_base["D_tight"]

    def test_remote_irrelevant_obstacle_has_exact_zero_effect(self) -> None:
        base = _make_rich_l4_contract()
        r_base = score_contract(base)

        remote_box = OrientedBox3D.from_aabb((5000.0, 5000.0, 5000.0, 5200.0, 5200.0, 5200.0))
        remote_union = ExclusionFieldUnion("far_away_bumper", (remote_box,))
        new_excl = dict(base.exclusion_fields)
        new_excl["far_away_bumper"] = {sl: remote_union for sl in base.duty_states}
        remote_pair = PrescribedClearancePair(
            name="boss_vs_far_bumper",
            feature_frame="actuator_tip_frame",
            feature_primitive=base.prescribed_clearances[0].feature_primitive,
            obstacle_by_state={"static": remote_union},
            required_clearance=10.0,
        )
        c_remote = replace(
            base,
            exclusion_fields=new_excl,
            prescribed_clearances=base.prescribed_clearances + (remote_pair,),
        )
        r_remote = score_contract(c_remote)
        _assert_scores_equal(r_base, r_remote, tol=1e-15)

    def test_adding_oblique_datum_and_joint_exposure_strictly_increases_difficulty(self) -> None:
        t1_l1 = v5._build_v5_t1_ladder_contracts()[0][2]
        ortho_only = replace(
            t1_l1,
            datum_normals=(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
        )
        r_ortho = score_contract(ortho_only)
        r_oblique = score_contract(t1_l1)
        assert r_oblique["D_deriv"] > r_ortho["D_deriv"]
        assert r_oblique["D_v5"] > r_ortho["D_v5"]

        t1_l4 = v5._build_v5_t1_ladder_contracts()[-1][2]
        r_l4_j1 = score_contract(t1_l4)
        r_l4_j0 = score_contract(replace(t1_l4, exclusion_fields={}))
        assert r_l4_j1["coordinates"]["j"] == 1 and r_l4_j1["G"] == 4
        assert r_l4_j0["coordinates"]["j"] == 0 and r_l4_j0["G"] == 3
        assert r_l4_j1["D_struct"] > r_l4_j0["D_struct"]
        assert r_l4_j1["D_v5"] > r_l4_j0["D_v5"]


# ---------------------------------------------------------------------------
# 6. V5 16-Cell Ladder (P0-3 Faithful T1-L1) & Old V4_T1 vs New V5_T1
# ---------------------------------------------------------------------------

class TestV5LadderAndDiagnostic:
    def test_p0_3_v5_16cell_ladder_monotonicity_and_real_t1_l1_scalar_eco(self) -> None:
        suite = score_v5_contract_suite()
        assert len(suite["ladder_16"]) == 16
        assert len(suite["exemplars_5"]) == 5
        assert suite["monotonicity_summary"]["all_families_strictly_increasing_D_v5"] is True
        assert suite["monotonicity_summary"]["all_families_match_expected_G_ladder"] is True

        by_fam = suite["monotonicity_summary"]["by_family"]
        # P0-3: V5_T1 L1 includes its real required single scalar ECO -> G = [2, 2, 3, 4]!
        assert by_fam["V5_T1_DRAWING_PARAM_ECO"]["G_ladder"] == [2, 2, 3, 4]
        for fid in ("V5_T2_SUBASSEMBLY_SYNTHESIS", "V5_T3_MULTIPART_COUPLED_ECO", "V5_T4_PACKAGED_MULTILOAD_FEA"):
            assert by_fam[fid]["G_ladder"] == [1, 2, 3, 4]

        for fam_id, m in by_fam.items():
            vals = m["D_v5_ladder"]
            assert vals[0] < vals[1] < vals[2] < vals[3], f"{fam_id} failed D_v5 monotonicity: {vals}"

        # Verify V5_T1_L1 genuinely has d_int == 1, a == 1, G == 2 and authored demo tag
        t1_l1 = next(r for r in suite["ladder_16"] if r["task_id"] == "V5_T1_L1_OBLIQUE_SOLID")
        assert t1_l1["coordinates"]["d_int"] == 1
        assert t1_l1["coordinates"]["a"] == 1
        assert t1_l1["G"] == 2
        assert t1_l1["contract_geometry_status"] == "authored_contract_demonstration"

        # Every L4 cell must have an ACTUAL certified 3D ball proof with status CERTIFIED_J1
        l4_cells = [r for r in suite["ladder_16"] if r["target_tier"] == "L4"]
        assert len(l4_cells) == 4
        for r in l4_cells:
            je = r["submetrics"]["joint_exposure"]
            assert r["coordinates"]["j"] == 1
            assert je["certification_status"] == "CERTIFIED_J1"
            assert len(je["certified_proofs"]) >= 1

    def test_p0_3_empty_and_malformed_v5_contract_rejected(self, tmp_path: Path) -> None:
        empty_p = tmp_path / "empty.json"
        empty_p.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(empty_p)

        # Missing one required family
        real_doc = json.loads(v5.DEFAULT_V5_CONTRACT_JSON.read_text(encoding="utf-8"))
        missing_fam = dict(real_doc)
        missing_fam["task_families"] = real_doc["task_families"][:3]
        mf_p = tmp_path / "missing_fam.json"
        mf_p.write_text(json.dumps(missing_fam), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(mf_p)

        # Missing L1 tier inside ladder_progression
        missing_l1 = json.loads(v5.DEFAULT_V5_CONTRACT_JSON.read_text(encoding="utf-8"))
        del missing_l1["task_families"][0]["ladder_progression"]["L1"]
        ml1_p = tmp_path / "missing_l1.json"
        ml1_p.write_text(json.dumps(missing_l1), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(ml1_p)

        # Empty sample_specs
        empty_samples = json.loads(v5.DEFAULT_V5_CONTRACT_JSON.read_text(encoding="utf-8"))
        empty_samples["sample_specs"] = []
        es_p = tmp_path / "empty_samples.json"
        es_p.write_text(json.dumps(empty_samples), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(es_p)

    def test_p0_3_null_gate_and_empty_t1_exemplar_rejected(self, tmp_path: Path) -> None:
        """Astra Round-2 P0-3: null minimum_3d_gate / L1 / cleared T1 exemplar MUST raise ValueError."""
        base_doc = json.loads(v5.DEFAULT_V5_CONTRACT_JSON.read_text(encoding="utf-8"))

        # Exact Astra combined mutation
        doc_combined = json.loads(json.dumps(base_doc))
        doc_combined["task_families"][0]["entry_threshold_l1"]["minimum_3d_gate"] = None
        doc_combined["task_families"][0]["ladder_progression"]["L1"] = None
        doc_combined["sample_specs"][0]["eco_parameters"] = []
        doc_combined["sample_specs"][0]["gauge_and_load_requirements"] = {}
        p_comb = tmp_path / "astra_p0_3_combined.json"
        p_comb.write_text(json.dumps(doc_combined), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(p_comb)

        # Individual mutation 1: JSON null minimum_3d_gate
        doc_null_gate = json.loads(json.dumps(base_doc))
        doc_null_gate["task_families"][0]["entry_threshold_l1"]["minimum_3d_gate"] = None
        p_ng = tmp_path / "null_gate.json"
        p_ng.write_text(json.dumps(doc_null_gate), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(p_ng)

        # Individual mutation 2: JSON null L1 ladder_progression
        doc_null_l1 = json.loads(json.dumps(base_doc))
        doc_null_l1["task_families"][0]["ladder_progression"]["L1"] = None
        p_nl1 = tmp_path / "null_l1.json"
        p_nl1.write_text(json.dumps(doc_null_l1), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(p_nl1)

        # Individual mutation 3: V5_T1 L1 callout stripped of oblique / ECO reference
        doc_no_oblique = json.loads(json.dumps(base_doc))
        doc_no_oblique["task_families"][0]["ladder_progression"]["L1"] = "Simple orthogonal block only."
        p_no = tmp_path / "no_oblique_callout.json"
        p_no.write_text(json.dumps(doc_no_oblique), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(p_no)

        # Individual mutation 4: cleared T1 exemplar eco_parameters (must NOT fabricate fallback flange driver)
        doc_no_eco = json.loads(json.dumps(base_doc))
        doc_no_eco["sample_specs"][0]["eco_parameters"] = []
        p_ne = tmp_path / "empty_t1_eco.json"
        p_ne.write_text(json.dumps(doc_no_eco), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(p_ne)

        # Individual mutation 5: cleared T1 exemplar gauge_and_load_requirements
        doc_no_gauge = json.loads(json.dumps(base_doc))
        doc_no_gauge["sample_specs"][0]["gauge_and_load_requirements"] = {}
        p_ngauge = tmp_path / "empty_t1_gauge.json"
        p_ngauge.write_text(json.dumps(doc_no_gauge), encoding="utf-8")
        with pytest.raises(ValueError):
            score_v5_contract_suite(p_ngauge)

    @requires_historical_data
    def test_old_v4_t1_vs_new_v5_t1_diagnostic(self) -> None:
        suite = score_v5_contract_suite()
        diag = suite["v4_t1_vs_v5_t1_diagnostic"]
        assert len(diag) == 4
        for row in diag:
            assert row["v4_D_deriv"] == 0.0
            assert row["v5_D_deriv"] >= 1.0
            assert row["delta_D_deriv"] >= 1.0
            assert row["v5_D_v5"] > row["v4_D_v5"] + 1.0


# ---------------------------------------------------------------------------
# 7. Astra P0-1: Real Constructor-Reconstructed Public Token Baseline
# ---------------------------------------------------------------------------

class TestP01PublicTokenReconstruction:
    pytestmark = requires_historical_data

    ASTRA_4_ANCHORS = {
        ("exp4", "S1_B31__Part_028"): (3725, 1714, 482, 1529),
        ("exp4", "S1_C71KB__G_5"): (6112, 2634, 487, 2991),
        ("exp4", "S3_C71KB__G_5"): (2308, 470, 493, 1345),
        ("exp4", "S2_COOLANT_BRIDGE_BRACKET"): (681, 510, 171, 0),
    }

    DUAL_KEY_STRATUM_HASH_PREFIXES = {
        ("exp4", "S1_C71KB__G_5"): (6112, "a825a256f2c34d04"),
        ("exp4", "S1_C71KB__G_130"): (4028, "e3a4b371e6cd790c"),
        ("exp2", "S1_C71KB__G_5"): (6112, "5194bb0c12d80565"),
        ("exp2", "S1_C71KB__G_130"): (4028, "deffe75c0b7e53cf"),
    }

    def test_p0_1_stored_dual_key_registry_all_29_and_astra_anchors(self) -> None:
        assert len(CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS_BY_STUDY) == 29
        assert len(CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS) == 20
        res = score_exp4_and_exp2_tasks()
        by_study_id = {
            ("exp4", r["task_id"]): r for r in res["exp4_tasks"]
        }
        by_study_id.update({("exp2", r["task_id"]): r for r in res["exp2_tasks"]})
        assert len(by_study_id) == 29

        # Every one of the 29 (study, task_id) entries matches registry & carries valid SHA-256
        for key, stored in CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS_BY_STUDY.items():
            assert key in by_study_id
            b = by_study_id[key]["baselines"]
            assert b["prompt_tokens"] == stored["prompt_tokens"]
            assert b["task_md_tokens"] == stored["task_md_tokens"]
            assert b["meta_tokens"] == stored["meta_tokens"]
            assert b["asset_tokens"] == stored["asset_tokens"]
            assert b["public_content_sha256"] == stored["public_content_sha256"]
            assert len(b["public_content_sha256"]) == 64
            assert b["prompt_token_source"] == "constructor_reconstructed_public_tokens"

        # Astra 4 anchors
        for key, (tot, md, meta, asset) in self.ASTRA_4_ANCHORS.items():
            b = by_study_id[key]["baselines"]
            assert (b["prompt_tokens"], b["task_md_tokens"], b["meta_tokens"], b["asset_tokens"]) == (
                tot, md, meta, asset
            )

        # Dual-key stratum divergence for S1_C71KB__G_5 and S1_C71KB__G_130 across Exp 4 vs Exp 2
        for key, (tot, prefix) in self.DUAL_KEY_STRATUM_HASH_PREFIXES.items():
            b = by_study_id[key]["baselines"]
            assert b["prompt_tokens"] == tot
            assert b["public_content_sha256"].startswith(prefix), (
                f"{key}: expected hash prefix {prefix}, got {b['public_content_sha256']}"
            )
        assert (
            by_study_id[("exp4", "S1_C71KB__G_5")]["baselines"]["public_content_sha256"]
            != by_study_id[("exp2", "S1_C71KB__G_5")]["baselines"]["public_content_sha256"]
        )
        assert (
            by_study_id[("exp4", "S1_C71KB__G_130")]["baselines"]["public_content_sha256"]
            != by_study_id[("exp2", "S1_C71KB__G_130")]["baselines"]["public_content_sha256"]
        )

    def test_p0_1_live_dual_key_constructor_reconstruction_matches_anchors_and_strata(self) -> None:
        """Invoke build123d-venv in memory (ZERO disk writes) on Astra anchors + Exp4/Exp2 dual-key pairs."""
        pairs = tuple(
            sorted(set(self.ASTRA_4_ANCHORS.keys()) | set(self.DUAL_KEY_STRATUM_HASH_PREFIXES.keys()))
        )
        live = reconstruct_historical_public_inputs_live(study_task_pairs=pairs)
        assert not (v5._REPO_ROOT / "_in_memory_never_written").exists()

        for key in pairs:
            got = live[key]
            stored = CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS_BY_STUDY[key]
            assert (got["prompt_tokens"], got["task_md_tokens"], got["meta_tokens"], got["asset_tokens"]) == (
                stored["prompt_tokens"],
                stored["task_md_tokens"],
                stored["meta_tokens"],
                stored["asset_tokens"],
            )
            assert got["public_content_sha256"] == stored["public_content_sha256"]
            assert got["prompt_token_source"] == "constructor_reconstructed_public_tokens"

        for key, (tot, prefix) in self.DUAL_KEY_STRATUM_HASH_PREFIXES.items():
            assert live[key]["prompt_tokens"] == tot
            assert live[key]["public_content_sha256"].startswith(prefix)


# ---------------------------------------------------------------------------
# 8. Astra P0-2: Zero Private-Field Leakage & Provenance Tiers
# ---------------------------------------------------------------------------

class TestP02ZeroPrivateFieldLeakageAndProvenance:
    @requires_historical_data
    def test_private_field_perturbation_zero_delta(self, tmp_path: Path) -> None:
        """Mutate Part_051 & all private ECO thresholds (invariant_tol_mm x10, deltas x10) -> exact 0.0 delta!"""
        base_res = score_exp4_and_exp2_tasks()

        # Poison every private ECO threshold field in a temporary copy of canonical_eco_specs.json
        eco_doc = json.loads(v5.DEFAULT_ECO_SPECS_JSON.read_text(encoding="utf-8"))
        for container_key in ("families", "parts"):
            for obj in eco_doc.get(container_key, {}).values():
                for ep in obj.get("eco_params", []):
                    ep["invariant_tol_mm"] = float(ep.get("invariant_tol_mm", 0.25)) * 0.1  # 10x tighter!
                    ep["deltas"] = [float(d) * 10.0 for d in ep.get("deltas", [5.0, -5.0])]
                    ep["min_p95_disp_mm"] = float(ep.get("min_p95_disp_mm", 1.0)) * 5.0
                    ep["expected_active_axis"] = "XYZ"

        poisoned_eco = tmp_path / "poisoned_canonical_eco_specs.json"
        poisoned_eco.write_text(json.dumps(eco_doc), encoding="utf-8")

        pert_res = score_exp4_and_exp2_tasks(eco_specs_path=poisoned_eco)

        for split in ("exp4_tasks", "exp2_tasks"):
            for r0, r1 in zip(base_res[split], pert_res[split]):
                assert r0["task_id"] == r1["task_id"]
                assert r0["G"] == r1["G"]
                for key in ("D_struct", "D_tight", "D_deriv", "D_v5"):
                    assert r0[key] == r1[key], (
                        f"Private field perturbation leaked into {r0['task_id']}.{key}: {r0[key]} vs {r1[key]}"
                    )

    def test_explicit_provenance_tiers_on_all_outputs(self) -> None:
        suite = score_v5_contract_suite()
        for r in suite["ladder_16"]:
            assert r["provenance_tier"] == "public_contract_spec"
            assert r["contract_geometry_status"] == "authored_contract_demonstration"
            assert r["private_field_dependency"] == "none"
        for r in suite["exemplars_5"]:
            assert r["provenance_tier"] == "public_contract_spec"
            assert r["contract_geometry_status"] == "authored_contract_demonstration"
            assert r["private_field_dependency"] == "none"
        if v5.DEFAULT_V4_16FEATURES_JSON.exists():
            for r in score_v4_16tasks():
                assert r["provenance_tier"] == "v4_frozen_contract_with_private_judge_bounds"
                assert r["private_field_dependency"] == "legacy_v4_private_nominal_gaps_and_eco_states"
        if v5.DEFAULT_MANIFEST_24_JSON.exists():
            e = score_exp4_and_exp2_tasks()
            for r in e["exp4_tasks"] + e["exp2_tasks"]:
                assert r["provenance_tier"] == "curated_historical_public_annotation"
                assert r["private_field_dependency"] == "none_verified_by_perturbation"


# ---------------------------------------------------------------------------
# 9. Astra P0-4: All 4 Geometric & Invariance Counterexample Regressions
# ---------------------------------------------------------------------------

class TestP04AstraCounterexamples:
    def test_p0_4_1_two_box_gap_rejected_and_abutting_split_accepted(self) -> None:
        """Astra P0-4.1: gap x in (0.09, 0.10) MUST return False; truly abutting x=0 MUST return True."""
        gapped = ExclusionFieldUnion(
            "gapped_pair",
            (
                OrientedBox3D.from_aabb((-2.0, -2.0, -2.0, 0.09, 2.0, 2.0)),
                OrientedBox3D.from_aabb((0.10, -2.0, -2.0, 2.0, 2.0, 2.0)),
            ),
        )
        assert gapped.contains_ball(np.array([0.0, 0.0, 0.0]), 1.0) is False

        abutting = ExclusionFieldUnion(
            "abutting_pair",
            (
                OrientedBox3D.from_aabb((-2.0, -2.0, -2.0, 0.0, 2.0, 2.0)),
                OrientedBox3D.from_aabb((0.0, -2.0, -2.0, 2.0, 2.0, 2.0)),
            ),
        )
        assert abutting.contains_ball(np.array([0.0, 0.0, 0.0]), 1.0) is True

    def test_p0_4_1_t2_l4_certified_radius_is_exact_not_overestimated(self) -> None:
        """Astra P0-4.1: T2 L4 cylinder certified ball radius MUST be <= exact radial margin 3.783630 mm."""
        t2_l4 = v5._build_v5_t2_ladder_contracts()[-1][2]
        res = score_contract(t2_l4)
        je = res["submetrics"]["joint_exposure"]
        assert je["certification_status"] == "CERTIFIED_J1"
        assert len(je["certified_proofs"]) >= 1
        # Verify EVERY certified ball actually satisfies exact analytic cylinder SDF <= -r!
        cyl = t2_l4.exclusion_fields["bpillar_wrench_corridor"]["joint_squeeze"].primitives[0]
        tf_j = t2_l4.mobile_frames["roof_bolt_frame"]["joint_squeeze"]
        for prf in je["certified_proofs"]:
            p_nom = np.asarray(prf["nominal_probe"], dtype=np.float64)
            r_cert = float(prf["certified_ball_radius"])
            exact_margin = float(-cyl.signed_distance_points((p_nom + tf_j).reshape(1, 3))[0])
            assert r_cert <= exact_margin + 1e-6, f"Overestimated ball radius: {r_cert} > exact {exact_margin}"
        # Check exact Astra probe (1563.666667, -715, 1357) after shift has exact margin 3.783630
        astra_pt = np.array([1563.666667, -715.0, 1357.0])
        assert abs(float(-cyl.signed_distance_points(astra_pt.reshape(1, 3))[0]) - 3.783630) < 1e-5
        assert cyl.signed_distance_points(astra_pt.reshape(1, 3))[0] > -3.860454
        uf_cyl = ExclusionFieldUnion("t2_cyl", (cyl,))
        assert uf_cyl.contains_ball(astra_pt, 3.860454) is False
        assert uf_cyl.contains_ball(astra_pt, 3.783629) is True

    def test_p0_4_2_overlapping_boxes_exact_zero_distance(self) -> None:
        """Astra P0-4.2: overlapping [-1,1]^3 vs [0.21,0.29]^3 MUST return exact distance 0.0."""
        big = OrientedBox3D.from_aabb((-1.0, -1.0, -1.0, 1.0, 1.0, 1.0))
        tiny = OrientedBox3D.from_aabb((0.21, 0.21, 0.21, 0.29, 0.29, 0.29))
        assert exact_convex_primitive_distance(big, tiny) == 0.0
        assert exact_convex_primitive_distance(tiny, big) == 0.0
        u_tiny = ExclusionFieldUnion("tiny", (tiny,))
        assert v5._distance_primitive_to_union(big, np.zeros(3), u_tiny) == 0.0

        # Also test rotated overlapping boxes
        R = _random_so3_matrix(123)
        t = np.array([15.0, -22.0, 9.0])
        assert exact_convex_primitive_distance(big.transformed(R, t), tiny.transformed(R, t)) == 0.0

    def test_p0_4_2_small_box_joint_exposure_and_3state_status(self) -> None:
        """Astra P0-4.2: E=[0,100]^3, nom/x/y [10,11]^3, xy [20,20.1]x[20,21]^2 (r=0.05) -> CERTIFIED_J1 & 3-state."""
        env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 100.0, 100.0, 100.0))
        duty = {
            "nominal": {"x": 0.0, "y": 0.0},
            "x_pos": {"x": 1.0, "y": 0.0},
            "y_pos": {"x": 0.0, "y": 1.0},
            "xy": {"x": 1.0, "y": 1.0},
        }
        nom_obs = ExclusionFieldUnion("obs", (OrientedBox3D.from_aabb((10.0, 10.0, 10.0, 11.0, 11.0, 11.0)),))
        xy_obs = ExclusionFieldUnion("obs", (OrientedBox3D.from_aabb((20.0, 20.0, 20.0, 20.1, 21.0, 21.0)),))
        c_small = V5TaskContract(
            task_id="ASTRA_SMALL_JOINT_BOX",
            envelope=env,
            param_names=("x", "y"),
            duty_states=duty,
            has_protected_datum=True,
            mobile_frames={"id_frame": {sl: np.zeros(3) for sl in duty}},
            axis_functional_groups={"x": frozenset({"g1", "g2"}), "y": frozenset({"g1", "g2"})},
            exclusion_fields={"obs": {"nominal": nom_obs, "x_pos": nom_obs, "y_pos": nom_obs, "xy": xy_obs}},
        )

        # Default adaptive resolution (1e-4 * 100 = 0.01) MUST certify the r=0.05 ball as CERTIFIED_J1!
        rep = detect_physical_joint_exposure(c_small)
        assert rep["j"] == 1
        assert rep["certification_status"] == "CERTIFIED_J1"
        assert rep["unresolved_at_resolution"] is False
        assert rep["certified_proofs"][0]["certified_ball_radius"] >= 0.04
        assert rep["certified_proofs"][0]["certified_ball_radius"] <= 0.05 + 1e-6

        # Explicitly coarse resolution (r_min = 1.0 > 0.05) MUST report UNRESOLVED_AT_RESOLUTION (never exact empty!)
        rep_coarse = detect_physical_joint_exposure(c_small, resolution_rel_scale=0.01)
        assert rep_coarse["j"] == 0
        assert rep_coarse["certification_status"] == "UNRESOLVED_AT_RESOLUTION"
        assert rep_coarse["unresolved_at_resolution"] is True

        # Contract with no joint state MUST report CERTIFIED_J0_NO_JOINT_STATE
        c_no_joint = replace(c_small, duty_states={"nominal": {"x": 0.0, "y": 0.0}, "x_pos": {"x": 1.0, "y": 0.0}})
        rep_noj = detect_physical_joint_exposure(c_no_joint)
        assert rep_noj["j"] == 0
        assert rep_noj["certification_status"] == "CERTIFIED_J0_NO_JOINT_STATE"
        assert rep_noj["unresolved_at_resolution"] is False

    def test_p0_4_3_permutation_invariant_oblique_datum_all_6_orders(self) -> None:
        """Astra P0-4.3: all 6 permutations of (x, y, x+y) MUST yield oblique count == 1 and identical D_deriv."""
        env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 100.0, 100.0, 100.0))
        nx = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ny = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        nxy = np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)

        results = []
        for perm in itertools.permutations([nx, ny, nxy]):
            c = V5TaskContract(
                task_id="PERM_TEST",
                envelope=env,
                datum_normals=tuple(perm),
                leaked_coordinate_equations=False,
            )
            r = score_contract(c)
            assert r["coordinates"]["k_oblique"] == 1.0
            assert abs(r["D_deriv"] - 1.0) < 1e-12
            results.append(r["D_deriv"])
        assert max(results) - min(results) == 0.0

    def test_p0_4_4_inactive_parameter_in_nominal_contract_yields_G1(self) -> None:
        """Astra P0-4.4: nominal-only (q=0) contract with unused parameter annotated with 2 groups -> G=1."""
        env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 100.0, 100.0, 100.0))
        c_unused = V5TaskContract(
            task_id="NOMINAL_WITH_UNUSED_PARAM",
            envelope=env,
            param_names=("unused_p",),
            duty_states={"nominal": {"unused_p": 0.0}},
            has_protected_datum=True,
            axis_functional_groups={"unused_p": frozenset({"group_a", "group_b"})},
        )
        r = score_contract(c_unused)
        assert r["coordinates"]["q"] == 0
        assert r["coordinates"]["d_int"] == 0
        assert r["coordinates"]["a"] == 0
        assert r["coordinates"]["c"] == 0
        assert r["coordinates"]["j"] == 0
        assert r["G"] == 1
        assert r["D_struct"] == 0.0

    def test_p0_4_r2_intersecting_cylinders_exact_zero(self) -> None:
        """Astra Round-2 P0-4.1: grazing intersecting cylinders R=0.1, [0,100] -> exact 0.0 & D_tight == log2(17)."""
        cyl_a = CylinderCorridor3D.from_params([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.1, 0.0, 100.0)
        cyl_b = CylinderCorridor3D.from_params([0.0, 0.9, 0.0], [1.0, -0.01, 0.0], 0.1, 0.0, 100.0)

        dist, status, u_bound, l_bound = exact_convex_primitive_distance_certified(cyl_a, cyl_b)
        assert dist == 0.0 and dist < 1e-12
        assert status == "CERTIFIED_EXACT"
        assert u_bound == 0.0 and l_bound == 0.0

        # Also check symmetry and rotated/scaled version
        dist_ba, status_ba, _, _ = exact_convex_primitive_distance_certified(cyl_b, cyl_a)
        assert dist_ba == 0.0 and status_ba == "CERTIFIED_EXACT"
        R = _random_so3_matrix(77)
        t = np.array([12.5, -33.0, 44.2], dtype=np.float64)
        dist_rot, status_rot, _, _ = exact_convex_primitive_distance_certified(
            cyl_a.transformed(R, t, 1e-3), cyl_b.transformed(R, t, 1e-3)
        )
        assert dist_rot == 0.0 and status_rot == "CERTIFIED_EXACT"

        # Exact static clearance pair requiring 0.1 in [-1, 101] x [-2, 2]^2 -> D_tight == log2(17)
        env = OrientedBox3D.from_aabb((-1.0, -2.0, -2.0, 101.0, 2.0, 2.0))
        clr = PrescribedClearancePair(
            name="grazing_cylinders",
            feature_frame="static",
            feature_primitive=cyl_a,
            obstacle_by_state={"static": ExclusionFieldUnion("cyl_b", (cyl_b,))},
            required_clearance=0.1,
        )
        c = V5TaskContract(
            task_id="ASTRA_R2_GRAZING_CYLINDERS",
            envelope=env,
            prescribed_clearances=(clr,),
        )
        r = score_contract(c)
        assert r["geometry_certification_status"] == "CERTIFIED"
        assert r["submetrics"]["clearance_certification_status"] == "CERTIFIED_EXACT"
        assert abs(r["D_tight"] - math.log2(17.0)) < 1e-12

    def test_p0_4_r2_tilted_box_and_wide_gap_rejected_abutting_accepted(self) -> None:
        """Astra Round-2 P0-4.2: tilted box wedge & 1e-5 gap on 1e7 box rejected; true abutting seam accepted."""
        # Counterexample 2a: Box B rotated -0.00004 rad about Z leaves a wedge gap near (0.00002, 1, 0)
        theta = -0.00004
        Rz = np.array(
            [
                [math.cos(theta), -math.sin(theta), 0.0],
                [math.sin(theta), math.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        box_a = OrientedBox3D.from_aabb((-2.0, -2.0, -2.0, 0.0, 2.0, 2.0))
        box_b = OrientedBox3D(
            center=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            axes=Rz.T,  # local axes rotated by Rz in world frame
            half_extents=np.array([1.0, 2.0, 2.0], dtype=np.float64),
        )
        u_tilted = ExclusionFieldUnion("tilted_wedge", (box_a, box_b))
        assert u_tilted.contains_ball(np.array([0.00002, 1.0, 0.0]), 0.1) is False

        # Counterexample 2b: 1e-5 gap on y,z in [-1e7, 1e7] MUST NOT be bridged by scale-relative seam_tol
        wide_a = OrientedBox3D.from_aabb((-2.0, -1e7, -1e7, 0.0, 1e7, 1e7))
        wide_b = OrientedBox3D.from_aabb((0.00001, -1e7, -1e7, 2.0, 1e7, 1e7))
        u_wide_gap = ExclusionFieldUnion("wide_gap", (wide_a, wide_b))
        assert u_wide_gap.contains_ball(np.array([0.000005, 0.0, 0.0]), 0.1) is False

        # Positive control: seamless abutting split boxes x in [-2, 0] and [0, 2], y,z in [-2, 2]
        u_abut = ExclusionFieldUnion(
            "seamless_abut",
            (
                OrientedBox3D.from_aabb((-2.0, -2.0, -2.0, 0.0, 2.0, 2.0)),
                OrientedBox3D.from_aabb((0.0, -2.0, -2.0, 2.0, 2.0, 2.0)),
            ),
        )
        assert u_abut.contains_ball(np.array([0.0, 0.0, 0.0]), 0.5) is True

    def test_p0_4_r2_oblique_rotation_and_near_collinear_permutation_invariance(self) -> None:
        """Astra Round-2 P0-4.3: [0, pi/2 - 0.008] under rotvec(0.5,0.6,0.1) & near-collinear permutations."""
        # Counterexample 3a: XY datum normals at [0, pi/2 - 0.008], rotated by rotvec (0.5, 0.6, 0.1)
        env = OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
        a1 = math.pi / 2.0 - 0.008
        n0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        n1 = np.array([math.cos(a1), math.sin(a1), 0.0], dtype=np.float64)
        c_base = V5TaskContract(
            task_id="ASTRA_R2_OBLIQUE_ROT",
            envelope=env,
            datum_normals=(n0, n1),
            leaked_coordinate_equations=False,
        )
        # Rodrigues rotation matrix for rotvec = (0.5, 0.6, 0.1)
        rv = np.array([0.5, 0.6, 0.1], dtype=np.float64)
        ang = float(np.linalg.norm(rv))
        k = rv / ang
        K = np.array(
            [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64
        )
        R_rv = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)

        r_base = score_contract(c_base)
        r_rot = score_contract(c_base.transformed(rot=R_rv, trans=np.zeros(3)))
        assert r_base["coordinates"]["k_oblique"] == 1.0
        assert r_rot["coordinates"]["k_oblique"] == 1.0
        _assert_scores_equal(r_base, r_rot, tol=1e-12)

        # Counterexample 3b: XY datum normals at [0, pi/2, 0.6, 0.601, 0.602] under all permutations
        angles = [0.0, math.pi / 2.0, 0.6, 0.601, 0.602]
        vecs = [np.array([math.cos(a), math.sin(a), 0.0], dtype=np.float64) for a in angles]
        orders = [
            [0, 1, 2, 3, 4],
            [4, 3, 2, 1, 0],
            [3, 4, 2, 1, 0],
        ]
        rng = np.random.default_rng(2026)
        for _ in range(20):
            orders.append(list(rng.permutation(5)))

        k_vals = []
        d_vals = []
        for order in orders:
            c_ord = V5TaskContract(
                task_id="ASTRA_R2_CLUSTER_PERM",
                envelope=env,
                datum_normals=tuple(vecs[i] for i in order),
                leaked_coordinate_equations=False,
            )
            r_ord = score_contract(c_ord)
            k_vals.append(r_ord["coordinates"]["k_oblique"])
            d_vals.append(r_ord["D_deriv"])
        assert len(set(k_vals)) == 1, f"Order-dependent oblique counts: {k_vals}"
        assert max(d_vals) - min(d_vals) < 1e-12


# ---------------------------------------------------------------------------
# 10. Cross-Dataset Extractor Integrity, No-Zero-Imputation & Determinism
# ---------------------------------------------------------------------------

def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")


class TestCrossDatasetIntegrityAndDeterminism:
    pytestmark = requires_historical_data

    def test_v4_16tasks_integrity_and_missing_baselines_strict_none(self) -> None:
        rows = score_v4_16tasks()
        assert len(rows) == 16
        _assert_no_nan_or_inf(rows)
        json.dumps(rows, allow_nan=False)

        expected_lineages = {"T1_clevis", "T2_B31_node", "T3_carrier_cover", "T4_mount"}
        assert {r["lineage_id"] for r in rows} == expected_lineages
        for r in rows:
            assert r["G"] == r["expected_grade"]
            assert r["baselines"]["D3_v2"] is None
            if r["baselines"]["public_step_faces"] is not None:
                assert r["baselines"]["public_step_faces"] > 0
            if r["family"] in ("T1", "T4"):
                assert r["baselines"]["public_step_faces"] is None

    def test_exp4_and_exp2_integrity_lineage_and_baselines(self) -> None:
        res = score_exp4_and_exp2_tasks()
        exp4 = res["exp4_tasks"]
        exp2 = res["exp2_tasks"]
        assert len(exp4) == 14
        assert len(exp2) == 15
        _assert_no_nan_or_inf(res)
        json.dumps(res, allow_nan=False)

        by_id_4 = {r["task_id"]: r for r in exp4}
        by_id_2 = {r["task_id"]: r for r in exp2}
        assert by_id_4["S1_B31__Part_004"]["lineage_id"] == "B31__Part_004"
        assert by_id_4["S3_B31__Part_004"]["lineage_id"] == "B31__Part_004"
        assert by_id_4["S1_C71KB__G_5"]["lineage_id"] == "C71KB__G_5"
        assert by_id_4["S3_C71KB__G_5"]["lineage_id"] == "C71KB__G_5"
        assert by_id_2["S1_B31__Part_051"]["lineage_id"] == "B31__Part_051"
        assert by_id_2["S3_B31__Part_051"]["lineage_id"] == "B31__Part_051"

        for pk in ("B31__Part_004", "C71KB__G_5", "B31__Part_051"):
            assert by_id_2[f"S1_{pk}"]["D_deriv"] > by_id_2[f"S3_{pk}"]["D_deriv"]
            assert by_id_2[f"S1_{pk}"]["D_v5"] > by_id_2[f"S3_{pk}"]["D_v5"]

        for tid in ("S2_COOLANT_BRIDGE_BRACKET", "S4_STEEL_CANTILEVER_BRACKET", "S4_AL_BATTERY_LUG"):
            b = by_id_4[tid]["baselines"]
            assert by_id_4[tid]["lineage_id"] == tid
            assert b["D1_faces"] is None
            assert b["D3_v2"] is None
            assert b["prompt_tokens"] > 0
            assert b["raw_constraint_count"] > 0

        for tid in ("S3_ADV_C71KB__G_87", "S3_ADV_C71KB__G_86"):
            b = by_id_4[tid]["baselines"]
            assert by_id_4[tid]["track"] == "advanced_hpdc"
            assert b["D1_faces"] is not None and b["D1_faces"] > 0
            assert b["D3_v2"] is None

        assert by_id_4["S4_AL_BATTERY_LUG"]["D_tight"] > by_id_4["S4_STEEL_CANTILEVER_BRACKET"]["D_tight"]
        assert by_id_4["S4_AL_BATTERY_LUG"]["D_v5"] > by_id_4["S4_STEEL_CANTILEVER_BRACKET"]["D_v5"]
        assert by_id_2["S1_B31__Part_051"]["D_deriv"] > by_id_2["S1_C71KB__G_5"]["D_deriv"]
        assert by_id_2["S1_B31__Part_051"]["D_v5"] > by_id_2["S1_C71KB__G_5"]["D_v5"]

    def test_bitwise_deterministic_repeatability(self) -> None:
        s1 = json.dumps(score_v5_contract_suite(), sort_keys=True, allow_nan=False)
        s2 = json.dumps(score_v5_contract_suite(), sort_keys=True, allow_nan=False)
        assert s1 == s2

        v4_1 = json.dumps(score_v4_16tasks(), sort_keys=True, allow_nan=False)
        v4_2 = json.dumps(score_v4_16tasks(), sort_keys=True, allow_nan=False)
        assert v4_1 == v4_2

        e1 = json.dumps(score_exp4_and_exp2_tasks(), sort_keys=True, allow_nan=False)
        e2 = json.dumps(score_exp4_and_exp2_tasks(), sort_keys=True, allow_nan=False)
        assert e1 == e2

    def test_scorer_source_zero_outcome_leakage_guard(self) -> None:
        src = (_THIS_DIR / "v5_difficulty_scorer.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_literals = {
            "exp4_200ep_parsed_local.json",
            "episodes",
            "Mean CD",
            "Mean Score",
            "u_eco",
            "strict_pass",
            "pass_rate",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in forbidden_literals:
                    assert bad not in node.value, f"Forbidden outcome literal {bad!r} found in scorer!"


# ---------------------------------------------------------------------------
# 11. Astra Round-2 P1-1 & P1-2: Rasch Structural-Tie Row-Order Invariance & Report Reconciliation
# ---------------------------------------------------------------------------

class TestP11AndP12ReconciliationAndRaschTies:
    @requires_historical_data
    def test_p1_1_rasch_row_reversal_zero_drift(self) -> None:
        """Astra Round-2 P1-1: Exp 2 All-15 Rasch rho=+0.43301 (p=0.13333) & Pooled Rasch have 0.0 drift on row reversal."""
        import run_empirical_validation as rev

        exp_scored = score_exp4_and_exp2_tasks()
        pred_exp2 = {t["task_id"]: float(t["D_v5"]) for t in exp_scored["exp2_tasks"]}
        exp2_raw = json.loads(
            (Path(__file__).resolve().parents[1] / "cad_harness_stage0" / "exp2_difficulty" / "exp2_difficulty_results.json").read_text(encoding="utf-8")
        )
        eps2 = [
            {
                "task_id": str(ep["task_id"]),
                "model": str(ep["model_id"]),
                "y": 1 if bool(ep.get("judge", {}).get("strict_pass", False)) else 0,
            }
            for ep in exp2_raw["episodes"]
        ]
        res_fwd = rev.compute_rasch_spearman_row_order_invariant(eps2, pred_exp2, model_key="model", reg=0.25)
        res_rev = rev.compute_rasch_spearman_row_order_invariant(list(reversed(eps2)), pred_exp2, model_key="model", reg=0.25)
        assert abs(float(res_fwd["rho"]) - 0.4330127018922193) < 1e-5
        assert abs(float(res_fwd["rho"]) - float(res_rev["rho"])) == 0.0
        assert abs(float(res_fwd["p_perm"]) - (2.0 / 15.0)) < 1e-5
        assert abs(float(res_fwd["p_perm"]) - float(res_rev["p_perm"])) == 0.0

        # Also verify Exp 4 + Exp 2 pooled Rasch correlation is row-reversal invariant
        exp4_raw = json.loads(
            (Path(__file__).resolve().parents[1] / "cad_harness_stage0" / "exp4_leaderboard" / "exp4_200ep_parsed_local.json").read_text(encoding="utf-8")
        )
        eps4 = [
            {
                "task_id": str(r["task_id"]),
                "model": f"exp4::{r['model']}",
                "y": int(r["strict"]),
            }
            for r in exp4_raw["rows"]
            if r.get("status") == "OK"
        ]
        eps2_study = [
            {"task_id": e["task_id"], "model": f"exp2::{e['model']}", "y": e["y"]}
            for e in eps2
        ]
        pooled_eps = eps4 + eps2_study
        pred_pooled = {**pred_exp2, **{t["task_id"]: float(t["D_v5"]) for t in exp_scored["exp4_tasks"]}}
        p_fwd = rev.compute_rasch_spearman_row_order_invariant(pooled_eps, pred_pooled, model_key="model", reg=0.25)
        p_rev = rev.compute_rasch_spearman_row_order_invariant(list(reversed(pooled_eps)), pred_pooled, model_key="model", reg=0.25)
        assert abs(float(p_fwd["rho"]) - float(p_rev["rho"])) == 0.0
        assert abs(float(p_fwd["rho"]) - 0.45863) < 1e-4

    def test_p1_2_report_matches_verification_json(self) -> None:
        """Astra Round-2 P1-2: automated check guaranteeing zero transcription drift between JSON and report."""
        json_path = _THIS_DIR / "verification_results.json"
        report_path = _THIS_DIR / "V5_DIFFICULTY_METRIC_REPORT.md"
        assert json_path.exists() and report_path.exists()
        data = json.loads(json_path.read_text(encoding="utf-8"))
        report = report_path.read_text(encoding="utf-8")

        # 1. Optimizer diagnostics
        opt = data["optimizer_diagnostics"]
        assert opt["n_precision_loss"] == 0
        assert opt["total_fits"] == opt["n_converged"]
        assert f"{opt['total_fits']:,}/{opt['n_converged']:,}" in report
        assert f"{opt['max_abs_grad_inf']:.3e}" in report

        # 2. Key headline metrics across supports (exact 5-decimal Brier & pre-rounding BSS parity)
        e4 = data["common_support_showdowns"]["exp4_all_full_support"]
        e4_cv = e4["lolo_cv_lltm"]["results"]
        assert f"{e4_cv['D_v5']['micro_brier']:.5f}" in report
        assert f"+{e4_cv['D_v5']['bss_micro_vs_null']:.5f}" in report
        assert f"{e4_cv['D_v5']['lineage_macro_brier']:.5f}" in report
        assert f"{e4_cv['prompt_tokens']['micro_brier']:.5f}" in report
        assert f"+{e4_cv['prompt_tokens']['bss_micro_vs_null']:.5f}" in report
        assert f"{e4_cv['prompt_tokens']['lineage_macro_brier']:.5f}" in report
        assert f"{e4_cv['ability_plus_family_only']['micro_brier']:.5f}" in report
        assert f"{e4_cv['raw_constraint_count']['micro_brier']:.5f}" in report
        assert f"{e4_cv['null_ability_only']['micro_brier']:.5f}" in report

        # 3. Exp 2 All-15 Brier (0.05232, NOT stale 0.05252!) & Rasch structural-tie (+0.43301)
        e2 = data["common_support_showdowns"]["exp2_all_full_support"]
        e2_brier = e2["lolo_cv_lltm"]["results"]["D_v5"]["micro_brier"]
        e2_rasch = e2["task_level_spearman"]["D_v5"]["rasch_b_emp"]["rho"]
        assert f"{e2_brier:.5f}" in report
        assert "0.05252" not in report, "Stale Exp 2 Brier 0.05252 must not appear in report!"
        assert f"+{e2_rasch:.5f}" in report

        # 4. Pooled Rasch & Brier
        pool = data["common_support_showdowns"]["exp4_exp2_pooled_full_support"]
        pool_rasch = pool["task_level_spearman"]["D_v5"]["rasch_b_emp"]["rho"]
        pool_brier = pool["lolo_cv_lltm"]["results"]["D_v5"]["micro_brier"]
        assert f"+{pool_rasch:.5f}" in report
        assert f"{pool_brier:.5f}" in report

        # 5. LOSO equal-scenario macro Brier
        loso = data["loso_unseen_scenario_transfer"]["exp4_all_14_loso"]["loso_cv_lltm"]["results"]
        for mkey in ("D_v5", "V5_3axis", "G", "prompt_tokens"):
            assert f"{loso[mkey]['lineage_macro_brier']:.5f}" in report

        # 6. 208-cell all-8-unobserved sensitivity
        s208 = data["data_integrity_and_controls"]["exp4_missing_cells_and_sensitivity"]["sensitivity_on_scheduled_208_all_8_unobserved"]
        assert f"{s208['all_8_as_fail_208']['D_v5_lolo_micro_brier']:.5f}" in report
        assert f"{s208['all_8_as_fail_208']['prompt_tokens_lolo_micro_brier']:.5f}" in report
        assert f"{s208['all_8_as_pass_208']['D_v5_lolo_micro_brier']:.5f}" in report
        assert f"{s208['all_8_as_pass_208']['prompt_tokens_lolo_micro_brier']:.5f}" in report

        # 7. Exact measured SI / SO(3) drifts match l3_formula_theory.md & no stale 2.67e-15 / 1.69e-14
        theory = (_THIS_DIR / "l3_formula_theory.md").read_text(encoding="utf-8")
        for stale in ("2.67e-15", "1.69e-14"):
            assert stale not in report, f"Stale drift {stale} must not appear in report!"
        assert "3.553e-15" in report and "3.553e-15" in theory
        assert "2.487e-14" in report and "2.487e-14" in theory

        # 8. Provenance honesty: V4 private judge bounds explicitly disclosed, no blanket 0% private claim for V4
        assert "v4_frozen_contract_with_private_judge_bounds" in report
        assert "legacy_v4_private_nominal_gaps_and_eco_states" in report
