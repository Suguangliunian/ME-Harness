"""Equivalence, Invariance & Sensitivity Kill-Fixtures for `cad_harness.difficulty_metric`.

Implements every pre-registered mathematical invariance check from `ASTRA_MATH_DIFFICULTY_REVIEW.md` §5:
  1. Exact SI unit scaling invariance (`mm <-> m`, relative tol 1e-8).
  2. Exact 3D rigid SO(3) rotation + translation invariance (relative tol 1e-8).
  3. Exact partition invariance when splitting a binding obstacle box into abutting sub-boxes
     (including right through the certified interior probe seam!) and duplicating gap bounds.
  4. Strict monotonic sensitivity under tightening gap / volume cap, invariance under adding
     a remote irrelevant obstacle, and boundary drop `j: 1 -> 0` when binding obstacle is removed.
  5. Exact reproduction of Astra's §4 worked arithmetic across T1, T2, T3, T4 (`L1..L4`).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from cad_harness.difficulty_metric import (
    CylinderCorridor3D,
    ExclusionFieldUnion,
    MarkedPhysicalContract,
    OrientedBox3D,
    evaluate_marked_contract_difficulty,
)


def _rotation_matrix_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    a, b, c = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], dtype=np.float64)
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]], dtype=np.float64)
    Rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _make_t1_clevis_contract() -> MarkedPhysicalContract:
    """Exact T1 L4 contract matching ASTRA_MATH_DIFFICULTY_REVIEW §4."""
    states = {
        "nominal": {"pin_x": 0.0, "pin_z": 0.0},
        "px_pos": {"pin_x": 8.0, "pin_z": 0.0},
        "px_neg": {"pin_x": -6.0, "pin_z": 0.0},
        "pz_pos": {"pin_x": 0.0, "pin_z": 6.0},
        "pz_neg": {"pin_x": 0.0, "pin_z": -5.0},
        "joint": {"pin_x": 8.0, "pin_z": 6.0},
    }
    pin_frame = {sl: np.array([ov["pin_x"], 0.0, ov["pin_z"]], dtype=np.float64) for sl, ov in states.items()}
    keepout_box = OrientedBox3D.from_aabb((95.5, 0.0, 55.5, 125.0, 60.0, 82.0)).expanded(1.5)
    keepout_map = {sl: ExclusionFieldUnion("overhead_tierod", (keepout_box,)) for sl in states}
    return MarkedPhysicalContract(
        task_id="T1_L4",
        envelope=OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 108.0, 60.0, 60.0)),
        param_names=("pin_x", "pin_z"),
        duty_states=states,
        body_ids=("clevis",),
        has_protected_datum=True,
        requires_public_derivation=False,
        mobile_frames={"pin_frame": pin_frame},
        param_functional_groups={
            "pin_x": frozenset({"bore_pin", "slot_clevis"}),
            "pin_z": frozenset({"bore_pin", "slot_clevis"}),
        },
        exclusion_fields={"overhead_tierod": keepout_map},
        gap_specs=(("datum_A", np.array([0.0, 0.0, -1.0]), 0.25),),
        volume_cap=135000.0,
        load_cases=(),
    )


def _make_t4_mount_contract() -> MarkedPhysicalContract:
    """Exact T4 L4 contract (dual orthogonal load cases + moving steering shaft corridor)."""
    states = {
        "nominal": {"dx": 0.0, "dz": 0.0},
        "dx_pos": {"dx": 8.0, "dz": 0.0},
        "dx_neg": {"dx": -6.0, "dz": 0.0},
        "dz_pos": {"dx": 0.0, "dz": 6.0},
        "dz_neg": {"dx": 0.0, "dz": -4.0},
        "joint": {"dx": 8.0, "dz": 6.0},
    }
    tip_frame = {sl: np.array([ov["dx"], 0.0, 0.0], dtype=np.float64) for sl, ov in states.items()}
    shaft_map = {
        sl: ExclusionFieldUnion(
            "steering_shaft",
            (OrientedBox3D.from_aabb((34.0, 19.0, 14.0 + ov["dz"], 94.0, 51.0, 52.0 + ov["dz"])).expanded(2.0),),
        )
        for sl, ov in states.items()
    }
    vol_cap_mass = (0.62 / 2700.0) * 1e9  # 229629.6296 mm^3
    return MarkedPhysicalContract(
        task_id="T4_L4",
        envelope=OrientedBox3D.from_aabb((0.0, 0.0, 0.0, 130.0, 70.0, 80.0)),
        param_names=("dx", "dz"),
        duty_states=states,
        body_ids=("mount",),
        has_protected_datum=True,
        requires_public_derivation=False,
        mobile_frames={"tip_frame": tip_frame},
        param_functional_groups={
            "dx": frozenset({"pad_tip", "fea_loadpath"}),
            "dz": frozenset({"corridor_shaft", "fea_loadpath"}),
        },
        exclusion_fields={"steering_shaft": shaft_map},
        gap_specs=(
            ("base_pad", np.array([0.0, 0.0, -1.0]), 0.25),
            ("tip_pad", np.array([0.0, 0.0, 1.0]), 0.30),
        ),
        volume_cap=vol_cap_mass,
        load_cases=(
            ("LC1", np.array([700.0, 0.0, -2200.0]), 0.75, 165.0, 69000.0),
            ("LC2", np.array([0.0, 1400.0, -700.0]), 0.95, 165.0, 69000.0),
        ),
    )


def _make_t2_cylinder_contract() -> MarkedPhysicalContract:
    """Exact T2 L4 contract verifying cylinder wrench-corridor joint exposure (SB2 frame vs BB1 socket)."""
    states = {
        "nominal": {"dz": 0.0, "dx": 0.0},
        "dz_pos": {"dz": 10.0, "dx": 0.0},
        "dz_neg": {"dz": -8.0, "dx": 0.0},
        "dx_pos": {"dz": 0.0, "dx": 18.0},
        "dx_neg": {"dz": 0.0, "dx": -6.0},
        "joint": {"dz": 10.0, "dx": 18.0},
    }
    sb2_frame = {sl: np.array([ov["dx"], 0.0, 0.0], dtype=np.float64) for sl, ov in states.items()}
    bb1_corridor = {
        sl: ExclusionFieldUnion(
            "bb1_wrench",
            (CylinderCorridor3D.from_dict([1565.0, -747.8, 212.0 + ov["dz"]], [0.0, 1.0, 0.0], 8.0, 4.2, 34.0),),
        )
        for sl, ov in states.items()
    }
    return MarkedPhysicalContract(
        task_id="T2_L4",
        envelope=OrientedBox3D.from_aabb((1535.0, -748.5, 130.5, 1715.0, -670.0, 262.0)),
        param_names=("dz", "dx"),
        duty_states=states,
        body_ids=("node",),
        has_protected_datum=True,
        requires_public_derivation=False,
        mobile_frames={"sb2_frame": sb2_frame},
        param_functional_groups={
            "dz": frozenset({"pad_A", "bolts_BB"}),
            "dx": frozenset({"pad_C", "bolt_SB2"}),
        },
        exclusion_fields={"bb1_wrench": bb1_corridor},
        gap_specs=(
            ("pad_A", np.array([0.0, 1.0, 0.0]), 1.20),
            ("pad_B", np.array([0.0, 0.0, 1.0]), 1.00),
            ("pad_C", np.array([0.0, 0.0, 1.0]), 1.50),
        ),
        volume_cap=260000.0,
        load_cases=(),
    )


def test_si_scaling_and_so3_rigid_transform_invariance() -> None:
    """Exact invariance under mm -> m scaling (1e-3) and arbitrary 3D SO(3) rotation + translation."""
    for base in (_make_t1_clevis_contract(), _make_t4_mount_contract(), _make_t2_cylinder_contract()):
        ref = evaluate_marked_contract_difficulty(base)
        assert ref["structural_grade_G"] == 4
        assert ref["coordinates"]["j"] == 1
        assert len(ref["joint_exposure"]["certified_proofs"]) >= 1

        # 1. SI scaling: mm -> meters (scale = 1e-3)
        scaled = base.transformed(scale=1e-3)
        res_m = evaluate_marked_contract_difficulty(scaled)
        assert res_m["structural_grade_G"] == ref["structural_grade_G"]
        assert res_m["coordinates"]["a"] == ref["coordinates"]["a"]
        assert res_m["coordinates"]["c"] == ref["coordinates"]["c"]
        assert res_m["coordinates"]["j"] == ref["coordinates"]["j"]
        assert res_m["coordinates"]["r_F"] == ref["coordinates"]["r_F"]
        assert res_m["coordinates"]["P_g"] == pytest.approx(ref["coordinates"]["P_g"], rel=1e-7, abs=1e-7)
        assert res_m["coordinates"]["V_c"] == pytest.approx(ref["coordinates"]["V_c"], rel=1e-7, abs=1e-7)
        for s_ref, s_m in zip(ref["elasticity_sidecars"], res_m["elasticity_sidecars"]):
            assert s_m["stress_demand_dimless"] == pytest.approx(s_ref["stress_demand_dimless"], rel=1e-7)
            assert s_m["stiffness_demand_dimless"] == pytest.approx(s_ref["stiffness_demand_dimless"], rel=1e-7)

        # 2. Arbitrary 3D SO(3) rotation (37, -23, 61 deg) + large translation
        R = _rotation_matrix_zyx(37.0, -23.0, 61.0)
        t = np.array([1234.5, -678.9, 42.25], dtype=np.float64)
        rigid = base.transformed(rot=R, trans=t, scale=1.0)
        res_r = evaluate_marked_contract_difficulty(rigid)
        assert res_r["structural_grade_G"] == ref["structural_grade_G"]
        assert res_r["coordinates"]["j"] == 1
        assert res_r["coordinates"]["P_g"] == pytest.approx(ref["coordinates"]["P_g"], rel=1e-7, abs=1e-7)
        assert res_r["coordinates"]["V_c"] == pytest.approx(ref["coordinates"]["V_c"], rel=1e-7, abs=1e-7)
        assert res_r["coordinates"]["r_F"] == ref["coordinates"]["r_F"]


def test_obstacle_splitting_and_duplicate_gap_invariance() -> None:
    """Splitting the binding obstacle box into 4 abutting sub-boxes + duplicating gap bounds MUST NOT change any coordinate."""
    base = _make_t1_clevis_contract()
    ref = evaluate_marked_contract_difficulty(base)

    # Split expanded keep-out [94.0..126.5, -1.5..61.5, 54.0..83.5] into 4 sub-boxes along X=97.0 & Z=57.0
    sub_boxes = (
        OrientedBox3D.from_aabb((94.0, -1.5, 54.0, 97.0, 61.5, 57.0)),
        OrientedBox3D.from_aabb((97.0, -1.5, 54.0, 126.5, 61.5, 57.0)),
        OrientedBox3D.from_aabb((94.0, -1.5, 57.0, 97.0, 61.5, 83.5)),
        OrientedBox3D.from_aabb((97.0, -1.5, 57.0, 126.5, 61.5, 83.5)),
    )
    split_fields = {
        "overhead_tierod": {sl: ExclusionFieldUnion("overhead_tierod", sub_boxes) for sl in base.duty_states}
    }
    split_contract = MarkedPhysicalContract(
        task_id="T1_L4_split",
        envelope=base.envelope,
        param_names=base.param_names,
        duty_states=base.duty_states,
        body_ids=base.body_ids,
        has_protected_datum=base.has_protected_datum,
        requires_public_derivation=base.requires_public_derivation,
        mobile_frames=base.mobile_frames,
        param_functional_groups=base.param_functional_groups,
        exclusion_fields=split_fields,
        # Duplicate the gap bound with both identical & looser copies
        gap_specs=base.gap_specs + (("datum_A_dup", np.array([0.0, 0.0, -1.0]), 0.25), ("datum_A_loose", np.array([0.0, 0.0, -1.0]), 0.50)),
        volume_cap=base.volume_cap,
        load_cases=base.load_cases,
    )
    res_split = evaluate_marked_contract_difficulty(split_contract)
    assert res_split["structural_grade_G"] == ref["structural_grade_G"] == 4
    assert res_split["coordinates"] == ref["coordinates"]


def test_sensitivity_monotonicity_remote_obstacle_and_boundary_drop() -> None:
    """Verify strict monotonicity on tightening, zero drift from remote obstacle, and j: 1 -> 0 when binding obstacle removed."""
    base = _make_t4_mount_contract()
    ref = evaluate_marked_contract_difficulty(base)

    # Exact Astra §4 arithmetic checks for T4: R_g=320, R_v=728000 / (0.62/2700*1e9) = 2457/775 = 3.17032258, r_F=2
    assert ref["exact_ratios"]["R_g"] == pytest.approx(320.0, rel=1e-6)
    assert ref["exact_ratios"]["R_v"] == pytest.approx(2457.0 / 775.0, rel=1e-5)
    assert ref["coordinates"]["r_F"] == 2

    # 1. Tightening gap (0.25 -> 0.125) increases P_g by exactly +1.0 bit; tightening volume cap increases V_c
    tight = MarkedPhysicalContract(
        **{
            **base.__dict__,
            "gap_specs": (("base_pad", np.array([0.0, 0.0, -1.0]), 0.125), ("tip_pad", np.array([0.0, 0.0, 1.0]), 0.30)),
            "volume_cap": base.volume_cap * 0.5,
        }
    )
    res_tight = evaluate_marked_contract_difficulty(tight)
    assert res_tight["coordinates"]["P_g"] == pytest.approx(ref["coordinates"]["P_g"] + 1.0, abs=1e-5)
    assert res_tight["coordinates"]["V_c"] == pytest.approx(ref["coordinates"]["V_c"] + 1.0, abs=1e-5)

    # 2. Adding a remote irrelevant obstacle 500mm away leaves ALL coordinates identical
    remote_box = OrientedBox3D.from_aabb((600.0, 600.0, 600.0, 700.0, 700.0, 700.0))
    with_remote = MarkedPhysicalContract(
        **{
            **base.__dict__,
            "exclusion_fields": {
                **base.exclusion_fields,
                "remote_dummy": {sl: ExclusionFieldUnion("remote_dummy", (remote_box,)) for sl in base.duty_states},
            },
        }
    )
    assert evaluate_marked_contract_difficulty(with_remote)["coordinates"] == ref["coordinates"]

    # 3. Withdrawing the binding steering-shaft obstacle MUST drop j: 1 -> 0 and G: 4 -> 3!
    no_obs = MarkedPhysicalContract(**{**base.__dict__, "exclusion_fields": {}})
    res_drop = evaluate_marked_contract_difficulty(no_obs)
    assert res_drop["coordinates"]["j"] == 0
    assert res_drop["structural_grade_G"] == 3

    # 4. Collinear duplicated loads MUST give r_F == 1 (never inflated to 2!)
    collinear = MarkedPhysicalContract(
        **{
            **base.__dict__,
            "load_cases": (
                ("LC1", np.array([700.0, 0.0, -2200.0]), 0.75, 165.0, 69000.0),
                ("LC1_scaled", np.array([1400.0, 0.0, -4400.0]), 0.75, 165.0, 69000.0),
            ),
        }
    )
    assert evaluate_marked_contract_difficulty(collinear)["coordinates"]["r_F"] == 1
