"""V4 Stage 0 Regression Tests covering all Astra blind-audit bugs, V1.2.1 Params anti-smuggling,
public STEP geometry inspection, masked-vs-disclosed 2x2 parity, Go/No-Go bore gauges, and T3 multi-part export."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from cad_harness.cad_ops_policy import resolve_cad_ops_policy
from cad_harness.layer1_bundle import (
    EcoParamContract,
    PrivateContract,
    PublicParamRange,
    PublicTaskSpec,
    Scenario,
    Track,
    write_task_bundle,
)
from cad_harness.layer2_context import ContextPackage
from cad_harness.layer3_runner import (
    ApiToolLoopRunner,
    GatewayConfig,
    run_public_geometry_inspector,
)
from cad_harness.layer5a_exporter import export_candidate_stage5a
from cad_harness.layer5b_judge import (
    check_analytic_feature_preservation,
    judge_stage5b_readonly,
)
from cad_harness.legacy_adapter import (
    EVAL_ADJUSTABLE_PATH,
    audit_ast_with_policy,
    check_extreme_coord_table_breaker,
    has_build123d,
)
from cad_harness.s2_assembly_plugin import (
    S2AssemblySpec,
    S2InterfacePad,
    S2NeighborKeepOut,
    _exact_brep_distance_mm,
    _exact_intersection_volume_mm3,
    evaluate_go_nogo_through_holes,
    evaluate_s2_assembly_readonly,
)
from cad_harness.s4_fea_plugin import (
    check_mesh_bc_connectivity,
    compute_consistent_nodal_loads_3d,
)

requires_build123d = pytest.mark.skipif(not has_build123d(), reason="Requires build123d 0.13.0 + OCP")


def test_astra_bug1_s4_disjoint_c3d10_and_zero_area_load_rejected() -> None:
    """Exact reproduction of Astra Round 1 in-memory S4 counterexamples."""
    # Counterexample A: two disjoint 10-node tetrahedra (IDs 1..10 and 11..20), fix=1, load=2
    tets = [
        (1, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
        (2, (11, 12, 13, 14, 15, 16, 17, 18, 19, 20)),
    ]
    conn = check_mesh_bc_connectivity(tets, fix_nids=[1], load_nids=[2])
    assert conn["reachable_elements"] == 1
    assert conn["total_c3d10"] == 2
    assert conn["all_elements_connected"] is False
    assert conn["connected"] is False, "Floating detached solid element MUST NOT pass connectivity!"

    # Overlapping fix & load node must also fail
    conn_ov = check_mesh_bc_connectivity([tets[0]], fix_nids=[1, 2], load_nids=[2])
    assert conn_ov["bc_node_overlap"] == 1
    assert conn_ov["connected"] is False

    # Counterexample B: one in-ROI node, zero triangles -> MUST return ({}, 0.0), NOT -2000N point load!
    nodes = {1: (100.0, 30.0, 80.0)}
    loads, area = compute_consistent_nodal_loads_3d(
        nodes,
        tris=[],
        load_bbox=(95.0, 0.0, 79.5, 120.0, 60.0, 80.5),
        load_vector_n=(0.0, 0.0, -2000.0),
    )
    assert area == 0.0
    assert loads == {}, "Zero-area load ROI must NEVER fall back to single-node point load!"


@pytest.mark.skipif(not EVAL_ADJUSTABLE_PATH.exists(), reason="Requires optional upstream adapter")
def test_v121_params_scalar_default_smuggling_blocked(tmp_path: Path) -> None:
    """Verify GeometryMentor V1.2.1 MAX_EXCLUDED_PARAM_SCALARS=24 and indexed coordinate regex breaker."""
    # Case 1: Indexed coordinate names (`s0_x0`, `s0_y0`, ...) in Params -> trips immediately
    indexed_fields = "\n".join(f"    s{i}_x0: float = {10.5 + i}" for i in range(12))
    src_indexed = (
        "from dataclasses import dataclass\n"
        "from build123d import Box, Shape\n"
        "@dataclass\nclass Params:\n"
        "    lug_delta_mm: float = 0.0\n"
        f"{indexed_fields}\n"
        "def build(params: Params = Params()) -> Shape:\n"
        "    return Box(10, 10, 10)\n"
    )
    p1 = tmp_path / "smuggle_indexed.py"
    p1.write_text(src_indexed, encoding="utf-8")
    ast1 = audit_ast_with_policy(p1, policy=resolve_cad_ops_policy("pure_native"))
    assert ast1["params_coord_smuggling_detected"] is True
    brk1 = check_extreme_coord_table_breaker(ast1, reference_face_count=6, max_floats_per_face=16.0)
    assert brk1["tripped"] is True

    # Case 2: 140 unindexed scalar floats dumped into Params for a 6-face part -> excess (>24) trips floats_per_face > 16
    many_fields = "\n".join(f"    dim_val_{i}: float = {12.345 + i * 0.1:.3f}" for i in range(140))
    src_excess = (
        "from dataclasses import dataclass\n"
        "from build123d import Box, Shape\n"
        "@dataclass\nclass Params:\n"
        "    eco_shift_mm: float = 0.0\n"
        f"{many_fields}\n"
        "def build(params: Params = Params()) -> Shape:\n"
        "    return Box(params.dim_val_0, params.dim_val_1, params.dim_val_2)\n"
    )
    p2 = tmp_path / "smuggle_excess.py"
    p2.write_text(src_excess, encoding="utf-8")
    ast2 = audit_ast_with_policy(p2, policy=resolve_cad_ops_policy("pure_native"))
    assert ast2["params_non_eco_numeric_count"] == 140
    assert ast2["params_excess_numeric_literals"] == 116
    brk2 = check_extreme_coord_table_breaker(ast2, reference_face_count=6, max_floats_per_face=16.0)
    assert brk2["tripped"] is True
    assert brk2["floats_per_face"] > 16.0


def test_masked_vs_disclosed_verify_receipt_parity(tmp_path: Path) -> None:
    """Verify V4 Exp 3 2x2 switch: identical runner binary masks V2/V3 feedback while keeping full server logs."""
    calls: list[dict] = []

    def fake_transport(_gw: GatewayConfig, payload: dict) -> dict:
        calls.append(payload)
        if len(calls) == 1:
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "write_and_verify_solution",
                                "arguments": json.dumps({"code": "from dataclasses import dataclass\n@dataclass\nclass Params:\n    d_mm: float = 0.0\ndef build(p=Params()):\n    return None\n"}),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30},
            }
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "tc2", "type": "function", "function": {"name": "submit_final", "arguments": "{}"}}],
                },
            }],
            "usage": {"prompt_tokens": 60, "completion_tokens": 10},
        }

    def fake_verify(_p: Path) -> dict:
        return {
            "v1_ok": True,
            "v1_errors": [],
            "v2_ok": True,
            "v3_ok": True,
            "v3_topology": {"surface_area_mm2": 12345.6, "n_faces": 14},
        }

    pub_dir = tmp_path / "public"
    pub_dir.mkdir()
    ctx = ContextPackage(
        task_id="T_MASK",
        scenario="S1",
        track="main",
        system_prompt="sys",
        user_prompt="usr",
        cheatsheet_included=True,
        public_files_listed=(),
    )
    runner = ApiToolLoopRunner(
        GatewayConfig(base_url="http://localhost:9999/v1", api_key_env="DUMMY", model_id="m"),
        mode="H3_cad_harness",
        max_rounds=4,
        mask_public_verify_feedback=True,
        enable_rollback=False,
        transport_fn=fake_transport,
    )
    rec = runner.run_episode(ctx, public_dir=pub_dir, vault_root=tmp_path / "vault", episode_id="ep_mask", verify_fn=fake_verify)
    # Inspect second turn tool message sent to model: must NOT contain surface_area_mm2!
    second_turn_msgs = calls[1]["messages"]
    tool_msg = next(m for m in second_turn_msgs if m.get("role") == "tool")
    assert "surface_area_mm2" not in tool_msg["content"]
    assert "MASKED_NEUTRAL_RECEIPT" in tool_msg["content"]
    # Meanwhile server trajectory MUST retain full verify dict for audit accounting!
    traj_txt = (rec.vault_dir / "trajectory.jsonl").read_text(encoding="utf-8")
    assert "12345.6" in traj_txt


@requires_build123d
def test_s2_zero_silent_pass_and_gonogo_bore_gauges(tmp_path: Path) -> None:
    """Verify S2 rejects missing obstacle STEP, null geometry ops, blocked bolt corridors, and passes valid bores."""
    from build123d import Align, Box, Cylinder, Location, export_step

    # 1. Null shapes raise RuntimeError (never 9999.0 or 0.0!)
    with pytest.raises(RuntimeError):
        _exact_brep_distance_mm(None, None)
    with pytest.raises(RuntimeError):
        _exact_intersection_volume_mm3(None, None)

    # 2. Missing obstacle STEP file MUST produce UNGRADABLE (passed=False, utility=0.0)
    plate = Box(60, 40, 10, align=(Align.MIN, Align.MIN, Align.MIN)) - Location((30, 20, 0)) * Cylinder(
        radius=5.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    spec_missing = S2AssemblySpec(
        obstacles=(S2NeighborKeepOut(name="missing_neighbor", step_path="nonexistent_neighbor.step"),),
    )
    import numpy as np

    rep_missing = evaluate_s2_assembly_readonly(plate, np.zeros((0, 3)), {"n_shells": 1}, spec_missing, base_dir=tmp_path)
    assert rep_missing["status"] == "UNGRADABLE"
    assert rep_missing["passed"] is False
    assert rep_missing["utility"] == 0.0

    # 3. Go/No-Go bore + tool corridor check on 10mm hole at (30, 20), Z in [0, 10]
    hole_spec = ({
        "name": "M10_mount_bore",
        "origin_mm": [30.0, 20.0, 0.0],
        "axis": [0.0, 0.0, 1.0],
        "diameter_mm": 10.0,
        "diameter_tol_mm": 0.4,
        "depth_range_mm": [0.5, 9.5],
        "tool_corridor_radius_mm": 9.0,
        "tool_corridor_range_mm": [10.5, 45.0],
    },)
    ok_clean, _, fails_clean = evaluate_go_nogo_through_holes(plate, hole_spec)
    assert ok_clean is True, f"Valid 10mm bore failed: {fails_clean}"

    # Add overhanging flange blocking wrench corridor above Z=20 -> MUST fail tool corridor!
    blocked = plate + Location((18, 10, 20)) * Box(24, 20, 6, align=(Align.MIN, Align.MIN, Align.MIN))
    ok_blk, _, fails_blk = evaluate_go_nogo_through_holes(blocked, hole_spec)
    assert ok_blk is False
    assert any("corridor blocked" in f for f in fails_blk)

    # 4. Public STEP geometry inspector reads public neighbor STEP cleanly and blocks private/open()
    pub_dir = tmp_path / "bundle_pub"
    (pub_dir / "assets").mkdir(parents=True)
    export_step(plate, str(pub_dir / "assets" / "neighbor.step"))

    res_ok = run_public_geometry_inspector(
        "sh = load_public_step('neighbor.step')\n"
        "bb = sh.bounding_box()\n"
        "print(round(bb.max.X - bb.min.X, 2), len(list(sh.faces())))\n",
        pub_dir,
    )
    assert res_ok["ok"] is True, f"Inspector failed: {res_ok}"
    assert "60.0" in res_ok["stdout"]

    res_bad = run_public_geometry_inspector("import os\nprint(os.listdir('/'))\n", pub_dir)
    assert res_bad["ok"] is False
    assert "Forbidden import" in str(res_bad.get("violations", ""))


@requires_build123d
def test_missing_gt_and_vanished_hole_and_t3_multipart_judge(tmp_path: Path) -> None:
    """Verify missing GT fails JUDGE_UNGRADABLE, vanished hole fails Hard Baseline ②, and T3 multi-part round-trips."""
    from build123d import Align, Box, Cylinder, Location

    # 1. Vanished circular hole post-ECO MUST fail check_analytic_feature_preservation (not silently skip!)
    with_hole = Box(50, 50, 6, align=(Align.MIN, Align.MIN, Align.MIN)) - Location((25, 25, 0)) * Cylinder(
        radius=6.0, height=6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    no_hole = Box(50, 50, 6, align=(Align.MIN, Align.MIN, Align.MIN))
    hb2_vanished = check_analytic_feature_preservation(with_hole, no_hole)
    assert hb2_vanished["passed"] is False
    assert any("vanished" in f for f in hb2_vanished["failures"])

    # Ballooned hole radius (R=6 -> R=10) MUST fail when allow_hole_radius_change=False
    big_hole = Box(50, 50, 6, align=(Align.MIN, Align.MIN, Align.MIN)) - Location((25, 25, 0)) * Cylinder(
        radius=10.0, height=6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    hb2_balloon = check_analytic_feature_preservation(with_hole, big_hole, allow_hole_radius_change=False)
    assert hb2_balloon["passed"] is False

    # Concentric R=6 bore inside R=11 cylindrical boss shifted together by +10mm MUST match 1-to-1 and PASS
    def _turret_plate(cx: float):
        base = Box(80, 60, 6, align=(Align.MIN, Align.MIN, Align.MIN))
        boss = Location((cx, 30, 6)) * Cylinder(radius=11.0, height=12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        bore = Location((cx, 30, 0)) * Cylinder(radius=6.0, height=18.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        return (base + boss - bore).clean()

    hb2_concentric = check_analytic_feature_preservation(_turret_plate(35.0), _turret_plate(45.0))
    assert hb2_concentric["passed"] is True, f"Concentric shifted bore/boss false-failed: {hb2_concentric}"

    # 2. Missing gt_step_path MUST return JUDGE_UNGRADABLE (0.0), NEVER 100.0!
    pub_missing = PublicTaskSpec(
        schema_version="1.4",
        task_id="T_MISS_GT",
        title="Missing GT test",
        scenario=Scenario.S1_SPEC_MODELING.value,
        track=Track.MAIN.value,
        layer_tier="Layer_A",
        cad_ops_profile="pure_native",
        allowed_cad_ops_symbols=(),
        part_family="test",
        target_tier="L1",
        public_params=(),
    )
    priv_missing = PrivateContract(
        schema_version="1.4",
        task_id="T_MISS_GT",
        part_key="T_MISS_GT",
        scenario=Scenario.S1_SPEC_MODELING.value,
        track=Track.MAIN.value,
        cad_ops_profile="pure_native",
        reference_face_count=6,
        gt_step_path="does_not_exist_gt.step",
    )
    b_miss = write_task_bundle(tmp_path / "b_miss", public_spec=pub_missing, private_contract=priv_missing, task_md="# T")
    cand_box = tmp_path / "box_sol.py"
    cand_box.write_text(
        "from dataclasses import dataclass\nfrom build123d import Box\n"
        "@dataclass\nclass Params:\n    d_mm: float = 0.0\n"
        "def build(params: Params = Params()):\n    return Box(20, 20, 10)\n",
        encoding="utf-8",
    )
    m5a_miss = export_candidate_stage5a(cand_box, b_miss, tmp_path / "out_miss")
    card_miss = judge_stage5b_readonly(m5a_miss, b_miss)
    assert card_miss.strict_pass == 0
    assert card_miss.continuous_official == 0.0
    assert card_miss.failure_category == "JUDGE_UNGRADABLE"

    # 3. T3 Persistent Multi-Part (`dict[str, Shape]`) round-trip + swap detection
    pub_mp = PublicTaskSpec(
        schema_version="1.4",
        task_id="T3_MP_TEST",
        title="Two-part coupled ECO test",
        scenario=Scenario.S3_PARAMETRIC_ECO.value,
        track=Track.MAIN.value,
        layer_tier="Layer_A",
        cad_ops_profile="pure_native",
        allowed_cad_ops_symbols=(),
        part_family="t3_coupled",
        target_tier="L3",
        public_params=(PublicParamRange(name="split_shift_mm", description="Lap shift", public_range=(-10.0, 10.0)),),
    )
    priv_mp = PrivateContract(
        schema_version="1.4",
        task_id="T3_MP_TEST",
        part_key="T3_MP_TEST",
        scenario=Scenario.S3_PARAMETRIC_ECO.value,
        track=Track.MAIN.value,
        cad_ops_profile="pure_native",
        reference_face_count=12,
        gt_step_path=None,
        eco_params=(
            EcoParamContract(
                name="split_shift_mm",
                deltas=(5.0, -5.0),
                expected_active_axis="X",
                signed_direction_mode="none",
                min_p95_disp_mm=1.0,
                invariant_fraction_min=0.20,
                non_affine_residual_min_mm=0.20,
                non_affine_residual_min_frac=0.02,
            ),
        ),
        coupled_multipart_spec={
            "required_part_ids": ["carrier", "cover"],
            "part_anchor_boxes": {
                "carrier": [-0.5, 0.0, 0.0, 2.0, 30.0, 8.0],
                "cover": [78.0, 0.0, 8.0, 80.5, 30.0, 16.0],
            },
            "max_inter_part_overlap_mm3": 0.50,
            "max_mating_gap_mm": 0.25,
            "min_mating_face_area_mm2": 200.0,
        },
    )
    b_mp = write_task_bundle(tmp_path / "b_mp", public_spec=pub_mp, private_contract=priv_mp, task_md="# T3")

    good_mp = tmp_path / "good_mp.py"
    good_mp.write_text(
        "from dataclasses import dataclass\n"
        "from build123d import Align, Box, Location\n"
        "@dataclass\nclass Params:\n    split_shift_mm: float = 0.0\n"
        "def build(params: Params = Params()):\n"
        "    s = params.split_shift_mm\n"
        "    carrier = Box(50.0 + s, 30.0, 8.0, align=(Align.MIN, Align.MIN, Align.MIN))\n"
        "    cover = Location((35.0 + s, 0.0, 8.0)) * Box(45.0 - s, 30.0, 8.0, align=(Align.MIN, Align.MIN, Align.MIN))\n"
        "    return {'carrier': carrier, 'cover': cover}\n",
        encoding="utf-8",
    )
    m5a_good = export_candidate_stage5a(good_mp, b_mp, tmp_path / "out_mp_good")
    card_good = judge_stage5b_readonly(m5a_good, b_mp)
    assert card_good.strict_pass == 1, f"Valid T3 multi-part failed: {card_good.failure_reasons}"
    assert card_good.continuous_official == 100.0

    # Swapping 'carrier' and 'cover' IDs MUST fail anti-swap datum anchors!
    swapped_mp = tmp_path / "swapped_mp.py"
    swapped_mp.write_text(
        good_mp.read_text(encoding="utf-8").replace(
            "return {'carrier': carrier, 'cover': cover}",
            "return {'carrier': cover, 'cover': carrier}",
        ),
        encoding="utf-8",
    )
    m5a_swap = export_candidate_stage5a(swapped_mp, b_mp, tmp_path / "out_mp_swap")
    card_swap = judge_stage5b_readonly(m5a_swap, b_mp)
    assert card_swap.strict_pass == 0
    assert card_swap.continuous_official == 0.0
    assert any("missing/swapped" in r for r in card_swap.failure_reasons)
