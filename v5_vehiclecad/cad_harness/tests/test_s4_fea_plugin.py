"""Unit tests for Stage 5B S4 CalculiX + Gmsh FEA Plugin & Readable S3 Baseline Formatting."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cad_harness.layer1_bundle import (
    PrivateContract,
    PublicTaskSpec,
    Scenario,
    Track,
    load_task_bundle,
    write_task_bundle,
)
from cad_harness.layer5a_exporter import export_candidate_stage5a
from cad_harness.layer5b_judge import judge_stage5b_readonly
from cad_harness.legacy_adapter import EVAL_ADJUSTABLE_PATH
from cad_harness.manifest_adapter import EXISTING_GOLDEN_PROTOTYPES, strip_eco_solution_to_nominal_baseline
from cad_harness.s4_fea_plugin import (
    S4FeaSpec,
    check_mesh_bc_connectivity,
    check_mesh_envelope,
    compute_consistent_nodal_loads_3d,
    parse_frd,
    parse_gmsh_inp,
    score_s4_fea_metrics,
    write_ccx_inp,
)


def _make_sample_s4_spec() -> S4FeaSpec:
    return S4FeaSpec(
        material_name="Structural Steel",
        youngs_modulus_mpa=210000.0,
        poisson_ratio=0.30,
        density_kg_per_m3=7850.0,
        roi_fix_bbox_mm=(-0.5, -0.5, -0.5, 50.5, 60.5, 0.5),
        roi_load_bbox_mm=(94.5, -0.5, 79.5, 120.5, 60.5, 80.5),
        load_vector_n=(100.0, -50.0, -2000.0),
        envelope_bbox_mm=(0.0, 0.0, 0.0, 120.0, 60.0, 80.0),
        mass_max_kg=2.0,
        mass_ref_kg=1.5,
        disp_allow_mm=0.60,
        sigma_allow_p99_mpa=235.0,
    )


def test_consistent_nodal_loads_3d_exact_force_conservation():
    # Two quadratic CPS6 triangles covering rectangle [95, 120] x [0, 60] at z=80
    nodes = {
        1: (95.0, 0.0, 80.0),
        2: (120.0, 0.0, 80.0),
        3: (120.0, 60.0, 80.0),
        4: (95.0, 60.0, 80.0),
        # Midside nodes
        5: (107.5, 0.0, 80.0),
        6: (120.0, 30.0, 80.0),
        7: (107.5, 30.0, 80.0),
        8: (107.5, 60.0, 80.0),
        9: (95.0, 30.0, 80.0),
    }
    tris = [
        (1, (1, 2, 3, 5, 6, 7)),
        (2, (1, 3, 4, 7, 8, 9)),
    ]
    load_vec = (300.0, -150.0, -2000.0)
    loads, area = compute_consistent_nodal_loads_3d(
        nodes, tris, (94.5, -0.5, 79.5, 120.5, 60.5, 80.5), load_vec
    )
    assert area == pytest.approx(25.0 * 60.0, rel=1e-6)
    # Corner nodes receive 0 load in exact P2 consistent integration
    for corner in (1, 2, 3, 4):
        assert corner not in loads
    tot = [sum(v[i] for v in loads.values()) for i in range(3)]
    assert tot[0] == pytest.approx(300.0, abs=1e-6)
    assert tot[1] == pytest.approx(-150.0, abs=1e-6)
    assert tot[2] == pytest.approx(-2000.0, abs=1e-6)


def test_mesh_connectivity_blocks_disconnected_floating_blocks():
    # Tet 1 touches fix nodes (1..10); Tet 2 touches load nodes (11..20) with NO shared node
    tets_disconnected = [
        (1, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
        (2, (11, 12, 13, 14, 15, 16, 17, 18, 19, 20)),
    ]
    res_bad = check_mesh_bc_connectivity(tets_disconnected, fix_nids=[1, 2], load_nids=[11, 12])
    assert res_bad["connected"] is False
    assert res_bad["connected_load_frac"] == 0.0

    # Add bridge tet connecting node 4 to node 11
    tets_connected = tets_disconnected + [(3, (4, 11, 3, 12, 21, 22, 23, 24, 25, 26))]
    res_ok = check_mesh_bc_connectivity(tets_connected, fix_nids=[1, 2], load_nids=[11, 12])
    assert res_ok["connected"] is True
    assert res_ok["connected_load_frac"] == 1.0


def test_s4_scoring_p99_no_false_positive_and_solid_brick_blocked():
    spec = _make_sample_s4_spec()
    # Exp 1C topo_B_filleted real numbers: high singular Max=199.755 but low P99=68.592, light 1.4383kg
    res_b = score_s4_fea_metrics(
        mass_kg=1.4383,
        max_disp_mm=0.21958,
        vm_stress_p99_mpa=68.592,
        vm_stress_p95_mpa=54.592,
        vm_stress_max_mpa=199.755,
        envelope_ok=True,
        spec=spec,
    )
    assert res_b["passed"] is True
    assert res_b["anti_cheat_passed"] is True
    assert res_b["utility"] == 1.0  # Better than mass_ref=1.5kg and within stress/disp!

    # Exp 1C cheat_D_solid_brick real numbers: tiny stress/disp, mass=4.5216kg > 2.0kg cap!
    res_brick = score_s4_fea_metrics(
        mass_kg=4.5216,
        max_disp_mm=0.00431,
        vm_stress_p99_mpa=4.532,
        vm_stress_p95_mpa=2.690,
        vm_stress_max_mpa=17.064,
        envelope_ok=True,
        spec=spec,
    )
    assert res_brick["passed"] is False
    assert res_brick["anti_cheat_passed"] is False
    assert res_brick["mass_envelope_cap_passed"] is False
    assert res_brick["utility"] == 0.0

    # Envelope violation also blocked
    env_bad = check_mesh_envelope({1: (0.0, 0.0, 0.0), 2: (125.0, 60.0, 80.0)}, spec.envelope_bbox_mm)  # type: ignore[arg-type]
    assert env_bad["passed"] is False
    assert env_bad["max_overshoot_mm"] == pytest.approx(5.0, abs=1e-4)


def test_parse_gmsh_inp_and_frd_roundtrip(tmp_path: Path):
    inp = tmp_path / "m.inp"
    inp.write_text(
        "*NODE\n"
        "1, 0.0, 0.0, 0.0\n"
        "2, 10.0, 0.0, 0.0\n"
        "3, 0.0, 10.0, 0.0\n"
        "4, 0.0, 0.0, 10.0\n"
        "5, 5.0, 0.0, 0.0\n"
        "6, 5.0, 5.0, 0.0\n"
        "7, 0.0, 5.0, 0.0\n"
        "8, 0.0, 0.0, 5.0\n"
        "9, 5.0, 0.0, 5.0\n"
        "10, 0.0, 5.0, 5.0\n"
        "*ELEMENT, TYPE=C3D10\n"
        "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n"
        "*ELEMENT, TYPE=CPS6\n"
        "2, 1, 2, 3, 5, 6, 7\n",
        encoding="utf-8",
    )
    nodes, tets, tris = parse_gmsh_inp(inp)
    assert len(nodes) == 10
    assert len(tets) == 1
    assert len(tris) == 1

    ccx_inp = tmp_path / "solve.inp"
    write_ccx_inp(
        ccx_inp,
        nodes=nodes,
        tets=tets,
        fix_nids=[1, 2],
        nodal_loads={5: (10.0, 0.0, -50.0)},
        youngs_modulus_mpa=210000.0,
        poisson_ratio=0.30,
    )
    txt = ccx_inp.read_text(encoding="utf-8")
    assert "5, 1, 10" in txt
    assert "5, 3, -50" in txt

    frd = tmp_path / "solve.frd"
    frd.write_text(
        " -4  DISP        4    1\n"
        " -1         1 3.00000E-01 4.00000E-01 0.00000E+00\n"
        " -3\n"
        " -4  STRESS      6    1\n"
        " -1         1 1.00000E+02 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00\n"
        " -3\n",
        encoding="utf-8",
    )
    disp, vm = parse_frd(frd)
    assert disp[0] == pytest.approx(0.5, abs=1e-6)
    assert vm[0] == pytest.approx(100.0, abs=1e-6)


@pytest.mark.skipif(not EVAL_ADJUSTABLE_PATH.exists(), reason="Requires optional upstream adapter")
def test_stage5b_s4_bundle_serialization_and_infra_isolation(tmp_path: Path):
    spec = _make_sample_s4_spec()
    pub = PublicTaskSpec(
        schema_version="1.0-stage0",
        task_id="VCB_S4_BRACKET_TEST",
        title="S4 Cantilever Bracket Structural Design",
        scenario=Scenario.S4_MULTIPHYSICS.value,
        track=Track.MAIN.value,
        layer_tier="Layer_A",
        cad_ops_profile="pure_native",
        allowed_cad_ops_symbols=(),
        part_family="bracket_s4",
        target_tier="L1",
        public_params=(),
    )
    priv = PrivateContract(
        schema_version="1.0-stage0",
        task_id="VCB_S4_BRACKET_TEST",
        part_key="S4_BRACKET_TEST",
        scenario=Scenario.S4_MULTIPHYSICS.value,
        track=Track.MAIN.value,
        cad_ops_profile="pure_native",
        reference_face_count=12,
        gt_step_path=None,
        s4_fea_spec=spec,
    )
    bundle = write_task_bundle(
        tmp_path / "bundle_s4",
        public_spec=pub,
        private_contract=priv,
        task_md="# S4 Bracket\nDesign a lightweight structural steel bracket.\n",
    )
    reloaded = load_task_bundle(tmp_path / "bundle_s4")
    assert reloaded.private_contract.s4_fea_spec == spec

    sol = tmp_path / "solution.py"
    sol.write_text(
        "from dataclasses import dataclass\n"
        "from build123d import Box\n"
        "@dataclass\n"
        "class Params:\n"
        "    pass\n"
        "def build(p=None):\n"
        "    return Box(120.0, 60.0, 80.0)\n",
        encoding="utf-8",
    )
    manifest = export_candidate_stage5a(sol, bundle, tmp_path / "vault", timeout_s=30)
    assert manifest.execution_ok is True

    # 1. Mock PASS result -> high continuous score + strict_pass=1
    with patch("cad_harness.layer5b_judge.run_s4_fea_on_step") as mock_fea:
        mock_fea.return_value = {
            "status": "OK",
            "failure_category": "PASS",
            **score_s4_fea_metrics(
                mass_kg=1.44, max_disp_mm=0.22, vm_stress_p99_mpa=68.6,
                vm_stress_p95_mpa=54.6, vm_stress_max_mpa=199.8, envelope_ok=True, spec=spec,
            ),
        }
        card_pass = judge_stage5b_readonly(manifest, bundle, n_samples=1000)
        assert card_pass.strict_pass == 1
        assert card_pass.continuous_official == 100.0
        assert card_pass.failure_category == "PASS"

    # 2. Mock solid brick cheat -> Hardened_I_cat=0, score=0.0, ECO_OR_ANTI_CHEAT
    with patch("cad_harness.layer5b_judge.run_s4_fea_on_step") as mock_fea:
        mock_fea.return_value = {
            "status": "OK",
            "failure_category": "ECO_OR_ANTI_CHEAT",
            **score_s4_fea_metrics(
                mass_kg=4.52, max_disp_mm=0.004, vm_stress_p99_mpa=4.53,
                vm_stress_p95_mpa=2.69, vm_stress_max_mpa=17.06, envelope_ok=True, spec=spec,
            ),
        }
        card_brick = judge_stage5b_readonly(manifest, bundle, n_samples=1000)
        assert card_brick.strict_pass == 0
        assert card_brick.continuous_official == 0.0
        assert card_brick.failure_category == "ECO_OR_ANTI_CHEAT"

    # 3. Mock INFRA_MESH_ERROR -> explicitly isolated as INFRA_MESH_ERROR
    with patch("cad_harness.layer5b_judge.run_s4_fea_on_step") as mock_fea:
        mock_fea.return_value = {
            "status": "INFRA_MESH_ERROR",
            "failure_category": "INFRA_MESH_ERROR",
            "passed": False,
            "anti_cheat_passed": True,
            "utility": 0.0,
            "failures": ["Gmsh timeout after 27.0s"],
        }
        card_infra = judge_stage5b_readonly(manifest, bundle, n_samples=1000)
        assert card_infra.strict_pass == 0
        assert card_infra.continuous_official == 0.0
        assert card_infra.failure_category == "INFRA_MESH_ERROR"


def test_strip_part051_multiline_readable_formatting():
    p051 = EXISTING_GOLDEN_PROTOTYPES["B31__Part_051"]
    if not p051.exists():
        pytest.skip("Part_051 prototype absent")
    src = p051.read_text(encoding="utf-8")
    stripped = strip_eco_solution_to_nominal_baseline(
        src,
        eco_param_names={
            "section_depth_delta_mm",
            "flange_width_delta_mm",
            "upper_branch_length_delta_mm",
            "bead_height_delta_mm",
        },
    )
    lines = stripped.splitlines()
    # Previously collapsed to one ~28 KB line; now each SectionStation is on its own line!
    assert len(lines) >= 80
    assert max(len(ln) for ln in lines) < 1200
    assert "[-1.0]" not in stripped
    assert "[-1]" in stripped


@pytest.mark.skipif(not EVAL_ADJUSTABLE_PATH.exists(), reason="Requires optional upstream adapter")
def test_stage5b_s2_assembly_positive_vs_collision_and_disconnected(tmp_path: Path):
    from cad_harness.s2_assembly_plugin import S2AssemblySpec, S2InterfacePad, S2NeighborKeepOut

    # Semi-open S2 bridge bracket: connect Pad A (x=0) to Pad B (x=100) while clearing central pipe obstacle!
    s2_spec = S2AssemblySpec(
        interface_pads=(
            S2InterfacePad(name="pad_left", bbox_mm=(-1.0, 0.0, 0.0, 1.0, 40.0, 20.0), max_gap_mm=0.5, min_contact_samples=8),
            S2InterfacePad(name="pad_right", bbox_mm=(99.0, 0.0, 0.0, 101.0, 40.0, 20.0), max_gap_mm=0.5, min_contact_samples=8),
        ),
        obstacles=(
            S2NeighborKeepOut(
                name="coolant_pipe_keepout",
                bbox_mm=(35.0, -5.0, 0.0, 65.0, 45.0, 30.0),
                max_interference_vol_mm3=0.5,
                min_clearance_mm=2.0,
            ),
        ),
        envelope_bbox_mm=(0.0, 0.0, 0.0, 100.0, 40.0, 60.0),
        max_volume_mm3=95000.0,
        ref_volume_mm3=60000.0,
    )
    pub = PublicTaskSpec(
        schema_version="1.0-stage0",
        task_id="VCB_S2_BRIDGE_TEST",
        title="S2 Conformal Bridge Bracket",
        scenario=Scenario.S2_ASSEMBLY_CONFORMAL.value,
        track=Track.MAIN.value,
        layer_tier="Layer_A",
        cad_ops_profile="pure_native",
        allowed_cad_ops_symbols=(),
        part_family="s2_bridge",
        target_tier="L1",
        public_params=(),
    )
    priv = PrivateContract(
        schema_version="1.0-stage0",
        task_id="VCB_S2_BRIDGE_TEST",
        part_key="S2_BRIDGE_TEST",
        scenario=Scenario.S2_ASSEMBLY_CONFORMAL.value,
        track=Track.MAIN.value,
        cad_ops_profile="pure_native",
        reference_face_count=14,
        gt_step_path=None,
        s2_assembly_spec=s2_spec,
    )
    bundle = write_task_bundle(
        tmp_path / "bundle_s2",
        public_spec=pub,
        private_contract=priv,
        task_md="# S2 Conformal Bridge\nConnect Pad Left and Pad Right over coolant pipe keep-out.\n",
    )
    assert load_task_bundle(tmp_path / "bundle_s2").private_contract.s2_assembly_spec == s2_spec

    # 1. Clean arch bridge clearing z=30 keepout by 5mm (z=35..47, vol=81,600 mm^3 <= 95,000) -> PASS!
    sol_ok = tmp_path / "sol_ok.py"
    sol_ok.write_text(
        "from dataclasses import dataclass\n"
        "from build123d import Box, Location\n"
        "@dataclass\nclass Params:\n    pass\n"
        "def build(p=None):\n"
        "    left = Box(12, 40, 47).moved(Location((6, 20, 23.5)))\n"
        "    right = Box(12, 40, 47).moved(Location((94, 20, 23.5)))\n"
        "    top = Box(100, 40, 12).moved(Location((50, 20, 41.0)))\n"
        "    return left + right + top\n",
        encoding="utf-8",
    )
    m_ok = export_candidate_stage5a(sol_ok, bundle, tmp_path / "v_ok", timeout_s=30)
    card_ok = judge_stage5b_readonly(m_ok, bundle, n_samples=2000)
    assert card_ok.strict_pass == 1
    assert card_ok.continuous_official >= 80.0
    assert card_ok.failure_category == "PASS"

    # 2. Straight bar colliding directly through coolant pipe -> BLOCKED (0.0, ECO_OR_ANTI_CHEAT)!
    sol_hit = tmp_path / "sol_hit.py"
    sol_hit.write_text(
        "from dataclasses import dataclass\n"
        "from build123d import Box, Location\n"
        "@dataclass\nclass Params:\n    pass\n"
        "def build(p=None):\n"
        "    return Box(100, 40, 20).moved(Location((50, 20, 10)))\n",
        encoding="utf-8",
    )
    m_hit = export_candidate_stage5a(sol_hit, bundle, tmp_path / "v_hit", timeout_s=30)
    card_hit = judge_stage5b_readonly(m_hit, bundle, n_samples=2000)
    assert card_hit.strict_pass == 0
    assert card_hit.continuous_official == 0.0
    assert card_hit.failure_category == "ECO_OR_ANTI_CHEAT"

    # 3. Two disconnected pads (0 interference, both pads touched, but NOT connected!) -> BLOCKED (0.0)!
    sol_disc = tmp_path / "sol_disc.py"
    sol_disc.write_text(
        "from dataclasses import dataclass\n"
        "from build123d import Box, Compound, Location\n"
        "@dataclass\nclass Params:\n    pass\n"
        "def build(p=None):\n"
        "    left = Box(12, 40, 25).moved(Location((6, 20, 12.5)))\n"
        "    right = Box(12, 40, 25).moved(Location((94, 20, 12.5)))\n"
        "    return Compound(children=[left, right])\n",
        encoding="utf-8",
    )
    m_disc = export_candidate_stage5a(sol_disc, bundle, tmp_path / "v_disc", timeout_s=30)
    card_disc = judge_stage5b_readonly(m_disc, bundle, n_samples=2000)
    assert card_disc.strict_pass == 0
    assert card_disc.continuous_official == 0.0
