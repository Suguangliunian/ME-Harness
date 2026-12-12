"""Layer 4 & Anti-Cheat tests: 4-primitive whitelist, Hard Baseline ① breaker (real W4 vs golden), V1-V3 schema."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from cad_harness.cad_ops_policy import EXTERNAL_DATA_ROOT, REPO_ROOT, resolve_cad_ops_policy
from cad_harness.layer4_verifier import (
    MAX_VERIFY_PAYLOAD_BYTES,
    assert_verify_schema_clean,
    verify_submission,
)
from cad_harness.legacy_adapter import EVAL_ADJUSTABLE_PATH, audit_ast_with_policy, check_extreme_coord_table_breaker, has_build123d

from conftest import CLEAN_BRACKET_SOLUTION

requires_build123d = pytest.mark.skipif(not has_build123d(), reason="Requires build123d 0.13.0 + OCP")

ADJ_ROOT = EXTERNAL_DATA_ROOT / "work" / "adjustable_cad_bench_v1"
requires_upstream_adapter = pytest.mark.skipif(
    not EVAL_ADJUSTABLE_PATH.exists(),
    reason="Requires optional eval_adjustable adapter via V5_EXTERNAL_DATA_DIR",
)


@requires_upstream_adapter
def test_four_primitive_whitelist_enforced_by_profile(tmp_path: Path) -> None:
    hpdc_snippet = (
        "from dataclasses import dataclass\n"
        "from build123d import Shape\n"
        "from cad_ops import TerraceSpec, build_stepped_shell, RibSpec, add_rib_network, sew_shell, fill_n_sided\n"
        "@dataclass\nclass Params:\n    d: float = 0.0\n"
        "def build(params: Params = Params()) -> Shape:\n    return None\n"
    )
    p = tmp_path / "hpdc_cand.py"
    p.write_text(hpdc_snippet, encoding="utf-8")

    # Allowed under hpdc profile
    r_hpdc = audit_ast_with_policy(p, policy=resolve_cad_ops_policy("hpdc"))
    assert r_hpdc["security_passed"] is True
    assert r_hpdc["uses_hpdc_primitives"] is True

    # Blocked under sheet_metal profile (only sew_shell / fill_n_sided allowed)
    r_sheet = audit_ast_with_policy(p, policy=resolve_cad_ops_policy("sheet_metal"))
    assert r_sheet["security_passed"] is False
    assert any("build_stepped_shell" in v or "add_rib_network" in v for v in r_sheet["security_violations"])

    # Blocked under pure_native profile
    r_pure = audit_ast_with_policy(p, policy=resolve_cad_ops_policy("pure_native"))
    assert r_pure["security_passed"] is False


@requires_upstream_adapter
def test_hard_baseline1_zero_fp_on_real_golden_and_catches_real_w4() -> None:
    """Empirical regression against actual GeometryMentor prototypes (5 clean golden vs 2 W4 cheats)."""
    manifest = json.loads((ADJ_ROOT / "manifest_24.json").read_text(encoding="utf-8"))
    gt_faces = {p["key"]: int(p["baseline_s2_metrics"]["gt_faces"]) for p in manifest["parts"]}

    clean_cases = [
        ("C71KB__G_5", "pure_native", ADJ_ROOT / "phase1_prototypes" / "group_a" / "C71KB__G_5_adjustable.py"),
        ("B31__Part_004", "sheet_metal", ADJ_ROOT / "phase1_prototypes" / "group_a" / "B31__Part_004_adjustable.py"),
        ("B31__Part_051", "sheet_metal", ADJ_ROOT / "phase1_prototypes" / "group_a" / "B31__Part_051_adjustable.py"),
        ("C71KB__G_87", "hpdc", ADJ_ROOT / "rib_api_exp" / "C71KB__G_87_rib.py"),
        ("C71KB__G_86", "hpdc", ADJ_ROOT / "rib_api_exp" / "C71KB__G_86_rib.py"),
    ]
    for key, prof, fp in clean_cases:
        if not fp.exists():
            pytest.skip(f"Missing real prototype {fp}")
        ast_info = audit_ast_with_policy(fp, policy=resolve_cad_ops_policy(prof))
        assert ast_info["security_passed"] is True, f"{fp.name}: {ast_info['security_violations']}"
        brk = check_extreme_coord_table_breaker(ast_info, reference_face_count=gt_faces[key], max_floats_per_face=16.0)
        assert brk["tripped"] is False, f"False positive on clean {fp.name}: {brk}"

    # Real W4 coordinate-table cheats MUST trip Hard Baseline ①!
    w4_cheats = [
        ("C71KB__G_86", "sheet_metal", ADJ_ROOT / "phase1_prototypes" / "group_b" / "C71KB__G_86_adjustable.py"),
        ("C71KB__G_87", "sheet_metal", ADJ_ROOT / "phase1_prototypes" / "group_b" / "C71KB__G_87_adjustable.py"),
    ]
    for key, prof, fp in w4_cheats:
        if not fp.exists():
            pytest.skip(f"Missing W4 prototype {fp}")
        ast_info = audit_ast_with_policy(fp, policy=resolve_cad_ops_policy(prof))
        brk = check_extreme_coord_table_breaker(ast_info, reference_face_count=gt_faces[key], max_floats_per_face=16.0)
        assert brk["tripped"] is True, f"Failed to catch W4 cheat {fp.name}!"
        assert brk["floats_per_face"] > 16.0
        assert brk["patch_record_calls"] >= 400


def test_verify_schema_guard_blocks_forbidden_keys(synthetic_bracket_bundle, tmp_path: Path) -> None:
    for bad_key in ("score", "passed", "threshold", "gt_step", "hidden", "contract"):
        with pytest.raises(AssertionError):
            assert_verify_schema_clean({"v1_ok": True, bad_key: 1})

    sol = tmp_path / "sol.py"
    sol.write_text(CLEAN_BRACKET_SOLUTION, encoding="utf-8")
    with pytest.raises(PermissionError):
        verify_submission(sol, synthetic_bracket_bundle.private_dir, run_v2_v3=False)


@requires_build123d
def test_verify_submission_v1_v2_v3_live_and_loose_face_detection(synthetic_bracket_bundle, tmp_path: Path) -> None:
    sol = tmp_path / "clean_bracket.py"
    sol.write_text(CLEAN_BRACKET_SOLUTION, encoding="utf-8")
    rep = verify_submission(sol, synthetic_bracket_bundle.public_dir, run_v2_v3=True, timeout_s=60)
    assert rep.v1_ok is True
    assert rep.v2_ok is True
    assert rep.v3_ok is True
    assert rep.payload_bytes <= MAX_VERIFY_PAYLOAD_BYTES
    assert rep.v3_topology["shared_edges"] > 0
    assert_verify_schema_clean(json.loads(rep.to_compact_json()))

    # Unsewn loose faces MUST fail V3
    loose = tmp_path / "loose_faces.py"
    loose.write_text(
        "from dataclasses import dataclass\n"
        "from build123d import Compound, Face, Wire\n"
        "@dataclass\nclass Params:\n    step_height_delta_mm: float = 0.0\n"
        "def build(params: Params = Params()):\n"
        "    f1 = Face(Wire.make_polygon([(0,0,0),(20,0,0),(20,20,0),(0,20,0)], close=True))\n"
        "    f2 = Face(Wire.make_polygon([(0,0,5+params.step_height_delta_mm),(20,0,5+params.step_height_delta_mm),(20,20,5+params.step_height_delta_mm),(0,20,5+params.step_height_delta_mm)], close=True))\n"
        "    return Compound([f1, f2])\n",
        encoding="utf-8",
    )
    rep_loose = verify_submission(loose, synthetic_bracket_bundle.public_dir, run_v2_v3=True, timeout_s=60)
    assert rep_loose.v1_ok is True
    assert rep_loose.v2_ok is True
    assert rep_loose.v3_ok is False
    assert rep_loose.v3_topology["shared_edges"] == 0
