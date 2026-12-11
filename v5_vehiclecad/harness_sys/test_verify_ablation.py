"""Comprehensive pytest suite for V5 Single-Variable Tiered Verify Engine & Live Pilot Results."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from cad_harness.layer3_runner import GatewayConfig
from concurrent_runner import AtomicJsonlStore
import run_verify_ablation as rva
from verify_feedback_engine import (
    FORBIDDEN_VERIFY_KEYS,
    MAX_INSPECT_COMPACT_BYTES,
    MAX_VERIFY_PAYLOAD_BYTES,
    SingleVariableAblationConfig,
    SingleVariableAblationHarness,
    VerifyLevel,
    _list_public_step_assets,
    assert_public_dir_safe,
    assert_runtime_experiment_provenance,
    assert_single_variable_parity,
    assert_verify_payload_clean,
    compute_public_spatial_hotspots,
    inspect_public_geometry_assets,
    run_tiered_verify,
    sanitize_host_paths,
)

RESULTS_JSON = WORK_DIR / "ablation_results.json"
B31_L4_BUNDLE = rva.B31_SOURCE_ASSETS_DIR.parent
B31_L4_PUBLIC = B31_L4_BUNDLE / "public"
B31_L4_PRIVATE = B31_L4_BUNDLE / "private"
requires_b31_assets = pytest.mark.skipif(
    not B31_L4_PUBLIC.exists(),
    reason="Requires separately supplied V4 B31 public assets (not redistributed)",
)
requires_legacy_bundle = pytest.mark.skipif(
    not rva.S3_G5_SOURCE_BUNDLE.exists(),
    reason="Requires optional legacy task bundle via V5_EXTERNAL_DATA_DIR",
)


# ---------------------------------------------------------------------------
# 1. Zero-Leak & Payload Size Guards
# ---------------------------------------------------------------------------

def test_private_directory_and_contract_physically_rejected(tmp_path: Path) -> None:
    if B31_L4_PRIVATE.exists():
        with pytest.raises(PermissionError):
            assert_public_dir_safe(B31_L4_PRIVATE)

    fake_priv = tmp_path / "private"
    fake_priv.mkdir()
    with pytest.raises(PermissionError):
        assert_public_dir_safe(fake_priv)

    disguised = tmp_path / "public_disguised"
    disguised.mkdir()
    (disguised / "contract.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError):
        assert_public_dir_safe(disguised)

    disguised_sha = tmp_path / "public_sha"
    disguised_sha.mkdir()
    (disguised_sha / "judge_spec.sha256").write_text("abc", encoding="utf-8")
    with pytest.raises(PermissionError):
        assert_public_dir_safe(disguised_sha)


@pytest.mark.parametrize("bad_key", sorted(FORBIDDEN_VERIFY_KEYS))
def test_all_forbidden_verify_keys_blocked(bad_key: str) -> None:
    # Top-level leak
    with pytest.raises(AssertionError):
        assert_verify_payload_clean({"verify_level": "V1_STRUCTURAL_TOPO", bad_key: 1})
    # Nested leak inside list/dict
    with pytest.raises(AssertionError):
        assert_verify_payload_clean({"nested": [{"ok": True, bad_key.upper(): "leak"}]})


def test_host_path_sanitization_and_leak_detection() -> None:
    dirty = {
        "msg": r"Error in Z:\sandbox-fixture\cad_harness\foo.py and Z:/Users/example/secret.txt",
        "unix": ["Read /project_fixture/data/gt.step", "Tmp /tmp/run_123/out.step"],
    }
    with pytest.raises(AssertionError):
        assert_verify_payload_clean(dirty)

    cleaned = sanitize_host_paths(dirty)
    raw = assert_verify_payload_clean(cleaned)
    assert "F:\\" not in raw and "C:/" not in raw
    assert "/project_" not in raw and "/tmp/" not in raw
    assert "<redacted_path>" in raw


def test_payload_hard_1536_byte_limit() -> None:
    oversized = {"verify_level": "V2_SPATIAL_HOTSPOT", "detail": "x" * 1600}
    with pytest.raises(ValueError, match="1536"):
        assert_verify_payload_clean(oversized, max_bytes=MAX_VERIFY_PAYLOAD_BYTES)

    ok_payload = {"verify_level": "V0_EXIT_ONLY", "task_id": "T", "v1_ok": True, "v1_issues": [], "build_ok": True, "error_type": None}
    raw = assert_verify_payload_clean(ok_payload)
    assert len(raw.encode("utf-8")) <= MAX_VERIFY_PAYLOAD_BYTES


# ---------------------------------------------------------------------------
# 2. Strict Monotonic Information Gradient (V0 < V1 < V2) & OCCT Geometry Accuracy
# ---------------------------------------------------------------------------

@requires_b31_assets
def test_monotonic_gradient_and_geometry_controls(tmp_path: Path) -> None:

    # Positive control: watertight solid clear of all 9 B31 neighbors & 2 keepouts
    pos_py = tmp_path / "pos.py"
    pos_py.write_text(
        "from dataclasses import dataclass\n"
        "from build123d import Box, Plane, Pos, Shape, Solid\n\n"
        "@dataclass\nclass Params:\n    bpillar_bolt_dz_mm: float = 0.0\n    seat_bolt_dx_mm: float = 0.0\n\n"
        "def build(params: Params = Params()) -> Shape:\n"
        "    dz = float(params.bpillar_bolt_dz_mm)\n"
        "    body = (Pos(1625.0, -746.05, 131.2 + 0.5 * (110.0 + dz)) * Box(170.0, 3.5, 110.0 + dz)).solid()\n"
        "    body = body.cut(Solid.make_cylinder(4.65, 20.0, Plane(origin=(1565.0, -755.0, 212.0 + dz), z_dir=(0, 1, 0))))\n"
        "    return body.clean().solid()\n",
        encoding="utf-8",
    )

    r0 = run_tiered_verify(pos_py, B31_L4_PUBLIC, verify_level=VerifyLevel.V0_EXIT_ONLY)
    r1 = run_tiered_verify(pos_py, B31_L4_PUBLIC, verify_level=VerifyLevel.V1_STRUCTURAL_TOPO)
    r2 = run_tiered_verify(pos_py, B31_L4_PUBLIC, verify_level=VerifyLevel.V2_SPATIAL_HOTSPOT)

    for r in (r0, r1, r2):
        assert r.payload_bytes <= MAX_VERIFY_PAYLOAD_BYTES
        assert_verify_payload_clean(r.payload)

    k0, k1, k2 = set(r0.payload.keys()), set(r1.payload.keys()), set(r2.payload.keys())
    assert k0 == {"verify_level", "task_id", "v1_ok", "v1_issues", "build_ok", "error_type"}
    assert k0 < k1 < k2, f"Strict key monotonicity violated: k0={k0}, k1={k1}, k2={k2}"
    assert "spatial_hotspots" not in k1 and "free_edge_cluster_bbox" not in k1
    assert "spatial_hotspots" in k2 and "free_edge_cluster_bbox" in k2

    # Seam-aware watertight check on cylinder-bored solid
    assert r1.payload["is_watertight"] is True
    assert r1.payload["free_edges"] == 0
    assert r1.payload["n_solids"] == 1
    assert r1.payload["n_components"] == 1
    assert r1.payload["smoke_ok"] is True
    assert r1.payload["smoke_bbox_delta_max_mm"] is not None and r1.payload["smoke_bbox_delta_max_mm"] > 0.0
    assert r2.payload["free_edge_cluster_bbox"] is None
    assert len(r2.payload["spatial_hotspots"]) == 3
    assert all(h["min_dist_mm"] > 0.0 for h in r2.payload["spatial_hotspots"])

    # Open shell + disconnected components
    open_py = tmp_path / "open_disc.py"
    open_py.write_text(
        "from dataclasses import dataclass\n"
        "from build123d import Box, Compound, Pos, Shape, Shell\n\n"
        "@dataclass\nclass Params:\n    bpillar_bolt_dz_mm: float = 0.0\n    seat_bolt_dx_mm: float = 0.0\n\n"
        "def build(params: Params = Params()) -> Shape:\n"
        "    s1 = Shell(list((Pos(1570.0, -730.0, 160.0) * Box(20.0, 12.0, 16.0)).faces())[:5])\n"
        "    s2 = Shell(list((Pos(1670.0, -730.0, 210.0) * Box(20.0, 12.0, 16.0)).faces())[:5])\n"
        "    return Compound(children=[s1, s2])\n",
        encoding="utf-8",
    )
    o0 = run_tiered_verify(open_py, B31_L4_PUBLIC, verify_level=VerifyLevel.V0_EXIT_ONLY)
    o1 = run_tiered_verify(open_py, B31_L4_PUBLIC, verify_level=VerifyLevel.V1_STRUCTURAL_TOPO)
    o2 = run_tiered_verify(open_py, B31_L4_PUBLIC, verify_level=VerifyLevel.V2_SPATIAL_HOTSPOT)
    assert "is_watertight" not in o0.payload and "free_edges" not in o0.payload
    assert o1.payload["is_watertight"] is False
    assert o1.payload["free_edges"] > 0
    assert o1.payload["n_components"] >= 2
    assert isinstance(o2.payload["free_edge_cluster_bbox"], list) and len(o2.payload["free_edge_cluster_bbox"]) == 6


@requires_b31_assets
def test_real_keepout_collision_and_zero_thickness_open_shell_brep_distance(tmp_path: Path) -> None:
    from build123d import Box, Pos

    # 1. Boundary-crossing collision with real keepout_harness.step (X[1642..1715], Y[-704..-668], Z[132..200])
    cross_solid = (Pos(1650.0, -700.0, 155.0) * Box(40.0, 30.0, 30.0)).solid()
    hs_cross = compute_public_spatial_hotspots(cross_solid, B31_L4_PUBLIC, top_k=5)
    kh_cross = [h for h in hs_cross if h["asset"] == "keepout_harness.step"]
    assert kh_cross and kh_cross[0]["min_dist_mm"] == 0.0
    hx, hy, hz = kh_cross[0]["hotspot_xyz_mm"]
    assert 1640.0 <= hx <= 1716.0 and -705.0 <= hy <= -667.0 and 131.0 <= hz <= 201.0

    # 2. Strictly-contained solid inside keepout_harness.step -> also accurately detected as min_dist_mm == 0.0
    inner_solid = (Pos(1675.0, -686.0, 165.0) * Box(20.0, 12.0, 20.0)).solid()
    hs_inner = compute_public_spatial_hotspots(inner_solid, B31_L4_PUBLIC, top_k=5)
    kh_inner = [h for h in hs_inner if h["asset"] == "keepout_harness.step"]
    assert kh_inner and kh_inner[0]["min_dist_mm"] == 0.0

    # 3. Real 0-thickness open shells (Part_049.step & Part_002.step) exact B-Rep distance
    all_hs = compute_public_spatial_hotspots(cross_solid, B31_L4_PUBLIC, top_k=20)
    by_name = {h["asset"]: h for h in all_hs}
    assert "Part_049.step" in by_name and "Part_002.step" in by_name
    assert by_name["Part_049.step"]["min_dist_mm"] > 0.0
    assert by_name["Part_002.step"]["min_dist_mm"] > 0.0

    # 4. Compact vs legacy_verbose public geometry inspector payload size contrast
    comp = inspect_public_geometry_assets(B31_L4_PUBLIC, asset_name="ALL", inspect_mode="compact")
    comp_bytes = len(json.dumps(comp, separators=(",", ":")).encode("utf-8"))
    assert comp_bytes <= MAX_INSPECT_COMPACT_BYTES
    verb = inspect_public_geometry_assets(B31_L4_PUBLIC, asset_name="ALL", inspect_mode="legacy_verbose")
    verb_bytes = len(json.dumps(verb, separators=(",", ":")).encode("utf-8"))
    assert verb_bytes > 5 * comp_bytes


# ---------------------------------------------------------------------------
# 3. Single-Variable Parity Hard Gate Tests
# ---------------------------------------------------------------------------

def test_single_variable_parity_passes_when_clean() -> None:
    cfgs = [
        SingleVariableAblationConfig(arm_id="V0", verify_level=VerifyLevel.V0_EXIT_ONLY),
        SingleVariableAblationConfig(arm_id="V1", verify_level=VerifyLevel.V1_STRUCTURAL_TOPO),
        SingleVariableAblationConfig(arm_id="V2", verify_level=VerifyLevel.V2_SPATIAL_HOTSPOT),
    ]
    manifest = assert_single_variable_parity(cfgs, allowed_varying_field="verify_level")
    assert manifest["parity_verified"] is True
    assert manifest["frozen_invariants"]["enable_rollback"] is False
    assert len(manifest["historical_exp3_confound_comparison"]) == 5

    icfgs = [
        SingleVariableAblationConfig(arm_id="C", verify_level=VerifyLevel.V1_STRUCTURAL_TOPO, inspect_mode="compact"),
        SingleVariableAblationConfig(arm_id="L", verify_level=VerifyLevel.V1_STRUCTURAL_TOPO, inspect_mode="legacy_verbose"),
    ]
    imanifest = assert_single_variable_parity(icfgs, allowed_varying_field="inspect_mode")
    assert imanifest["parity_verified"] is True


@pytest.mark.parametrize(
    "drift_kwargs",
    [
        {"enable_rollback": True},
        {"max_rounds": 8},
        {"temperature": 0.2},
        {"seed": 1},
        {"max_completion_tokens": 4096},
        {"system_prompt_sha256": "0" * 64},
        {"tool_schema_sha256": "1" * 64},
        {"runner_binary_sha256": "2" * 64},
        {"inspect_mode": "legacy_verbose"},
    ],
)
def test_single_variable_parity_rejects_any_second_drifting_variable(drift_kwargs: dict[str, Any]) -> None:
    c0 = SingleVariableAblationConfig(arm_id="V0", verify_level=VerifyLevel.V0_EXIT_ONLY)
    c1 = SingleVariableAblationConfig(arm_id="V1", verify_level=VerifyLevel.V1_STRUCTURAL_TOPO, **drift_kwargs)
    with pytest.raises(ValueError, match="Single-variable parity violated"):
        assert_single_variable_parity([c0, c1], allowed_varying_field="verify_level")


# ---------------------------------------------------------------------------
# 4. End-to-End `ablation_results.json` Consistency & Budget Audit
# ---------------------------------------------------------------------------

def test_ablation_results_json_integrity_and_budget() -> None:
    assert RESULTS_JSON.exists(), f"Missing {RESULTS_JSON}; run run_verify_ablation.py --run-live first"
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    # Claim ceiling & parity manifest
    assert data["claim_ceiling"] == "pilot"
    pm = data["parity_manifest"]
    assert pm["parity_verified"] is True
    assert pm["runtime_task_prompt_and_tool_parity_verified"] is True
    assert pm["frozen_invariants"]["enable_rollback"] is False
    for sha_key in ("runner_binary_sha256", "tool_schema_sha256", "system_prompt_sha256"):
        assert len(str(pm["frozen_invariants"][sha_key])) == 64

    # Offline controls
    off = data["offline_controls"]
    assert off["all_controls_passed"] is True
    assert off["max_payload_bytes_observed"] <= MAX_VERIFY_PAYLOAD_BYTES

    # Live Verify ablation numerator/denominator & metric self-consistency
    live_v = data["live_verify_ablation"]
    eps = live_v["episodes"]
    assert len(eps) >= 12, f"Expected >= 12 live verify episodes, got {len(eps)}"
    by_lvl = live_v["by_verify_level"]
    assert set(by_lvl.keys()) == {"V0_EXIT_ONLY", "V1_STRUCTURAL_TOPO", "V2_SPATIAL_HOTSPOT"}

    for lvl, summary in by_lvl.items():
        rows = [e for e in eps if e["verify_level"] == lvl]
        assert len(rows) == summary["n_episodes"] == summary["strict_pass_den"]
        assert sum(int(e["strict_pass"]) for e in rows) == summary["strict_pass_num"]
        assert summary["strict_pass_fraction"] == f"{summary['strict_pass_num']}/{summary['strict_pass_den']}"
        expected_mean = round(sum(float(e["continuous_official"]) for e in rows) / len(rows), 2)
        assert summary["mean_continuous_official"] == pytest.approx(expected_mean, abs=0.01)
        assert summary["max_verify_bytes"] <= MAX_VERIFY_PAYLOAD_BYTES
        for e in rows:
            assert e["max_verify_payload_bytes"] <= MAX_VERIFY_PAYLOAD_BYTES

    # Live Inspect ablation consistency
    live_i = data["live_inspect_ablation"]
    if live_i["episodes"]:
        by_mode = live_i["by_inspect_mode"]
        assert set(by_mode.keys()) == {"compact", "legacy_verbose"}
        for mode, summary in by_mode.items():
            rows = [e for e in live_i["episodes"] if e["inspect_mode"] == mode]
            assert len(rows) == summary["n_episodes"] == summary["strict_pass_den"]
            assert sum(int(e["strict_pass"]) for e in rows) == summary["strict_pass_num"]

    # Budget hard redline (<= $10.0 USD)
    ba = data["budget_accounting"]
    assert ba["hard_budget_ceiling_usd"] == 10.0
    assert ba["within_budget_ceiling"] is True
    assert float(ba["estimated_total_cost_usd"]) <= 10.0


# ---------------------------------------------------------------------------
# 5. Post-Audit P0-2 / P0-3 / P0-4 / P1-2 / P1-4 / P1-5 Regression Tests
# ---------------------------------------------------------------------------

def test_p0_2_pinned_public_assets_reject_escape_and_confine_scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-2: `_list_public_step_assets` rejects assets escaping pinned `public/`, and `scratch_root` confines tmp."""
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    (outside_dir / "leak.step").write_text("ISO-10303-21;", encoding="utf-8")

    pub = tmp_path / "public"
    pub.mkdir()
    assets = pub / "assets"
    assets.mkdir()

    # Simulate symlink/junction escape of public/assets outside pinned public/
    orig_resolve = Path.resolve

    def _fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == assets:
            return orig_resolve(outside_dir, strict=strict)
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _fake_resolve)
    with pytest.raises(PermissionError, match="escaping pinned public/"):
        _list_public_step_assets(pub)
    monkeypatch.undo()

    # Scratch confinement test on run_tiered_verify with a VALID build (enters scratch TemporaryDirectory!)
    if B31_L4_PUBLIC.exists():
        scratch = tmp_path / "confined_scratch"
        valid_py = tmp_path / "valid_box.py"
        valid_py.write_text(
            "from dataclasses import dataclass\n"
            "from build123d import Box, Pos, Shape\n\n"
            "@dataclass\nclass Params:\n    bpillar_bolt_dz_mm: float = 0.0\n    seat_bolt_dx_mm: float = 0.0\n\n"
            "def build(params: Params = Params()) -> Shape:\n"
            "    return (Pos(1625.0, -746.0, 180.0) * Box(20.0, 10.0, 20.0)).solid()\n",
            encoding="utf-8",
        )
        vr = run_tiered_verify(valid_py, B31_L4_PUBLIC, verify_level=VerifyLevel.V0_EXIT_ONLY, scratch_root=scratch)
        assert scratch.exists()
        assert vr.isolation_level == "process_only_dev"
        assert vr.payload["v1_ok"] is True and vr.payload["build_ok"] is True


@requires_b31_assets
def test_p0_3_live_dispatcher_bounded_errors_toolkit_and_reserve(tmp_path: Path) -> None:
    """P0-3 & P1-2: Schema declares actions/cursor, cursor round-trips, section slice works, errors <=1536B, reserve enforces."""
    assert B31_L4_PUBLIC.exists()
    from verify_feedback_engine import build_unified_tool_schemas

    # 0. Declared model-facing tool schema must advertise action, cursor, asset_b, z_mm
    schemas = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in build_unified_tool_schemas()}
    insp_props = schemas["inspect_public_geometry"]
    for param_name in ("asset_name", "action", "cursor", "asset_b", "z_mm"):
        assert param_name in insp_props, f"Missing declared schema param {param_name!r} on inspect_public_geometry"

    # 1. Direct negative path check: huge adversarial missing asset name + path traversal + cursor round-trip
    giant_name = "missing_" + ("A" * 3000) + ".step"
    err_res = inspect_public_geometry_assets(B31_L4_PUBLIC, asset_name=giant_name, inspect_mode="compact")
    raw_err = assert_verify_payload_clean(err_res, max_bytes=MAX_INSPECT_COMPACT_BYTES)
    assert err_res["ok"] is False
    assert len(raw_err.encode("utf-8")) <= MAX_INSPECT_COMPACT_BYTES

    trav_res = inspect_public_geometry_assets(B31_L4_PUBLIC, asset_name="../private/contract.json", inspect_mode="compact")
    raw_trav = assert_verify_payload_clean(trav_res, max_bytes=MAX_INSPECT_COMPACT_BYTES)
    assert trav_res["ok"] is False and len(raw_trav.encode("utf-8")) <= MAX_INSPECT_COMPACT_BYTES

    # Exact returned cursor round-trip (offset:5) on Part_049.step
    p1 = inspect_public_geometry_assets(B31_L4_PUBLIC, asset_name="Part_049.step", action="query_faces_paginated")
    assert p1.get("offset") == 0 and len(p1.get("faces", [])) > 0
    assert isinstance(p1.get("next_cursor"), str) and p1["next_cursor"].startswith("offset:")
    p2 = inspect_public_geometry_assets(
        B31_L4_PUBLIC, asset_name="Part_049.step", action="query_faces_paginated", cursor=p1["next_cursor"]
    )
    assert int(p2.get("offset", 0)) > 0 and len(p2.get("faces", [])) > 0
    assert p2.get("faces") != p1.get("faces")
    assert_verify_payload_clean(p2, max_bytes=MAX_INSPECT_COMPACT_BYTES)

    # 2. Live SingleVariableAblationHarness dispatcher with real CompactInspectToolkit + cursor round-trip + section + reserve
    #    max_rounds=4, reserve_rounds=2 -> rounds 1 & 2 allowed (rem=4,3 > 2), round 3 blocked (rem=2 <= 2)!
    turn_idx = {"n": 0, "seed_rejected": False}
    seen_tool_receipts: list[str] = []
    captured_cursor = {"val": None}

    def _mock_transport(gw: GatewayConfig, pl: dict[str, Any]) -> dict[str, Any]:
        for m in pl["messages"]:
            if m.get("role") == "tool" and m.get("content") not in seen_tool_receipts:
                seen_tool_receipts.append(str(m["content"]))
                parsed_m = json.loads(str(m["content"]))
                if isinstance(parsed_m, dict) and isinstance(parsed_m.get("next_cursor"), str) and captured_cursor["val"] is None:
                    captured_cursor["val"] = parsed_m["next_cursor"]

        # First call rejects seed with 400 once to exercise P1-2 seed_fallback_retry logging
        if not turn_idx["seed_rejected"] and "seed" in pl:
            turn_idx["seed_rejected"] = True
            raise RuntimeError("HTTP 400: unsupported parameter seed")

        turn_idx["n"] += 1
        n = turn_idx["n"]

        if n == 1:
            return {
                "model": "mock-qwen4-20261210",
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "type": "function",
                                "function": {"name": "inspect_public_geometry", "arguments": json.dumps({"asset_name": giant_name})},
                            },
                            {
                                "id": "tc_2",
                                "type": "function",
                                "function": {
                                    "name": "inspect_public_geometry",
                                    "arguments": json.dumps({"asset_name": "Part_049.step", "action": "overview"}),
                                },
                            },
                            {
                                "id": "tc_3",
                                "type": "function",
                                "function": {
                                    "name": "inspect_public_geometry",
                                    "arguments": json.dumps({"asset_name": "Part_049.step", "action": "query_faces_paginated"}),
                                },
                            },
                            {
                                "id": "tc_4",
                                "type": "function",
                                "function": {
                                    "name": "inspect_public_geometry",
                                    "arguments": json.dumps({
                                        "asset_name": "Part_049.step",
                                        "action": "measure_clearance_between_assets",
                                        "asset_b": "keepout_retractor.step",
                                    }),
                                },
                            },
                            {
                                "id": "tc_4b",
                                "type": "function",
                                "function": {
                                    "name": "inspect_public_geometry",
                                    "arguments": json.dumps({
                                        "asset_name": "Part_049.step",
                                        "action": "inspect_section_slice",
                                        "z_mm": 180.0,
                                    }),
                                },
                            },
                        ],
                    },
                }],
            }
        if n == 2:
            # Round 2 passes the EXACT returned cursor ("offset:5") back through the live dispatcher!
            assert captured_cursor["val"] is not None
            return {
                "model": "mock-qwen4-20261210",
                "usage": {"prompt_tokens": 650, "completion_tokens": 90},
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_p2",
                                "type": "function",
                                "function": {
                                    "name": "inspect_public_geometry",
                                    "arguments": json.dumps({
                                        "asset_name": "Part_049.step",
                                        "action": "query_faces_paginated",
                                        "cursor": captured_cursor["val"],
                                    }),
                                },
                            }
                        ],
                    },
                }],
            }
        if n == 3:
            # Round 3 (remaining_rounds=2 <= reserve_rounds=2) MUST block inspection!
            return {
                "model": "mock-qwen4-20261210",
                "usage": {"prompt_tokens": 700, "completion_tokens": 80},
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_5",
                                "type": "function",
                                "function": {"name": "inspect_public_geometry", "arguments": json.dumps({"asset_name": "Part_135.step"})},
                            }
                        ],
                    },
                }],
            }
        return {
            "model": "mock-qwen4-20261210",
            "usage": {"prompt_tokens": 800, "completion_tokens": 60},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_6",
                            "type": "function",
                            "function": {
                                "name": "submit_final",
                                "arguments": json.dumps({"code": "from dataclasses import dataclass\n@dataclass\nclass Params:\n    x: float = 0.0\ndef build(params=Params()):\n    return None\n"}),
                            },
                        }
                    ],
                },
            }],
        }

    cfg = SingleVariableAblationConfig(
        arm_id="V1_RESERVE_TEST",
        verify_level=VerifyLevel.V1_STRUCTURAL_TOPO,
        inspect_mode="compact",
        max_rounds=4,
    )
    gw = GatewayConfig(base_url="http://mock.local", model_id="qwen4-max")
    scratch = tmp_path / "ep_scratch"
    harness = SingleVariableAblationHarness(
        cfg,
        gw,
        transport_fn=_mock_transport,
        scratch_root=scratch,
        enable_inspect_budget_reserve=True,
        reserve_rounds=2,
        reserve_tokens=32_768,
    )
    outcome = harness.run_episode(B31_L4_PUBLIC, vault_root=tmp_path / "vault", episode_id="ep_p03")
    assert outcome.termination == "submitted"
    assert outcome.max_inspect_payload_bytes <= MAX_INSPECT_COMPACT_BYTES
    assert outcome.reserve_blocked_calls >= 1
    assert outcome.seed_accepted is False
    assert outcome.resolved_models == ("mock-qwen4-20261210",)
    assert len(outcome.user_prompt_sha256) == 64
    assert outcome.isolation_level == "process_only_dev"
    assert scratch.exists()

    # Verify P1-2 trajectory telemetry: request_sha256, post-dispatch candidate_sha256, submit_final digests, exposure flag
    traj_lines = [json.loads(ln) for ln in (outcome.vault_record.vault_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("request_sha256" in ev and "candidate_sha256_post_dispatch" in ev for ev in traj_lines)
    assert any(ev.get("event") == "submit_final" and len(str(ev.get("tool_receipt_sha256", ""))) == 64 for ev in traj_lines)
    assert any(ev.get("event") == "inspect" and ev.get("receipt_exposed_to_subsequent_turn") is True for ev in traj_lines)

    # Every tool receipt returned to the model in compact mode must be <= 1536 B and clean
    assert len(seen_tool_receipts) >= 7
    for r_str in seen_tool_receipts:
        assert len(r_str.encode("utf-8")) <= MAX_INSPECT_COMPACT_BYTES
        parsed = json.loads(r_str)
        assert_verify_payload_clean(parsed, max_bytes=MAX_INSPECT_COMPACT_BYTES)

    # Confirm reserve refusal receipt, page-2 cursor round-trip, & section slice appeared
    parsed_receipts = [json.loads(r) for r in seen_tool_receipts]
    assert any(r.get("reason") == "inspection_budget_reserved" for r in parsed_receipts)
    assert any(int(r.get("offset", 0)) > 0 and len(r.get("faces", [])) > 0 for r in parsed_receipts)
    assert any(r.get("axis") == "Z" and float(r.get("coord_mm", -1)) == 180.0 for r in parsed_receipts)


@requires_legacy_bundle
def test_p0_4_and_p1_4_live_orchestration_resume_config_hash_vault_and_budget(tmp_path: Path) -> None:
    """P0-4 & P1-4: Live run_live_ablation uses AtomicJsonlStore, config_hash resume, vault history & budget reserve."""
    s3_bundle = REPO_ROOT / "work" / "cad_harness_stage0" / "bundles" / "S3_C71KB__G_5"
    assert s3_bundle.exists(), f"Expected real S3_C71KB__G_5 bundle at {s3_bundle}"

    registry = {"S3_C71KB__G_5": {"bundle_dir": str(s3_bundle)}}
    calls_made = {"n": 0}
    baseline_code = (s3_bundle / "public" / "assets" / "baseline_nominal.py").read_text(encoding="utf-8")

    def _fast_transport(gw: GatewayConfig, pl: dict[str, Any]) -> dict[str, Any]:
        calls_made["n"] += 1
        return {
            "model": "mock-fast-v1",
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": f"tc_{calls_made['n']}",
                        "type": "function",
                        "function": {"name": "submit_final", "arguments": json.dumps({"code": baseline_code})},
                    }],
                },
            }],
        }

    # Phase 1: run all 3 Verify arms on S3_C71KB__G_5 via live orchestrator (versioned mock transport with mutable counter)
    work1 = tmp_path / "live_orch"
    res1 = rva.run_live_ablation(
        registry,
        models=["qwen4-max"],
        work_dir=work1,
        max_workers=2,
        max_budget_usd=5.0,
        per_episode_reserve_usd=0.25,
        run_inspect_control=False,
        task_ids=["S3_C71KB__G_5"],
        transport_fn=_fast_transport,
        execution_source_id="fast-mock-v1",
    )
    assert res1["live_verify_ablation"]["n_episodes_total"] == 3
    assert res1["parity_manifest"]["runtime_task_prompt_and_tool_parity_verified"] is True
    assert calls_made["n"] == 3

    # Corrupt the tail (strip final newline of line 1 and truncate line 3 to simulate abrupt crash!)
    jsonl_p = work1 / "episodes.jsonl"
    lines = jsonl_p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    jsonl_p.write_bytes((lines[0] + "\n" + lines[1] + "\n" + '{"episode_id":"trunc').encode("utf-8"))

    # Phase 2: unchanged versioned transport (despite mutable calls_made counter advancing!) MUST skip 2 intact rows & run ONLY 1!
    calls_before = calls_made["n"]
    res2 = rva.run_live_ablation(
        registry,
        models=["qwen4-max"],
        work_dir=work1,
        max_workers=2,
        max_budget_usd=5.0,
        per_episode_reserve_usd=0.25,
        run_inspect_control=False,
        task_ids=["S3_C71KB__G_5"],
        transport_fn=_fast_transport,
        execution_source_id="fast-mock-v1",
    )
    assert res2["store_recovery"]["corrupted_lines_repaired"] == 1
    assert calls_made["n"] - calls_before == 1
    assert res2["live_verify_ablation"]["n_episodes_total"] == 3
    assert res2["experiment_complete"] is True
    # Non-overwriting vault history: the re-executed episode created __attempt_2_* preserving original vault dir!
    vault_dirs = [p.name for p in (work1 / "vault").iterdir() if p.is_dir()]
    assert any("__attempt_2_" in name for name in vault_dirs)

    # Phase 3 (P0-4 reserve-policy change invalidation): toggling enable_inspect_budget_reserve=True MUST NOT reuse old rows!
    calls_before_p3 = calls_made["n"]
    res3 = rva.run_live_ablation(
        registry,
        models=["qwen4-max"],
        work_dir=work1,
        max_workers=2,
        max_budget_usd=5.0,
        per_episode_reserve_usd=0.25,
        run_inspect_control=False,
        task_ids=["S3_C71KB__G_5"],
        transport_fn=_fast_transport,
        execution_source_id="fast-mock-v1",
        enable_inspect_budget_reserve=True,
    )
    assert calls_made["n"] - calls_before_p3 == 3
    assert res3["experiment_complete"] is True

    # Phase 4 (P1-4 prospective budget admission boundary): $0.75 cap with $0.50 reserve & ~$0.50/ep spend MUST admit ONLY 1!
    work_b = tmp_path / "budget_bound"

    def _expensive_transport(gw: GatewayConfig, pl: dict[str, Any]) -> dict[str, Any]:
        # qwen4-max pricing: $0.80/1M in, $2.40/1M out -> 625k prompt = $0.50
        return {
            "model": "mock-exp-v1",
            "usage": {"prompt_tokens": 625_000, "completion_tokens": 0},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "tc_exp",
                        "type": "function",
                        "function": {"name": "submit_final", "arguments": json.dumps({"code": baseline_code})},
                    }],
                },
            }],
        }

    res_b = rva.run_live_ablation(
        registry,
        models=["qwen4-max"],
        work_dir=work_b,
        max_workers=2,
        max_budget_usd=0.75,
        per_episode_reserve_usd=0.50,
        run_inspect_control=False,
        task_ids=["S3_C71KB__G_5"],
        transport_fn=_expensive_transport,
    )
    assert res_b["live_verify_ablation"]["n_episodes_total"] == 1
    assert res_b["budget_accounting"]["estimated_cumulative_attempt_and_probe_cost_usd"] <= 0.75
    assert res_b["budget_accounting"]["budget_fuse_triggered"] is True
    assert res_b["experiment_complete"] is False


def test_p1_5_runtime_provenance_guard_rejects_incomplete_and_user_prompt_drift() -> None:
    """P1-5: Runtime provenance guard rejects missing cells, prompt/binary drift, empty/reordered resolved_models, and null seed."""
    sha_a = "a" * 64
    sha_b = "b" * 64
    good_records = [
        {
            "arm_id": "V0",
            "task_id": "T1",
            "model_id": "M1",
            "system_prompt_sha256_task": sha_a,
            "user_prompt_sha256": sha_a,
            "tool_schema_sha256": sha_a,
            "runner_binary_sha256": sha_a,
            "rounds_used": 2,
            "resolved_models": ["m-rev-1"],
            "resolved_models_per_turn": ["m-rev-1", "m-rev-1"],
            "seed_accepted": True,
        },
        {
            "arm_id": "V1",
            "task_id": "T1",
            "model_id": "M1",
            "system_prompt_sha256_task": sha_a,
            "user_prompt_sha256": sha_a,
            "tool_schema_sha256": sha_a,
            "runner_binary_sha256": sha_a,
            "rounds_used": 3,
            "resolved_models": ["m-rev-1"],
            "resolved_models_per_turn": ["m-rev-1", "m-rev-1", "m-rev-1"],
            "seed_accepted": True,
        },
    ]
    out = assert_runtime_experiment_provenance(good_records, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])
    assert out["provenance_verified"] is True

    # Missing cell -> rejected
    with pytest.raises(ValueError, match="Incomplete experiment cells"):
        assert_runtime_experiment_provenance(good_records[:1], expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    # Drifted user_prompt_sha256 -> rejected
    drifted = [dict(good_records[0]), {**good_records[1], "user_prompt_sha256": sha_b}]
    with pytest.raises(ValueError, match="drifted user_prompt_sha256"):
        assert_runtime_experiment_provenance(drifted, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    # Cross-task global drift in runner_binary_sha256 (even when each task is internally consistent) -> rejected!
    cross_task_drifted = list(good_records) + [
        {
            "arm_id": "V0",
            "task_id": "T2",
            "model_id": "M1",
            "system_prompt_sha256_task": sha_b,
            "user_prompt_sha256": sha_b,
            "tool_schema_sha256": sha_a,
            "runner_binary_sha256": sha_b,
            "rounds_used": 1,
            "resolved_models": ["m-rev-1"],
            "resolved_models_per_turn": ["m-rev-1"],
            "seed_accepted": True,
        },
        {
            "arm_id": "V1",
            "task_id": "T2",
            "model_id": "M1",
            "system_prompt_sha256_task": sha_b,
            "user_prompt_sha256": sha_b,
            "tool_schema_sha256": sha_a,
            "runner_binary_sha256": sha_b,
            "rounds_used": 1,
            "resolved_models": ["m-rev-1"],
            "resolved_models_per_turn": ["m-rev-1"],
            "seed_accepted": True,
        },
    ]
    with pytest.raises(ValueError, match="Manifest-wide drifted runner_binary_sha256"):
        assert_runtime_experiment_provenance(
            cross_task_drifted,
            expected_arms=["V0", "V1"],
            expected_tasks=["T1", "T2"],
            expected_models=["M1"],
        )

    # P1-5: Drifted, absent/null/truncated, empty, mixed mid-episode, or missing-turn resolved_models_per_turn -> rejected!
    rm_drifted = [
        {**good_records[0], "rounds_used": 1, "resolved_models": ["m-rev-1"], "resolved_models_per_turn": ["m-rev-1"]},
        {**good_records[1], "rounds_used": 1, "resolved_models": ["m-rev-2"], "resolved_models_per_turn": ["m-rev-2"]},
    ]
    with pytest.raises(ValueError, match="drifted effective resolved_model"):
        assert_runtime_experiment_provenance(rm_drifted, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    rm_mid_switch = [
        {**good_records[0], "rounds_used": 3, "resolved_models": ["A", "B"], "resolved_models_per_turn": ["A", "B", "A"]},
        {**good_records[1], "rounds_used": 3, "resolved_models": ["A", "B"], "resolved_models_per_turn": ["A", "B", "B"]},
    ]
    with pytest.raises(ValueError, match="switched effective model mid-episode"):
        assert_runtime_experiment_provenance(rm_mid_switch, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    rm_missing_turn = [
        {**good_records[0], "rounds_used": 3, "resolved_models": ["A", "B"], "resolved_models_per_turn": ["A", None, "B"]},
        {**good_records[1], "rounds_used": 3, "resolved_models": ["A"], "resolved_models_per_turn": ["A", "A", "A"]},
    ]
    with pytest.raises(ValueError, match="turn missing resolved_model"):
        assert_runtime_experiment_provenance(rm_missing_turn, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    # Absent or null resolved_models_per_turn (even when summary resolved_models is present) -> rejected!
    rm_absent = [dict(good_records[0]), {k: v for k, v in good_records[1].items() if k != "resolved_models_per_turn"}]
    with pytest.raises(ValueError, match="missing non-empty resolved_models_per_turn"):
        assert_runtime_experiment_provenance(rm_absent, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    rm_null = [dict(good_records[0]), {**good_records[1], "resolved_models_per_turn": None}]
    with pytest.raises(ValueError, match="missing non-empty resolved_models_per_turn"):
        assert_runtime_experiment_provenance(rm_null, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    # Truncated resolved_models_per_turn (len 1 != rounds_used 3) -> rejected!
    rm_truncated = [dict(good_records[0]), {**good_records[1], "rounds_used": 3, "resolved_models_per_turn": ["m-rev-1"]}]
    with pytest.raises(ValueError, match="!= rounds_used"):
        assert_runtime_experiment_provenance(rm_truncated, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    rm_empty = [
        {**good_records[0], "resolved_models_per_turn": []},
        {**good_records[1], "resolved_models_per_turn": []},
    ]
    with pytest.raises(ValueError, match="missing non-empty resolved_models_per_turn"):
        assert_runtime_experiment_provenance(rm_empty, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    seed_null = [
        {**good_records[0], "seed_accepted": None},
        {**good_records[1], "seed_accepted": None},
    ]
    with pytest.raises(ValueError, match="missing boolean seed_accepted"):
        assert_runtime_experiment_provenance(seed_null, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])

    seed_drifted = [
        {**good_records[0], "seed_accepted": True},
        {**good_records[1], "seed_accepted": False},
    ]
    with pytest.raises(ValueError, match="drifted seed_accepted"):
        assert_runtime_experiment_provenance(seed_drifted, expected_arms=["V0", "V1"], expected_tasks=["T1"], expected_models=["M1"])


def test_p0_4_resume_rejects_mock_to_live_switch_and_external_ref_change(tmp_path: Path) -> None:
    """P0-4: Switching mock->live transport OR mutating external gt_step_path MUST invalidate resume & preflight digests."""
    cfg = SingleVariableAblationConfig(arm_id="V0", verify_level=VerifyLevel.V0_EXIT_ONLY)

    # Build a minimal bundle whose private/contract.json points to an EXTERNAL STEP file
    ext_step = tmp_path / "external_gt.step"
    ext_step.write_text("ISO-10303-21;VERSION_A;", encoding="utf-8")

    bundle = tmp_path / "bundle_x"
    (bundle / "public").mkdir(parents=True)
    (bundle / "private").mkdir(parents=True)
    (bundle / "public" / "task.md").write_text("# Task\n", encoding="utf-8")
    (bundle / "private" / "contract.json").write_text(
        json.dumps({"gt_step_path": str(ext_step)}),
        encoding="utf-8",
    )

    # Factory capturing large 256-char dict prefix + differing model field (unversioned -> cache reuse DISABLED!)
    def _factory(cfg_dict: dict[str, Any]):
        def _custom(gw: GatewayConfig, pl: dict[str, Any]) -> dict[str, Any]:
            return {"model": cfg_dict["model"]}
        return _custom

    fn_a = _factory({"prefix": "P" * 256, "model": "rev-A"})
    fn_b = _factory({"prefix": "P" * 256, "model": "rev-B"})
    h_unver_a = rva.compute_episode_config_hash(
        cfg, bundle, "qwen4-max", "verify_ablation", execution_source=rva._resolve_execution_source(fn_a)
    )
    h_unver_b = rva.compute_episode_config_hash(
        cfg, bundle, "qwen4-max", "verify_ablation", execution_source=rva._resolve_execution_source(fn_b)
    )
    h_ver_a = rva.compute_episode_config_hash(
        cfg, bundle, "qwen4-max", "verify_ablation", execution_source=rva._resolve_execution_source(fn_a, execution_source_id="cfg-A")
    )
    h_ver_b = rva.compute_episode_config_hash(
        cfg, bundle, "qwen4-max", "verify_ablation", execution_source=rva._resolve_execution_source(fn_b, execution_source_id="cfg-B")
    )
    h_live = rva.compute_episode_config_hash(
        cfg, bundle, "qwen4-max", "verify_ablation", execution_source=rva._resolve_execution_source(None)
    )
    assert h_unver_a != h_unver_b, "Unversioned factory closures with large config dicts MUST NOT share cache keys!"
    assert h_ver_a != h_ver_b, "Distinct explicit execution_source_id values MUST produce distinct config_hash!"
    assert h_ver_a != h_live and h_unver_a != h_live, "Custom and live execution sources MUST produce distinct config_hash!"

    # Default live gateway (`transport_fn=None`) MUST reject custom `execution_source_id` (cannot spoof custom namespace!)
    with pytest.raises(ValueError, match="forbidden when using default live gateway"):
        rva._resolve_execution_source(None, execution_source_id="fast-mock-v1")

    # S2 assembly plugin & all cad_harness evaluator modules must be bound in evaluator digest
    eval_mods = rva._hash_evaluator_modules()
    assert "cad_harness/s2_assembly_plugin.py" in eval_mods
    assert "cad_harness/layer5b_judge.py" in eval_mods

    # Mutate external STEP file at the EXACT SAME path -> config_hash MUST change!
    ext_step.write_text("ISO-10303-21;VERSION_B_MUTATED;", encoding="utf-8")
    h_live_after = rva.compute_episode_config_hash(
        cfg, bundle, "qwen4-max", "verify_ablation", execution_source=rva._resolve_execution_source(None)
    )
    assert h_live_after != h_live, "Mutating external gt_step_path MUST invalidate config_hash!"


def test_p1_2_instrumented_transport_records_400_stream_options_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-2: Default instrumented transport logs effective_body_sha256 and http_status for every HTTP attempt."""
    import io
    import urllib.error
    import urllib.request
    from verify_feedback_engine import instrumented_openai_chat_transport

    monkeypatch.setenv("CAD_BENCH_API_KEY", "test_dummy_key")
    gw = GatewayConfig(base_url="http://mock.gateway.local/v1", model_id="qwen4-max")
    calls = {"n": 0}

    class _FakeResp:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self) -> bytes:
            return json.dumps({"model": "qwen4-max", "choices": [{"message": {"content": "ok"}}], "usage": {}}).encode("utf-8")

    def _fake_urlopen(req, timeout=30):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {}, io.BytesIO(b"unsupported stream_options")
            )
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    attempts: list[dict[str, Any]] = []
    out = instrumented_openai_chat_transport(gw, {"model": "qwen4-max", "messages": []}, attempt_log=attempts)
    assert out["choices"][0]["message"]["content"] == "ok"
    assert len(attempts) == 2
    assert attempts[0]["http_status"] == 400 and attempts[0]["include_stream_options"] is True
    assert attempts[1]["http_status"] == 200 and attempts[1]["include_stream_options"] is False
    assert attempts[0]["effective_body_sha256"] != attempts[1]["effective_body_sha256"]


@requires_legacy_bundle
def test_p1_4_probe_ledger_persists_cumulative_probe_spend_across_restarts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-4: Standalone probe_live_models AND live launches persist cumulative probe spend in probe_ledger.jsonl."""
    s3_bundle = REPO_ROOT / "work" / "cad_harness_stage0" / "bundles" / "S3_C71KB__G_5"
    assert s3_bundle.exists()
    registry = {"S3_C71KB__G_5": {"bundle_dir": str(s3_bundle)}}
    baseline_code = (s3_bundle / "public" / "assets" / "baseline_nominal.py").read_text(encoding="utf-8")

    # 1. Standalone probe_live_models call persists $0.02 into probe_ledger.jsonl (qwen4-max: 25,000 prompt = $0.02)
    wdir = tmp_path / "probe_persist"
    monkeypatch.setattr(
        rva,
        "default_openai_chat_transport",
        lambda gw, pl, **kw: {
            "model": "qwen4-max",
            "usage": {"prompt_tokens": 25_000, "completion_tokens": 0},
            "choices": [{"message": {"content": "OK"}}],
        },
    )
    pr = rva.probe_live_models(["qwen4-max"], work_dir=wdir)
    assert pr["qwen4-max"]["ok"] is True and pr["qwen4-max"]["estimated_cost_usd"] == pytest.approx(0.02, abs=1e-6)

    def _cheap_transport(gw: GatewayConfig, pl: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": "mock-probe-v1",
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "tc_p",
                        "type": "function",
                        "function": {"name": "submit_final", "arguments": json.dumps({"code": baseline_code})},
                    }],
                },
            }],
        }

    # 2. First live launch adds $0.03 probe -> cumulative retains standalone $0.02 ($0.05 + ep_cost)
    r1 = rva.run_live_ablation(
        registry,
        models=["qwen4-max"],
        work_dir=wdir,
        max_workers=2,
        max_budget_usd=5.0,
        per_episode_reserve_usd=0.25,
        prior_probe_cost_usd=0.03,
        run_inspect_control=False,
        task_ids=["S3_C71KB__G_5"],
        transport_fn=_cheap_transport,
        execution_source_id="probe-mock-v1",
    )
    ep_cost = r1["budget_accounting"]["estimated_total_cost_usd"]
    assert r1["budget_accounting"]["estimated_cumulative_attempt_and_probe_cost_usd"] == pytest.approx(ep_cost + 0.05, abs=1e-5)

    # 3. Second live launch adds $0.04 probe -> cumulative retains standalone $0.02 + $0.03 + $0.04 = $0.09 + ep_cost!
    r2 = rva.run_live_ablation(
        registry,
        models=["qwen4-max"],
        work_dir=wdir,
        max_workers=2,
        max_budget_usd=5.0,
        per_episode_reserve_usd=0.25,
        prior_probe_cost_usd=0.04,
        run_inspect_control=False,
        task_ids=["S3_C71KB__G_5"],
        transport_fn=_cheap_transport,
        execution_source_id="probe-mock-v1",
    )
    assert r2["budget_accounting"]["estimated_cumulative_attempt_and_probe_cost_usd"] == pytest.approx(ep_cost + 0.09, abs=1e-5)
