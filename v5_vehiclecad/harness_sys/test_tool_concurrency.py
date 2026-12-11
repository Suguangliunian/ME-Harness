"""Comprehensive offline pytest suite for V5 Compact Inspect API & Concurrent Runner."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import pytest

# Ensure sibling modules in work/v5_harness_sys are importable
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from compact_inspect_api import (
    FORBIDDEN_INSPECT_KEYS,
    MAX_INSPECT_PAYLOAD_BYTES,
    CompactInspectToolkit,
    InspectSecurityError,
    InspectionBudgetReserve,
    assert_inspect_payload_clean,
    dumps_compact,
    inspect_section_slice,
    inspect_step_overview,
    measure_clearance_between_assets,
    query_faces_paginated,
    resolve_safe_public_asset,
    sanitize_and_pack_payload,
    strip_host_paths,
)
from concurrent_runner import (
    AtomicJsonlStore,
    ConcurrentEpisodeScheduler,
    EpisodeSpec,
    ModelLimitConfig,
    ModelRateLimiter,
    NonRetryableError,
    RetryPolicy,
    TransientRateLimitError,
    TransientServerError,
    compute_config_hash,
)

DATA_ROOT = Path(os.environ.get("V5_EXTERNAL_DATA_DIR", _THIS_DIR.parents[1] / "_external_data"))
B31_PUBLIC_DIR = Path(
    os.environ["V5_B31_PUBLIC_DIR"]
) if "V5_B31_PUBLIC_DIR" in os.environ else (
    DATA_ROOT / "work" / "cad_harness_stage0" / "v4_16ladder_bank"
    / "public_blind_workspace" / "V4_T2_L4_B31_9OF10_NODE" / "public"
)
BENCH_JSON_PATH = _THIS_DIR / "tool_concurrency_bench.json"


# ===========================================================================
# 1. Payload Cap (<= 1536 bytes), Sanitization & Zero-Leak Security Guards
# ===========================================================================

def test_payload_hard_cap_and_truncation() -> None:
    huge_payload = {
        "asset": "assets/huge.step",
        "items": [{"id": i, "desc": "x" * 120, "vals": [1.234567, -0.0, 9.87654]} for i in range(60)],
        "notes": "y" * 2000,
    }
    packed, raw = sanitize_and_pack_payload(
        huge_payload,
        max_bytes=MAX_INSPECT_PAYLOAD_BYTES,
        list_field="items",
        next_cursor="offset:5",
        truncated=False,
    )
    raw_bytes = len(raw.encode("utf-8"))
    assert raw_bytes <= MAX_INSPECT_PAYLOAD_BYTES
    assert packed["payload_bytes"] == raw_bytes
    assert packed["truncated"] is True
    assert packed["next_cursor"] == "offset:5"
    assert len(packed["items"]) < 60
    assert_inspect_payload_clean(packed)


@pytest.mark.parametrize("bad_key", sorted(FORBIDDEN_INSPECT_KEYS))
def test_forbidden_keys_blocked_recursively(bad_key: str) -> None:
    nested = {
        "asset": "assets/a.step",
        "details": [
            {"ok_field": 1},
            {"sub": {bad_key.upper(): 0.99}},
        ],
    }
    with pytest.raises(AssertionError):
        assert_inspect_payload_clean(nested)
    with pytest.raises(AssertionError):
        sanitize_and_pack_payload(nested)


def test_host_path_stripping_preserves_relative_assets() -> None:
    samples = [
        r"Error at Z:\sandbox-fixture\private\contract.json",
        "Loaded Z:/Users/example/secret/gt.step",
        "Mount /project_cad/private/gt_step.step and /root/secret.py and /tmp/leak.txt",
        r"UNC \\fileserver\share\hidden\gt.step",
    ]
    for s in samples:
        cleaned = strip_host_paths(s)
        assert "<redacted_path>" in cleaned
        assert "F:" not in cleaned
        assert "C:" not in cleaned
        assert "/project_cad" not in cleaned
        assert "/root/" not in cleaned
        assert "/tmp/" not in cleaned
        assert r"\\fileserver" not in cleaned
        assert_inspect_payload_clean({"msg": cleaned})

    # Safe relative public asset paths remain intact
    safe_rel = "assets/Part_049.step"
    assert strip_host_paths(safe_rel) == safe_rel


def test_path_isolation_blocks_private_contract_traversal_absolute_and_ext(tmp_path: Path) -> None:
    pub = tmp_path / "public"
    assets = pub / "assets"
    assets.mkdir(parents=True)
    ok_step = assets / "ok.step"
    ok_step.write_text("ISO-10303-21;", encoding="utf-8")
    (assets / "note.json").write_text("{}", encoding="utf-8")

    # 1. Valid public STEP succeeds
    resolved, norm_rel = resolve_safe_public_asset(pub, "assets/ok.step")
    assert resolved == ok_step.resolve()
    assert norm_rel == "assets/ok.step"

    # 2. Reject private/ directory as public_dir
    priv = tmp_path / "private"
    priv.mkdir()
    (priv / "gt.step").write_text("ISO-10303-21;", encoding="utf-8")
    with pytest.raises(InspectSecurityError):
        resolve_safe_public_asset(priv, "gt.step")

    # 3. Reject directory containing contract.json
    with_contract = tmp_path / "has_contract"
    with_contract.mkdir()
    (with_contract / "contract.json").write_text("{}", encoding="utf-8")
    (with_contract / "ok.step").write_text("ISO-10303-21;", encoding="utf-8")
    with pytest.raises(InspectSecurityError):
        resolve_safe_public_asset(with_contract, "ok.step")

    # 4. Reject path traversal ('..')
    for bad_rel in (
        "../private/gt.step",
        r"..\private\gt.step",
        "assets/../../private/gt.step",
        "private/gt.step",
        "contract.json",
    ):
        with pytest.raises(InspectSecurityError):
            resolve_safe_public_asset(pub, bad_rel)

    # 5. Reject absolute / drive / UNC / home paths
    for abs_rel in (
        str(ok_step),
        "Z:/sandbox-fixture/file.step",
        r"C:\secret\gt.step",
        "/etc/passwd",
        r"\\host\share\gt.step",
        "~/gt.step",
    ):
        with pytest.raises(InspectSecurityError):
            resolve_safe_public_asset(pub, abs_rel)

    # 6. Reject non-geometry extensions
    with pytest.raises(InspectSecurityError):
        resolve_safe_public_asset(pub, "assets/note.json")


def test_path_isolation_blocks_symlink_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pub = tmp_path / "public"
    assets = pub / "assets"
    assets.mkdir(parents=True)
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    outside_step = outside / "gt.step"
    outside_step.write_text("ISO-10303-21;", encoding="utf-8")

    link_path = assets / "escape_link.step"
    created_real_symlink = False
    try:
        os.symlink(outside_step, link_path)
        created_real_symlink = True
    except OSError:
        created_real_symlink = False

    if created_real_symlink:
        with pytest.raises(InspectSecurityError):
            resolve_safe_public_asset(pub, "assets/escape_link.step")
    else:
        # Windows without Developer Mode symlink privilege: simulate symlink resolution escape
        link_path.write_text("placeholder", encoding="utf-8")
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape_link.step":
                return outside_step
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)
        with pytest.raises(InspectSecurityError):
            resolve_safe_public_asset(pub, "assets/escape_link.step")


# ===========================================================================
# 2. Real BAIC B31 STEP Assets Inspection, Open-Shell Clearance & Slicing
# ===========================================================================

@pytest.mark.skipif(not B31_PUBLIC_DIR.exists(), reason="BAIC B31 public assets directory not present")
def test_real_b31_overview_open_shell_and_solid() -> None:
    ov_open = inspect_step_overview(B31_PUBLIC_DIR, "assets/Part_049.step")
    assert ov_open["asset"] == "assets/Part_049.step"
    assert ov_open["n_faces"] == 254
    assert ov_open["shell_type"] == "open_shell"
    assert ov_open["is_watertight"] is False
    assert ov_open["volume_mm3"] is None
    assert ov_open["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    assert len(dumps_compact(ov_open).encode("utf-8")) == ov_open["payload_bytes"]
    assert_inspect_payload_clean(ov_open)

    ov_solid = inspect_step_overview(B31_PUBLIC_DIR, "assets/keepout_harness.step")
    assert ov_solid["shell_type"] == "closed_solid"
    assert ov_solid["is_watertight"] is True
    assert ov_solid["volume_mm3"] is not None and ov_solid["volume_mm3"] > 100000.0
    assert ov_solid["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    assert_inspect_payload_clean(ov_solid)


@pytest.mark.skipif(not B31_PUBLIC_DIR.exists(), reason="BAIC B31 public assets directory not present")
def test_real_b31_query_faces_pagination_and_filters() -> None:
    # Even with huge page_size=100 on 254-face Part_049, dynamic cap strictly stays <= 1536 bytes
    p1 = query_faces_paginated(B31_PUBLIC_DIR, "assets/Part_049.step", page_size=100)
    assert p1["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    assert p1["truncated"] is True
    assert p1["next_cursor"] is not None
    assert p1["returned"] >= 1
    assert p1["returned"] < 50
    assert_inspect_payload_clean(p1)

    p2 = query_faces_paginated(
        B31_PUBLIC_DIR,
        "assets/Part_049.step",
        page_size=100,
        cursor=p1["next_cursor"],
    )
    assert p2["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    ids_1 = {f["id"] for f in p1["faces"]}
    ids_2 = {f["id"] for f in p2["faces"]}
    assert ids_1.isdisjoint(ids_2)
    assert min(ids_2) > max(ids_1)

    # Filtered query on solid keepout_harness: Z-normal planes should return top & bottom faces (2)
    z_planes = query_faces_paginated(
        B31_PUBLIC_DIR,
        "assets/keepout_harness.step",
        face_type="plane",
        normal_axis="Z",
        min_area_mm2=100.0,
        page_size=10,
    )
    assert z_planes["matched_faces"] == 2
    assert z_planes["truncated"] is False
    assert z_planes["next_cursor"] is None
    assert z_planes["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES


@pytest.mark.skipif(not B31_PUBLIC_DIR.exists(), reason="BAIC B31 public assets directory not present")
def test_real_b31_clearance_open_shell_and_in_memory_candidate() -> None:
    from build123d import Box, Pos

    # 0-thickness open shell vs closed solid keepout
    res = measure_clearance_between_assets(
        B31_PUBLIC_DIR,
        "assets/Part_049.step",
        "assets/keepout_harness.step",
    )
    assert res["shell_type_a"] == "open_shell"
    assert res["shell_type_b"] == "closed_solid"
    assert 44.0 <= res["min_distance_mm"] <= 47.0
    assert res["clearance_state"] == "separated"
    assert res["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    assert_inspect_payload_clean(res)

    # In-memory candidate solid overlapping keepout_harness bbox (1642..1715, -704..-668, 132..200)
    cand_overlap = Pos(1675.0, -686.0, 166.0) * Box(20.0, 20.0, 20.0)
    res_ov = measure_clearance_between_assets(
        B31_PUBLIC_DIR,
        "candidate",
        "assets/keepout_harness.step",
        candidate_shape=cand_overlap,
    )
    assert res_ov["asset_a"] == "candidate"
    assert res_ov["min_distance_mm"] == 0.0
    assert res_ov["clearance_state"] == "contact_or_overlap"
    assert res_ov["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    assert_inspect_payload_clean(res_ov)

    # In-memory candidate solid cleanly separated by 10 mm in +Z (top of keepout is Z=200)
    cand_sep = Pos(1675.0, -686.0, 220.0) * Box(20.0, 20.0, 20.0)  # Z in [210, 230]
    res_sep = measure_clearance_between_assets(
        B31_PUBLIC_DIR,
        None,
        "assets/keepout_harness.step",
        candidate_shape=cand_sep,
    )
    assert abs(res_sep["min_distance_mm"] - 10.0) < 0.05
    assert res_sep["clearance_state"] == "separated"
    assert res_sep["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES


@pytest.mark.skipif(not B31_PUBLIC_DIR.exists(), reason="BAIC B31 public assets directory not present")
def test_real_b31_section_slice() -> None:
    sl_open = inspect_section_slice(B31_PUBLIC_DIR, "assets/Part_049.step", axis="Z", coord_mm=200.0)
    assert sl_open["n_edges"] > 0
    assert sl_open["n_components"] >= 1
    assert sl_open["n_closed_loops"] == 0  # open sheet-metal shell
    assert sl_open["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    assert_inspect_payload_clean(sl_open)

    sl_solid = inspect_section_slice(B31_PUBLIC_DIR, "assets/keepout_harness.step", axis="Z", coord_mm=166.0)
    assert sl_solid["n_edges"] == 4
    assert sl_solid["n_closed_loops"] == 1
    assert sl_solid["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES

    # Non-intersecting plane returns empty slice cleanly
    sl_empty = inspect_section_slice(B31_PUBLIC_DIR, "assets/keepout_harness.step", axis="Z", coord_mm=9999.0)
    assert sl_empty["n_edges"] == 0
    assert sl_empty["section_bbox_mm"] is None
    assert sl_empty["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES


# ===========================================================================
# 3. InspectionBudgetReserve & CompactInspectToolkit
# ===========================================================================

def test_inspection_budget_reserve_rounds_and_tokens() -> None:
    # Reserve by rounds
    budget = InspectionBudgetReserve(
        total_token_budget=240_000,
        reserve_tokens=32_768,
        max_rounds=12,
        reserve_rounds=2,
    )
    budget.current_round = 9  # remaining_rounds = 3 > 2
    ok_gate = budget.check_tool_allowed("inspect_step_overview")
    assert ok_gate["allowed"] is True
    assert ok_gate["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES

    budget.current_round = 10  # remaining_rounds = 2 <= 2 -> BLOCK inspect!
    blocked = budget.check_tool_allowed("inspect_step_overview")
    assert blocked["allowed"] is False
    assert blocked["reason"] == "inspection_budget_reserved"
    assert blocked["trigger"] == "reserve_rounds"
    assert blocked["payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    assert_inspect_payload_clean(blocked)

    # Write / verify / submit tools MUST still be allowed!
    for wtool in ("write_solution", "write_and_verify_solution", "verify_submission", "submit_final"):
        wgate = budget.check_tool_allowed(wtool)
        assert wgate["allowed"] is True
        assert wgate["reason"] == "write_or_submit_always_allowed"

    # Reserve by tokens
    budget2 = InspectionBudgetReserve(
        total_token_budget=240_000,
        reserve_tokens=32_768,
        max_rounds=12,
        reserve_rounds=2,
    )
    budget2.record_usage(207_000)
    # 207_000 + 500 = 207_500 > 240_000 - 32_768 (207_232) -> BLOCK
    tok_blocked = budget2.check_tool_allowed("query_faces_paginated", estimated_next_tokens=500)
    assert tok_blocked["allowed"] is False
    assert tok_blocked["reason"] == "inspection_budget_reserved"
    assert tok_blocked["trigger"] == "reserve_tokens"
    assert budget2.check_tool_allowed("submit_final")["allowed"] is True


@pytest.mark.skipif(not B31_PUBLIC_DIR.exists(), reason="BAIC B31 public assets directory not present")
def test_compact_inspect_toolkit_enforces_budget() -> None:
    budget = InspectionBudgetReserve(
        total_token_budget=240_000,
        reserve_tokens=32_768,
        max_rounds=12,
        reserve_rounds=2,
        max_inspect_calls=1,
    )
    tk = CompactInspectToolkit(B31_PUBLIC_DIR, budget_reserve=budget)
    raw1 = tk.call_tool("inspect_step_overview", relpath="assets/keepout_harness.step")
    assert len(raw1.encode("utf-8")) <= MAX_INSPECT_PAYLOAD_BYTES
    d1 = json.loads(raw1)
    assert d1["shell_type"] == "closed_solid"
    assert budget.inspect_calls == 1

    # Second inspect call hits max_inspect_calls=1 -> returns structured guardrail JSON
    raw2 = tk.call_tool("query_faces_paginated", relpath="assets/keepout_harness.step")
    assert len(raw2.encode("utf-8")) <= MAX_INSPECT_PAYLOAD_BYTES
    d2 = json.loads(raw2)
    assert d2["allowed"] is False
    assert d2["reason"] == "inspection_budget_reserved"
    assert d2["trigger"] == "max_inspect_calls"


# ===========================================================================
# 4. ConcurrentEpisodeScheduler, RateLimiter, RetryPolicy, AtomicJsonlStore
# ===========================================================================

def test_atomic_jsonl_store_concurrent_writes_and_tail_recovery(tmp_path: Path) -> None:
    store = AtomicJsonlStore(tmp_path / "episodes.jsonl")

    # Concurrent appends from 12 threads x 10 lines = 120 lines
    def _writer(tid: int) -> None:
        for j in range(10):
            store.append_record({
                "episode_id": f"ep_{tid}_{j}",
                "config_hash": compute_config_hash("m1", f"t_{tid}", f"a_{j}"),
                "status": "ok" if j % 2 == 0 else "failed",
                "payload": "z" * 80,
            })

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Inject a simulated crash truncated line at tail
    with open(store.path, "ab") as fh:
        fh.write(b'{"episode_id":"truncated_tail","status":"o')

    rec = store.recover_and_load()
    assert rec.valid_lines == 120
    assert rec.corrupted_lines_repaired == 1
    assert len(rec.completed_keys) == 60  # only status == "ok"

    # Re-loading after atomic repair must see 0 corrupted lines
    rec2 = store.recover_and_load()
    assert rec2.valid_lines == 120
    assert rec2.corrupted_lines_repaired == 0
    assert rec2.completed_keys == rec.completed_keys


def test_retry_policy_429_retry_after_503_and_4xx_fast_fail(tmp_path: Path) -> None:
    store = AtomicJsonlStore(tmp_path / "retry.jsonl")
    policy = RetryPolicy(max_retries=3, base_delay_s=0.01, max_delay_s=0.5, jitter="equal", rng_seed=123)

    # Verify Retry-After is explicitly respected (>= 0.08s)
    delay = policy.compute_backoff_s(0, retry_after_s=0.08)
    assert delay >= 0.08

    specs = [
        EpisodeSpec("ep_429", "m1", "t1", "a1", timeout_s=5.0),
        EpisodeSpec("ep_503", "m1", "t2", "a1", timeout_s=5.0),
        EpisodeSpec("ep_401", "m1", "t3", "a1", timeout_s=5.0),
    ]
    attempts: dict[str, int] = {}
    lock = threading.Lock()

    def _worker(spec: EpisodeSpec, work_dir: Path) -> dict[str, Any]:
        with lock:
            attempts[spec.episode_id] = attempts.get(spec.episode_id, 0) + 1
            n = attempts[spec.episode_id]
        if spec.episode_id == "ep_429" and n == 1:
            raise TransientRateLimitError("429 limited", retry_after_s=0.08)
        if spec.episode_id == "ep_503" and n <= 2:
            raise TransientServerError("503 upstream", status_code=503)
        if spec.episode_id == "ep_401":
            raise NonRetryableError("401 unauthorized", status_code=401)
        return {"attempts": n}

    sched = ConcurrentEpisodeScheduler(
        store,
        tmp_path / "work",
        rate_limiter=ModelRateLimiter({"m1": ModelLimitConfig(max_concurrency=3, requests_per_second=100.0)}),
        retry_policy=policy,
        max_workers=3,
    )
    summary = sched.run(specs, _worker)
    by_id = {r["episode_id"]: r for r in summary.records}

    assert by_id["ep_429"]["status"] == "ok"
    assert by_id["ep_429"]["retries"] == 1
    assert by_id["ep_429"]["retry_after_respected"] == 1
    assert by_id["ep_429"]["backoff_total_s"] >= 0.08

    assert by_id["ep_503"]["status"] == "ok"
    assert by_id["ep_503"]["retries"] == 2

    # 401 must fail fast with ZERO retries
    assert by_id["ep_401"]["status"] == "failed"
    assert by_id["ep_401"]["attempts"] == 1
    assert by_id["ep_401"]["retries"] == 0


def test_concurrent_24ep_speedup_cap_timeout_and_crash_resume(tmp_path: Path) -> None:
    models = ["m_a", "m_b", "m_c"]
    specs = [
        EpisodeSpec(
            episode_id=f"ep_{i:02d}",
            model_id=models[i % 3],
            task_id=f"T{i % 4}",
            arm_id=f"arm{i % 2}",
            payload={"idx": i},
            timeout_s=5.0,
        )
        for i in range(24)
    ]

    # 1. Concurrency speedup > 2.0x and per-model concurrency <= 3
    limits = {m: ModelLimitConfig(max_concurrency=3, requests_per_second=80.0, burst=12) for m in models}
    limiter = ModelRateLimiter(limits)
    store = AtomicJsonlStore(tmp_path / "run24.jsonl")
    exec_counts: dict[str, int] = {}
    lock = threading.Lock()

    def _work(spec: EpisodeSpec, work_dir: Path) -> dict[str, Any]:
        with lock:
            exec_counts[spec.episode_id] = exec_counts.get(spec.episode_id, 0) + 1
        # Verify isolated work_dir
        f = work_dir / "state.txt"
        f.write_text(spec.episode_id, encoding="utf-8")
        time.sleep(0.08)
        assert f.read_text(encoding="utf-8") == spec.episode_id
        return {"idx": spec.payload["idx"]}

    # Phase 1: run first 14 episodes
    sched1 = ConcurrentEpisodeScheduler(store, tmp_path / "wd", rate_limiter=limiter, max_workers=9)
    s1 = sched1.run(specs[:14], _work)
    assert s1.succeeded == 14
    for m, peak in s1.peak_concurrency_by_model.items():
        assert peak <= limits[m].max_concurrency

    # Simulate crash truncated JSONL line
    with open(store.path, "ab") as fh:
        fh.write(b'{"episode_id":"ep_14","config_hash":"broken')

    # Phase 2: resume all 24 -> repair 1 line, skip 14, run remaining 10
    sched2 = ConcurrentEpisodeScheduler(
        store,
        tmp_path / "wd",
        rate_limiter=ModelRateLimiter(limits),
        max_workers=9,
    )
    s2 = sched2.run(specs, _work)
    assert s2.corrupted_lines_repaired == 1
    assert s2.skipped_completed == 14
    assert s2.executed == 10
    assert s2.succeeded == 10
    assert all(cnt == 1 for cnt in exec_counts.values())
    assert len(exec_counts) == 24

    # Full fresh 24-episode speedup verification (> 2.0x)
    store_speed = AtomicJsonlStore(tmp_path / "speed24.jsonl")
    sched_speed = ConcurrentEpisodeScheduler(
        store_speed,
        tmp_path / "wd_speed",
        rate_limiter=ModelRateLimiter(limits),
        max_workers=9,
    )
    t_sum = sched_speed.run(specs, lambda sp, wd: (time.sleep(0.08), {"ok": True})[1])
    serial_est = 24 * 0.08
    assert t_sum.succeeded == 24
    assert (serial_est / t_sum.wall_time_s) > 2.0

    # Timeout circuit breaker isolation
    store_to = AtomicJsonlStore(tmp_path / "timeout.jsonl")
    to_specs = [
        EpisodeSpec("ep_slow", "m_a", "T0", "arm0", timeout_s=0.12),
        EpisodeSpec("ep_ok_1", "m_b", "T1", "arm0", timeout_s=2.0),
        EpisodeSpec("ep_ok_2", "m_c", "T2", "arm0", timeout_s=2.0),
    ]

    def _hang_worker(sp: EpisodeSpec, wd: Path, cancel: threading.Event) -> dict[str, Any]:
        if sp.episode_id == "ep_slow":
            cancel.wait(timeout=2.0)
        else:
            time.sleep(0.05)
        return {"id": sp.episode_id}

    sched_to = ConcurrentEpisodeScheduler(
        store_to,
        tmp_path / "wd_to",
        rate_limiter=ModelRateLimiter(limits),
        retry_policy=RetryPolicy(max_retries=0),
        max_workers=3,
    )
    s_to = sched_to.run(to_specs, _hang_worker)
    assert s_to.timed_out == 1
    assert s_to.succeeded == 2
    assert s_to.wall_time_s < 1.0


# ===========================================================================
# 5. Benchmark Artifact Integrity Verification (tool_concurrency_bench.json)
# ===========================================================================

def test_benchmark_json_exists_and_self_consistent() -> None:
    assert BENCH_JSON_PATH.exists(), f"Missing benchmark artifact: {BENCH_JSON_PATH}"
    data = json.loads(BENCH_JSON_PATH.read_text(encoding="utf-8"))

    # B31 STEP compression section
    b31 = data["b31_step_compression"]
    assert b31["n_assets"] == 11
    assert b31["open_shell_count"] == 9
    assert b31["closed_solid_count"] == 2
    assert b31["all_payloads_within_limit"] is True
    assert b31["max_observed_payload_bytes"] <= MAX_INSPECT_PAYLOAD_BYTES
    assert b31["compression_ratio_all_assets_overview_vs_face_dump"] > 10.0
    assert b31["compression_ratio_7call_vs_r4_stdout"] > 3.0
    assert len(b31["per_asset"]) == 11
    assert len(b31["clearance_samples"]) >= 3
    assert len(b31["section_samples"]) >= 2

    # Ensure zero leaked host paths or forbidden judge keys inside B31 benchmark outputs
    assert_inspect_payload_clean(b31)

    # Concurrency & crash-resume section
    conc = data["concurrency_scheduler"]
    sa = conc["scenario_a_24ep_concurrency"]
    assert sa["total_episodes"] == 24
    assert sa["succeeded"] == 24
    assert sa["failed"] == 0
    assert sa["total_retries"] == sa["injected_429_count"] + sa["injected_503_count"]
    assert sa["retry_after_respected_count"] == sa["injected_429_count"]
    assert sa["speedup_factor"] > 2.0
    assert sa["per_model_cap_respected"] is True
    assert sa["unique_isolated_work_dirs"] == 24

    sb = conc["scenario_b_timeout_isolation"]
    assert sb["timeout_fuse_isolated"] is True

    sc = conc["scenario_c_crash_resume_24ep"]
    assert sc["zero_loss_zero_dup_verified"] is True
    assert sc["final_unique_ok_records"] == 24
    assert sc["duplicate_executions"] == 0


def test_atomic_jsonl_store_repairs_valid_json_missing_trailing_newline(tmp_path: Path) -> None:
    """P1-5 regression: valid final JSON object lacking trailing newline must NOT fuse with next append."""
    jsonl = tmp_path / "no_nl.jsonl"
    rec1 = {"episode_id": "ep_001", "config_hash": "cfg_a", "status": "ok"}
    # Simulate abrupt crash right after writing valid JSON object but before writing '\n'
    jsonl.write_bytes(json.dumps(rec1, separators=(",", ":")).encode("utf-8"))

    store = AtomicJsonlStore(jsonl)
    res = store.recover_and_load()
    assert res.corrupted_lines_repaired == 0
    assert res.trailing_newline_repaired is True
    assert ("ep_001", "cfg_a") in res.completed_keys
    assert jsonl.read_bytes().endswith(b"\n")

    # Next append must remain a separate valid JSON line (zero fused lines)
    rec2 = {"episode_id": "ep_002", "config_hash": "cfg_a", "status": "ok"}
    store.append_record(rec2)
    res2 = store.recover_and_load()
    assert res2.corrupted_lines_repaired == 0
    assert res2.trailing_newline_repaired is False
    assert res2.valid_lines == 2
    assert {("ep_001", "cfg_a"), ("ep_002", "cfg_a")} == res2.completed_keys
