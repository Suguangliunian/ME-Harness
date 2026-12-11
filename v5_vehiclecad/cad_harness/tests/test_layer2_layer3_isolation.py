"""Layer 2 & Layer 3 tests: public-only context, air-gap flags, env stripping, budget breaker, vault."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pytest

from cad_harness.layer2_context import PromptContextBuilder, SlidingVisualWindow
from cad_harness.layer3_runner import (
    BudgetLedger,
    BwrapAirGapBackend,
    DockerAirGapBackend,
    EpisodeState,
    GatewayConfig,
    LocalSubprocessBackend,
    freeze_submission_to_vault,
)


def test_layer2_public_only_context_and_cheatsheet(synthetic_bracket_bundle) -> None:
    builder = PromptContextBuilder(include_cheatsheet=True, max_visual_frames=1)
    # Must refuse private/
    with pytest.raises(ValueError, match="private/"):
        builder.build(synthetic_bracket_bundle.private_dir)

    win = SlidingVisualWindow(max_images=1)
    win.push("round1", "img1.png")
    win.push("round2", "img2.png")
    assert len(win.active_frames) == 1
    assert win.active_frames[0]["label"] == "round2"

    ctx = builder.build(synthetic_bracket_bundle.public_dir, visual_window=win)
    assert ctx.task_id == "S3_SYNTH_BRACKET"
    assert ctx.cheatsheet_included is True
    assert "pure_native" in ctx.system_prompt
    assert len(ctx.visual_frames) == 1


def test_airgap_backends_flags_and_private_refusal(synthetic_bracket_bundle) -> None:
    bwrap = BwrapAirGapBackend()
    cmd = bwrap.build_command(
        "/sandbox/run.py",
        ro_binds={synthetic_bracket_bundle.public_dir: "/public"},
        timeout_s=75,
    )
    joined = " ".join(cmd)
    for required in (
        "timeout",
        "75s",
        "bwrap",
        "--clearenv",
        "--unshare-user",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--setenv HOME /tmp",
        "--setenv XDG_CONFIG_HOME /tmp",
        "--setenv TMPDIR /tmp",
        "--setenv OPENBLAS_NUM_THREADS 2",
        "--setenv OMP_NUM_THREADS 2",
        "/venv/bin/python -u /sandbox/run.py",
    ):
        assert required in joined, f"Missing expected bwrap flag: {required}"

    with pytest.raises(PermissionError):
        bwrap.build_command("/sandbox/run.py", ro_binds={synthetic_bracket_bundle.private_dir: "/private"})

    docker = DockerAirGapBackend()
    dcmd = docker.build_command("/sandbox/run.py", ro_binds={synthetic_bracket_bundle.public_dir: "/public"})
    djoined = " ".join(dcmd)
    assert "--network none" in djoined and "--read-only" in djoined and "--cap-drop ALL" in djoined
    with pytest.raises(PermissionError):
        docker.build_command("/sandbox/run.py", ro_binds={synthetic_bracket_bundle.private_dir: "/private"})


def test_local_subprocess_strips_secrets_and_refuses_private(synthetic_bracket_bundle, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CAD_BENCH_API_KEY", "test-placeholder-not-a-secret")
    probe = tmp_path / "probe_env.py"
    probe.write_text("import os; print(os.environ.get('CAD_BENCH_API_KEY', 'STRIPPED'))\n", encoding="utf-8")
    backend = LocalSubprocessBackend()
    res = backend.run_python(probe, timeout_s=15)
    assert res.ok
    assert res.stdout.strip() == "STRIPPED"

    with pytest.raises(PermissionError):
        backend.run_python(probe, ro_binds={synthetic_bracket_bundle.private_dir: "/private"})


def test_gateway_blocks_delinquent_bailian(monkeypatch) -> None:
    monkeypatch.setenv("CAD_BENCH_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    with pytest.raises(ValueError, match="Bailian"):
        GatewayConfig.from_env()


def test_budget_ledger_and_one_way_vault(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "ledger.json", max_total_tokens=1000, max_rounds=2)
    ledger.transition(EpisodeState.GEN_RUN)
    ledger.record_turn(prompt_tokens=300, completion_tokens=200, elapsed_s=1.2)
    assert ledger.total_tokens() == 500
    assert json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))["state"] == "GEN_RUN"

    with pytest.raises(RuntimeError, match="Budget circuit breaker"):
        ledger.record_turn(prompt_tokens=400, completion_tokens=200, elapsed_s=1.5)

    rec = freeze_submission_to_vault(
        tmp_path / "eval_vault",
        episode_id="ep_001",
        task_id="S3_SYNTH_BRACKET",
        model_id="kimi-k3.1-pro",
        harness_id="H3",
        seed=0,
        solution_code="x = 1\n",
        trajectory_events=[{"round": 1, "v1_ok": True}],
    )
    assert rec.solution_path.exists()
    assert len(rec.solution_sha256) == 64
    assert (rec.vault_dir / "vault_meta.json").exists()
    assert (rec.vault_dir / "trajectory.jsonl").exists()


def test_api_tool_loop_runner_h0_h1_h3_and_path_jail(synthetic_bracket_bundle, tmp_path: Path) -> None:
    from cad_harness.layer3_runner import ApiToolLoopRunner, extract_python_code_from_text

    ctx = PromptContextBuilder(include_cheatsheet=True).build(synthetic_bracket_bundle.public_dir)
    gw = GatewayConfig(base_url="https://open.bohrium.com/openapi/v1", model_id="kimi-k3.1-pro")

    # 1. H0_one_shot extracts fenced Python code & records reasoning tokens
    def mock_h0(gateway, payload):
        assert "tools" not in payload
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Here is the code:\n```python\nfrom dataclasses import dataclass\n@dataclass\nclass Params: pass\ndef build(params=Params()): return None\n```\n",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 80,
                "completion_tokens_details": {"reasoning_tokens": 35},
            },
        }

    h0 = ApiToolLoopRunner(gw, mode="H0_one_shot", transport_fn=mock_h0)
    rec0 = h0.run_episode(
        ctx,
        public_dir=synthetic_bracket_bundle.public_dir,
        vault_root=tmp_path / "vault",
        episode_id="ep_h0",
        seed=0,
    )
    meta0 = json.loads((rec0.vault_dir / "vault_meta.json").read_text(encoding="utf-8"))
    assert "def build" in rec0.solution_path.read_text(encoding="utf-8")
    assert meta0["usage_summary"]["termination"] == "submitted"
    assert meta0["usage_summary"]["reasoning_tokens"] == 35
    assert meta0["usage_summary"]["verify_calls"] == 0

    # 2. H3_cad_harness tool loop: blocks ../private traversal, calls verify_submission, submits final
    turns = iter(
        [
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_public_file",
                                        "arguments": json.dumps({"relpath": "../private/contract.json"}),
                                    },
                                },
                                {
                                    "id": "tc_2",
                                    "type": "function",
                                    "function": {
                                        "name": "write_solution",
                                        "arguments": json.dumps({"code": "class Params: pass\ndef build(p=Params()): return 1\n"}),
                                    },
                                },
                                {
                                    "id": "tc_3",
                                    "type": "function",
                                    "function": {"name": "verify_submission", "arguments": "{}"},
                                },
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 90},
            },
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc_4",
                                    "type": "function",
                                    "function": {"name": "submit_final", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 260, "completion_tokens": 20},
            },
        ]
    )
    captured_payloads: list[dict] = []

    def mock_h3(gateway, payload):
        captured_payloads.append(payload)
        return next(turns)

    verify_seen: list[Path] = []

    def fake_verify(sol_path: Path) -> dict:
        verify_seen.append(sol_path)
        return {"v1_ok": True, "v2_ok": True, "v3_ok": True}

    h3 = ApiToolLoopRunner(gw, mode="H3_cad_harness", max_rounds=4, transport_fn=mock_h3)
    rec3 = h3.run_episode(
        ctx,
        public_dir=synthetic_bracket_bundle.public_dir,
        vault_root=tmp_path / "vault",
        episode_id="ep_h3",
        seed=1,
        verify_fn=fake_verify,
    )
    meta3 = json.loads((rec3.vault_dir / "vault_meta.json").read_text(encoding="utf-8"))
    assert len(verify_seen) == 1
    assert meta3["usage_summary"]["verify_calls"] == 1
    assert meta3["usage_summary"]["rounds_used"] == 2
    assert meta3["usage_summary"]["termination"] == "submitted"
    # Verify private traversal attempt was cleanly rejected in the tool response sent back to turn 2
    tool_msgs = [m for m in captured_payloads[1]["messages"] if m.get("role") == "tool"]
    assert "rejected" in tool_msgs[0]["content"].lower()
    assert "contract.json" not in rec3.solution_path.read_text(encoding="utf-8")
    assert extract_python_code_from_text("```python\ndef build(): pass\n```").startswith("def build")


def test_patch_and_verify_solution_and_rollback_guard(synthetic_bracket_bundle, tmp_path: Path):
    from cad_harness.layer3_runner import ApiToolLoopRunner

    base_asset = synthetic_bracket_bundle.public_dir / "assets" / "baseline_nominal.py"
    base_asset.parent.mkdir(parents=True, exist_ok=True)
    base_asset.write_text("class Params:\n    pass\n\ndef build(p=Params()):\n    return 1\n", encoding="utf-8")
    ctx = PromptContextBuilder(include_cheatsheet=True).build(synthetic_bracket_bundle.public_dir)
    gw = GatewayConfig(base_url="https://mock.local/v1", model_id="mock-model")

    # Turn 1: surgical patch from baseline_nominal.py -> passes verify
    # Turn 2: bad edit fails verify -> hits max_rounds=2 -> MUST roll back to last verified code!
    turns = iter(
        [
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "p1",
                                    "type": "function",
                                    "function": {
                                        "name": "patch_and_verify_solution",
                                        "arguments": json.dumps({
                                            "old_text": "return 1",
                                            "new_text": "return 2",
                                            "init_from_public_relpath": "assets/baseline_nominal.py",
                                        }),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30},
            },
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "p2",
                                    "type": "function",
                                    "function": {
                                        "name": "patch_and_verify_solution",
                                        "arguments": json.dumps({
                                            "old_text": "return 2",
                                            "new_text": "raise RuntimeError('debug')",
                                        }),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            },
        ]
    )

    def fake_verify(sol_path: Path) -> dict:
        txt = sol_path.read_text(encoding="utf-8")
        ok = "raise RuntimeError" not in txt
        return {"v1_ok": True, "v2_ok": ok, "v3_ok": ok}

    runner = ApiToolLoopRunner(gw, mode="H3_cad_harness", max_rounds=2, transport_fn=lambda g, p: next(turns))
    rec = runner.run_episode(
        ctx,
        public_dir=synthetic_bracket_bundle.public_dir,
        vault_root=tmp_path / "vault_patch",
        episode_id="ep_patch_rb",
        seed=0,
        verify_fn=fake_verify,
    )
    meta = json.loads((rec.vault_dir / "vault_meta.json").read_text(encoding="utf-8"))
    assert meta["usage_summary"]["rolled_back_to_last_verified"] is True
    final_src = rec.solution_path.read_text(encoding="utf-8")
    assert "return 2" in final_src
    assert "raise RuntimeError" not in final_src
