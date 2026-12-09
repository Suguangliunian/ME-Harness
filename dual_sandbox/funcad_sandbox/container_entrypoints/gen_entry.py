"""Generation sandbox entrypoint (runs as uid 20001 inside Docker or bwrap+jail).

Reads ONLY:
  - /workspace/task/task.md
  - /workspace/task/policy.json
  - /workspace/task/feedback.json (optional, revision >= 2)
  - /workspace/task/input/        (optional attachments)
  - /opt/gen-sdk                  (stripped SDK, zero funcad_scoring)

Writes ONLY into /workspace/design (scene.json, STEP files, parts.json, task_template.py, etc.).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

GEN_SDK = Path("/opt/gen-sdk")
if GEN_SDK.is_dir() and str(GEN_SDK) not in sys.path:
    sys.path.append(str(GEN_SDK))


def _emit_gravity_block_design(design_dir: Path, trials: list[tuple[str, float]]) -> None:
    """Author a real build123d STEP geometry + scene.json + parts.json + task_template.py."""
    from build123d import Box, export_step

    design_dir.mkdir(parents=True, exist_ok=True)
    export_step(Box(10, 10, 10), str(design_dir / "block.step"))

    scene = {
        "schema_version": "slim_scene_v1",
        "units": "mm",
        "gravity_m_s2": [0, -9.81, 0],
        "bodies": [{"id": "block", "source": "block.step", "fixed": False}],
        "joints": [],
        "tests": [],
    }
    (design_dir / "scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")

    parts = {
        "body_sources": {"block": "block.step"},
        "parts": [{"name": "block", "body": "block", "quantity": 1}],
    }
    (design_dir / "parts.json").write_text(json.dumps(parts, indent=2) + "\n", encoding="utf-8")

    trial_names = tuple(name for name, _ in trials)
    template_src = (
        "from benchmark_templates.runtime import Check, Trial, Template\n"
        "PARAMETERS = ()\n"
        "def build(p):\n"
        f"    limits = {trials!r}\n"
        "    trials = tuple(\n"
        "        Trial(\n"
        "            name,\n"
        "            0.05,\n"
        "            (),\n"
        "            (\n"
        "                Check(\n"
        "                    'drop',\n"
        "                    (name,),\n"
        "                    f\"first(signal('block.y_m'))-last(signal('block.y_m')) >= {target}\",\n"
        "                    'vertical drop under gravity',\n"
        "                ),\n"
        "            ),\n"
        "        )\n"
        "        for name, target in limits\n"
        "    )\n"
        f"    return Template('gravity_block', {trial_names!r}, ('block.y_m',), trials)\n"
    )
    (design_dir / "task_template.py").write_text(template_src, encoding="utf-8")


def _verify_clean_feedback(feedback: dict[str, Any]) -> None:
    forbidden = {
        "score",
        "stage_points",
        "stage_gates",
        "best_verified",
        "best_verified_score",
        "rubric",
        "publication_valid",
        "binding_py",
        "parameter_sources",
        "scorecard",
        "funcad_scoring",
    }
    raw = json.dumps(feedback, ensure_ascii=False)
    for token in ("funcad_scoring", "scorecard.json", "binding.py", "reviewer_binding", "eval_vault"):
        if token in raw.lower():
            raise RuntimeError(f"Feedback leakage detected inside Gen sandbox: {token!r}")

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() in forbidden:
                    raise RuntimeError(f"Forbidden key {k!r} leaked into Gen feedback.json")
                _walk(v)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)

    _walk(feedback)


def _run_deterministic(
    fixture: str,
    *,
    task_dir: Path,
    design_dir: Path,
    revision: int,
    policy: dict[str, Any],
    feedback: dict[str, Any] | None,
) -> dict[str, Any]:
    if feedback is not None:
        _verify_clean_feedback(feedback)

    if fixture == "oneshot_pass_block":
        _emit_gravity_block_design(design_dir, [("first", 0.002), ("second", 0.004)])
        return {"status": "ready", "fixture": fixture, "revision": revision, "trials": 2}

    if fixture == "closedloop_repair_block":
        if revision == 1:
            _emit_gravity_block_design(design_dir, [("first", 0.002), ("second", 0.020)])
            return {"status": "ready", "fixture": fixture, "revision": revision, "repaired": False}
        # Revision >= 2: verify feedback informed the repair
        if feedback is None:
            raise RuntimeError("closedloop_repair_block expected sanitized feedback.json on revision >= 2")
        failed = feedback.get("failed_checks") or []
        saw_second = any(fc.get("trial_id") == "second" for fc in failed if isinstance(fc, dict))
        _emit_gravity_block_design(design_dir, [("first", 0.002), ("second", 0.004)])
        return {
            "status": "ready",
            "fixture": fixture,
            "revision": revision,
            "repaired": True,
            "saw_second_failure_in_feedback": saw_second,
        }

    if fixture == "simple_pass_block":
        _emit_gravity_block_design(design_dir, [("first", 0.002)])
        return {"status": "ready", "fixture": fixture, "revision": revision, "trials": 1}

    if fixture == "hard_pass_block":
        _emit_gravity_block_design(design_dir, [("first", 0.002), ("second", 0.004), ("third", 0.006)])
        return {"status": "ready", "fixture": fixture, "revision": revision, "trials": 3}

    if fixture == "difficulty_too_many_trials":
        _emit_gravity_block_design(design_dir, [("first", 0.002), ("second", 0.004)])
        return {"status": "ready", "fixture": fixture, "revision": revision, "trials": 2}

    if fixture == "difficulty_too_few_trials":
        _emit_gravity_block_design(design_dir, [("first", 0.002), ("second", 0.004)])
        return {"status": "ready", "fixture": fixture, "revision": revision, "trials": 2}

    if fixture == "custom_hook":
        hook_path = task_dir / "author_hook.py"
        if not hook_path.is_file():
            raise RuntimeError(f"Missing custom author hook: {hook_path}")
        spec = importlib.util.spec_from_file_location("funcad_gen_custom_hook", str(hook_path))
        if spec is None or spec.loader is None:
            raise RuntimeError("Failed to load custom author hook")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.generate(task_dir=task_dir, design_dir=design_dir, revision=revision, policy=policy, feedback=feedback)
        return res if isinstance(res, dict) else {"status": "ready", "fixture": fixture, "revision": revision}

    raise ValueError(f"Unknown deterministic Gen fixture: {fixture!r}")


def _build_llm_prompt(task_text: str, policy: dict[str, Any], feedback: dict[str, Any] | None, design_dir: Path) -> str:
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness.trial_difficulty import (
        author_trial_guidance,
    )

    trial_guidance = author_trial_guidance(policy)
    prompt = (
        f"Build the mechanism in {design_dir}. Use build123d / CadQuery and deliver detailed, valid STEP geometry.\n"
        f"Read /opt/gen-sdk/CAD_TOOLCHAIN.md and "
        f"/opt/gen-sdk/simulation_ready_cad_workflow/validation_pipeline/slim_harness/README.md.\n\n"
        f"TASK:\n{task_text.strip()}\n\n"
        f"EXPLICIT MODE: free. {trial_guidance}"
        "Decompose the task into task points and create task_template.py using the public "
        "benchmark_templates.runtime Template/Trial/Action/Check API. Declare PARAMETERS and build(p). "
        "Deliver model source, STEP files, scene.json, and source-bound parts.json in this design directory. "
        "Source scene tests may be empty: task_template.py owns the functional tests. "
        "Do NOT write binding.py, parameter_sources.json, result.json, or any evaluation/scoring files.\n"
    )
    if feedback is not None:
        prompt += (
            "\nPREVIOUS REVISION ENGINEERING FEEDBACK (repair the design and/or task_template.py to resolve these defects):\n"
            + json.dumps(feedback, ensure_ascii=False, indent=2)
            + "\n"
        )
    return prompt


def _run_llm_provider(
    provider: str,
    *,
    model: str | None,
    reasoning: str,
    task_text: str,
    policy: dict[str, Any],
    feedback: dict[str, Any] | None,
    design_dir: Path,
    timeout_s: int,
) -> dict[str, Any]:
    from simulation_ready_cad_workflow.validation_pipeline.cold_start.worker_factory import (
        create_worker,
        default_worker_model,
        normalize_worker_provider,
    )

    norm_prov = normalize_worker_provider(provider)
    eff_model = model or os.environ.get("FUNCAD_MODEL") or default_worker_model(norm_prov)
    worker = create_worker(
        provider=norm_prov,
        model=eff_model,
        reasoning_effort=reasoning,
        disabled_features=("multi_agent", "multi_agent_v2"),
    )
    prompt = _build_llm_prompt(task_text, policy, feedback, design_dir)
    turn_dir = Path("/tmp/gen_turn")
    turn_dir.mkdir(parents=True, exist_ok=True)
    return worker.run_turn(design_dir, prompt, turn_dir, timeout_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FunCAD isolated generation entrypoint")
    parser.add_argument("--task-dir", type=Path, default=Path("/workspace/task"))
    parser.add_argument("--design-dir", type=Path, default=Path("/workspace/design"))
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--provider", default=os.environ.get("FUNCAD_PROVIDER", "deterministic"))
    parser.add_argument("--model", default=os.environ.get("FUNCAD_MODEL", ""))
    parser.add_argument("--reasoning", default=os.environ.get("FUNCAD_REASONING", "medium"))
    parser.add_argument("--deterministic-fixture", default=os.environ.get("FUNCAD_DETERMINISTIC_FIXTURE", "oneshot_pass_block"))
    parser.add_argument("--timeout-s", type=int, default=3600)
    parser.add_argument("--no-draft-sim", action="store_true")
    args = parser.parse_args(argv)

    if args.no_draft_sim:
        os.environ.pop("SIMREADY_TEST_CHRONO_PYTHON", None)
        os.environ.pop("FUNCAD_CHRONO_PYTHON", None)

    task_text = (args.task_dir / "task.md").read_text(encoding="utf-8")
    policy = json.loads((args.task_dir / "policy.json").read_text(encoding="utf-8"))
    fb_path = args.task_dir / "feedback.json"
    feedback = json.loads(fb_path.read_text(encoding="utf-8")) if fb_path.is_file() else None

    if args.provider == "deterministic":
        res = _run_deterministic(
            args.deterministic_fixture,
            task_dir=args.task_dir,
            design_dir=args.design_dir,
            revision=args.revision,
            policy=policy,
            feedback=feedback,
        )
    else:
        res = _run_llm_provider(
            args.provider,
            model=args.model or None,
            reasoning=args.reasoning,
            task_text=task_text,
            policy=policy,
            feedback=feedback,
            design_dir=args.design_dir,
            timeout_s=args.timeout_s,
        )

    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("status") in ("ready", "ok", None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
