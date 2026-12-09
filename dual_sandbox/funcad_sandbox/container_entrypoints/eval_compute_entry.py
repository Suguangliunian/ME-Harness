"""Offline Evaluation Compute entrypoint (runs inside --network=none Docker as uid 20002).

Supports two modes:
  1. --mode eval : Runs FunCAD SlimWorkflow / template_workflow + PyChrono + 10Hz B-Rep
                   audit + publication_valid() + funcad_scoring.reporting.generate()
                   completely offline. Intercepts sandbox_binding.bind_worker in-memory
                   so Author is hard-forbidden and Reviewer is dispatched via host IPC
                   to an ephemeral uid 20003 container.
  2. --mode score: Runs offline batch funcad_scoring.reporting.generate() with optional
                   --verifier-checkout taking strict sys.path precedence over /opt/funcad-release.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _configure_import_paths(release_root: Path, verifier_checkout: Path | None = None) -> None:
    """Append /opt/funcad-release (NEVER insert(0)) so --verifier-checkout always wins."""
    existing_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    new_pp: list[str] = []

    if verifier_checkout is not None:
        vc = str(verifier_checkout.resolve())
        if vc in sys.path:
            sys.path.remove(vc)
        sys.path.insert(0, vc)
        new_pp.append(vc)

    for p in existing_pp:
        if p not in new_pp:
            new_pp.append(p)

    rr = str(release_root.resolve())
    if rr not in sys.path:
        sys.path.append(rr)
    if rr not in new_pp:
        new_pp.append(rr)

    os.environ["PYTHONPATH"] = os.pathsep.join(new_pp)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class _ForbiddenAuthorProxy:
    session_id = None

    def run_turn(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(
            "Security violation: Author turn is strictly forbidden inside eval_compute (--network=none)"
        )


class _IpcReviewerProxy:
    """Proxies SlimWorkflow reviewer.run_turn calls over /eval_ipc to host-managed ephemeral eval_reviewer."""

    def __init__(self, *, ipc_dir: Path, project_dir: Path, timeout_s: int = 1200):
        self.ipc_dir = ipc_dir
        self.project_dir = project_dir.resolve()
        self.timeout_s = int(timeout_s)
        self.session_id = None
        self._seq = 0

    def run_turn(
        self,
        workspace: Path | str,
        prompt: str,
        output_dir: Path | str,
        timeout_seconds: float | int = 1200,
        fresh: bool = True,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        bdir = Path(workspace).resolve()
        tdir = Path(output_dir).resolve()
        if bdir.name != "reviewer_binding":
            raise RuntimeError(f"Unexpected reviewer workspace directory: {bdir}")
        if not bdir.is_relative_to(self.project_dir):
            raise RuntimeError(f"Reviewer binding dir escapes project: {bdir}")

        bdir.mkdir(parents=True, exist_ok=True)
        tdir.mkdir(parents=True, exist_ok=True)

        binding_rel = bdir.relative_to(self.project_dir).as_posix()
        turn_rel = tdir.relative_to(self.project_dir).as_posix() if tdir.is_relative_to(self.project_dir) else ""

        self._seq += 1
        seq = self._seq
        req_path = self.ipc_dir / f"reviewer_req_{seq:03d}.json"
        resp_path = self.ipc_dir / f"reviewer_resp_{seq:03d}.json"

        eff_timeout = min(int(timeout_seconds or self.timeout_s), self.timeout_s)
        req_payload = {
            "schema_version": "dual_sandbox_reviewer_req_v1",
            "seq": seq,
            "binding_rel": binding_rel,
            "turn_rel": turn_rel,
            "binding_abs": str(bdir),
            "prompt": prompt,
            "timeout_s": eff_timeout,
            "fresh": bool(fresh),
        }
        _atomic_write_json(req_path, req_payload)

        deadline = time.monotonic() + eff_timeout + 60
        while time.monotonic() < deadline:
            if resp_path.is_file():
                try:
                    data = json.loads(resp_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except (OSError, json.JSONDecodeError):
                    pass
            time.sleep(0.1)

        return {
            "status": "timeout",
            "summary": f"Host reviewer IPC timed out after {eff_timeout}s (seq={seq})",
            "issues": ["reviewer_ipc_timeout"],
            "evidence_paths": [],
        }


def _install_worker_interceptor(ipc_dir: Path, project_dir: Path, reviewer_timeout_s: int) -> None:
    """In-memory factory patch of sandbox_binding.bind_worker (zero disk modification)."""
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness import sandbox_binding

    reviewer_proxy = _IpcReviewerProxy(
        ipc_dir=ipc_dir,
        project_dir=project_dir,
        timeout_s=reviewer_timeout_s,
    )
    author_proxy = _ForbiddenAuthorProxy()

    def _patched_bind_worker(worker, workspace, project, role, author_visual_policy=None, *, context_window=None):
        if role == "author":
            return author_proxy
        if role == "reviewer":
            return reviewer_proxy
        raise ValueError(f"Unsupported role in eval_compute: {role!r}")

    sandbox_binding.bind_worker = _patched_bind_worker  # type: ignore[assignment]


def _run_eval_mode(args: argparse.Namespace) -> int:
    workspace = args.workspace.resolve()
    project_id = args.project_id
    revision = int(args.revision)
    project_dir = workspace / ".runtime_runs" / "projects" / project_id

    _install_worker_interceptor(args.ipc_dir, project_dir, args.reviewer_timeout_s)

    from simulation_ready_cad_workflow.validation_pipeline.mechanism.io import write_json_atomic
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness import cli
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness.workflow import SlimWorkflow
    from funcad_scoring.reporting import generate as generate_score_report

    task_text = args.task_file.read_text(encoding="utf-8")
    policy = json.loads(args.policy_file.read_text(encoding="utf-8"))
    scene_path = args.handoff_dir.resolve() / "scene.json"
    if not scene_path.is_file():
        raise FileNotFoundError(f"Handoff scene.json missing: {scene_path}")

    chrono_python = str(args.chrono_python)

    if revision == 1 and not project_dir.exists():
        eval_result = cli.start(
            workspace,
            project_id,
            task_text,
            title=policy.get("title") or project_id,
            scene_path=scene_path,
            construction=False,
            mode="free",
            task_difficulty=policy.get("difficulty") or "auto",
            max_tests_override=policy.get("max_tests_override"),
            chrono_python=chrono_python,
            worker_provider="codex",
            reviewer_provider="codex",
        )
    else:
        if not project_dir.is_dir():
            raise FileNotFoundError(f"Existing project missing for revision {revision}: {project_dir}")
        rev_tag = f"r{revision:02d}"
        design_dir = project_dir / "runs" / rev_tag / "design"
        design_dir.mkdir(parents=True, exist_ok=True)
        cli.copy_delivery(
            scene_path,
            design_dir,
            model_only=True,
            preserve_source_layout=True,
        )
        wf_path = project_dir / "workflow.json"
        state = json.loads(wf_path.read_text(encoding="utf-8"))
        state["revision"] = revision
        state["phase"] = "template_review"
        state["stop_reason"] = ""
        state["active_turn"] = {}
        state["complete_instance_pass"] = False
        write_json_atomic(wf_path, state)

        flow = SlimWorkflow(
            workspace,
            project_dir,
            worker_provider="codex",
            chrono_python=chrono_python,
        )
        eval_result = flow.run(one_revision=True)

    # Always generate offline funcad_scoring report inside --network=none container
    args.report_dir.mkdir(parents=True, exist_ok=True)
    batch = generate_score_report(project_dir, args.report_dir)
    scorecard_path = args.report_dir / "scorecard.json"
    scorecard = json.loads(scorecard_path.read_text(encoding="utf-8")) if scorecard_path.is_file() else {}

    summary = {
        "schema_version": "dual_sandbox_eval_summary_v1",
        "project_id": project_id,
        "revision": revision,
        "eval_status": eval_result.get("status") if isinstance(eval_result, dict) else None,
        "latest_score": scorecard.get("latest", {}).get("score"),
        "best_verified_score": scorecard.get("best_verified_score"),
        "publication_valid": bool(scorecard.get("latest", {}).get("publication_valid")),
        "task_difficulty": scorecard.get("task_difficulty"),
        "trial_count_range": scorecard.get("trial_count_range"),
        "input_warnings": scorecard.get("input_warnings", []),
        "batch_project_count": batch.get("project_count"),
    }
    if args.result_out:
        _atomic_write_json(args.result_out, summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _run_score_mode(args: argparse.Namespace) -> int:
    from funcad_scoring.reporting import generate as generate_score_report

    args.report_dir.mkdir(parents=True, exist_ok=True)
    batch = generate_score_report(
        args.score_input,
        args.report_dir,
        baseline_path=args.baseline,
    )
    summary = {
        "schema_version": "dual_sandbox_score_summary_v1",
        "project_count": batch.get("project_count"),
        "rubric": batch.get("rubric"),
        "scoreboard": str((args.report_dir / "batch_scoreboard.json").resolve()),
    }
    if args.result_out:
        _atomic_write_json(args.result_out, summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FunCAD offline evaluation compute entrypoint")
    parser.add_argument("--mode", choices=("eval", "score"), default="eval")
    parser.add_argument("--release-root", type=Path, default=Path("/opt/funcad-release"))
    parser.add_argument("--verifier-checkout", type=Path, default=None)
    parser.add_argument("--workspace", type=Path, default=Path("/eval_workspace"))
    parser.add_argument("--project-id", default="")
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--handoff-dir", type=Path, default=Path("/handoff"))
    parser.add_argument("--task-file", type=Path, default=Path("/handoff_meta/task.md"))
    parser.add_argument("--policy-file", type=Path, default=Path("/handoff_meta/policy.json"))
    parser.add_argument("--ipc-dir", type=Path, default=Path("/eval_ipc"))
    parser.add_argument("--report-dir", type=Path, default=Path("/eval_reports"))
    parser.add_argument("--score-input", type=Path, default=Path("/score_input"))
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument(
        "--chrono-python",
        type=Path,
        default=Path("/personal_fast_storage/funcad-runtime/mamba/envs/funcad-chrono/bin/python"),
    )
    parser.add_argument("--reviewer-timeout-s", type=int, default=1200)
    parser.add_argument("--result-out", type=Path, default=None)
    args = parser.parse_args(argv)

    _configure_import_paths(args.release_root, args.verifier_checkout)

    if args.mode == "score":
        return _run_score_mode(args)
    return _run_eval_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
