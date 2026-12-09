"""CLI entrypoint for `funcad-sandbox` / `python -m funcad_sandbox`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .orchestrator import (
    init_environment,
    run_leakage_audit,
    run_workflow,
    score_batch,
    verify_release,
)


def _read_task_arg(raw: str) -> str:
    if raw.startswith("@"):
        return Path(raw[1:]).read_text(encoding="utf-8")
    p = Path(raw)
    if p.is_file():
        return p.read_text(encoding="utf-8")
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="funcad-sandbox", description="FunCAD Dual-Sandbox Isolation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Initialize vaults, Docker internal networks, and RELEASE.lock.json")
    p_init.add_argument("--config", type=Path, default=None)
    p_init.add_argument("--baseline-ref", default="2c33c2a")

    # run
    p_run = sub.add_parser("run", help="Run isolated Gen -> Handoff -> Eval -> Sanitizer workflow")
    p_run.add_argument("--config", type=Path, default=None)
    p_run.add_argument("--run-id", required=True)
    p_run.add_argument("--task", required=True, help="Task string, file path, or @path")
    p_run.add_argument("--title", default=None)
    p_run.add_argument("--attachment", action="append", default=[])
    p_run.add_argument("--difficulty", default="auto", choices=("auto", "simple", "medium", "hard"))
    p_run.add_argument("--max-tests-override", type=int, default=None)
    mode_grp = p_run.add_mutually_exclusive_group()
    mode_grp.add_argument("--oneshot", action="store_true", help="Single revision (max-revisions=1)")
    mode_grp.add_argument("--closed-loop", action="store_true", help="Iterative closed-loop repair")
    p_run.add_argument("--max-revisions", type=int, default=None)
    p_run.add_argument("--no-draft-sim", action="store_true")
    p_run.add_argument("--gen-provider", default="deterministic")
    p_run.add_argument("--gen-model", default=None)
    p_run.add_argument("--gen-reasoning", default="medium")
    p_run.add_argument("--reviewer-provider", default="deterministic")
    p_run.add_argument("--reviewer-model", default=None)
    p_run.add_argument("--reviewer-reasoning", default="medium")
    p_run.add_argument("--deterministic-fixture", default="oneshot_pass_block")

    # score
    p_score = sub.add_parser("score", help="Run offline --network=none batch funcad_scoring inside Docker")
    p_score.add_argument("input", type=Path)
    p_score.add_argument("--output", "-o", type=Path, required=True)
    p_score.add_argument("--baseline", type=Path, default=None)
    p_score.add_argument("--verifier-checkout", type=Path, default=None)
    p_score.add_argument("--config", type=Path, default=None)

    # audit-leakage
    p_audit = sub.add_parser("audit-leakage", help="Run live red-team isolation probes")
    p_audit.add_argument("--config", type=Path, default=None)
    p_audit.add_argument("--backend", choices=("all", "docker", "remote-bwrap"), default="all")

    # verify-release
    p_ver = sub.add_parser("verify-release", help="Verify zero diff against upstream ME-Harness RELEASE.lock.json")
    p_ver.add_argument("--config", type=Path, default=None)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "init":
        res = init_environment(cfg, baseline_ref=args.baseline_ref)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "run":
        if args.oneshot:
            max_rev = 1
        elif args.max_revisions is not None:
            max_rev = int(args.max_revisions)
        elif args.closed_loop:
            max_rev = 3
        else:
            max_rev = 1
        res = run_workflow(
            cfg,
            run_id=args.run_id,
            task_text=_read_task_arg(args.task),
            title=args.title,
            attachments=args.attachment,
            task_difficulty=args.difficulty,
            max_tests_override=args.max_tests_override,
            max_revisions=max_rev,
            no_draft_sim=args.no_draft_sim,
            gen_provider=args.gen_provider,
            gen_model=args.gen_model,
            gen_reasoning=args.gen_reasoning,
            reviewer_provider=args.reviewer_provider,
            reviewer_model=args.reviewer_model,
            reviewer_reasoning=args.reviewer_reasoning,
            deterministic_fixture=args.deterministic_fixture,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "score":
        res = score_batch(
            cfg,
            input_dir=args.input,
            output_dir=args.output,
            baseline=args.baseline,
            verifier_checkout=args.verifier_checkout,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "audit-leakage":
        res = run_leakage_audit(cfg, backend=args.backend)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("passed") else 1

    if args.command == "verify-release":
        res = verify_release(cfg)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("passed") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
