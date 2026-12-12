"""Unified CLI for VehicleCAD-Bench 6-Layer CAD-Harness & Dual-Sandbox Engine.

Subcommands:
  - `build-stage0-bundles`: Maps `manifest_24.json` into curated registry + materialized Layer 1 Task Bundles
  - `security-ci`         : Runs the 5 deterministic security & anti-cheat CI probes against a Task Bundle
  - `eval-candidate`      : Runs Stage 5A Sandbox Export -> Stage 5B Read-Only STEP Judge (supports `--dual-sandbox-config`)
  - `run-dual-sandbox`    : Runs full 6-layer V5 Dual-Sandbox pipeline (Pro6000 bwrap Gen -> Handoff -> A100 Docker Eval)
  - `dual-sandbox-audit`  : Runs live red-team isolation probes on Pro6000 bwrap (Gen) + A100 Docker (Eval) + V5 CI
  - `run-funcad-legacy`   : Delegates a FunCAD PyChrono workflow onto the same dual-sandbox config
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .cad_ops_policy import REPO_ROOT
from .dual_sandbox_engine import DualSandboxV5Engine
from .layer1_bundle import Scenario, load_task_bundle
from .layer3_runner import ApiToolLoopRunner, GatewayConfig
from .layer5a_exporter import export_candidate_stage5a
from .layer5b_judge import judge_stage5b_readonly
from .layer6_report import run_security_ci_probes
from .manifest_adapter import (
    EXISTING_GOLDEN_PROTOTYPES,
    build_manifest_24_registry,
    materialize_manifest_part_bundle,
)

DEFAULT_STAGE0_DIR = REPO_ROOT / "work" / "cad_harness_stage0"


def cmd_build_stage0_bundles(out_dir: Path) -> None:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    registry = build_manifest_24_registry()
    reg_path = out_dir / "manifest_24_registry.json"
    reg_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    bundles_dir = out_dir / "bundles"
    materialized: list[dict[str, str]] = []
    for part_key in sorted(EXISTING_GOLDEN_PROTOTYPES.keys()):
        if not EXISTING_GOLDEN_PROTOTYPES[part_key].exists():
            continue
        bdir = bundles_dir / f"S3_{part_key}"
        bundle = materialize_manifest_part_bundle(part_key, bdir, scenario=Scenario.S3_PARAMETRIC_ECO)
        materialized.append({
            "task_id": bundle.public_spec.task_id,
            "track": bundle.public_spec.track,
            "cad_ops_profile": bundle.public_spec.cad_ops_profile,
            "bundle_dir": str(bdir.relative_to(REPO_ROOT).as_posix()),
            "judge_spec_sha256": bundle.judge_spec_sha256[:16],
        })

    print(json.dumps({"registry": str(reg_path), "summary": registry["summary"], "bundles": materialized}, indent=2, ensure_ascii=False))


def cmd_security_ci(bundle_dir: Path) -> None:
    bundle = load_task_bundle(bundle_dir)
    report = run_security_ci_probes(bundle)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["all_intercepted"] else 1)


def cmd_eval_candidate(
    solution_py: Path,
    bundle_dir: Path,
    out_dir: Path,
    samples: int,
    dual_sandbox_config: Path | None = None,
) -> None:
    bundle = load_task_bundle(bundle_dir)
    sandbox = None
    if dual_sandbox_config is not None:
        engine = DualSandboxV5Engine.from_config(dual_sandbox_config)
        sandbox = engine.eval_sandbox
    m5a = export_candidate_stage5a(solution_py, bundle, out_dir / "stage5a", sandbox=sandbox)
    card = judge_stage5b_readonly(m5a, bundle, n_samples=samples, scorecard_out=out_dir / "scorecard.json")
    print(
        json.dumps(
            {
                "task_id": card.task_id,
                "track": card.track,
                "isolation_level": m5a.isolation_level,
                "strict_pass": card.strict_pass,
                "continuous_official": card.continuous_official,
                "failure_category": card.failure_category,
                "failure_reasons": list(card.failure_reasons)[:8],
                "elapsed_s": card.elapsed_s,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def cmd_run_dual_sandbox(args: argparse.Namespace) -> None:
    engine = DualSandboxV5Engine.from_config(args.config, vaults_root=args.vault_dir)
    bundle = load_task_bundle(args.bundle)
    if args.solution is not None:
        res = engine.eval_solution_file(
            args.solution,
            bundle,
            episode_id=args.episode_id,
            model_id=args.model or "external-submission",
            seed=args.seed,
            run_gen_verify=bool(args.gen_verify),
            n_samples=args.samples,
        )
    else:
        gw = GatewayConfig.from_env(model_id=args.model or "kimi-k3.1-pro")
        runner = ApiToolLoopRunner(
            gw,
            mode=args.mode,
            max_rounds=args.max_rounds,
        )
        res = engine.run_episode(
            bundle,
            runner=runner,
            episode_id=args.episode_id,
            seed=args.seed,
            run_verify_in_gen=(args.mode == "H3_cad_harness"),
            n_samples=args.samples,
        )
    print(json.dumps(asdict(res), indent=2, ensure_ascii=False))


def cmd_dual_sandbox_audit(args: argparse.Namespace) -> None:
    engine = DualSandboxV5Engine.from_config(args.config)
    bundle = load_task_bundle(args.bundle) if args.bundle is not None else None
    rep = engine.run_redteam_audit(
        bundle=bundle,
        audit_gen=args.side in ("all", "gen"),
        audit_eval=args.side in ("all", "eval"),
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(0 if rep.get("passed") else 1)


def cmd_run_funcad_legacy(args: argparse.Namespace) -> None:
    engine = DualSandboxV5Engine.from_config(args.config)
    task_text = Path(args.task).read_text(encoding="utf-8") if Path(args.task).is_file() else args.task
    res = engine.run_legacy_funcad_workflow(
        run_id=args.run_id,
        task_text=task_text,
        task_difficulty=args.difficulty,
        max_revisions=args.max_revisions,
        no_draft_sim=bool(args.no_draft_sim),
        gen_provider=args.gen_provider,
        gen_model=args.gen_model,
        reviewer_provider=args.reviewer_provider,
        reviewer_model=args.reviewer_model,
        deterministic_fixture=args.deterministic_fixture,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="VehicleCAD-Bench Unified 6-Layer Dual-Sandbox CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("build-stage0-bundles")
    p1.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE0_DIR)

    p2 = sub.add_parser("security-ci")
    p2.add_argument("bundle_dir", type=Path)

    p3 = sub.add_parser("eval-candidate")
    p3.add_argument("solution_py", type=Path)
    p3.add_argument("bundle_dir", type=Path)
    p3.add_argument("--out-dir", type=Path, required=True)
    p3.add_argument("--samples", type=int, default=8000)
    p3.add_argument("--dual-sandbox-config", type=Path, default=None)

    p4 = sub.add_parser("run-dual-sandbox", help="Run V5 6-layer pipeline on Pro6000 bwrap Gen + A100 Docker Eval")
    p4.add_argument("--config", type=Path, default=None, help="Path to sandbox.pro6000_a100.toml")
    p4.add_argument("--bundle", type=Path, required=True, help="Layer 1 TaskBundle directory")
    p4.add_argument("--episode-id", required=True)
    p4.add_argument("--solution", type=Path, default=None, help="Optional existing solution.py (skips LLM loop)")
    p4.add_argument("--gen-verify", action="store_true", help="Run Layer 4 Verify on Gen sandbox before Handoff")
    p4.add_argument("--mode", choices=("H0_one_shot", "H1_generic_react", "H3_cad_harness"), default="H3_cad_harness")
    p4.add_argument("--model", default=None)
    p4.add_argument("--max-rounds", type=int, default=6)
    p4.add_argument("--seed", type=int, default=0)
    p4.add_argument("--samples", type=int, default=8000)
    p4.add_argument("--vault-dir", type=Path, default=None)

    p5 = sub.add_parser("dual-sandbox-audit", help="Live red-team isolation probe on Pro6000 bwrap & A100 Docker")
    p5.add_argument("--config", type=Path, default=None)
    p5.add_argument("--bundle", type=Path, default=None)
    p5.add_argument("--side", choices=("all", "gen", "eval"), default="all")

    p6 = sub.add_parser("run-funcad-legacy", help="Run legacy FunCAD PyChrono workflow via shared dual-sandbox config")
    p6.add_argument("--config", type=Path, default=None)
    p6.add_argument("--run-id", required=True)
    p6.add_argument("--task", required=True)
    p6.add_argument("--difficulty", default="auto", choices=("auto", "simple", "medium", "hard"))
    p6.add_argument("--max-revisions", type=int, default=1)
    p6.add_argument("--no-draft-sim", action="store_true")
    p6.add_argument("--gen-provider", default="deterministic")
    p6.add_argument("--gen-model", default=None)
    p6.add_argument("--reviewer-provider", default="deterministic")
    p6.add_argument("--reviewer-model", default=None)
    p6.add_argument("--deterministic-fixture", default="oneshot_pass_block")

    args = ap.parse_args()
    if args.cmd == "build-stage0-bundles":
        cmd_build_stage0_bundles(args.out_dir)
    elif args.cmd == "security-ci":
        cmd_security_ci(args.bundle_dir)
    elif args.cmd == "eval-candidate":
        cmd_eval_candidate(args.solution_py, args.bundle_dir, args.out_dir, args.samples, args.dual_sandbox_config)
    elif args.cmd == "run-dual-sandbox":
        cmd_run_dual_sandbox(args)
    elif args.cmd == "dual-sandbox-audit":
        cmd_dual_sandbox_audit(args)
    elif args.cmd == "run-funcad-legacy":
        cmd_run_funcad_legacy(args)


if __name__ == "__main__":
    main()
