"""Stage 0 CLI for VehicleCAD-Bench 6-Layer CAD-Harness.

Subcommands:
  - `build-stage0-bundles`: Maps `manifest_24.json` into curated registry + materialized Layer 1 Task Bundles
  - `security-ci`: Runs the 5 deterministic security & anti-cheat CI probes against a Task Bundle
  - `eval-candidate`: Runs full two-stage (Stage 5A Sandbox Export -> Stage 5B Read-Only STEP Judge) pipeline
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .cad_ops_policy import REPO_ROOT
from .layer1_bundle import Scenario, load_task_bundle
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


def cmd_eval_candidate(solution_py: Path, bundle_dir: Path, out_dir: Path, samples: int) -> None:
    bundle = load_task_bundle(bundle_dir)
    m5a = export_candidate_stage5a(solution_py, bundle, out_dir / "stage5a")
    card = judge_stage5b_readonly(m5a, bundle, n_samples=samples, scorecard_out=out_dir / "scorecard.json")
    print(
        json.dumps(
            {
                "task_id": card.task_id,
                "track": card.track,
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


def main() -> None:
    ap = argparse.ArgumentParser(description="VehicleCAD-Bench CAD-Harness Stage 0 CLI")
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

    args = ap.parse_args()
    if args.cmd == "build-stage0-bundles":
        cmd_build_stage0_bundles(args.out_dir)
    elif args.cmd == "security-ci":
        cmd_security_ci(args.bundle_dir)
    elif args.cmd == "eval-candidate":
        cmd_eval_candidate(args.solution_py, args.bundle_dir, args.out_dir, args.samples)


if __name__ == "__main__":
    main()
