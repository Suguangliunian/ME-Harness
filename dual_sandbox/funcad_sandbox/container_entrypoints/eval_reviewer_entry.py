"""Ephemeral Evaluation Reviewer entrypoint (runs as uid 20003 inside funcad-eval:v1).

Mounts:
  - /opt/funcad-release                  :ro  (with funcad_scoring masked by an empty :ro mount)
  - /eval_workspace/.runtime_runs/...    :ro  (project files read-only)
  - <project>/<binding_rel>              :rw  (ONLY reviewer_binding/ is writable!)
  - /reviewer_io                         :rw  (request.json in, response.json out)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

RELEASE_ROOT = Path("/opt/funcad-release")
if RELEASE_ROOT.is_dir() and str(RELEASE_ROOT) not in sys.path:
    sys.path.append(str(RELEASE_ROOT))


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _run_deterministic_reviewer(binding_dir: Path, request: dict[str, Any], io_dir: Path) -> dict[str, Any]:
    hook_path = io_dir / "reviewer_hook.py"
    if hook_path.is_file():
        spec = importlib.util.spec_from_file_location("funcad_reviewer_custom_hook", str(hook_path))
        if spec is None or spec.loader is None:
            raise RuntimeError("Failed to load custom reviewer hook")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.review(binding_dir=binding_dir, request=request)
        return res if isinstance(res, dict) else {"status": "ready", "summary": "custom reviewer hook", "issues": [], "evidence_paths": []}

    # Built-in deterministic reviewer for gravity_block native CAD/PyChrono fixtures
    binding_dir.mkdir(parents=True, exist_ok=True)
    binding_src = (
        "from benchmark_templates import cad_native\n"
        "from benchmark_templates.native import Signal\n"
        "\n"
        "PROTOCOL = {}\n"
        "\n"
        "def build_model(source_dir, step_s, protocol):\n"
        "    model = cad_native.build_native(source_dir)\n"
        "    model.signals['block.y_m'] = Signal(\n"
        "        model.objects['bodies']['block'],\n"
        "        'body_position',\n"
        "        axis=(0, 1, 0),\n"
        "    )\n"
        "    return model\n"
    )
    (binding_dir / "binding.py").write_text(binding_src, encoding="utf-8")
    (binding_dir / "parameter_sources.json").write_text("{}\n", encoding="utf-8")
    return {
        "status": "ready",
        "summary": "Deterministic dual-sandbox reviewer binding",
        "issues": [],
        "evidence_paths": [],
    }


def _run_llm_reviewer(
    provider: str,
    *,
    model: str | None,
    reasoning: str,
    binding_dir: Path,
    prompt: str,
    timeout_s: int,
    fresh: bool,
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
    )
    turn_dir = Path("/tmp/reviewer_turn")
    turn_dir.mkdir(parents=True, exist_ok=True)
    return worker.run_turn(binding_dir, prompt, turn_dir, timeout_s, fresh=fresh)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FunCAD ephemeral evaluation reviewer entrypoint")
    parser.add_argument("--io-dir", type=Path, default=Path("/reviewer_io"))
    parser.add_argument("--provider", default=os.environ.get("FUNCAD_PROVIDER", "deterministic"))
    parser.add_argument("--model", default=os.environ.get("FUNCAD_MODEL", ""))
    parser.add_argument("--reasoning", default=os.environ.get("FUNCAD_REASONING", "medium"))
    args = parser.parse_args(argv)

    req_path = args.io_dir / "request.json"
    resp_path = args.io_dir / "response.json"
    request = json.loads(req_path.read_text(encoding="utf-8"))

    binding_dir = Path(request["binding_abs"])
    if binding_dir.name != "reviewer_binding":
        raise RuntimeError(f"Refusing to write outside reviewer_binding: {binding_dir}")

    t0 = time.monotonic()
    if args.provider == "deterministic":
        res = _run_deterministic_reviewer(binding_dir, request, args.io_dir)
    else:
        res = _run_llm_reviewer(
            args.provider,
            model=args.model or None,
            reasoning=args.reasoning,
            binding_dir=binding_dir,
            prompt=request["prompt"],
            timeout_s=int(request.get("timeout_s") or 1200),
            fresh=bool(request.get("fresh", True)),
        )
    res.setdefault("elapsed_seconds", round(time.monotonic() - t0, 3))
    _atomic_write_json(resp_path, res)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
