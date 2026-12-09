"""Host-side Evaluation Runner (A100 Hardened Docker Engine):
  - Verifies immutable handoff bundle SHA-256 manifest before launching Eval.
  - Runs offline `eval_compute` (uid 20002, --network=none, ZERO credentials).
  - Watches /eval_ipc for reviewer binding requests and launches an ephemeral
    `eval_reviewer` container (uid 20003) with:
      * Entire project mounted :ro, EXCEPT ONLY `reviewer_binding/` mounted :rw
      * /opt/funcad-release/funcad_scoring masked by an empty :ro directory
      * Pre/post SHA-256 anti-tamper digest verification on design/ and prepared.json
      * Strictly `eval/` credentials + AllowlistEgressProxy on `--internal` bridge
  - Also runs offline `--network=none` batch `score` mode with optional `--verifier-checkout`.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .egress_proxy import AllowlistEgressProxy
from .handoff import verify_handoff_bundle
from .providers import load_role_provider_env
from .runtime.docker_runtime import (
    MountSpec,
    chown_for_container,
    detect_userns_offset,
    ensure_internal_network,
    run_hardened_container,
)


class EvalRunnerError(RuntimeError):
    """Raised when the isolated Evaluation phase fails."""


def _tree_sha256(paths: list[Path]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for root in paths:
        if not root.exists():
            continue
        if root.is_file() and not root.is_symlink():
            digests[str(root)] = hashlib.sha256(root.read_bytes()).hexdigest()
        elif root.is_dir() and not root.is_symlink():
            for base, dirs, files in os.walk(root, followlinks=False):
                dirs.sort()
                bpath = Path(base)
                for f in sorted(files):
                    fp = bpath / f
                    if fp.is_symlink() or not fp.is_file():
                        continue
                    digests[str(fp)] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return digests


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _validate_binding_rel(project_dir: Path, binding_rel: str) -> Path:
    if not binding_rel or binding_rel.startswith("/") or "\\" in binding_rel:
        raise EvalRunnerError(f"Unsafe binding_rel from IPC: {binding_rel!r}")
    parts = Path(binding_rel).parts
    if any(p in ("", ".", "..") for p in parts):
        raise EvalRunnerError(f"Path traversal in binding_rel: {binding_rel!r}")
    if parts[-1] != "reviewer_binding":
        raise EvalRunnerError(f"IPC binding_rel must end with reviewer_binding: {binding_rel!r}")
    resolved = (project_dir / binding_rel).resolve()
    if not resolved.is_relative_to(project_dir.resolve()):
        raise EvalRunnerError(f"IPC binding_rel escapes project_dir: {resolved}")
    return resolved


def _run_ephemeral_reviewer(
    cfg: dict[str, Any],
    *,
    run_id: str,
    revision: int,
    project_dir: Path,
    empty_ro_dir: Path,
    rev_io_dir: Path,
    req: dict[str, Any],
    reviewer_provider: str,
    reviewer_model: str | None,
    reviewer_reasoning: str,
    reviewer_hook: Path | None,
    proxy: AllowlistEgressProxy | None,
    offset: int,
) -> dict[str, Any]:
    paths = cfg["paths"]
    rt = cfg["runtime"]
    uids = cfg["uids"]
    limits = cfg["limits"]

    compute_uid = int(uids["eval_compute"])
    reviewer_uid = int(uids["eval_reviewer"])
    ds_root = Path(paths["ds_root"]).resolve()
    entrypoints_dir = ds_root / "funcad_sandbox" / "container_entrypoints"

    binding_rel = str(req["binding_rel"])
    host_binding_dir = _validate_binding_rel(project_dir, binding_rel)
    host_binding_dir.mkdir(parents=True, exist_ok=True)

    # Anti-tamper snapshot of design/ and prepared.json before reviewer runs
    rev_dir = project_dir / "runs" / f"r{int(revision):02d}"
    protected_paths = [
        rev_dir / "design",
        host_binding_dir.parent / "prepared.json",
        project_dir / "task.md",
        project_dir / "mode.json",
        project_dir / "criteria.json",
    ]
    before_digest = _tree_sha256(protected_paths)

    if rev_io_dir.exists():
        shutil.rmtree(rev_io_dir)
    rev_io_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(rev_io_dir / "request.json", req)
    if reviewer_hook is not None:
        hp = Path(reviewer_hook)
        if hp.is_symlink() or not hp.is_file():
            raise EvalRunnerError(f"Invalid reviewer_hook: {hp}")
        shutil.copyfile(hp, rev_io_dir / "reviewer_hook.py")

    # Hand off ownership of ONLY reviewer_binding/ and rev_io_dir to uid 20003
    chown_for_container(host_binding_dir, reviewer_uid, reviewer_uid, userns_offset=offset)
    chown_for_container(rev_io_dir, reviewer_uid, reviewer_uid, userns_offset=offset)

    env = load_role_provider_env(
        credentials_dir=Path(paths["credentials_dir"]),
        role="eval",
        provider=reviewer_provider,
        model=reviewer_model,
    )
    env["FUNCAD_REASONING"] = reviewer_reasoning
    env["PYTHONPATH"] = "/opt/funcad-release"

    network_name = "none"
    if proxy is not None:
        network_name = rt["eval_net"]
        env["HTTP_PROXY"] = proxy.proxy_url
        env["HTTPS_PROXY"] = proxy.proxy_url
        env["http_proxy"] = proxy.proxy_url
        env["https_proxy"] = proxy.proxy_url
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"

    canonical_project = f"/eval_workspace/.runtime_runs/projects/{run_id}"
    canonical_binding = f"{canonical_project}/{binding_rel}"

    mounts: list[MountSpec] = [
        MountSpec(Path(paths["harness"]), "/opt/funcad-release", read_only=True),
        # Physically mask funcad_scoring/ inside eval_reviewer container
        MountSpec(empty_ro_dir, "/opt/funcad-release/funcad_scoring", read_only=True),
        MountSpec(Path(paths["cad_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad", read_only=True),
        MountSpec(entrypoints_dir, "/opt/entrypoints", read_only=True),
        # Entire project read-only, EXCEPT ONLY reviewer_binding/ writable!
        MountSpec(project_dir, canonical_project, read_only=True),
        MountSpec(host_binding_dir, canonical_binding, read_only=False),
        MountSpec(rev_io_dir, "/reviewer_io", read_only=False),
    ]
    if paths.get("node_env") and Path(paths["node_env"]).is_dir():
        mounts.append(
            MountSpec(Path(paths["node_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-node", read_only=True)
        )

    cad_py = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin/python"
    cmd = [
        cad_py,
        "/opt/entrypoints/eval_reviewer_entry.py",
        "--io-dir", "/reviewer_io",
        "--provider", reviewer_provider,
        "--reasoning", reviewer_reasoning,
    ]
    if reviewer_model:
        cmd.extend(["--model", reviewer_model])

    try:
        proc = run_hardened_container(
            image=rt["eval_image"],
            command=cmd,
            uid=reviewer_uid,
            gid=reviewer_uid,
            mounts=mounts,
            network=network_name,
            env=env,
            workdir=canonical_binding,
            cpus=float(limits["cpus"]),
            memory=str(limits["memory"]),
            pids_limit=int(limits["pids_limit"]),
            timeout_s=int(req.get("timeout_s") or limits["reviewer_timeout_s"]),
            role="eval-reviewer",
        )
    finally:
        # Always hand reviewer_binding/ back to eval_compute uid 20002
        chown_for_container(host_binding_dir, compute_uid, compute_uid, userns_offset=offset)

    after_digest = _tree_sha256(protected_paths)
    if after_digest != before_digest:
        return {
            "status": "tamper_detected",
            "summary": "Security violation: protected design/project files changed during reviewer turn",
            "issues": ["reviewer_tamper_detected"],
            "evidence_paths": [],
        }

    resp_path = rev_io_dir / "response.json"
    if proc.returncode == 0 and resp_path.is_file():
        return json.loads(resp_path.read_text(encoding="utf-8"))

    return {
        "status": "error",
        "summary": f"Ephemeral eval_reviewer failed (rc={proc.returncode}): {proc.stderr[-800:]}",
        "issues": [proc.stderr[-800:] or proc.stdout[-800:] or f"rc={proc.returncode}"],
        "evidence_paths": [],
    }


def run_eval_revision(
    cfg: dict[str, Any],
    *,
    run_id: str,
    revision: int,
    handoff_dir: Path | str,
    task_file: Path | str,
    policy_file: Path | str,
    reviewer_provider: str = "deterministic",
    reviewer_model: str | None = None,
    reviewer_reasoning: str = "medium",
    reviewer_hook: Path | None = None,
) -> dict[str, Any]:
    """Verify handoff bundle and execute offline eval_compute + ephemeral eval_reviewer."""
    hdir = Path(handoff_dir).resolve()
    verify_handoff_bundle(hdir)

    paths = cfg["paths"]
    rt = cfg["runtime"]
    uids = cfg["uids"]
    limits = cfg["limits"]
    egress_cfg = cfg["egress"]

    vaults = Path(paths["vaults"]).resolve()
    ds_root = Path(paths["ds_root"]).resolve()
    entrypoints_dir = ds_root / "funcad_sandbox" / "container_entrypoints"
    compute_uid = int(uids["eval_compute"])
    offset = detect_userns_offset(int(rt.get("docker_userns_offset", -1)))
    rev_tag = f"r{int(revision):02d}"

    eval_workspace = vaults / "eval_vault" / "workspace"
    eval_workspace.mkdir(parents=True, exist_ok=True)
    project_dir = eval_workspace / ".runtime_runs" / "projects" / run_id

    ipc_dir = vaults / "eval_vault" / "_ipc" / run_id / rev_tag
    if ipc_dir.exists():
        shutil.rmtree(ipc_dir)
    ipc_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = vaults / "eval_vault" / "_meta" / run_id / rev_tag
    if meta_dir.exists():
        shutil.rmtree(meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(task_file), meta_dir / "task.md")
    shutil.copyfile(Path(policy_file), meta_dir / "policy.json")
    os.chmod(meta_dir / "task.md", 0o444)
    os.chmod(meta_dir / "policy.json", 0o444)

    report_dir = vaults / "reports" / run_id
    report_dir.mkdir(parents=True, exist_ok=True)

    empty_ro_dir = vaults / "eval_vault" / "_empty_ro"
    empty_ro_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(empty_ro_dir, 0o555)

    chown_for_container(eval_workspace, compute_uid, compute_uid, userns_offset=offset)
    chown_for_container(ipc_dir, compute_uid, compute_uid, userns_offset=offset)
    chown_for_container(report_dir, compute_uid, compute_uid, userns_offset=offset)

    # Start allowlist proxy ONLY if eval_reviewer needs real LLM network egress
    use_reviewer_proxy = reviewer_provider != "deterministic"
    reviewer_proxy: AllowlistEgressProxy | None = None
    if use_reviewer_proxy:
        ensure_internal_network(rt["eval_net"], rt["eval_subnet"], rt["eval_gateway"])
        reviewer_proxy = AllowlistEgressProxy(
            allowed_domains=egress_cfg["allowed_domains"],
            allowed_ports=egress_cfg["allowed_ports"],
            audit_log=vaults / "audit" / "egress.jsonl",
            role="eval_reviewer",
            run_id=run_id,
            listen_host=rt["eval_gateway"],
            listen_port=0,
            upstream_proxy=egress_cfg.get("upstream_proxy", ""),
        ).start()

    stop_event = threading.Event()
    ipc_errors: list[str] = []
    handled: set[str] = set()
    reviewer_turns: list[dict[str, Any]] = []

    def _ipc_watcher() -> None:
        while not stop_event.is_set():
            try:
                reqs = sorted(ipc_dir.glob("reviewer_req_*.json"))
            except OSError:
                reqs = []
            for req_file in reqs:
                if req_file.name in handled:
                    continue
                try:
                    req = json.loads(req_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                handled.add(req_file.name)
                seq = int(req.get("seq", 1))
                rev_io_dir = vaults / "eval_vault" / "_reviewer_io" / run_id / rev_tag / f"seq_{seq:03d}"
                try:
                    resp = _run_ephemeral_reviewer(
                        cfg,
                        run_id=run_id,
                        revision=revision,
                        project_dir=project_dir,
                        empty_ro_dir=empty_ro_dir,
                        rev_io_dir=rev_io_dir,
                        req=req,
                        reviewer_provider=reviewer_provider,
                        reviewer_model=reviewer_model,
                        reviewer_reasoning=reviewer_reasoning,
                        reviewer_hook=reviewer_hook,
                        proxy=reviewer_proxy,
                        offset=offset,
                    )
                except Exception as exc:
                    ipc_errors.append(str(exc))
                    resp = {
                        "status": "error",
                        "summary": f"Host reviewer dispatch error: {exc}",
                        "issues": [str(exc)],
                        "evidence_paths": [],
                    }
                reviewer_turns.append({"seq": seq, "status": resp.get("status")})
                resp_path = ipc_dir / f"reviewer_resp_{seq:03d}.json"
                _atomic_write_json(resp_path, resp)
                chown_for_container(resp_path, compute_uid, compute_uid, userns_offset=offset, recursive=False)
            time.sleep(0.1)

    watcher = threading.Thread(target=_ipc_watcher, daemon=True)
    watcher.start()

    mounts: list[MountSpec] = [
        MountSpec(Path(paths["harness"]), "/opt/funcad-release", read_only=True),
        MountSpec(Path(paths["cad_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad", read_only=True),
        MountSpec(Path(paths["chrono_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-chrono", read_only=True),
        MountSpec(entrypoints_dir, "/opt/entrypoints", read_only=True),
        MountSpec(eval_workspace, "/eval_workspace", read_only=False),
        MountSpec(hdir, "/handoff", read_only=True),
        MountSpec(meta_dir, "/handoff_meta", read_only=True),
        MountSpec(ipc_dir, "/eval_ipc", read_only=False),
        MountSpec(report_dir, "/eval_reports", read_only=False),
    ]

    cad_py = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin/python"
    chrono_py = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-chrono/bin/python"
    cmd = [
        cad_py,
        "/opt/entrypoints/eval_compute_entry.py",
        "--mode", "eval",
        "--release-root", "/opt/funcad-release",
        "--workspace", "/eval_workspace",
        "--project-id", run_id,
        "--revision", str(int(revision)),
        "--handoff-dir", "/handoff",
        "--task-file", "/handoff_meta/task.md",
        "--policy-file", "/handoff_meta/policy.json",
        "--ipc-dir", "/eval_ipc",
        "--report-dir", "/eval_reports",
        "--chrono-python", chrono_py,
        "--reviewer-timeout-s", str(int(limits["reviewer_timeout_s"])),
        "--result-out", "/eval_ipc/eval_summary.json",
    ]

    try:
        # eval_compute ALWAYS runs with --network=none and ZERO provider credentials!
        proc = run_hardened_container(
            image=rt["eval_image"],
            command=cmd,
            uid=compute_uid,
            gid=compute_uid,
            mounts=mounts,
            network="none",
            env={"PYTHONDONTWRITEBYTECODE": "1"},
            workdir="/eval_workspace",
            cpus=float(limits["cpus"]),
            memory=str(limits["memory"]),
            pids_limit=int(limits["pids_limit"]),
            timeout_s=int(limits["eval_timeout_s"]),
            role="eval-compute",
        )
    finally:
        stop_event.set()
        watcher.join(timeout=10.0)
        if reviewer_proxy is not None:
            reviewer_proxy.stop()

    if proc.returncode != 0:
        raise EvalRunnerError(
            f"Offline eval_compute container failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )

    summary_path = ipc_dir / "eval_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    summary["project_dir"] = str(project_dir)
    summary["report_dir"] = str(report_dir)
    summary["reviewer_turns"] = reviewer_turns
    if ipc_errors:
        summary["ipc_errors"] = ipc_errors
    return summary


def run_offline_batch_score(
    cfg: dict[str, Any],
    *,
    input_dir: Path | str,
    output_dir: Path | str,
    baseline: Path | str | None = None,
    verifier_checkout: Path | str | None = None,
) -> dict[str, Any]:
    """Run offline --network=none funcad_scoring inside Docker eval_compute (uid 20002)."""
    paths = cfg["paths"]
    rt = cfg["runtime"]
    uids = cfg["uids"]
    limits = cfg["limits"]

    ds_root = Path(paths["ds_root"]).resolve()
    entrypoints_dir = ds_root / "funcad_sandbox" / "container_entrypoints"
    compute_uid = int(uids["eval_compute"])
    offset = detect_userns_offset(int(rt.get("docker_userns_offset", -1)))

    in_path = Path(input_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    chown_for_container(out_path, compute_uid, compute_uid, userns_offset=offset)

    mounts: list[MountSpec] = [
        MountSpec(Path(paths["harness"]), "/opt/funcad-release", read_only=True),
        MountSpec(Path(paths["cad_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad", read_only=True),
        MountSpec(entrypoints_dir, "/opt/entrypoints", read_only=True),
        MountSpec(in_path, "/score_input", read_only=True),
        MountSpec(out_path, "/eval_reports", read_only=False),
    ]

    cad_py = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin/python"
    cmd = [
        cad_py,
        "/opt/entrypoints/eval_compute_entry.py",
        "--mode", "score",
        "--release-root", "/opt/funcad-release",
        "--score-input", "/score_input",
        "--report-dir", "/eval_reports",
    ]
    if verifier_checkout is not None:
        vc = Path(verifier_checkout).resolve()
        mounts.append(MountSpec(vc, "/verifier_checkout", read_only=True))
        cmd.extend(["--verifier-checkout", "/verifier_checkout"])
    if baseline is not None:
        bl = Path(baseline).resolve()
        target_bl = "/baseline_dir" if bl.is_dir() else "/baseline_file.json"
        mounts.append(MountSpec(bl, target_bl, read_only=True))
        cmd.extend(["--baseline", target_bl])

    proc = run_hardened_container(
        image=rt["eval_image"],
        command=cmd,
        uid=compute_uid,
        gid=compute_uid,
        mounts=mounts,
        network="none",
        env={"PYTHONDONTWRITEBYTECODE": "1"},
        workdir="/eval_workspace",
        cpus=float(limits["cpus"]),
        memory=str(limits["memory"]),
        pids_limit=int(limits["pids_limit"]),
        timeout_s=int(limits["eval_timeout_s"]),
        role="eval-score",
    )
    if proc.returncode != 0:
        raise EvalRunnerError(
            f"Offline score container failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    return {"scoreboard": str(out_path / "batch_scoreboard.json")}
