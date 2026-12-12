"""Host-side Generation Runner supporting BOTH:
  - local Docker Engine (`gen_backend = "docker"`, uid 20001 on funcad-gen-net / none)
  - remote Pro6000 Linux bwrap + jail.py (`gen_backend = "remote-ssh-bwrap"`, uid 20001)

In remote-ssh-bwrap mode, A100 pushes ONLY sanitized task.md, policy.json, input/,
optional sanitized feedback.json, and the stripped gen_sdk (zero funcad_scoring)
over one-way SSH to Pro6000, executes inside bwrap + jail.py (uid 20001, CapEff=0,
NoNewPrivs=1, isolated netns + Unix-socket allowlist egress proxy), and pulls ONLY
the candidate design directory back to A100 for Handoff Gatekeeper verification.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

from .egress_proxy import AllowlistEgressProxy
from .providers import load_role_provider_env
from .runtime.docker_runtime import (
    MountSpec,
    chown_for_container,
    detect_userns_offset,
    ensure_internal_network,
    run_hardened_container,
)
from .sanitizer import assert_feedback_clean


class GenRunnerError(RuntimeError):
    """Raised when the isolated Generation phase fails."""


def _prepare_task_stage(
    *,
    vaults_root: Path,
    run_id: str,
    revision: int,
    feedback: dict[str, Any] | None = None,
    author_hook: Path | None = None,
) -> Path:
    gen_root = vaults_root / "gen_vault" / run_id
    rev_tag = f"r{int(revision):02d}"
    task_stage = gen_root / f"{rev_tag}_task"
    if task_stage.exists():
        shutil.rmtree(task_stage)
    task_stage.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(gen_root / "task.md", task_stage / "task.md")
    shutil.copyfile(gen_root / "policy.json", task_stage / "policy.json")
    os.chmod(task_stage / "task.md", 0o444)
    os.chmod(task_stage / "policy.json", 0o444)

    src_input = gen_root / "input"
    if src_input.is_dir() and any(src_input.iterdir()):
        dst_input = task_stage / "input"
        dst_input.mkdir(parents=True, exist_ok=True)
        for item in sorted(src_input.iterdir()):
            if item.is_file() and not item.is_symlink():
                shutil.copyfile(item, dst_input / item.name)
                os.chmod(dst_input / item.name, 0o444)

    if feedback is not None:
        # Defense in depth: re-assert zero leakage right before staging into Gen
        assert_feedback_clean(feedback)
        fb_path = task_stage / "feedback.json"
        fb_path.write_text(json.dumps(feedback, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.chmod(fb_path, 0o444)

    if author_hook is not None:
        hp = Path(author_hook)
        if hp.is_symlink() or not hp.is_file():
            raise GenRunnerError(f"Invalid author_hook: {hp}")
        dst_hook = task_stage / "author_hook.py"
        shutil.copyfile(hp, dst_hook)
        os.chmod(dst_hook, 0o444)

    return task_stage


def _run_gen_docker(
    cfg: dict[str, Any],
    *,
    run_id: str,
    revision: int,
    task_stage: Path,
    design_dir: Path,
    provider: str,
    model: str | None,
    reasoning: str,
    deterministic_fixture: str,
    no_draft_sim: bool,
    force_proxy: bool = False,
) -> dict[str, Any]:
    paths = cfg["paths"]
    rt = cfg["runtime"]
    uids = cfg["uids"]
    limits = cfg["limits"]
    egress_cfg = cfg["egress"]

    vaults = Path(paths["vaults"]).resolve()
    ds_root = Path(paths["ds_root"]).resolve()
    entrypoints_dir = ds_root / "funcad_sandbox" / "container_entrypoints"
    gen_uid = int(uids["gen"])
    offset = detect_userns_offset(int(rt.get("docker_userns_offset", -1)))

    chown_for_container(design_dir, gen_uid, gen_uid, userns_offset=offset, dir_mode=0o755)

    env = load_role_provider_env(
        credentials_dir=Path(paths["credentials_dir"]),
        role="gen",
        provider=provider,
        model=model,
    )
    env["FUNCAD_REASONING"] = reasoning
    env["FUNCAD_DETERMINISTIC_FIXTURE"] = deterministic_fixture
    env["PYTHONPATH"] = "/opt/gen-sdk"

    mounts: list[MountSpec] = [
        MountSpec(Path(paths["cad_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad", read_only=True),
        MountSpec(entrypoints_dir, "/opt/entrypoints", read_only=True),
        MountSpec(task_stage, "/workspace/task", read_only=True),
        MountSpec(design_dir, "/workspace/design", read_only=False),
    ]
    if not no_draft_sim and paths.get("chrono_env") and Path(paths["chrono_env"]).is_dir():
        mounts.append(
            MountSpec(Path(paths["chrono_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-chrono", read_only=True)
        )
    if paths.get("node_env") and Path(paths["node_env"]).is_dir():
        mounts.append(
            MountSpec(Path(paths["node_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-node", read_only=True)
        )

    cad_py = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin/python"
    cmd = [
        cad_py,
        "/opt/entrypoints/gen_entry.py",
        "--task-dir", "/workspace/task",
        "--design-dir", "/workspace/design",
        "--revision", str(int(revision)),
        "--provider", provider,
        "--reasoning", reasoning,
        "--deterministic-fixture", deterministic_fixture,
        "--timeout-s", str(int(limits["gen_timeout_s"])),
    ]
    if model:
        cmd.extend(["--model", model])
    if no_draft_sim:
        cmd.append("--no-draft-sim")

    use_proxy = force_proxy or (provider != "deterministic")
    proxy: AllowlistEgressProxy | None = None
    network_name = "none"

    try:
        if use_proxy:
            ensure_internal_network(rt["gen_net"], rt["gen_subnet"], rt["gen_gateway"])
            proxy = AllowlistEgressProxy(
                allowed_domains=egress_cfg["allowed_domains"],
                allowed_ports=egress_cfg["allowed_ports"],
                audit_log=vaults / "audit" / "egress.jsonl",
                role="gen",
                run_id=run_id,
                listen_host=rt["gen_gateway"],
                listen_port=0,
                upstream_proxy=egress_cfg.get("upstream_proxy", ""),
            ).start()
            network_name = rt["gen_net"]
            env["HTTP_PROXY"] = proxy.proxy_url
            env["HTTPS_PROXY"] = proxy.proxy_url
            env["http_proxy"] = proxy.proxy_url
            env["https_proxy"] = proxy.proxy_url
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"

        proc = run_hardened_container(
            image=rt["gen_image"],
            command=cmd,
            uid=gen_uid,
            gid=gen_uid,
            mounts=mounts,
            network=network_name,
            env=env,
            workdir="/workspace/design",
            cpus=float(limits["cpus"]),
            memory=str(limits["memory"]),
            pids_limit=int(limits["pids_limit"]),
            timeout_s=int(limits["gen_timeout_s"]),
            role="gen",
        )
    finally:
        if proxy is not None:
            proxy.stop()

    if proc.returncode != 0:
        raise GenRunnerError(
            f"Docker Gen container failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    parsed: dict[str, Any] = {}
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                pass
    return {
        "backend": "docker",
        "design_dir": str(design_dir),
        "returncode": proc.returncode,
        "result": parsed,
    }


def _ssh_base_cmd(remote_cfg: dict[str, Any]) -> list[str]:
    host = str(remote_cfg.get("host") or "").strip()
    if not host:
        raise GenRunnerError("remote_gen.host is empty; configure Pro6000 SSH host before using remote-ssh-bwrap")
    user = str(remote_cfg.get("user") or "root").strip()
    port = int(remote_cfg.get("port") or 22)
    ssh_key = str(remote_cfg.get("ssh_key") or "").strip()
    known_hosts = str(remote_cfg.get("known_hosts") or "").strip()

    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-p", str(port),
    ]
    if ssh_key:
        cmd.extend(["-i", ssh_key])
    if known_hosts:
        cmd.extend(["-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known_hosts}"])
    else:
        cmd.extend(["-o", "StrictHostKeyChecking=accept-new"])
    cmd.append(f"{user}@{host}")
    return cmd


def _tar_bytes_from_dir(src_dir: Path, *, exclude_prefixes: tuple[str, ...] = ()) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for base, dirs, files in os.walk(src_dir, followlinks=False):
            bpath = Path(base)
            rel_base = bpath.relative_to(src_dir).as_posix()
            # Filter excluded dirs in-place
            kept_dirs = []
            for d in sorted(dirs):
                if d in ("__pycache__", ".git", ".pytest_cache"):
                    continue
                dp = bpath / d
                if dp.is_symlink():
                    continue
                rel_d = d if rel_base == "." else f"{rel_base}/{d}"
                if any(rel_d == ex or rel_d.startswith(ex + "/") for ex in exclude_prefixes):
                    continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs
            for f in sorted(files):
                if f.endswith(".pyc"):
                    continue
                fp = bpath / f
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel_f = f if rel_base == "." else f"{rel_base}/{f}"
                if any(rel_f == ex or rel_f.startswith(ex + "/") for ex in exclude_prefixes):
                    continue
                tf.add(fp, arcname=rel_f, recursive=False)
    return buf.getvalue()


def _safe_extract_tar_bytes(raw_gz: bytes, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw_gz), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise GenRunnerError(f"Remote Gen returned forbidden tar entry type: {member.name}")
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise GenRunnerError(f"Remote Gen returned path traversal entry: {member.name}")
            target = (dst_dir / member.name).resolve()
            if not target.is_relative_to(dst_dir.resolve()):
                raise GenRunnerError(f"Remote Gen tar member escapes destination: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                with extracted, target.open("wb") as out_fh:
                    shutil.copyfileobj(extracted, out_fh)


def sync_remote_gen_assets(cfg: dict[str, Any]) -> None:
    """Sync stripped gen_sdk (ZERO funcad_scoring) and minimal runtime helpers to Pro6000."""
    paths = cfg["paths"]
    remote_cfg = cfg["remote_gen"]
    remote_root = str(remote_cfg["remote_work_root"]).rstrip("/")
    harness_root = Path(paths["harness"]).resolve()
    ds_root = Path(paths["ds_root"]).resolve()
    ssh_cmd = _ssh_base_cmd(remote_cfg)

    # 1. Build stripped gen_sdk tarball (strictly excludes funcad_scoring, v5_vehiclecad, tests, examples, dual_sandbox, .git)
    sdk_tar = _tar_bytes_from_dir(
        harness_root,
        exclude_prefixes=(
            "funcad_scoring",
            "v5_vehiclecad",
            "examples",
            "dual_sandbox",
            "simulation_ready_cad_workflow/validation_pipeline/tests",
            ".git",
            ".github",
            ".env",
            ".runtime_runs",
        ),
    )
    sdk_hash = hashlib.sha256(sdk_tar).hexdigest()

    # Check if remote already has matching gen_sdk hash
    chk = subprocess.run(
        ssh_cmd + [f"cat {shlex.quote(remote_root + '/gen_sdk/.sdk_sha256')} 2>/dev/null || true"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if chk.stdout.strip() != sdk_hash:
        remote_script = (
            f"set -euo pipefail; "
            f"rm -rf {shlex.quote(remote_root + '/gen_sdk.new')}; "
            f"mkdir -p {shlex.quote(remote_root + '/gen_sdk.new')}; "
            f"tar -C {shlex.quote(remote_root + '/gen_sdk.new')} -xzf -; "
            f"LEAK=$(find {shlex.quote(remote_root + '/gen_sdk.new')} -iname '*funcad_scoring*' -o -iname '*test_funcad_scor*' -o -iname '*layer5b_judge*' || true); "
            f"if [ -n \"$LEAK\" ]; then echo \"LEAK:$LEAK\" >&2; exit 1; fi; "
            f"printf '%s\\n' {shlex.quote(sdk_hash)} > {shlex.quote(remote_root + '/gen_sdk.new/.sdk_sha256')}; "
            f"chmod -R a+rX {shlex.quote(remote_root + '/gen_sdk.new')}; "
            f"rm -rf {shlex.quote(remote_root + '/gen_sdk')}; "
            f"mv {shlex.quote(remote_root + '/gen_sdk.new')} {shlex.quote(remote_root + '/gen_sdk')}"
        )
        p = subprocess.run(ssh_cmd + [remote_script], input=sdk_tar, capture_output=True, timeout=180, check=False)
        if p.returncode != 0:
            raise GenRunnerError(f"Failed syncing stripped gen_sdk to remote Gen host: {p.stderr.decode('utf-8', 'replace')}")

    # 2. Sync ONLY minimal Gen runtime scripts (egress_proxy.py, runtime/jail.py, runtime/bwrap_runtime.py, container_entrypoints/gen_entry.py)
    buf = io.BytesIO()
    rt_files = [
        ("egress_proxy.py", ds_root / "funcad_sandbox" / "egress_proxy.py"),
        ("jail.py", ds_root / "funcad_sandbox" / "runtime" / "jail.py"),
        ("bwrap_runtime.py", ds_root / "funcad_sandbox" / "runtime" / "bwrap_runtime.py"),
        ("entrypoints/gen_entry.py", ds_root / "funcad_sandbox" / "container_entrypoints" / "gen_entry.py"),
    ]
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for arcname, src_p in rt_files:
            tf.add(src_p, arcname=arcname)
    rt_tar = buf.getvalue()
    rt_script = (
        f"set -euo pipefail; "
        f"mkdir -p {shlex.quote(remote_root + '/runtime_code/entrypoints')} {shlex.quote(remote_root + '/runs')} {shlex.quote(remote_root + '/sock')}; "
        f"tar -C {shlex.quote(remote_root + '/runtime_code')} -xzf -; "
        f"chmod -R a+rX {shlex.quote(remote_root + '/runtime_code')}"
    )
    p2 = subprocess.run(ssh_cmd + [rt_script], input=rt_tar, capture_output=True, timeout=60, check=False)
    if p2.returncode != 0:
        raise GenRunnerError(f"Failed syncing remote Gen runtime helpers: {p2.stderr.decode('utf-8', 'replace')}")


def _run_gen_remote_bwrap(
    cfg: dict[str, Any],
    *,
    run_id: str,
    revision: int,
    task_stage: Path,
    design_dir: Path,
    provider: str,
    model: str | None,
    reasoning: str,
    deterministic_fixture: str,
    no_draft_sim: bool,
    force_proxy: bool = False,
) -> dict[str, Any]:
    paths = cfg["paths"]
    uids = cfg["uids"]
    limits = cfg["limits"]
    egress_cfg = cfg["egress"]
    remote_cfg = cfg["remote_gen"]

    vaults = Path(paths["vaults"]).resolve()
    remote_root = str(remote_cfg["remote_work_root"]).rstrip("/")
    ssh_cmd = _ssh_base_cmd(remote_cfg)
    gen_uid = int(uids["gen"])
    rev_tag = f"r{int(revision):02d}"

    sync_remote_gen_assets(cfg)

    # Push ONLY sanitized task_stage (task.md, policy.json, input/, optional sanitized feedback.json)
    remote_run_dir = f"{remote_root}/runs/{run_id}/{rev_tag}"
    task_tar = _tar_bytes_from_dir(task_stage)
    push_script = (
        f"set -euo pipefail; "
        f"rm -rf {shlex.quote(remote_run_dir)}; "
        f"mkdir -p {shlex.quote(remote_run_dir + '/task')} {shlex.quote(remote_run_dir + '/design')} {shlex.quote(remote_run_dir + '/etc')}; "
        f"tar -C {shlex.quote(remote_run_dir + '/task')} -xzf -; "
        f"chmod -R a+rX {shlex.quote(remote_run_dir + '/task')}; "
        f"chmod 0755 {shlex.quote(remote_run_dir + '/design')}"
    )
    p_push = subprocess.run(ssh_cmd + [push_script], input=task_tar, capture_output=True, timeout=60, check=False)
    if p_push.returncode != 0:
        raise GenRunnerError(f"Failed staging task to Pro6000: {p_push.stderr.decode('utf-8', 'replace')}")

    env = load_role_provider_env(
        credentials_dir=Path(paths["credentials_dir"]),
        role="gen",
        provider=provider,
        model=model,
    )
    env["FUNCAD_REASONING"] = reasoning
    env["FUNCAD_DETERMINISTIC_FIXTURE"] = deterministic_fixture

    use_proxy = force_proxy or (provider != "deterministic")
    remote_cad_env = str(remote_cfg.get("cad_env") or paths["cad_env"])
    remote_chrono_env = None if no_draft_sim else str(remote_cfg.get("chrono_env") or paths.get("chrono_env") or "")
    remote_node_env = str(remote_cfg.get("node_env") or paths.get("node_env") or "")

    exec_spec = {
        "remote_root": remote_root,
        "remote_run_dir": remote_run_dir,
        "run_id": run_id,
        "revision": int(revision),
        "uid": gen_uid,
        "gid": gen_uid,
        "cad_env": remote_cad_env,
        "chrono_env": remote_chrono_env or None,
        "node_env": remote_node_env or None,
        "provider": provider,
        "model": model or "",
        "reasoning": reasoning,
        "deterministic_fixture": deterministic_fixture,
        "no_draft_sim": bool(no_draft_sim),
        "use_proxy": bool(use_proxy),
        "allowed_domains": list(egress_cfg["allowed_domains"]),
        "allowed_ports": [int(p) for p in egress_cfg["allowed_ports"]],
        "upstream_proxy": str(remote_cfg.get("upstream_proxy") or ""),
        "as_gib": int(limits.get("address_space_gib", 64)),
        "fsize_gib": int(limits.get("file_size_gib", 8)),
        "nproc": int(limits.get("nproc", 4096)),
        "timeout_s": int(limits["gen_timeout_s"]),
        "env": env,
    }

    remote_driver = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path

spec = json.loads(sys.stdin.read())
rt_dir = Path(spec["remote_root"]) / "runtime_code"
sys.path.insert(0, str(rt_dir))
from bwrap_runtime import build_bwrap_gen_argv, write_synthetic_etc

run_dir = Path(spec["remote_run_dir"])
etc_dir = write_synthetic_etc(run_dir / "etc", spec["uid"], spec["gid"])
sock_path = None
proxy_proc = None
audit_path = run_dir / "egress.jsonl"

try:
    if spec["use_proxy"]:
        sock_dir = Path(spec["remote_root"]) / "sock"
        sock_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(sock_dir, 0o755)
        sock_path = sock_dir / f"{spec['run_id']}_r{spec['revision']:02d}_{os.getpid()}.sock"
        proxy_cmd = [
            f"{spec['cad_env']}/bin/python",
            str(rt_dir / "egress_proxy.py"),
            "--unix-socket", str(sock_path),
            "--allowed-domains", ",".join(spec["allowed_domains"]),
            "--allowed-ports", ",".join(str(p) for p in spec["allowed_ports"]),
            "--audit-log", str(audit_path),
            "--role", "gen",
            "--run-id", spec["run_id"],
        ]
        if spec["upstream_proxy"]:
            proxy_cmd.extend(["--upstream-proxy", spec["upstream_proxy"]])
        proxy_proc = subprocess.Popen(proxy_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        ready_line = proxy_proc.stdout.readline() if proxy_proc.stdout else ""
        if not ready_line.strip():
            err = proxy_proc.stderr.read() if proxy_proc.stderr else ""
            raise RuntimeError(f"Remote egress proxy failed to start: {err}")

    cad_py_in = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin/python"
    inner_cmd = [
        cad_py_in,
        "/opt/entrypoints/gen_entry.py",
        "--task-dir", "/workspace/task",
        "--design-dir", "/workspace/design",
        "--revision", str(spec["revision"]),
        "--provider", spec["provider"],
        "--reasoning", spec["reasoning"],
        "--deterministic-fixture", spec["deterministic_fixture"],
        "--timeout-s", str(spec["timeout_s"]),
    ]
    if spec["model"]:
        inner_cmd.extend(["--model", spec["model"]])
    if spec["no_draft_sim"]:
        inner_cmd.append("--no-draft-sim")

    bwrap_argv = build_bwrap_gen_argv(
        uid=spec["uid"],
        gid=spec["gid"],
        cad_env=spec["cad_env"],
        chrono_env=spec["chrono_env"],
        node_env=spec["node_env"],
        gen_sdk_dir=str(Path(spec["remote_root"]) / "gen_sdk"),
        entrypoints_dir=str(rt_dir / "entrypoints"),
        jail_script=str(rt_dir / "jail.py"),
        task_dir=str(run_dir / "task"),
        design_dir=str(run_dir / "design"),
        egress_sock=str(sock_path) if sock_path else None,
        inner_command=inner_cmd,
        env=spec["env"],
        as_gib=spec["as_gib"],
        fsize_gib=spec["fsize_gib"],
        nproc=spec["nproc"],
        synthetic_etc_dir=str(etc_dir),
    )
    proc = subprocess.run(bwrap_argv, capture_output=True, text=True, timeout=spec["timeout_s"], check=False)
    egress_lines = audit_path.read_text(encoding="utf-8").splitlines() if audit_path.is_file() else []
    print(json.dumps({
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "egress_lines": egress_lines,
    }))
    sys.exit(0 if proc.returncode == 0 else proc.returncode)
finally:
    if proxy_proc is not None:
        proxy_proc.terminate()
        try:
            proxy_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proxy_proc.kill()
    if sock_path is not None and sock_path.exists():
        try:
            sock_path.unlink()
        except OSError:
            pass
'''

    driver_cmd = f"{shlex.quote(remote_cad_env + '/bin/python')} -c {shlex.quote(remote_driver)}"
    proc = subprocess.run(
        ssh_cmd + [driver_cmd],
        input=json.dumps(exec_spec).encode("utf-8"),
        capture_output=True,
        timeout=int(limits["gen_timeout_s"]) + 120,
        check=False,
    )
    stdout_text = proc.stdout.decode("utf-8", errors="replace")
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        raise GenRunnerError(
            f"Remote Pro6000 bwrap Gen failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{stdout_text[-2000:]}\nSTDERR:\n{stderr_text[-2000:]}"
        )

    payload = json.loads(stdout_text.strip().splitlines()[-1])
    if payload.get("egress_lines"):
        audit_file = vaults / "audit" / "egress.jsonl"
        audit_file.parent.mkdir(parents=True, exist_ok=True)
        with audit_file.open("a", encoding="utf-8") as fh:
            for line in payload["egress_lines"]:
                fh.write(line + "\n")

    # Pull ONLY remote design/ back to A100 design_dir via tar stream
    pull_cmd = f"tar -C {shlex.quote(remote_run_dir + '/design')} -czf - ."
    p_pull = subprocess.run(
        ssh_cmd + [pull_cmd],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if p_pull.returncode != 0:
        raise GenRunnerError(f"Failed pulling design from Pro6000: {p_pull.stderr.decode('utf-8', 'replace')}")
    _safe_extract_tar_bytes(p_pull.stdout, design_dir)

    parsed: dict[str, Any] = {}
    for line in reversed((payload.get("stdout") or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                pass
    return {
        "backend": "remote-ssh-bwrap",
        "design_dir": str(design_dir),
        "returncode": payload.get("returncode", 0),
        "result": parsed,
    }


def run_gen_revision(
    cfg: dict[str, Any],
    *,
    run_id: str,
    revision: int,
    provider: str = "deterministic",
    model: str | None = None,
    reasoning: str = "medium",
    deterministic_fixture: str = "oneshot_pass_block",
    no_draft_sim: bool = False,
    feedback: dict[str, Any] | None = None,
    author_hook: Path | None = None,
    force_proxy: bool = False,
) -> dict[str, Any]:
    """Execute one isolated Generation revision via Docker or remote Pro6000 bwrap."""
    vaults = Path(cfg["paths"]["vaults"]).resolve()
    rev_tag = f"r{int(revision):02d}"
    task_stage = _prepare_task_stage(
        vaults_root=vaults,
        run_id=run_id,
        revision=revision,
        feedback=feedback,
        author_hook=author_hook,
    )
    design_dir = vaults / "gen_vault" / run_id / f"{rev_tag}_design"
    if design_dir.exists():
        shutil.rmtree(design_dir)
    design_dir.mkdir(parents=True, exist_ok=True)

    backend = str(cfg["runtime"].get("gen_backend") or "docker").strip().lower()
    if backend == "docker":
        return _run_gen_docker(
            cfg,
            run_id=run_id,
            revision=revision,
            task_stage=task_stage,
            design_dir=design_dir,
            provider=provider,
            model=model,
            reasoning=reasoning,
            deterministic_fixture=deterministic_fixture,
            no_draft_sim=no_draft_sim,
            force_proxy=force_proxy,
        )
    if backend == "remote-ssh-bwrap":
        return _run_gen_remote_bwrap(
            cfg,
            run_id=run_id,
            revision=revision,
            task_stage=task_stage,
            design_dir=design_dir,
            provider=provider,
            model=model,
            reasoning=reasoning,
            deterministic_fixture=deterministic_fixture,
            no_draft_sim=no_draft_sim,
            force_proxy=force_proxy,
        )
    raise GenRunnerError(f"Unsupported gen_backend: {backend!r}")
