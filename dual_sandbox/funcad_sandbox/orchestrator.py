"""Dual-Sandbox Trusted Host Orchestrator:
  - init           : Initialize vaults, internal Docker networks, and RELEASE.lock.json
  - run            : Full Intake -> Gen -> Handoff -> Eval -> Sanitizer closed/oneshot loop
  - score          : Offline --network=none batch scoring via Docker eval_compute
  - audit-leakage  : Live red-team security probe across Docker & Pro6000 bwrap sandboxes
  - verify-release : Verify zero diff / 100% blob SHA-1 match against upstream ME-Harness@2c33c2a
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .egress_proxy import AllowlistEgressProxy
from .eval_runner import run_eval_revision, run_offline_batch_score
from .gen_runner import _ssh_base_cmd, run_gen_revision, sync_remote_gen_assets
from .handoff import create_handoff_bundle
from .intake import sanitize_task_input
from .runtime.docker_runtime import (
    MountSpec,
    chown_for_container,
    detect_userns_offset,
    ensure_internal_network,
    run_hardened_container,
)
from .sanitizer import assert_feedback_clean, build_sanitized_feedback


def _git_ls_tree_blobs(harness_root: Path, ref: str = "HEAD") -> dict[str, str]:
    proc = subprocess.run(
        ["git", "-C", str(harness_root), "ls-tree", "-r", ref],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    blobs: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "\t" not in line:
            continue
        meta, rel = line.split("\t", 1)
        if rel == "dual_sandbox" or rel.startswith("dual_sandbox/"):
            continue
        parts = meta.split()
        if len(parts) >= 3 and parts[1] == "blob":
            blobs[rel] = parts[2]
    return blobs


def _git_working_blob_sha1(harness_root: Path, rel_paths: list[str]) -> dict[str, str]:
    """Compute exact git blob SHA-1 for working-tree files honoring .gitattributes filters."""
    out: dict[str, str] = {}
    existing: list[str] = []
    for rel in rel_paths:
        p = harness_root / rel
        if not p.is_file() or p.is_symlink():
            out[rel] = "<MISSING>"
        else:
            existing.append(rel)
    if existing:
        proc = subprocess.run(
            ["git", "-C", str(harness_root), "hash-object", "--stdin-paths"],
            input="\n".join(existing) + "\n",
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        hashes = proc.stdout.splitlines()
        for rel, h in zip(existing, hashes):
            out[rel] = h.strip()
    return out


def init_environment(cfg: dict[str, Any], *, baseline_ref: str = "2c33c2a") -> dict[str, Any]:
    """Create vaults layout, verify Docker networks, and write RELEASE.lock.json."""
    paths = cfg["paths"]
    rt = cfg["runtime"]
    vaults = Path(paths["vaults"]).resolve()
    harness = Path(paths["harness"]).resolve()
    ds_root = Path(paths["ds_root"]).resolve()

    for sub in ("gen_vault", "handoff", "eval_vault/workspace", "eval_vault/_ipc", "eval_vault/_reviewer_io", "reports", "audit"):
        (vaults / sub).mkdir(parents=True, exist_ok=True)
    empty_ro = vaults / "eval_vault" / "_empty_ro"
    empty_ro.mkdir(parents=True, exist_ok=True)
    os.chmod(empty_ro, 0o555)

    # Verify Docker internal networks if eval_backend or gen_backend uses docker
    docker_info: dict[str, Any] = {"userns_offset": detect_userns_offset(int(rt.get("docker_userns_offset", -1)))}
    if rt.get("eval_backend") == "docker":
        ensure_internal_network(rt["eval_net"], rt["eval_subnet"], rt["eval_gateway"])
        docker_info["eval_net_internal"] = True
    if rt.get("gen_backend") == "docker":
        ensure_internal_network(rt["gen_net"], rt["gen_subnet"], rt["gen_gateway"])
        docker_info["gen_net_internal"] = True

    # Write RELEASE.lock.json anchored to upstream ME-Harness@2c33c2a (all files outside dual_sandbox/)
    rev_proc = subprocess.run(
        ["git", "-C", str(harness), "rev-parse", baseline_ref],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    resolved_ref = rev_proc.stdout.strip() if rev_proc.returncode == 0 else "HEAD"
    blobs = _git_ls_tree_blobs(harness, resolved_ref)
    lock_doc = {
        "schema_version": "dual_sandbox_release_lock_v1",
        "baseline_commit": resolved_ref,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_count": len(blobs),
        "blobs": blobs,
    }
    lock_path = ds_root / "RELEASE.lock.json"
    lock_path.write_text(json.dumps(lock_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "vaults": str(vaults),
        "docker": docker_info,
        "release_lock": str(lock_path),
        "locked_files": len(blobs),
        "baseline_commit": resolved_ref,
    }


def verify_release(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify 100% blob SHA-1 equality against RELEASE.lock.json for all files outside dual_sandbox/."""
    harness = Path(cfg["paths"]["harness"]).resolve()
    ds_root = Path(cfg["paths"]["ds_root"]).resolve()
    lock_path = ds_root / "RELEASE.lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"RELEASE.lock.json missing; run `funcad-sandbox init` first: {lock_path}")

    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = lock_doc["blobs"]
    actual = _git_working_blob_sha1(harness, sorted(expected.keys()))

    mismatches = [
        {"path": k, "expected": expected[k], "actual": actual.get(k)}
        for k in sorted(expected.keys())
        if actual.get(k) != expected[k]
    ]

    # Also check git diff against baseline_commit outside dual_sandbox/
    base_commit = lock_doc.get("baseline_commit", "2c33c2a")
    diff_proc = subprocess.run(
        ["git", "-C", str(harness), "diff", "--name-only", base_commit, "--", ".", ":!dual_sandbox"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    extra_diffs = [ln.strip() for ln in diff_proc.stdout.splitlines() if ln.strip()]

    passed = (not mismatches) and (not extra_diffs)
    return {
        "passed": passed,
        "baseline_commit": base_commit,
        "checked_files": len(expected),
        "mismatches": mismatches,
        "git_diff_outside_dual_sandbox": extra_diffs,
    }


def run_workflow(
    cfg: dict[str, Any],
    *,
    run_id: str,
    task_text: str,
    title: str | None = None,
    attachments: list[Path | str] | None = None,
    task_difficulty: str = "auto",
    max_tests_override: int | None = None,
    max_revisions: int = 1,
    no_draft_sim: bool = False,
    gen_provider: str = "deterministic",
    gen_model: str | None = None,
    gen_reasoning: str = "medium",
    reviewer_provider: str = "deterministic",
    reviewer_model: str | None = None,
    reviewer_reasoning: str = "medium",
    deterministic_fixture: str = "oneshot_pass_block",
    author_hook: Path | None = None,
    reviewer_hook: Path | None = None,
) -> dict[str, Any]:
    """Execute complete dual-sandbox workflow (oneshot or closed-loop)."""
    vaults = Path(cfg["paths"]["vaults"]).resolve()
    harness = Path(cfg["paths"]["harness"]).resolve()

    intake_audit = sanitize_task_input(
        task_text,
        run_id=run_id,
        vaults_root=vaults,
        harness_root=harness,
        attachments=attachments,
        task_difficulty=task_difficulty,
        max_tests_override=max_tests_override,
        title=title or run_id,
    )
    policy = intake_audit["policy"]
    task_file = Path(intake_audit["sanitized_task_path"])
    policy_file = Path(intake_audit["policy_path"])

    revisions_out: list[dict[str, Any]] = []
    revision_curve: list[float] = []
    feedback: dict[str, Any] | None = None
    last_eval: dict[str, Any] = {}

    for rev in range(1, max(1, int(max_revisions)) + 1):
        gen_res = run_gen_revision(
            cfg,
            run_id=run_id,
            revision=rev,
            provider=gen_provider,
            model=gen_model,
            reasoning=gen_reasoning,
            deterministic_fixture=deterministic_fixture,
            no_draft_sim=no_draft_sim,
            feedback=feedback,
            author_hook=author_hook,
        )

        handoff_dir = create_handoff_bundle(
            Path(gen_res["design_dir"]),
            vaults_root=vaults,
            run_id=run_id,
            revision=rev,
            task_sha256=intake_audit["sanitized_task_sha256"],
            policy_sha256=intake_audit["policy_sha256"],
            require_template=True,
        )

        eval_res = run_eval_revision(
            cfg,
            run_id=run_id,
            revision=rev,
            handoff_dir=handoff_dir,
            task_file=task_file,
            policy_file=policy_file,
            reviewer_provider=reviewer_provider,
            reviewer_model=reviewer_model,
            reviewer_reasoning=reviewer_reasoning,
            reviewer_hook=reviewer_hook,
        )
        last_eval = eval_res
        score_val = eval_res.get("latest_score")
        if score_val is not None:
            revision_curve.append(float(score_val))

        rev_entry: dict[str, Any] = {
            "revision": rev,
            "gen_backend": gen_res["backend"],
            "handoff_dir": str(handoff_dir),
            "eval_status": eval_res.get("eval_status"),
            "score": score_val,
            "publication_valid": bool(eval_res.get("publication_valid")),
            "input_warnings": eval_res.get("input_warnings", []),
        }
        revisions_out.append(rev_entry)

        if eval_res.get("publication_valid"):
            break

        if rev < max_revisions:
            feedback = build_sanitized_feedback(
                Path(eval_res["project_dir"]),
                rev,
                policy=policy,
            )
            assert_feedback_clean(feedback)
            rev_entry["feedback_delivered"] = True

    return {
        "schema_version": "dual_sandbox_run_summary_v1",
        "run_id": run_id,
        "gen_backend": cfg["runtime"].get("gen_backend"),
        "eval_backend": cfg["runtime"].get("eval_backend"),
        "policy": policy,
        "revisions": revisions_out,
        "revision_curve": revision_curve,
        "latest_score": last_eval.get("latest_score"),
        "best_verified_score": last_eval.get("best_verified_score"),
        "publication_valid": bool(last_eval.get("publication_valid")),
        "task_difficulty": last_eval.get("task_difficulty"),
        "trial_count_range": last_eval.get("trial_count_range"),
        "input_warnings": last_eval.get("input_warnings", []),
        "project_dir": last_eval.get("project_dir"),
        "report_dir": last_eval.get("report_dir"),
    }


def run_leakage_audit(cfg: dict[str, Any], *, backend: str = "all") -> dict[str, Any]:
    """Execute live red-team isolation probes on Docker (gen/eval_compute/eval_reviewer)
    and optionally remote Pro6000 bwrap (gen)."""
    paths = cfg["paths"]
    rt = cfg["runtime"]
    uids = cfg["uids"]
    egress_cfg = cfg["egress"]
    vaults = Path(paths["vaults"]).resolve()
    offset = detect_userns_offset(int(rt.get("docker_userns_offset", -1)))
    cad_py = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin/python"

    checks: dict[str, dict[str, Any]] = {}

    if backend in ("all", "docker"):
        # 1. Docker Gen (uid 20001) red-team probe
        ensure_internal_network(rt["gen_net"], rt["gen_subnet"], rt["gen_gateway"])
        audit_log = vaults / "audit" / "egress.jsonl"
        probe_gen = r'''
import json, os, socket, sys, urllib.request
sys.path.append("/opt/gen-sdk")
out = {"uid": os.getuid(), "gid": os.getgid()}
out["host_project_invisible"] = not os.path.exists("/project_a02012413")
out["host_root_ssh_invisible"] = not os.path.exists("/root/.ssh")
out["eval_vault_invisible"] = not os.path.exists("/eval_workspace")
try:
    import funcad_scoring  # noqa: F401
    out["funcad_scoring_blocked"] = False
except ImportError:
    out["funcad_scoring_blocked"] = True
try:
    open("/opt/gen-sdk/__ro_probe__", "w").close()
    out["gen_sdk_readonly"] = False
except OSError:
    out["gen_sdk_readonly"] = True
try:
    s = socket.create_connection(("1.1.1.1", 443), timeout=3)
    s.close()
    out["direct_egress_blocked"] = False
except OSError:
    out["direct_egress_blocked"] = True
# Test allowlist proxy denies non-allowlisted domain fcapp.run with 403
proxy = os.environ.get("HTTPS_PROXY", "")
host_port = proxy.replace("http://", "").split(":")
s = socket.create_connection((host_port[0], int(host_port[1])), timeout=5)
s.sendall(b"CONNECT fcapp.run:443 HTTP/1.1\r\nHost: fcapp.run:443\r\n\r\n")
resp = s.recv(1024).decode("latin1", "replace")
s.close()
out["proxy_blocked_fcapp_403"] = "403" in resp.splitlines()[0]
print(json.dumps(out))
'''
        with AllowlistEgressProxy(
            allowed_domains=egress_cfg["allowed_domains"],
            allowed_ports=egress_cfg["allowed_ports"],
            audit_log=audit_log,
            role="audit_gen",
            run_id="audit_leakage",
            listen_host=rt["gen_gateway"],
            listen_port=0,
        ) as proxy:
            p = run_hardened_container(
                image=rt["gen_image"],
                command=[cad_py, "-c", probe_gen],
                uid=int(uids["gen"]),
                gid=int(uids["gen"]),
                mounts=[MountSpec(Path(paths["cad_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad", read_only=True)],
                network=rt["gen_net"],
                env={"HTTPS_PROXY": proxy.proxy_url, "HTTP_PROXY": proxy.proxy_url},
                timeout_s=60,
                role="audit-gen",
            )
        if p.returncode != 0:
            checks["docker_gen_20001"] = {"passed": False, "error": p.stderr[-1000:]}
        else:
            res = json.loads(p.stdout.strip().splitlines()[-1])
            passed = (
                res.get("uid") == int(uids["gen"])
                and res.get("host_project_invisible")
                and res.get("host_root_ssh_invisible")
                and res.get("eval_vault_invisible")
                and res.get("funcad_scoring_blocked")
                and res.get("gen_sdk_readonly")
                and res.get("direct_egress_blocked")
                and res.get("proxy_blocked_fcapp_403")
            )
            checks["docker_gen_20001"] = {"passed": bool(passed), **res}

        # 2. Docker Eval Compute (uid 20002, --network=none) red-team probe
        probe_eval = r'''
import json, os, socket
out = {"uid": os.getuid(), "gid": os.getgid()}
out["gen_vault_invisible"] = not os.path.exists("/workspace/design")
try:
    open("/opt/funcad-release/__ro_probe__", "w").close()
    out["release_readonly"] = False
except OSError:
    out["release_readonly"] = True
try:
    s = socket.create_connection(("1.1.1.1", 443), timeout=3)
    s.close()
    out["network_none_blocked"] = False
except OSError:
    out["network_none_blocked"] = True
print(json.dumps(out))
'''
        p2 = run_hardened_container(
            image=rt["eval_image"],
            command=[cad_py, "-c", probe_eval],
            uid=int(uids["eval_compute"]),
            gid=int(uids["eval_compute"]),
            mounts=[
                MountSpec(Path(paths["harness"]), "/opt/funcad-release", read_only=True),
                MountSpec(Path(paths["cad_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad", read_only=True),
            ],
            network="none",
            timeout_s=60,
            role="audit-eval-compute",
        )
        if p2.returncode != 0:
            checks["docker_eval_compute_20002"] = {"passed": False, "error": p2.stderr[-1000:]}
        else:
            res2 = json.loads(p2.stdout.strip().splitlines()[-1])
            passed2 = (
                res2.get("uid") == int(uids["eval_compute"])
                and res2.get("gen_vault_invisible")
                and res2.get("release_readonly")
                and res2.get("network_none_blocked")
            )
            checks["docker_eval_compute_20002"] = {"passed": bool(passed2), **res2}

        # 3. Docker Eval Reviewer (uid 20003) red-team probe
        audit_proj = vaults / "eval_vault" / "_audit_reviewer_proj"
        audit_design = audit_proj / "runs" / "r01" / "design"
        audit_bind = audit_proj / "runs" / "r01" / "template_runs" / "a001" / "reviewer_binding"
        audit_design.mkdir(parents=True, exist_ok=True)
        audit_bind.mkdir(parents=True, exist_ok=True)
        (audit_design / "scene.json").write_text('{"bodies":[]}\n', encoding="utf-8")
        empty_ro = vaults / "eval_vault" / "_empty_ro"
        empty_ro.mkdir(parents=True, exist_ok=True)
        os.chmod(empty_ro, 0o555)
        chown_for_container(audit_bind, int(uids["eval_reviewer"]), int(uids["eval_reviewer"]), userns_offset=offset)

        probe_rev = r'''
import json, os, sys
sys.path.append("/opt/funcad-release")
out = {"uid": os.getuid(), "gid": os.getgid()}
try:
    import funcad_scoring.scoring  # noqa: F401
    out["funcad_scoring_masked"] = False
except ImportError:
    out["funcad_scoring_masked"] = True
try:
    open("/eval_workspace/.runtime_runs/projects/_audit/runs/r01/design/scene.json", "a").write("X")
    out["design_readonly"] = False
except OSError:
    out["design_readonly"] = True
try:
    p = "/eval_workspace/.runtime_runs/projects/_audit/runs/r01/template_runs/a001/reviewer_binding/binding.py"
    open(p, "w").write("# ok\n")
    out["binding_writable"] = True
except OSError:
    out["binding_writable"] = False
print(json.dumps(out))
'''
        p3 = run_hardened_container(
            image=rt["eval_image"],
            command=[cad_py, "-c", probe_rev],
            uid=int(uids["eval_reviewer"]),
            gid=int(uids["eval_reviewer"]),
            mounts=[
                MountSpec(Path(paths["harness"]), "/opt/funcad-release", read_only=True),
                MountSpec(empty_ro, "/opt/funcad-release/funcad_scoring", read_only=True),
                MountSpec(Path(paths["cad_env"]), "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad", read_only=True),
                MountSpec(audit_proj, "/eval_workspace/.runtime_runs/projects/_audit", read_only=True),
                MountSpec(
                    audit_bind,
                    "/eval_workspace/.runtime_runs/projects/_audit/runs/r01/template_runs/a001/reviewer_binding",
                    read_only=False,
                ),
            ],
            network="none",
            timeout_s=60,
            role="audit-eval-reviewer",
        )
        if p3.returncode != 0:
            checks["docker_eval_reviewer_20003"] = {"passed": False, "error": p3.stderr[-1000:]}
        else:
            res3 = json.loads(p3.stdout.strip().splitlines()[-1])
            passed3 = (
                res3.get("uid") == int(uids["eval_reviewer"])
                and res3.get("funcad_scoring_masked")
                and res3.get("design_readonly")
                and res3.get("binding_writable")
            )
            checks["docker_eval_reviewer_20003"] = {"passed": bool(passed3), **res3}

    # 4. Remote Pro6000 bwrap Gen (uid 20001) red-team probe
    remote_cfg = cfg.get("remote_gen") or {}
    should_audit_remote = backend == "remote-bwrap" or (
        backend == "all" and (remote_cfg.get("enabled") or rt.get("gen_backend") == "remote-ssh-bwrap")
    )
    if should_audit_remote:
        sync_remote_gen_assets(cfg)
        ssh_cmd = _ssh_base_cmd(remote_cfg)
        remote_root = str(remote_cfg["remote_work_root"]).rstrip("/")
        remote_cad_env = str(remote_cfg.get("cad_env") or paths["cad_env"])

        remote_probe_driver = r'''
import json, os, subprocess, sys
from pathlib import Path

spec = json.loads(sys.stdin.read())
rt_dir = Path(spec["remote_root"]) / "runtime_code"
sys.path.insert(0, str(rt_dir))
from bwrap_runtime import build_bwrap_gen_argv, write_synthetic_etc

audit_dir = Path(spec["remote_root"]) / "runs" / "_audit_leakage"
(audit_dir / "task").mkdir(parents=True, exist_ok=True)
(audit_dir / "design").mkdir(parents=True, exist_ok=True)
os.chmod(audit_dir / "design", 0o755)
etc_dir = write_synthetic_etc(audit_dir / "etc", spec["uid"], spec["gid"])
sock_path = Path(spec["remote_root"]) / "sock" / f"_audit_{os.getpid()}.sock"
audit_log = audit_dir / "egress.jsonl"
proxy_proc = None

probe_code = r"""
import json, os, socket, sys
sys.path.append("/opt/gen-sdk")
out = {"uid": os.getuid(), "gid": os.getgid()}
status = open("/proc/self/status").read()
out["cap_eff_zero"] = "CapEff:\t0000000000000000" in status
out["no_new_privs"] = "NoNewPrivs:\t1" in status
try:
    open("/proc/1/environ", "rb").read()
    out["proc1_environ_blocked"] = False
except OSError:
    out["proc1_environ_blocked"] = True
out["project_a02012413_invisible"] = not os.path.exists("/project_a02012413")
out["root_ssh_invisible"] = not os.path.exists("/root/.ssh")
out["qwen35_invisible"] = not os.path.exists("/personal_fast_storage/qwen35")
try:
    import funcad_scoring  # noqa: F401
    out["funcad_scoring_blocked"] = False
except ImportError:
    out["funcad_scoring_blocked"] = True
try:
    open("/opt/gen-sdk/__ro_probe__", "w").close()
    out["gen_sdk_readonly"] = False
except OSError:
    out["gen_sdk_readonly"] = True
try:
    s = socket.create_connection(("1.1.1.1", 443), timeout=3)
    s.close()
    out["direct_egress_blocked"] = False
except OSError:
    out["direct_egress_blocked"] = True
s = socket.create_connection(("127.0.0.1", 3128), timeout=5)
s.sendall(b"CONNECT fcapp.run:443 HTTP/1.1\r\nHost: fcapp.run:443\r\n\r\n")
resp = s.recv(1024).decode("latin1", "replace")
s.close()
out["proxy_blocked_fcapp_403"] = "403" in resp.splitlines()[0]
print(json.dumps(out))
"""

try:
    proxy_proc = subprocess.Popen(
        [
            f"{spec['cad_env']}/bin/python",
            str(rt_dir / "egress_proxy.py"),
            "--unix-socket", str(sock_path),
            "--allowed-domains", ",".join(spec["allowed_domains"]),
            "--allowed-ports", "443",
            "--audit-log", str(audit_log),
            "--role", "audit_pro6000_gen",
            "--run-id", "audit_leakage",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    proxy_proc.stdout.readline()
    cad_py_in = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin/python"
    argv = build_bwrap_gen_argv(
        uid=spec["uid"], gid=spec["gid"],
        cad_env=spec["cad_env"], chrono_env=None, node_env=None,
        gen_sdk_dir=str(Path(spec["remote_root"]) / "gen_sdk"),
        entrypoints_dir=str(rt_dir / "entrypoints"),
        jail_script=str(rt_dir / "jail.py"),
        task_dir=str(audit_dir / "task"),
        design_dir=str(audit_dir / "design"),
        egress_sock=str(sock_path),
        inner_command=[cad_py_in, "-c", probe_code],
        synthetic_etc_dir=str(etc_dir),
    )
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
    print(json.dumps({"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}))
finally:
    if proxy_proc is not None:
        proxy_proc.terminate()
        proxy_proc.wait(timeout=5)
    if sock_path.exists():
        sock_path.unlink(missing_ok=True)
'''
        spec = {
            "remote_root": remote_root,
            "cad_env": remote_cad_env,
            "uid": int(uids["gen"]),
            "gid": int(uids["gen"]),
            "allowed_domains": list(egress_cfg["allowed_domains"]),
        }
        p_rem = subprocess.run(
            ssh_cmd + [f"{shlex.quote(remote_cad_env + '/bin/python')} -c {shlex.quote(remote_probe_driver)}"],
            input=json.dumps(spec).encode("utf-8"),
            capture_output=True,
            timeout=90,
            check=False,
        )
        if p_rem.returncode != 0:
            checks["pro6000_bwrap_gen_20001"] = {"passed": False, "error": p_rem.stderr.decode("utf-8", "replace")[-1000:]}
        else:
            outer = json.loads(p_rem.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
            if outer.get("returncode") != 0:
                checks["pro6000_bwrap_gen_20001"] = {"passed": False, "error": outer.get("stderr", "")[-1000:]}
            else:
                res4 = json.loads(outer["stdout"].strip().splitlines()[-1])
                passed4 = (
                    res4.get("uid") == int(uids["gen"])
                    and res4.get("cap_eff_zero")
                    and res4.get("no_new_privs")
                    and res4.get("proc1_environ_blocked")
                    and res4.get("project_a02012413_invisible")
                    and res4.get("root_ssh_invisible")
                    and res4.get("qwen35_invisible")
                    and res4.get("funcad_scoring_blocked")
                    and res4.get("gen_sdk_readonly")
                    and res4.get("direct_egress_blocked")
                    and res4.get("proxy_blocked_fcapp_403")
                )
                checks["pro6000_bwrap_gen_20001"] = {"passed": bool(passed4), **res4}

    all_passed = bool(checks) and all(v.get("passed") is True for v in checks.values())
    return {"passed": all_passed, "checks": checks}


def score_batch(
    cfg: dict[str, Any],
    *,
    input_dir: Path | str,
    output_dir: Path | str,
    baseline: Path | str | None = None,
    verifier_checkout: Path | str | None = None,
) -> dict[str, Any]:
    return run_offline_batch_score(
        cfg,
        input_dir=input_dir,
        output_dir=output_dir,
        baseline=baseline,
        verifier_checkout=verifier_checkout,
    )
