"""Bubblewrap (bwrap) + jail.py isolated sandbox builder for Linux hosts without Docker
(specifically the Pro6000 Generation worker running as uid 20001).

Can execute either locally (if invoked on a Linux host with bwrap) or emit a
self-contained bwrap command for remote SSH execution on Pro6000.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any


class BwrapRuntimeError(RuntimeError):
    """Raised when a bwrap sandbox execution fails."""


def build_bwrap_gen_argv(
    *,
    uid: int,
    gid: int,
    cad_env: str,
    chrono_env: str | None,
    node_env: str | None,
    gen_sdk_dir: str,
    entrypoints_dir: str,
    jail_script: str,
    task_dir: str,
    design_dir: str,
    egress_sock: str | None,
    inner_command: list[str],
    env: dict[str, str] | None = None,
    as_gib: int = 64,
    fsize_gib: int = 8,
    nproc: int = 4096,
    proxy_port: int = 3128,
    synthetic_etc_dir: str | None = None,
) -> list[str]:
    """Construct a strict bwrap argv with isolated netns/pid/ipc/uts and minimal RO mounts.

    Crucially masks `/personal_fast_storage` with an empty tmpfs and bind-mounts ONLY the
    explicit FunCAD toolchain leaves (`funcad-cad`, optional `funcad-chrono`, `funcad-node`).
    Never exposes `/project_a02012413`, `/root`, host datasets, or `funcad_scoring`.
    """
    argv: list[str] = [
        "bwrap",
        "--clearenv",
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--uid", str(int(uid)),
        "--gid", str(int(gid)),
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-net",
        "--ro-bind", "/proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--tmpfs", "/sandbox_home",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind-try", "/bin", "/bin",
        "--ro-bind-try", "/sbin", "/sbin",
        "--ro-bind-try", "/lib", "/lib",
        "--ro-bind-try", "/lib64", "/lib64",
        "--dir", "/etc",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--ro-bind-try", "/etc/ld.so.conf", "/etc/ld.so.conf",
        "--ro-bind-try", "/etc/ld.so.conf.d", "/etc/ld.so.conf.d",
        "--ro-bind-try", "/etc/ssl", "/etc/ssl",
        "--ro-bind-try", "/etc/ca-certificates", "/etc/ca-certificates",
        "--ro-bind-try", "/etc/resolv.conf", "/etc/resolv.conf",
        "--ro-bind-try", "/etc/hosts", "/etc/hosts",
        "--ro-bind-try", "/etc/nsswitch.conf", "/etc/nsswitch.conf",
        "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
    ]
    if synthetic_etc_dir:
        argv.extend([
            "--ro-bind", f"{synthetic_etc_dir}/passwd", "/etc/passwd",
            "--ro-bind", f"{synthetic_etc_dir}/group", "/etc/group",
        ])

    # Mask /personal_fast_storage with an empty tmpfs and expose ONLY FunCAD toolchain leaves
    argv.extend([
        "--tmpfs", "/personal_fast_storage",
        "--perms", "0755", "--dir", "/personal_fast_storage/funcad-runtime",
        "--perms", "0755", "--dir", "/personal_fast_storage/funcad-runtime/mamba",
        "--perms", "0755", "--dir", "/personal_fast_storage/funcad-runtime/mamba/envs",
        "--ro-bind", cad_env, "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad",
    ])
    if chrono_env:
        argv.extend([
            "--ro-bind", chrono_env, "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-chrono",
        ])
    if node_env:
        argv.extend([
            "--ro-bind", node_env, "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-node",
        ])

    # Read-only Gen SDK (stripped of funcad_scoring/tests/examples) and entrypoints
    argv.extend([
        "--perms", "0755", "--dir", "/opt",
        "--ro-bind", gen_sdk_dir, "/opt/gen-sdk",
        "--ro-bind", entrypoints_dir, "/opt/entrypoints",
        "--ro-bind", jail_script, "/opt/jail.py",
        "--perms", "0755", "--dir", "/workspace",
        "--ro-bind", task_dir, "/workspace/task",
        "--bind", design_dir, "/workspace/design",
    ])

    net_mode = "none"
    if egress_sock:
        net_mode = "proxy"
        argv.extend([
            "--perms", "0755", "--dir", "/run",
            "--bind", egress_sock, "/run/egress.sock",
        ])

    path_parts = [
        "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin",
    ]
    if node_env:
        path_parts.append("/personal_fast_storage/funcad-runtime/mamba/envs/funcad-node/bin")
    path_parts.extend(["/usr/local/bin", "/usr/bin", "/bin"])

    base_env: dict[str, str] = {
        "HOME": "/sandbox_home",
        "TMPDIR": "/tmp",
        "USER": "gen_worker",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": ":".join(path_parts),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SIMREADY_CONTAINER_ISOLATION": "1",
        "SIMREADY_RENDER_LANG": "en",
        "QT_QPA_PLATFORM": "offscreen",
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "PYTHONPATH": "/opt/gen-sdk",
    }
    if env:
        base_env.update({str(k): str(v) for k, v in env.items()})

    for k, v in sorted(base_env.items()):
        argv.extend(["--setenv", k, v])

    argv.extend(["--chdir", "/workspace/design"])

    # Execute jail.py using the sandboxed cad Python to drop privileges, set rlimits & proxy bridge
    cad_py = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad/bin/python"
    argv.extend([
        "--",
        cad_py,
        "/opt/jail.py",
        "--uid", str(int(uid)),
        "--gid", str(int(gid)),
        "--net", net_mode,
        "--proxy-port", str(int(proxy_port)),
        "--as-gib", str(int(as_gib)),
        "--fsize-gib", str(int(fsize_gib)),
        "--nproc", str(int(nproc)),
    ])
    if egress_sock:
        argv.extend(["--egress-sock", "/run/egress.sock"])
    argv.append("--")
    argv.extend(inner_command)
    return argv


def run_local_bwrap(argv: list[str], *, timeout_s: int = 3600) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BwrapRuntimeError(f"bwrap sandbox timed out after {timeout_s}s") from exc


def write_synthetic_etc(target_dir: Path, uid: int = 20001, gid: int = 20001) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "passwd").write_text(
        "root:x:0:0:root:/root:/bin/bash\n"
        f"gen_worker:x:{uid}:{gid}:gen_worker:/sandbox_home:/bin/bash\n"
        "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n",
        encoding="utf-8",
    )
    (target_dir / "group").write_text(
        "root:x:0:\n"
        f"gen_worker:x:{gid}:\n"
        "nogroup:x:65534:\n",
        encoding="utf-8",
    )
    os.chmod(target_dir / "passwd", 0o444)
    os.chmod(target_dir / "group", 0o444)
    return target_dir
