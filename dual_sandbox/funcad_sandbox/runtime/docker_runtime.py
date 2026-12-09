"""Hardened Docker Engine runtime wrapper with userns-remap awareness,
strict --internal network assertion, 0600 env-file secret passing,
resource limits, and orphan-container cleanup on timeout."""
from __future__ import annotations

import json
import os
import secrets
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class DockerRuntimeError(RuntimeError):
    """Raised when a hardened Docker operation fails."""


@dataclass(frozen=True)
class MountSpec:
    source: Path
    target: str
    read_only: bool = True


_CACHED_USERNS_OFFSET: int | None = None


def detect_userns_offset(configured: int = -1) -> int:
    """Detect Docker userns-remap UID/GID offset (e.g. 165536 on A100, 0 on standard Docker)."""
    global _CACHED_USERNS_OFFSET
    if configured >= 0:
        return int(configured)
    if _CACHED_USERNS_OFFSET is not None:
        return _CACHED_USERNS_OFFSET

    offset = 0
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.DockerRootDir}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        root_dir = (proc.stdout or "").strip()
        base = os.path.basename(root_dir.rstrip("/"))
        parts = base.split(".")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            offset = int(parts[0])
    except (OSError, subprocess.SubprocessError):
        offset = 0
    _CACHED_USERNS_OFFSET = offset
    return offset


def chown_for_container(
    path: Path | str,
    uid: int,
    gid: int,
    *,
    userns_offset: int = 0,
    recursive: bool = True,
    dir_mode: int | None = None,
) -> None:
    """Chown a host path to match a container UID:GID under Docker userns-remap."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    p = Path(path)
    if not p.exists() or p.is_symlink():
        return
    host_uid = int(userns_offset) + int(uid)
    host_gid = int(userns_offset) + int(gid)
    os.chown(p, host_uid, host_gid)
    if dir_mode is not None and p.is_dir():
        os.chmod(p, dir_mode)
    if recursive and p.is_dir():
        for base, dirs, files in os.walk(p, followlinks=False):
            bpath = Path(base)
            for d in dirs:
                dp = bpath / d
                if not dp.is_symlink():
                    os.chown(dp, host_uid, host_gid)
            for f in files:
                fp = bpath / f
                if not fp.is_symlink():
                    os.chown(fp, host_uid, host_gid)


def ensure_internal_network(name: str, subnet: str, gateway: str) -> dict[str, Any]:
    """Ensure a Docker bridge network exists AND assert Internal == True."""
    inspect = subprocess.run(
        ["docker", "network", "inspect", name],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if inspect.returncode != 0:
        create = subprocess.run(
            [
                "docker",
                "network",
                "create",
                "--driver",
                "bridge",
                "--internal",
                "--subnet",
                subnet,
                "--gateway",
                gateway,
                name,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if create.returncode != 0:
            raise DockerRuntimeError(
                f"Failed to create internal Docker network {name!r}: {create.stderr.strip()}"
            )
        inspect = subprocess.run(
            ["docker", "network", "inspect", name],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )

    data = json.loads(inspect.stdout)
    if not isinstance(data, list) or not data:
        raise DockerRuntimeError(f"Empty docker network inspect output for {name!r}")
    info = data[0]
    if info.get("Internal") is not True:
        raise DockerRuntimeError(
            f"Security violation: Docker network {name!r} is NOT internal (Internal={info.get('Internal')!r})"
        )
    return info


def _validate_mounts(mounts: list[MountSpec]) -> None:
    for m in mounts:
        src = Path(m.source)
        if src.is_symlink():
            raise DockerRuntimeError(f"Refusing to mount symlink path into container: {src}")
        if not src.exists():
            raise DockerRuntimeError(f"Mount source does not exist: {src}")
        if not m.target.startswith("/"):
            raise DockerRuntimeError(f"Container mount target must be absolute: {m.target!r}")


def run_hardened_container(
    *,
    image: str,
    command: list[str],
    uid: int,
    gid: int,
    mounts: list[MountSpec],
    network: str = "none",
    env: dict[str, str] | None = None,
    workdir: str | None = None,
    cpus: float = 4.0,
    memory: str = "16g",
    pids_limit: int = 512,
    timeout_s: int = 3600,
    role: str = "worker",
    tmpfs_tmp_size: str = "1g",
    tmpfs_home_size: str = "256m",
    extra_tmpfs: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a command inside a hardened read-only Docker container."""
    _validate_mounts(mounts)
    cname = f"funcad-{role}-{os.getpid()}-{secrets.token_hex(4)}"

    env_file_path: Path | None = None
    try:
        cmd: list[str] = [
            "docker",
            "run",
            "--rm",
            "--init",
            "--name",
            cname,
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--cpus",
            str(cpus),
            "--memory",
            str(memory),
            "--pids-limit",
            str(int(pids_limit)),
            "--user",
            f"{int(uid)}:{int(gid)}",
            "--network",
            network,
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,nodev,mode=1777,size={tmpfs_tmp_size}",
            "--tmpfs",
            f"/sandbox_home:rw,nosuid,nodev,mode=1777,size={tmpfs_home_size}",
        ]
        for tspec in extra_tmpfs or []:
            cmd.extend(["--tmpfs", tspec])

        if workdir:
            cmd.extend(["-w", workdir])

        for m in mounts:
            src_str = str(Path(m.source).resolve())
            mode = "ro" if m.read_only else "rw"
            cmd.extend(["-v", f"{src_str}:{m.target}:{mode}"])

        eff_threads = str(max(1, min(4, int(float(cpus) or 4))))
        merged_env: dict[str, str] = {
            "OPENBLAS_NUM_THREADS": eff_threads,
            "OMP_NUM_THREADS": eff_threads,
            "MKL_NUM_THREADS": eff_threads,
            "NUMEXPR_NUM_THREADS": eff_threads,
            "VECLIB_MAXIMUM_THREADS": eff_threads,
        }
        if env:
            merged_env.update(env)

        if merged_env:
            fd, tmp_name = tempfile.mkstemp(prefix="funcad_env_", suffix=".env")
            env_file_path = Path(tmp_name)
            try:
                os.chmod(env_file_path, stat.S_IRUSR | stat.S_IWUSR)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    for k, v in merged_env.items():
                        if "\n" in str(v) or "\r" in str(v):
                            raise DockerRuntimeError(f"Env value for {k!r} contains newline")
                        fh.write(f"{k}={v}\n")
            except BaseException:
                if env_file_path.exists():
                    env_file_path.unlink(missing_ok=True)
                raise
            cmd.extend(["--env-file", str(env_file_path)])

        cmd.append(image)
        cmd.extend(command)

        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            subprocess.run(
                ["docker", "rm", "-f", cname],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            raise DockerRuntimeError(
                f"Container {cname} ({role}) timed out after {timeout_s}s"
            ) from exc
    finally:
        if env_file_path is not None and env_file_path.exists():
            try:
                env_file_path.unlink()
            except OSError:
                pass
