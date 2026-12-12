"""Dual-Sandbox Physical Isolation Backends for V5 `cad_harness`.

Bridges the V5 6-Layer `SandboxBackend` abstraction onto the production two-machine
physical isolation topology:
  - `RemotePro6000BwrapBackend` (`isolation_level = "remote_pro6000_bwrap_airgap"`):
      A100 -> one-way SSH -> Pro6000 `bwrap` (`--unshare-user --uid 20001 --unshare-net
      --unshare-ipc --unshare-uts --clearenv`, `--tmpfs /personal_fast_storage` masking,
      read-only `funcad-cad`) + `jail.py` (`CapEff=0`, `NoNewPrivs=1`, `setrlimit`).
      Used for untrusted Generation-side geometry inspection & Layer 4 Verify.
  - `A100DockerAirGapBackend` (`isolation_level = "docker_airgap"`):
      A100 hardened Docker Engine (`--network none --read-only --cap-drop ALL
      --security-opt no-new-privileges:true --user 20002:20002 --cpus --memory --pids-limit`)
      with automatic `userns-remap` offset detection, safe read-only staging, ownership
      handoff/reclaim, and timeout orphan-container cleanup (`docker rm -f`).
      Used for Stage 5A UntrustedReplay STEP export (and single-host Docker Gen fallback).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import tomllib
from typing import Any, Sequence

from .layer3_runner import SandboxBackend, SandboxExecutionResult

ME_HARNESS_ROOT = Path(__file__).resolve().parents[2]
DUAL_SANDBOX_ROOT = ME_HARNESS_ROOT / "dual_sandbox"
DEFAULT_DUAL_SANDBOX_CONFIG = DUAL_SANDBOX_ROOT / "config" / "sandbox.default.toml"
JAIL_SCRIPT_PATH = DUAL_SANDBOX_ROOT / "funcad_sandbox" / "runtime" / "jail.py"

FORBIDDEN_UNTRUSTED_NAMES: frozenset[str] = frozenset({
    "private",
    "contract.json",
    "judge_spec.sha256",
    "funcad_scoring",
    "layer5b_judge.py",
})

_CACHED_DOCKER_USERNS_OFFSET: int | None = None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_rel(base_dir: Path, raw: str) -> str:
    if not raw:
        return ""
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def load_dual_sandbox_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load `sandbox.default.toml` merged with an optional runtime TOML/JSON (e.g. `sandbox.pro6000_a100.toml`)."""
    cfg: dict[str, Any] = {}
    if DEFAULT_DUAL_SANDBOX_CONFIG.is_file():
        cfg = tomllib.loads(DEFAULT_DUAL_SANDBOX_CONFIG.read_bytes().decode("utf-8"))
    base_dir = DUAL_SANDBOX_ROOT

    if config_path is not None:
        cp = Path(config_path).resolve()
        raw = cp.read_bytes()
        data = json.loads(raw.decode("utf-8")) if cp.suffix.lower() == ".json" else tomllib.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Dual-sandbox config must be a mapping: {cp}")
        cfg = _deep_merge(cfg, data)
        base_dir = cp.parent.parent if cp.parent.name == "config" else cp.parent

    if overrides:
        cfg = _deep_merge(cfg, overrides)

    paths = cfg.setdefault("paths", {})
    for key in ("harness", "vaults", "credentials_dir"):
        if paths.get(key):
            paths[key] = _resolve_rel(base_dir, str(paths[key]))
    paths.setdefault("harness", str(ME_HARNESS_ROOT))
    paths.setdefault("ds_root", str(DUAL_SANDBOX_ROOT))
    paths.setdefault("cad_env", "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad")
    return cfg


def redact_dual_sandbox_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return safe provenance metadata without leaking credentials or host private key paths."""
    rt = cfg.get("runtime", {})
    rg = cfg.get("remote_gen", {})
    uids = cfg.get("uids", {})
    return {
        "gen_backend": str(rt.get("gen_backend", "docker")),
        "eval_backend": str(rt.get("eval_backend", "docker")),
        "gen_image": str(rt.get("gen_image", "funcad-gen:v1")),
        "eval_image": str(rt.get("eval_image", "funcad-eval:v1")),
        "remote_gen_enabled": bool(rg.get("enabled", False)),
        "remote_gen_configured": bool(str(rg.get("host", "")).strip()),
        "gen_uid": int(uids.get("gen", 20001)),
        "eval_compute_uid": int(uids.get("eval_compute", 20002)),
    }


def assert_no_private_exposure(
    paths: Sequence[Path | str],
    *,
    sandbox_label: str,
    allow_missing: bool = False,
) -> None:
    """Hard security barrier preventing any `private/`, judge contract, or symlink from entering a sandbox."""
    for raw in paths:
        p = Path(raw)
        if p.is_symlink():
            raise PermissionError(f"Refusing to expose symlink into {sandbox_label}: {p}")
        parts_lower = {part.lower() for part in p.parts}
        if "private" in parts_lower or p.name.lower() in FORBIDDEN_UNTRUSTED_NAMES:
            raise PermissionError(f"Refusing to bind private/judge path into {sandbox_label}: {p}")
        if p.exists():
            if p.is_dir():
                for forbidden in ("contract.json", "judge_spec.sha256"):
                    if (p / forbidden).exists():
                        raise PermissionError(
                            f"Refusing to bind directory containing `{forbidden}` into {sandbox_label}: {p}"
                        )
                # Guard against symlinks inside directory trees
                for base, dirs, files in os.walk(p, followlinks=False):
                    bpath = Path(base)
                    for name in list(dirs) + list(files):
                        low = name.lower()
                        if low in FORBIDDEN_UNTRUSTED_NAMES:
                            raise PermissionError(
                                f"Refusing to bind tree containing `{name}` into {sandbox_label}: {bpath / name}"
                            )
                        if (bpath / name).is_symlink():
                            raise PermissionError(
                                f"Refusing to bind tree containing symlink into {sandbox_label}: {bpath / name}"
                            )
        elif not allow_missing:
            raise FileNotFoundError(f"Sandbox bind path does not exist for {sandbox_label}: {p}")


def detect_docker_userns_offset(configured: int = -1, docker_bin: str = "docker") -> int:
    """Detect Docker userns-remap UID/GID offset (e.g. 165536 on A100, 0 on standard Docker)."""
    global _CACHED_DOCKER_USERNS_OFFSET
    if configured >= 0:
        return int(configured)
    if _CACHED_DOCKER_USERNS_OFFSET is not None:
        return _CACHED_DOCKER_USERNS_OFFSET

    offset = 0
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.DockerRootDir}}"],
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
    _CACHED_DOCKER_USERNS_OFFSET = offset
    return offset


def _chown_tree(path: Path, host_uid: int, host_gid: int, *, dir_mode: int | None = None) -> None:
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    if not path.exists() or path.is_symlink():
        return
    os.chown(path, host_uid, host_gid)
    if dir_mode is not None and path.is_dir():
        os.chmod(path, dir_mode)
    if path.is_dir():
        for base, dirs, files in os.walk(path, followlinks=False):
            bpath = Path(base)
            for d in dirs:
                dp = bpath / d
                if not dp.is_symlink():
                    os.chown(dp, host_uid, host_gid)
            for f in files:
                fp = bpath / f
                if not fp.is_symlink():
                    os.chown(fp, host_uid, host_gid)


def _is_world_readable_tree(path: Path) -> bool:
    """Return True if path (and directory contents) already have o+r (and o+x for dirs)."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    if path.is_file():
        return bool(st.st_mode & stat.S_IROTH)
    if path.is_dir():
        if (st.st_mode & (stat.S_IROTH | stat.S_IXOTH)) != (stat.S_IROTH | stat.S_IXOTH):
            return False
        for base, dirs, files in os.walk(path, followlinks=False):
            bpath = Path(base)
            for d in dirs:
                dst = os.stat(bpath / d)
                if (dst.st_mode & (stat.S_IROTH | stat.S_IXOTH)) != (stat.S_IROTH | stat.S_IXOTH):
                    return False
            for f in files:
                fst = os.stat(bpath / f)
                if not (fst.st_mode & stat.S_IROTH):
                    return False
        return True
    return False


def _stage_ro_copy(src: Path, stage_root: Path, slot_name: str) -> Path:
    """Copy a private-mode host file/dir into a world-readable read-only staging slot."""
    dst = stage_root / slot_name
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=False)
        for base, dirs, files in os.walk(dst, followlinks=False):
            bpath = Path(base)
            os.chmod(bpath, 0o555)
            for d in dirs:
                os.chmod(bpath / d, 0o555)
            for f in files:
                os.chmod(bpath / f, 0o444)
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o444)
    return dst


class A100DockerAirGapBackend(SandboxBackend):
    """Hardened A100 Docker air-gap backend with `userns-remap`, `--network none`, and resource limits.

    Compatible with `funcad-eval:v1` / `funcad-gen:v1` images mounting the host FunCAD mamba
    CAD environment read-only, as well as self-contained images (`cad_env=None`).
    """

    isolation_level = "docker_airgap"

    def __init__(
        self,
        *,
        image: str = "funcad-eval:v1",
        cad_env: Path | str | None = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad",
        uid: int = 20002,
        gid: int = 20002,
        userns_offset: int = -1,
        cpus: float = 4.0,
        memory: str = "16g",
        pids_limit: int = 512,
        docker_bin: str = "docker",
        role: str = "v5-eval",
    ) -> None:
        self.image = str(image)
        self.cad_env = Path(cad_env) if cad_env else None
        self.uid = int(uid)
        self.gid = int(gid)
        self.configured_userns_offset = int(userns_offset)
        self.cpus = float(cpus)
        self.memory = str(memory)
        self.pids_limit = int(pids_limit)
        self.docker_bin = str(docker_bin)
        self.role = str(role)

    @classmethod
    def from_dual_sandbox_config(
        cls,
        cfg: dict[str, Any],
        *,
        role: str = "eval_compute",
    ) -> "A100DockerAirGapBackend":
        rt = cfg.get("runtime", {})
        paths = cfg.get("paths", {})
        uids = cfg.get("uids", {})
        limits = cfg.get("limits", {})
        is_gen = role == "gen"
        uid = int(uids.get("gen", 20001) if is_gen else uids.get("eval_compute", 20002))
        image = str(rt.get("gen_image", "funcad-gen:v1") if is_gen else rt.get("eval_image", "funcad-eval:v1"))
        return cls(
            image=image,
            cad_env=paths.get("cad_env") or None,
            uid=uid,
            gid=uid,
            userns_offset=int(rt.get("docker_userns_offset", -1)),
            cpus=float(limits.get("cpus", 4.0)),
            memory=str(limits.get("memory", "16g")),
            pids_limit=int(limits.get("pids_limit", 512)),
            role=f"v5-{role}",
        )

    def _python_guest_bin(self) -> str:
        if self.cad_env is not None:
            return f"{self.cad_env.as_posix().rstrip('/')}/bin/python"
        return "python"

    def build_command(
        self,
        script_guest_path: str,
        args: Sequence[str] = (),
        *,
        ro_binds: dict[Path, str] | None = None,
        rw_binds: dict[Path, str] | None = None,
        pythonpath_guest_dirs: Sequence[str] = (),
        timeout_s: int = 90,
        container_name: str | None = None,
    ) -> list[str]:
        all_paths = list((ro_binds or {}).keys()) + list((rw_binds or {}).keys())
        assert_no_private_exposure(all_paths, sandbox_label="A100DockerAirGapBackend", allow_missing=True)

        cname = container_name or f"funcad-{self.role}-{os.getpid()}-{secrets.token_hex(4)}"
        cmd = [
            self.docker_bin,
            "run",
            "--rm",
            "--init",
            "--name",
            cname,
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--cpus",
            str(self.cpus),
            "--memory",
            self.memory,
            "--pids-limit",
            str(self.pids_limit),
            "--user",
            f"{self.uid}:{self.gid}",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,mode=1777,size=1g",
            "--tmpfs",
            "/sandbox_home:rw,nosuid,nodev,mode=1777,size=256m",
            "-e",
            "HOME=/sandbox_home",
            "-e",
            "TMPDIR=/tmp",
            "-e",
            "XDG_CONFIG_HOME=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONNOUSERSITE=1",
            "-e",
            "QT_QPA_PLATFORM=offscreen",
            "-e",
            "MPLBACKEND=Agg",
            "-e",
            "OPENBLAS_NUM_THREADS=2",
            "-e",
            "OMP_NUM_THREADS=2",
        ]
        if pythonpath_guest_dirs:
            cmd.extend(["-e", f"PYTHONPATH={':'.join(pythonpath_guest_dirs)}"])
        if self.cad_env is not None:
            cad_str = str(self.cad_env)
            cmd.extend(["-v", f"{cad_str}:{cad_str}:ro"])
        for host_p, guest_p in (ro_binds or {}).items():
            cmd.extend(["-v", f"{Path(host_p).resolve()}:{guest_p}:ro"])
        for host_p, guest_p in (rw_binds or {}).items():
            cmd.extend(["-v", f"{Path(host_p).resolve()}:{guest_p}:rw"])
        cmd.extend([self.image, self._python_guest_bin(), "-u", script_guest_path, *[str(a) for a in args]])
        return cmd

    def run_python(
        self,
        script_path: Path,
        args: Sequence[str] = (),
        *,
        ro_binds: dict[Path, str] | None = None,
        rw_binds: dict[Path, str] | None = None,
        pythonpath_dirs: Sequence[Path] = (),
        timeout_s: int = 90,
        cwd: Path | None = None,
    ) -> SandboxExecutionResult:
        if shutil.which(self.docker_bin) is None:
            raise RuntimeError("Docker binary not available in PATH.")

        script_src = Path(script_path)
        assert_no_private_exposure(
            [script_src, *list((ro_binds or {}).keys()), *list((rw_binds or {}).keys()), *list(pythonpath_dirs)],
            sandbox_label="A100DockerAirGapBackend",
            allow_missing=False,
        )
        if self.cad_env is not None and not self.cad_env.is_dir():
            raise FileNotFoundError(f"Configured cad_env does not exist: {self.cad_env}")

        offset = detect_docker_userns_offset(self.configured_userns_offset, self.docker_bin)
        host_container_uid = offset + self.uid
        host_container_gid = offset + self.gid
        orig_uid = os.geteuid() if hasattr(os, "geteuid") else 0
        orig_gid = os.getegid() if hasattr(os, "getegid") else 0

        cname = f"funcad-{self.role}-{os.getpid()}-{secrets.token_hex(4)}"
        rw_hosts = [Path(p).resolve() for p in (rw_binds or {}).keys()]
        for rw_p in rw_hosts:
            rw_p.mkdir(parents=True, exist_ok=True)
            _chown_tree(rw_p, host_container_uid, host_container_gid, dir_mode=0o755)

        t0 = time.perf_counter()
        stage_dir = Path(tempfile.mkdtemp(prefix="v5_docker_stage_"))
        try:
            os.chmod(stage_dir, 0o755)
            staged_ro: dict[Path, str] = {}

            def _bind_ro(host_p: Path, guest_p: str, slot: str) -> None:
                rp = host_p.resolve()
                if _is_world_readable_tree(rp):
                    staged_ro[rp] = guest_p
                else:
                    staged_ro[_stage_ro_copy(rp, stage_dir, slot)] = guest_p

            script_guest = f"/sandbox_bin/{script_src.name}"
            _bind_ro(script_src, script_guest, f"script_{script_src.name}")

            for idx, (hp, gp) in enumerate((ro_binds or {}).items()):
                _bind_ro(Path(hp), gp, f"ro_{idx}_{Path(hp).name}")

            guest_pypaths: list[str] = []
            for idx, pp in enumerate(pythonpath_dirs):
                gp = f"/pypath_{idx}"
                _bind_ro(Path(pp), gp, f"pypath_{idx}_{Path(pp).name}")
                guest_pypaths.append(gp)

            cmd = self.build_command(
                script_guest,
                args,
                ro_binds=staged_ro,
                rw_binds={Path(k).resolve(): v for k, v in (rw_binds or {}).items()},
                pythonpath_guest_dirs=guest_pypaths,
                timeout_s=timeout_s,
                container_name=cname,
            )

            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
                dt = time.perf_counter() - t0
                return SandboxExecutionResult(
                    ok=proc.returncode == 0,
                    returncode=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    elapsed_s=round(dt, 3),
                    timed_out=False,
                    isolation_level=self.isolation_level,
                    command_preview=tuple(cmd[:18]),
                )
            except subprocess.TimeoutExpired as exc:
                subprocess.run(
                    [self.docker_bin, "rm", "-f", cname],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                dt = time.perf_counter() - t0
                return SandboxExecutionResult(
                    ok=False,
                    returncode=124,
                    stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    stderr=f"TimeoutExpired after {timeout_s}s",
                    elapsed_s=round(dt, 3),
                    timed_out=True,
                    isolation_level=self.isolation_level,
                    command_preview=tuple(cmd[:18]),
                )
        finally:
            # Reclaim rw_binds ownership for host Stage 5B / cleanup
            for rw_p in rw_hosts:
                try:
                    _chown_tree(rw_p, orig_uid, orig_gid, dir_mode=0o755)
                except OSError:
                    pass
            # Make staged read-only dirs writable before rmtree
            for base, dirs, files in os.walk(stage_dir, topdown=False, followlinks=False):
                bpath = Path(base)
                for f in files:
                    try:
                        os.chmod(bpath / f, 0o600)
                    except OSError:
                        pass
                for d in dirs:
                    try:
                        os.chmod(bpath / d, 0o700)
                    except OSError:
                        pass
                try:
                    os.chmod(bpath, 0o700)
                except OSError:
                    pass
            shutil.rmtree(stage_dir, ignore_errors=True)


def _tar_bytes_for_binds(entries: Sequence[tuple[Path, str]]) -> bytes:
    """Pack host files/directories into a gzip tar stream, rejecting symlinks & private files."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for src, arc_prefix in entries:
            sp = Path(src).resolve()
            if sp.is_symlink():
                raise PermissionError(f"Refusing to tar symlink for Pro6000 push: {sp}")
            if sp.is_file():
                tf.add(sp, arcname=arc_prefix, recursive=False)
            elif sp.is_dir():
                for base, dirs, files in os.walk(sp, followlinks=False):
                    bpath = Path(base)
                    rel_base = bpath.relative_to(sp).as_posix()
                    kept: list[str] = []
                    for d in sorted(dirs):
                        if d in ("__pycache__", ".git", ".pytest_cache"):
                            continue
                        if d.lower() in FORBIDDEN_UNTRUSTED_NAMES:
                            raise PermissionError(f"Refusing to push forbidden dir `{d}` to Pro6000")
                        if (bpath / d).is_symlink():
                            raise PermissionError(f"Refusing to push symlink dir `{bpath / d}` to Pro6000")
                        kept.append(d)
                    dirs[:] = kept
                    for f in sorted(files):
                        if f.endswith(".pyc"):
                            continue
                        if f.lower() in FORBIDDEN_UNTRUSTED_NAMES:
                            raise PermissionError(f"Refusing to push forbidden file `{f}` to Pro6000")
                        fp = bpath / f
                        if fp.is_symlink():
                            raise PermissionError(f"Refusing to push symlink file `{fp}` to Pro6000")
                        rel_f = f if rel_base == "." else f"{rel_base}/{f}"
                        tf.add(fp, arcname=f"{arc_prefix}/{rel_f}", recursive=False)
    return buf.getvalue()


def _safe_extract_remote_outputs(raw_gz: bytes, dst_dir: Path, *, reject_elf: bool = True) -> None:
    """Safely extract tar.gz returned from Pro6000 rw_binds (blocks traversal, symlinks, ELF)."""
    dst_root = dst_dir.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw_gz), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise PermissionError(f"Remote Pro6000 returned forbidden tar entry type: {member.name}")
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise PermissionError(f"Remote Pro6000 returned path traversal entry: {member.name}")
            target = (dst_root / member.name).resolve()
            if not target.is_relative_to(dst_root):
                raise PermissionError(f"Remote Pro6000 tar member escapes destination: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                data = extracted.read()
                if reject_elf and data[:4] == b"\x7fELF":
                    raise PermissionError(f"Remote Pro6000 returned forbidden ELF binary: {member.name}")
                target.write_bytes(data)


@dataclass(frozen=True)
class RemotePro6000Spec:
    host: str
    port: int = 22
    user: str = "root"
    ssh_key: str = ""
    known_hosts: str = ""
    remote_work_root: str = "/personal_fast_storage/funcad-gen-worker"
    cad_env: str = "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad"
    uid: int = 20001
    gid: int = 20001
    as_gib: int = 64
    fsize_gib: int = 8
    nproc: int = 4096


class RemotePro6000BwrapBackend(SandboxBackend):
    """Cross-machine Pro6000 bwrap + `jail.py` air-gap backend over one-way SSH from A100.

    Security invariants:
      1. One-way SSH push from A100 to Pro6000: NEVER pushes `private/`, `contract.json`,
         `judge_spec.sha256`, `funcad_scoring`, or `layer5b_judge.py`.
      2. Inside Pro6000: `bwrap --clearenv --die-with-parent --new-session --unshare-user
         --uid 20001 --gid 20001 --unshare-ipc --unshare-uts --unshare-net` masks
         `/personal_fast_storage` with an empty tmpfs and exposes ONLY read-only `funcad-cad`,
         staged `ro_binds`, and writable `rw_binds`.
      3. `jail.py` enforces `CapEff=0`, `NoNewPrivs=1`, `RLIMIT_AS/FSIZE/NPROC`, and `--net none`.
      4. Pulls back ONLY `rw_binds` outputs through a strict tar gatekeeper (blocks symlinks,
         path traversal, and ELF binaries) and wipes the remote ephemeral job directory.
    """

    isolation_level = "remote_pro6000_bwrap_airgap"

    def __init__(
        self,
        spec: RemotePro6000Spec,
        *,
        jail_script: Path = JAIL_SCRIPT_PATH,
        bwrap_bin: str = "bwrap",
        timeout_bin: str = "timeout",
    ) -> None:
        self.spec = spec
        self.jail_script = Path(jail_script)
        self.bwrap_bin = str(bwrap_bin)
        self.timeout_bin = str(timeout_bin)
        self._jail_synced_sha: str | None = None

    @classmethod
    def from_dual_sandbox_config(cls, cfg: dict[str, Any]) -> "RemotePro6000BwrapBackend":
        rg = cfg.get("remote_gen", {})
        paths = cfg.get("paths", {})
        uids = cfg.get("uids", {})
        limits = cfg.get("limits", {})
        host = str(rg.get("host") or "").strip()
        if not host:
            raise ValueError("remote_gen.host is empty; configure Pro6000 SSH host before creating RemotePro6000BwrapBackend")
        gen_uid = int(uids.get("gen", 20001))
        spec = RemotePro6000Spec(
            host=host,
            port=int(rg.get("port", 22)),
            user=str(rg.get("user") or "root"),
            ssh_key=str(rg.get("ssh_key") or ""),
            known_hosts=str(rg.get("known_hosts") or ""),
            remote_work_root=str(rg.get("remote_work_root") or "/personal_fast_storage/funcad-gen-worker").rstrip("/"),
            cad_env=str(rg.get("cad_env") or paths.get("cad_env") or "/personal_fast_storage/funcad-runtime/mamba/envs/funcad-cad"),
            uid=gen_uid,
            gid=gen_uid,
            as_gib=int(limits.get("address_space_gib", 64)),
            fsize_gib=int(limits.get("file_size_gib", 8)),
            nproc=int(limits.get("nproc", 4096)),
        )
        return cls(spec)

    def ssh_base_cmd(self) -> list[str]:
        cmd = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=15",
            "-p", str(self.spec.port),
        ]
        if self.spec.ssh_key:
            cmd.extend(["-i", self.spec.ssh_key])
        if self.spec.known_hosts:
            cmd.extend(["-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={self.spec.known_hosts}"])
        else:
            cmd.extend(["-o", "StrictHostKeyChecking=accept-new"])
        cmd.append(f"{self.spec.user}@{self.spec.host}")
        return cmd

    def build_remote_bwrap_argv(
        self,
        *,
        script_guest_path: str,
        args: Sequence[str] = (),
        remote_jail_script: str,
        remote_etc_dir: str,
        ro_binds: dict[str, str],
        rw_binds: dict[str, str],
        pythonpath_guest_dirs: Sequence[str] = (),
        timeout_s: int = 90,
    ) -> list[str]:
        """Build the Pro6000 `timeout + bwrap + jail.py --net none + python -u` argv list."""
        assert_no_private_exposure(
            [*list(ro_binds.keys()), *list(rw_binds.keys())],
            sandbox_label="RemotePro6000BwrapBackend",
            allow_missing=True,
        )
        cad_env = self.spec.cad_env.rstrip("/")
        cad_py = f"{cad_env}/bin/python"

        argv: list[str] = [
            self.timeout_bin,
            "--kill-after=5",
            f"{int(timeout_s)}s",
            self.bwrap_bin,
            "--clearenv",
            "--die-with-parent",
            "--new-session",
            "--unshare-user",
            "--uid", str(self.spec.uid),
            "--gid", str(self.spec.gid),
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
            "--ro-bind", f"{remote_etc_dir}/passwd", "/etc/passwd",
            "--ro-bind", f"{remote_etc_dir}/group", "/etc/group",
            # Mask /personal_fast_storage and expose ONLY funcad-cad read-only
            "--tmpfs", "/personal_fast_storage",
            "--perms", "0755", "--dir", "/personal_fast_storage/funcad-runtime",
            "--perms", "0755", "--dir", "/personal_fast_storage/funcad-runtime/mamba",
            "--perms", "0755", "--dir", "/personal_fast_storage/funcad-runtime/mamba/envs",
            "--ro-bind", cad_env, cad_env,
            "--perms", "0755", "--dir", "/opt",
            "--ro-bind", remote_jail_script, "/opt/jail.py",
            "--chdir", "/tmp",
            "--setenv", "HOME", "/sandbox_home",
            "--setenv", "TMPDIR", "/tmp",
            "--setenv", "XDG_CONFIG_HOME", "/tmp",
            "--setenv", "USER", "gen_worker",
            "--setenv", "LANG", "C.UTF-8",
            "--setenv", "LC_ALL", "C.UTF-8",
            "--setenv", "PATH", f"{cad_env}/bin:/usr/local/bin:/usr/bin:/bin",
            "--setenv", "PYTHONNOUSERSITE", "1",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "QT_QPA_PLATFORM", "offscreen",
            "--setenv", "MPLBACKEND", "Agg",
            "--setenv", "OPENBLAS_NUM_THREADS", "2",
            "--setenv", "OMP_NUM_THREADS", "2",
        ]
        if pythonpath_guest_dirs:
            argv.extend(["--setenv", "PYTHONPATH", ":".join(pythonpath_guest_dirs)])
        for remote_p, guest_p in ro_binds.items():
            argv.extend(["--ro-bind", remote_p, guest_p])
        for remote_p, guest_p in rw_binds.items():
            argv.extend(["--bind", remote_p, guest_p])

        argv.extend([
            "--remount-ro", "/",
            "--",
            cad_py,
            "/opt/jail.py",
            "--uid", str(self.spec.uid),
            "--gid", str(self.spec.gid),
            "--net", "none",
            "--as-gib", str(self.spec.as_gib),
            "--fsize-gib", str(self.spec.fsize_gib),
            "--nproc", str(self.spec.nproc),
            "--",
            cad_py,
            "-u",
            script_guest_path,
            *[str(a) for a in args],
        ])
        return argv

    def _ensure_remote_jail(self) -> str:
        if not self.jail_script.is_file():
            raise FileNotFoundError(f"jail.py not found at {self.jail_script}")
        raw = self.jail_script.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        remote_dir = f"{self.spec.remote_work_root}/v5_runtime"
        remote_jail = f"{remote_dir}/jail.py"
        if self._jail_synced_sha == sha:
            return remote_jail

        ssh_cmd = self.ssh_base_cmd()
        chk = subprocess.run(
            ssh_cmd + [f"cat {shlex.quote(remote_dir + '/.jail_sha256')} 2>/dev/null || true"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if chk.stdout.strip() != sha:
            push_cmd = (
                f"set -euo pipefail; "
                f"mkdir -p {shlex.quote(remote_dir)}; "
                f"cat > {shlex.quote(remote_jail + '.new')}; "
                f"chmod 0444 {shlex.quote(remote_jail + '.new')}; "
                f"mv {shlex.quote(remote_jail + '.new')} {shlex.quote(remote_jail)}; "
                f"printf '%s\\n' {shlex.quote(sha)} > {shlex.quote(remote_dir + '/.jail_sha256')}"
            )
            p = subprocess.run(ssh_cmd + [push_cmd], input=raw, capture_output=True, timeout=30, check=False)
            if p.returncode != 0:
                raise RuntimeError(
                    f"Failed syncing jail.py to Pro6000: {p.stderr.decode('utf-8', 'replace')}"
                )
        self._jail_synced_sha = sha
        return remote_jail

    def run_python(
        self,
        script_path: Path,
        args: Sequence[str] = (),
        *,
        ro_binds: dict[Path, str] | None = None,
        rw_binds: dict[Path, str] | None = None,
        pythonpath_dirs: Sequence[Path] = (),
        timeout_s: int = 90,
        cwd: Path | None = None,
    ) -> SandboxExecutionResult:
        script_src = Path(script_path)
        assert_no_private_exposure(
            [script_src, *list((ro_binds or {}).keys()), *list((rw_binds or {}).keys()), *list(pythonpath_dirs)],
            sandbox_label="RemotePro6000BwrapBackend",
            allow_missing=False,
        )

        remote_jail = self._ensure_remote_jail()
        ssh_cmd = self.ssh_base_cmd()
        job_id = f"v5_{os.getpid()}_{secrets.token_hex(6)}"
        remote_job_dir = f"{self.spec.remote_work_root}/v5_jobs/{job_id}"
        remote_in_dir = f"{remote_job_dir}/in"
        remote_out_dir = f"{remote_job_dir}/out"
        remote_etc_dir = f"{remote_job_dir}/etc"

        # Build tar payload of script + ro_binds + pythonpath_dirs
        tar_entries: list[tuple[Path, str]] = [(script_src, f"script/{script_src.name}")]
        remote_ro_binds: dict[str, str] = {f"{remote_in_dir}/script/{script_src.name}": f"/sandbox_bin/{script_src.name}"}

        for idx, (hp, gp) in enumerate((ro_binds or {}).items()):
            slot = f"ro_{idx}/{Path(hp).name}"
            tar_entries.append((Path(hp), slot))
            remote_ro_binds[f"{remote_in_dir}/{slot}"] = gp

        guest_pypaths: list[str] = []
        for idx, pp in enumerate(pythonpath_dirs):
            slot = f"pypath_{idx}/{Path(pp).name}"
            gp = f"/pypath_{idx}"
            tar_entries.append((Path(pp), slot))
            remote_ro_binds[f"{remote_in_dir}/{slot}"] = gp
            guest_pypaths.append(gp)

        rw_items: list[tuple[str, Path, str]] = []
        remote_rw_binds: dict[str, str] = {}
        for idx, (hp, gp) in enumerate((rw_binds or {}).items()):
            slot = f"rw_{idx}"
            rw_items.append((slot, Path(hp).resolve(), gp))
            remote_rw_binds[f"{remote_out_dir}/{slot}"] = gp

        payload_tar = _tar_bytes_for_binds(tar_entries)
        argv = self.build_remote_bwrap_argv(
            script_guest_path=f"/sandbox_bin/{script_src.name}",
            args=args,
            remote_jail_script=remote_jail,
            remote_etc_dir=remote_etc_dir,
            ro_binds=remote_ro_binds,
            rw_binds=remote_rw_binds,
            pythonpath_guest_dirs=guest_pypaths,
            timeout_s=timeout_s,
        )

        t0 = time.perf_counter()
        try:
            # 1. Push read-only inputs and create remote job layout
            rw_mkdirs = " ".join(shlex.quote(f"{remote_out_dir}/{slot}") for slot, _, _ in rw_items)
            push_script = (
                f"set -euo pipefail; "
                f"rm -rf {shlex.quote(remote_job_dir)}; "
                f"mkdir -p {shlex.quote(remote_in_dir)} {shlex.quote(remote_out_dir)} {shlex.quote(remote_etc_dir)} {rw_mkdirs}; "
                f"tar -C {shlex.quote(remote_in_dir)} -xzf -; "
                f"chmod -R a+rX {shlex.quote(remote_in_dir)}; "
                f"chmod 0755 {shlex.quote(remote_out_dir)} {rw_mkdirs}"
            )
            p_push = subprocess.run(ssh_cmd + [push_script], input=payload_tar, capture_output=True, timeout=60, check=False)
            if p_push.returncode != 0:
                raise RuntimeError(
                    f"Failed staging V5 job to Pro6000: {p_push.stderr.decode('utf-8', 'replace')}"
                )

            # 2. Execute bwrap + jail.py on Pro6000
            driver_spec = {
                "etc_dir": remote_etc_dir,
                "uid": self.spec.uid,
                "gid": self.spec.gid,
                "argv": argv,
                "timeout_s": int(timeout_s) + 15,
            }
            remote_driver = r'''
import json, os, subprocess, sys
from pathlib import Path

spec = json.loads(sys.stdin.read())
etc_dir = Path(spec["etc_dir"])
etc_dir.mkdir(parents=True, exist_ok=True)
(etc_dir / "passwd").write_text(
    "root:x:0:0:root:/root:/bin/bash\n"
    f"gen_worker:x:{spec['uid']}:{spec['gid']}:gen_worker:/sandbox_home:/bin/bash\n"
    "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n",
    encoding="utf-8",
)
(etc_dir / "group").write_text(
    "root:x:0:\n"
    f"gen_worker:x:{spec['gid']}:\n"
    "nogroup:x:65534:\n",
    encoding="utf-8",
)
os.chmod(etc_dir / "passwd", 0o444)
os.chmod(etc_dir / "group", 0o444)

try:
    proc = subprocess.run(spec["argv"], capture_output=True, text=True, timeout=spec["timeout_s"], check=False)
    print(json.dumps({
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "timed_out": proc.returncode == 124,
    }))
except subprocess.TimeoutExpired as exc:
    print(json.dumps({
        "returncode": 124,
        "stdout": exc.stdout if isinstance(exc.stdout, str) else "",
        "stderr": f"TimeoutExpired after {spec['timeout_s']}s",
        "timed_out": True,
    }))
'''
            cad_py = f"{self.spec.cad_env.rstrip('/')}/bin/python"
            p_run = subprocess.run(
                ssh_cmd + [f"{shlex.quote(cad_py)} -c {shlex.quote(remote_driver)}"],
                input=json.dumps(driver_spec).encode("utf-8"),
                capture_output=True,
                timeout=int(timeout_s) + 45,
                check=False,
            )
            dt = time.perf_counter() - t0
            if p_run.returncode != 0:
                return SandboxExecutionResult(
                    ok=False,
                    returncode=p_run.returncode,
                    stdout=p_run.stdout.decode("utf-8", errors="replace"),
                    stderr=p_run.stderr.decode("utf-8", errors="replace"),
                    elapsed_s=round(dt, 3),
                    timed_out=False,
                    isolation_level=self.isolation_level,
                    command_preview=tuple(argv[:18]),
                )

            lines = [ln for ln in p_run.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]
            payload = json.loads(lines[-1])

            # 3. Pull back rw_binds outputs safely
            for slot, host_dst, _ in rw_items:
                pull_cmd = f"tar -C {shlex.quote(remote_out_dir + '/' + slot)} -czf - ."
                p_pull = subprocess.run(
                    ssh_cmd + [pull_cmd],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=90,
                    check=False,
                )
                if p_pull.returncode != 0:
                    raise RuntimeError(
                        f"Failed pulling V5 output `{slot}` from Pro6000: "
                        f"{p_pull.stderr.decode('utf-8', 'replace')}"
                    )
                _safe_extract_remote_outputs(p_pull.stdout, host_dst, reject_elf=True)

            rc = int(payload.get("returncode", 1))
            return SandboxExecutionResult(
                ok=rc == 0,
                returncode=rc,
                stdout=str(payload.get("stdout", "")),
                stderr=str(payload.get("stderr", "")),
                elapsed_s=round(dt, 3),
                timed_out=bool(payload.get("timed_out", False)),
                isolation_level=self.isolation_level,
                command_preview=tuple(argv[:18]),
            )
        finally:
            # Always clean up ephemeral Pro6000 job directory
            try:
                subprocess.run(
                    ssh_cmd + [f"rm -rf {shlex.quote(remote_job_dir)}"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=20,
                    check=False,
                )
            except Exception:
                pass
