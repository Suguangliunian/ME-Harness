"""Layer 3 · Pluggable Isolation Backends, Agent RunnerAdapter, BudgetLedger & One-Way Vault.

Implements:
  - `SandboxBackend` hierarchy:
      * `BwrapAirGapBackend` : Verified zenith-dev Linux bwrap air-gap (--unshare-net, --clearenv,
                               HOME/TMPDIR/XDG_CONFIG_HOME=/tmp, OPENBLAS/OMP_NUM_THREADS=2, timeout, python -u)
      * `DockerAirGapBackend`: Standard Linux/A100 container air-gap (--network none --read-only --cap-drop ALL)
      * `LocalSubprocessBackend`: Clean local dev runner (allowlisted env, ephemeral cwd, strict timeout,
                                  NEVER mounts private/ — explicitly tagged `process_only_dev`)
  - `BudgetLedger` + `EpisodeState` state machine + `trajectory.jsonl` provenance
  - `freeze_submission_to_vault()`: One-way dead-valve freezing `solution.py` + SHA-256 into `eval_vault/`
  - `RunnerAdapter` (`ApiToolLoopRunner` on `CAD_BENCH_BASE_URL` + `ExternalCliRunner` for Codex/Claude Code)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Sequence
import urllib.error
import urllib.request

from .cad_ops_policy import REPO_ROOT, compute_file_sha256
from .layer2_context import ContextPackage


class EpisodeState(str, Enum):
    PENDING = "PENDING"
    GEN_RUN = "GEN_RUN"
    VAULT_FROZEN = "VAULT_FROZEN"
    REPLAY = "REPLAY"
    SCORE = "SCORE"
    DONE = "DONE"
    ERR = "ERR"


def resolve_build123d_python() -> str:
    """Resolve the best local Python executable with `build123d` installed."""
    env_py = os.environ.get("CAD_HARNESS_PYTHON")
    if env_py and Path(env_py).exists():
        return env_py
    return sys.executable


@dataclass(frozen=True)
class SandboxExecutionResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float
    timed_out: bool
    isolation_level: str
    command_preview: tuple[str, ...] = ()


CONTAINERIZED_ISOLATION_LEVELS: frozenset[str] = frozenset({
    "bwrap_airgap",
    "docker_airgap",
    "remote_pro6000_bwrap_airgap",
})


def is_containerized_backend(backend: "SandboxBackend") -> bool:
    """Return True when the backend uses an isolated guest filesystem namespace."""
    return getattr(backend, "isolation_level", "") in CONTAINERIZED_ISOLATION_LEVELS


class SandboxBackend(ABC):
    """Abstract isolation plane for short-lived offline CAD Python subprocesses."""

    isolation_level: str = "abstract"

    @abstractmethod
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
        """Execute a Python script inside the sandbox with strict timeout and zero network."""


class BwrapAirGapBackend(SandboxBackend):
    """Linux bubblewrap air-gap backend matching zenith-dev verified flags.

    Verified green on zenith-dev (`build123d 0.13.0`, `NET_BLOCKED:101`, `ZERO_LEAK_OK`).
    """

    isolation_level = "bwrap_airgap"

    def __init__(
        self,
        *,
        venv_host_dir: Path = Path(os.environ.get("CAD_HARNESS_HOST_VENV", REPO_ROOT / ".venv")),
        miniforge_host_dir: Path = Path("/root/miniforge"),
        bwrap_bin: str = "bwrap",
        timeout_bin: str = "timeout",
    ) -> None:
        self.venv_host_dir = Path(venv_host_dir)
        self.miniforge_host_dir = Path(miniforge_host_dir)
        self.bwrap_bin = bwrap_bin
        self.timeout_bin = timeout_bin

    def build_command(
        self,
        script_guest_path: str,
        args: Sequence[str] = (),
        *,
        ro_binds: dict[Path, str] | None = None,
        rw_binds: dict[Path, str] | None = None,
        pythonpath_guest_dirs: Sequence[str] = (),
        timeout_s: int = 90,
    ) -> list[str]:
        """Construct the exact air-gapped `timeout + bwrap + python -u` argv list."""
        for host_p in list((ro_binds or {}).keys()) + list((rw_binds or {}).keys()):
            if Path(host_p).name == "private":
                raise PermissionError(f"Refusing to bind private/ directory into bwrap sandbox: {host_p}")

        cmd = [
            self.timeout_bin,
            "--kill-after=5",
            f"{int(timeout_s)}s",
            self.bwrap_bin,
            "--clearenv",
            "--unshare-user",
            "--unshare-net",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            "--dev",
            "/dev",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--ro-bind",
            "/bin",
            "/bin",
            "--ro-bind-try",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
            "--ro-bind-try",
            str(self.miniforge_host_dir),
            str(self.miniforge_host_dir),
            "--ro-bind",
            str(self.venv_host_dir),
            "/venv",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "XDG_CONFIG_HOME",
            "/tmp",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "2",
            "--setenv",
            "OMP_NUM_THREADS",
            "2",
        ]
        if pythonpath_guest_dirs:
            cmd.extend(["--setenv", "PYTHONPATH", ":".join(pythonpath_guest_dirs)])
        for host_p, guest_p in (ro_binds or {}).items():
            cmd.extend(["--ro-bind", str(host_p), guest_p])
        for host_p, guest_p in (rw_binds or {}).items():
            cmd.extend(["--bind", str(host_p), guest_p])

        cmd.extend(["/venv/bin/python", "-u", script_guest_path, *[str(a) for a in args]])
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
        if os.name == "nt" or shutil.which(self.bwrap_bin) is None:
            raise RuntimeError("BwrapAirGapBackend requires Linux with `bwrap` installed (use LocalSubprocessBackend locally).")

        all_ro = dict(ro_binds or {})
        script_guest = f"/sandbox_bin/{script_path.name}"
        all_ro[script_path.resolve()] = script_guest
        guest_pypaths: list[str] = []
        for idx, pp in enumerate(pythonpath_dirs):
            gp = f"/pypath_{idx}"
            all_ro[Path(pp).resolve()] = gp
            guest_pypaths.append(gp)

        cmd = self.build_command(
            script_guest,
            args,
            ro_binds=all_ro,
            rw_binds=rw_binds,
            pythonpath_guest_dirs=guest_pypaths,
            timeout_s=timeout_s,
        )
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 10)
            dt = time.perf_counter() - t0
            return SandboxExecutionResult(
                ok=proc.returncode == 0,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                elapsed_s=round(dt, 3),
                timed_out=proc.returncode == 124,
                isolation_level=self.isolation_level,
                command_preview=tuple(cmd[:16]),
            )
        except subprocess.TimeoutExpired as exc:
            dt = time.perf_counter() - t0
            return SandboxExecutionResult(
                ok=False,
                returncode=124,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=f"TimeoutExpired after {timeout_s}s",
                elapsed_s=round(dt, 3),
                timed_out=True,
                isolation_level=self.isolation_level,
                command_preview=tuple(cmd[:16]),
            )


class DockerAirGapBackend(SandboxBackend):
    """Standard Docker air-gap backend for A100 / external open-source reproduction."""

    isolation_level = "docker_airgap"

    def __init__(self, image: str = "vehiclecad-ocp:0.13.0", docker_bin: str = "docker") -> None:
        self.image = image
        self.docker_bin = docker_bin

    def build_command(
        self,
        script_guest_path: str,
        args: Sequence[str] = (),
        *,
        ro_binds: dict[Path, str] | None = None,
        rw_binds: dict[Path, str] | None = None,
        pythonpath_guest_dirs: Sequence[str] = (),
        timeout_s: int = 90,
    ) -> list[str]:
        for host_p in list((ro_binds or {}).keys()) + list((rw_binds or {}).keys()):
            if Path(host_p).name == "private":
                raise PermissionError(f"Refusing to mount private/ into Docker sandbox: {host_p}")
        cmd = [
            self.docker_bin,
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=512m",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "OPENBLAS_NUM_THREADS=2",
            "-e",
            "OMP_NUM_THREADS=2",
        ]
        if pythonpath_guest_dirs:
            cmd.extend(["-e", f"PYTHONPATH={':'.join(pythonpath_guest_dirs)}"])
        for host_p, guest_p in (ro_binds or {}).items():
            cmd.extend(["-v", f"{host_p}:{guest_p}:ro"])
        for host_p, guest_p in (rw_binds or {}).items():
            cmd.extend(["-v", f"{host_p}:{guest_p}:rw"])
        cmd.extend([self.image, "python", "-u", script_guest_path, *[str(a) for a in args]])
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
        all_ro = dict(ro_binds or {})
        script_guest = f"/sandbox_bin/{script_path.name}"
        all_ro[script_path.resolve()] = script_guest
        guest_pypaths: list[str] = []
        for idx, pp in enumerate(pythonpath_dirs):
            gp = f"/pypath_{idx}"
            all_ro[Path(pp).resolve()] = gp
            guest_pypaths.append(gp)
        cmd = self.build_command(
            script_guest,
            args,
            ro_binds=all_ro,
            rw_binds=rw_binds,
            pythonpath_guest_dirs=guest_pypaths,
            timeout_s=timeout_s,
        )
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            dt = time.perf_counter() - t0
            return SandboxExecutionResult(
                ok=proc.returncode == 0,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                elapsed_s=round(dt, 3),
                timed_out=False,
                isolation_level=self.isolation_level,
                command_preview=tuple(cmd[:14]),
            )
        except subprocess.TimeoutExpired:
            dt = time.perf_counter() - t0
            return SandboxExecutionResult(
                ok=False,
                returncode=124,
                stdout="",
                stderr=f"TimeoutExpired after {timeout_s}s",
                elapsed_s=round(dt, 3),
                timed_out=True,
                isolation_level=self.isolation_level,
                command_preview=tuple(cmd[:14]),
            )


class LocalSubprocessBackend(SandboxBackend):
    """Local Windows/dev process-boundary runner (explicitly tagged `process_only_dev`).

    Enforces:
      - Minimal allowlisted environment (strips API keys like CAD_BENCH_API_KEY, OPENAI_API_KEY, etc.)
      - Ephemeral working directory with HOME/TMPDIR isolated
      - Strict wall-clock timeout and `python -u`
      - Refuses any bind referencing a `private/` directory
    """

    isolation_level = "process_only_dev"

    _ALLOWED_ENV_KEYS = (
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PATH",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
    )

    def __init__(self, python_executable: str | None = None) -> None:
        self.python_executable = python_executable or resolve_build123d_python()

    def _build_clean_env(self, tmp_dir: Path, pythonpath_dirs: Sequence[Path]) -> dict[str, str]:
        env: dict[str, str] = {}
        for k in self._ALLOWED_ENV_KEYS:
            if k in os.environ:
                env[k] = os.environ[k]
        env["HOME"] = str(tmp_dir)
        env["USERPROFILE"] = str(tmp_dir)
        env["TMP"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["TMPDIR"] = str(tmp_dir)
        env["XDG_CONFIG_HOME"] = str(tmp_dir)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        if pythonpath_dirs:
            env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in pythonpath_dirs)
        return env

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
        for host_p in list((ro_binds or {}).keys()) + list((rw_binds or {}).keys()):
            if Path(host_p).name == "private":
                raise PermissionError(f"Refusing to expose private/ to subprocess sandbox: {host_p}")

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="cad_harness_local_") as tmp:
            tmp_dir = Path(tmp)
            env = self._build_clean_env(tmp_dir, pythonpath_dirs)
            run_cwd = str(cwd or tmp_dir)
            cmd = [self.python_executable, "-u", str(Path(script_path).resolve()), *[str(a) for a in args]]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=env,
                    cwd=run_cwd,
                )
                dt = time.perf_counter() - t0
                return SandboxExecutionResult(
                    ok=proc.returncode == 0,
                    returncode=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    elapsed_s=round(dt, 3),
                    timed_out=False,
                    isolation_level=self.isolation_level,
                    command_preview=tuple(cmd[:6]),
                )
            except subprocess.TimeoutExpired as exc:
                dt = time.perf_counter() - t0
                return SandboxExecutionResult(
                    ok=False,
                    returncode=124,
                    stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    stderr=f"TimeoutExpired after {timeout_s}s",
                    elapsed_s=round(dt, 3),
                    timed_out=True,
                    isolation_level=self.isolation_level,
                    command_preview=tuple(cmd[:6]),
                )


# ---------------------------------------------------------------------------
# Budget Ledger, State Machine & One-Way Vault Freezer
# ---------------------------------------------------------------------------

@dataclass
class BudgetLedger:
    """Atomic budget & circuit-breaker ledger (tokens, rounds, wall time)."""

    ledger_path: Path
    max_total_tokens: int = 300_000
    max_rounds: int = 8
    max_wall_s: float = 900.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rounds_used: int = 0
    wall_s: float = 0.0
    state: EpisodeState = EpisodeState.PENDING

    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def check_within_budget(self) -> None:
        if self.total_tokens() > self.max_total_tokens:
            raise RuntimeError(
                f"Budget circuit breaker tripped: tokens {self.total_tokens()} > {self.max_total_tokens}"
            )
        if self.rounds_used > self.max_rounds:
            raise RuntimeError(
                f"Budget circuit breaker tripped: rounds {self.rounds_used} > {self.max_rounds}"
            )
        if self.wall_s > self.max_wall_s:
            raise RuntimeError(
                f"Budget circuit breaker tripped: wall_s {self.wall_s:.1f} > {self.max_wall_s:.1f}"
            )

    def record_turn(self, *, prompt_tokens: int, completion_tokens: int, elapsed_s: float) -> None:
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        self.rounds_used += 1
        self.wall_s = round(self.wall_s + float(elapsed_s), 3)
        self.save_atomic()
        self.check_within_budget()

    def transition(self, new_state: EpisodeState) -> None:
        self.state = new_state
        self.save_atomic()

    def save_atomic(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state": self.state.value,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens(),
            "rounds_used": self.rounds_used,
            "wall_s": self.wall_s,
            "limits": {
                "max_total_tokens": self.max_total_tokens,
                "max_rounds": self.max_rounds,
                "max_wall_s": self.max_wall_s,
            },
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.ledger_path)


@dataclass(frozen=True)
class EvalVaultRecord:
    """Immutable one-way snapshot written by `submit_final()` prior to Judge."""

    episode_id: str
    task_id: str
    model_id: str
    harness_id: str
    seed: int
    solution_path: Path
    solution_sha256: str
    vault_dir: Path
    frozen_at: str


def freeze_submission_to_vault(
    vault_root: Path,
    *,
    episode_id: str,
    task_id: str,
    model_id: str,
    harness_id: str,
    seed: int,
    solution_code: str,
    trajectory_events: Sequence[dict[str, Any]] = (),
    usage_summary: dict[str, Any] | None = None,
) -> EvalVaultRecord:
    """One-way dead valve: extract pure-text `solution.py`, hash, and freeze in `eval_vault/`."""
    ep_dir = Path(vault_root).resolve() / episode_id
    ep_dir.mkdir(parents=True, exist_ok=True)

    sol_path = ep_dir / "solution.py"
    sol_path.write_text(solution_code, encoding="utf-8")
    sol_sha = compute_file_sha256(sol_path)
    frozen_at = datetime.now(timezone.utc).isoformat()

    if trajectory_events:
        traj_path = ep_dir / "trajectory.jsonl"
        with traj_path.open("w", encoding="utf-8") as fh:
            for ev in trajectory_events:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")

    meta: dict[str, Any] = {
        "episode_id": episode_id,
        "task_id": task_id,
        "model_id": model_id,
        "harness_id": harness_id,
        "seed": seed,
        "solution_sha256": sol_sha,
        "frozen_at": frozen_at,
    }
    if usage_summary is not None:
        meta["usage_summary"] = dict(usage_summary)
    (ep_dir / "vault_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return EvalVaultRecord(
        episode_id=episode_id,
        task_id=task_id,
        model_id=model_id,
        harness_id=harness_id,
        seed=seed,
        solution_path=sol_path,
        solution_sha256=sol_sha,
        vault_dir=ep_dir,
        frozen_at=frozen_at,
    )


# ---------------------------------------------------------------------------
# Harness-Agnostic RunnerAdapter (H0 / H1 / H2 External CLI / H3 CAD-Harness)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GatewayConfig:
    """Model gateway configuration (defaults strictly to `cad-bench`, NEVER delinquent Bailian)."""

    base_url: str
    api_key_env: str = "CAD_BENCH_API_KEY"
    model_id: str = "kimi-k3.1-pro"

    @classmethod
    def from_env(cls, model_id: str = "kimi-k3.1-pro") -> "GatewayConfig":
        base_url = os.environ.get("CAD_BENCH_BASE_URL", "")
        if "dashscope.aliyuncs.com" in base_url.lower():
            raise ValueError("Refusing delinquent Aliyun Bailian endpoint; use CAD_BENCH_BASE_URL.")
        return cls(base_url=base_url, api_key_env="CAD_BENCH_API_KEY", model_id=model_id)


class RunnerAdapter(ABC):
    """Uniform interface enabling head-to-head comparison across H0/H1/H2/H3 harnesses."""

    harness_id: str = "abstract"

    @abstractmethod
    def run_episode(
        self,
        context: ContextPackage,
        *,
        public_dir: Path,
        vault_root: Path,
        episode_id: str,
        seed: int = 0,
        verify_fn: Callable[[Path], dict[str, Any]] | None = None,
        public_fea_fn: Callable[[Path], dict[str, Any]] | None = None,
        inspector_sandbox: SandboxBackend | None = None,
    ) -> EvalVaultRecord:
        """Execute generation under strict budget and freeze one-way output into `eval_vault/`."""


class ScriptedMockRunner(RunnerAdapter):
    """Deterministic zero-API runner for Stage 0 E2E & ablation pipeline testing."""

    harness_id = "H3_cad_harness_dryrun"

    def __init__(self, solution_supplier: Callable[[int, dict[str, Any] | None], str], *, max_rounds: int = 2) -> None:
        self.solution_supplier = solution_supplier
        self.max_rounds = max_rounds

    def run_episode(
        self,
        context: ContextPackage,
        *,
        public_dir: Path,
        vault_root: Path,
        episode_id: str,
        seed: int = 0,
        verify_fn: Callable[[Path], dict[str, Any]] | None = None,
        public_fea_fn: Callable[[Path], dict[str, Any]] | None = None,
        inspector_sandbox: SandboxBackend | None = None,
    ) -> EvalVaultRecord:
        events: list[dict[str, Any]] = []
        last_feedback: dict[str, Any] | None = None
        code = ""
        with tempfile.TemporaryDirectory(prefix="cad_harness_gen_") as tmp:
            draft_py = Path(tmp) / "solution.py"
            for rnd in range(1, self.max_rounds + 1):
                code = self.solution_supplier(rnd, last_feedback)
                draft_py.write_text(code, encoding="utf-8")
                ev: dict[str, Any] = {"round": rnd, "code_chars": len(code)}
                if verify_fn is not None:
                    last_feedback = verify_fn(draft_py)
                    ev["verify"] = last_feedback
                    events.append(ev)
                    if last_feedback.get("v1_ok") and last_feedback.get("v2_ok") and last_feedback.get("v3_ok"):
                        break
                else:
                    events.append(ev)
                    break

        return freeze_submission_to_vault(
            vault_root,
            episode_id=episode_id,
            task_id=context.task_id,
            model_id="dryrun-scripted",
            harness_id=self.harness_id,
            seed=seed,
            solution_code=code,
            trajectory_events=events,
        )


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code_from_text(text: str) -> str:
    """Extract the best Python `solution.py` block from model prose, or raw text if already Python."""
    if not text:
        return ""
    blocks = [m.group(1).strip() for m in _CODE_BLOCK_RE.finditer(text) if m.group(1).strip()]
    if blocks:
        # Prefer the block defining both Params and build, otherwise the longest block
        for blk in reversed(blocks):
            if "def build" in blk and "class Params" in blk:
                return blk + "\n"
        return max(blocks, key=len) + "\n"
    stripped = text.strip()
    if "def build" in stripped and ("import " in stripped or "class Params" in stripped):
        return stripped + "\n"
    return ""


_INSPECT_ALLOWED_IMPORTS: frozenset[str] = frozenset({
    "__future__",
    "build123d",
    "OCP",
    "math",
    "numpy",
    "scipy",
    "json",
    "dataclasses",
    "typing",
    "itertools",
    "functools",
    "collections",
})
_INSPECT_FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "export_step",
    "export_brep",
    "export_stl",
    "export_gltf",
})


def run_public_geometry_inspector(
    python_code: str,
    public_dir: Path,
    *,
    sandbox: SandboxBackend | None = None,
    timeout_s: int = 30,
    max_output_chars: int = 4000,
) -> dict[str, Any]:
    """Execute a read-only B-Rep measurement snippet against `public/` STEP assets inside `SandboxBackend`.

    Security contract:
      - AST-allowlisted imports (`build123d`, `OCP`, `numpy`, `scipy`, `math`, `json`) — blocks `os`,
        `sys`, `subprocess`, `pathlib`, `socket`, `open()`, and any `export_*` write call.
      - Provides `PUBLIC_DIR` and `load_public_step(relpath)` strictly confined inside `public/`.
      - Runs inside `SandboxBackend` (`BwrapAirGapBackend` on Linux) with `public_dir` bound `:ro`
        and ZERO access to `private/`.
    """
    import ast as _ast

    pub_root = Path(public_dir).resolve()
    if pub_root.name == "private" or (pub_root / "contract.json").exists():
        raise PermissionError("Refusing to run public geometry inspector on private/ directory!")

    code_str = (python_code or "").strip()
    if not code_str:
        return {"ok": False, "error": "Empty `python_code` passed to inspect_public_geometry."}

    try:
        tree = _ast.parse(code_str, filename="<inspect_public_geometry>")
    except SyntaxError as exc:
        return {"ok": False, "error": f"SyntaxError line {exc.lineno}: {exc.msg}"}

    violations: list[str] = []
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _INSPECT_ALLOWED_IMPORTS:
                    violations.append(f"Forbidden import in inspector: {alias.name}")
        elif isinstance(node, _ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _INSPECT_ALLOWED_IMPORTS:
                violations.append(f"Forbidden import-from in inspector: {node.module}")
            for alias in node.names:
                if alias.name in _INSPECT_FORBIDDEN_CALLS:
                    violations.append(f"Forbidden imported symbol in inspector: {alias.name}")
        elif isinstance(node, _ast.Call):
            fn = node.func.id if isinstance(node.func, _ast.Name) else (
                node.func.attr if isinstance(node.func, _ast.Attribute) else None
            )
            if fn in _INSPECT_FORBIDDEN_CALLS:
                violations.append(f"Forbidden call in inspector: {fn}()")
        elif isinstance(node, _ast.Attribute):
            if node.attr in ("__subclasses__", "__globals__", "__builtins__"):
                violations.append(f"Forbidden dunder escape in inspector: .{node.attr}")
        elif isinstance(node, _ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            if "private/" in low or "private\\" in low or ".." in Path(node.value.replace("\\", "/")).parts:
                violations.append(f"Forbidden path literal in inspector: {node.value[:60]}")

    if violations:
        return {"ok": False, "error": "Inspector AST security check failed", "violations": violations[:5]}

    backend = sandbox or (
        BwrapAirGapBackend()
        if (os.name != "nt" and shutil.which("bwrap") is not None)
        else LocalSubprocessBackend()
    )
    is_container = is_containerized_backend(backend)
    guest_pub = "/public" if is_container else pub_root.as_posix()

    preamble = (
        "import pathlib as __pl\n"
        "from build123d import import_step as __import_step\n"
        f"PUBLIC_DIR = {guest_pub!r}\n"
        "def load_public_step(relpath: str, _Path=__pl.Path, _imp=__import_step):\n"
        "    __root = _Path(PUBLIC_DIR).resolve()\n"
        "    __rel = _Path(str(relpath).replace('\\\\', '/'))\n"
        "    if __rel.is_absolute() or '..' in __rel.parts or 'private' in {p.lower() for p in __rel.parts}:\n"
        "        raise PermissionError(f'Illegal public STEP path: {relpath}')\n"
        "    __t = (__root / __rel).resolve()\n"
        "    __t.relative_to(__root)\n"
        "    if not __t.exists():\n"
        "        __alt = (__root / 'assets' / __rel).resolve()\n"
        "        __alt.relative_to(__root)\n"
        "        if __alt.exists():\n"
        "            __t = __alt\n"
        "        else:\n"
        "            raise FileNotFoundError(f'Public STEP not found: {relpath}')\n"
        "    return _imp(str(__t))\n"
        "del __pl, __import_step\n\n"
    )

    with tempfile.TemporaryDirectory(prefix="cad_inspect_pub_") as tmp:
        script_host = Path(tmp) / "_inspect_snippet.py"
        script_host.write_text(preamble + code_str + "\n", encoding="utf-8")
        ro_binds: dict[Path, str] = {pub_root: "/public"}
        res = backend.run_python(
            script_host,
            ro_binds=ro_binds,
            rw_binds={},
            timeout_s=timeout_s,
        )
    out_txt = (res.stdout or "").strip()
    err_txt = (res.stderr or "").strip()
    return {
        "ok": bool(res.ok),
        "returncode": int(res.returncode),
        "timed_out": bool(res.timed_out),
        "isolation_level": res.isolation_level,
        "stdout": out_txt[:max_output_chars],
        "stderr": err_txt[:1200] if not res.ok else "",
        "truncated": len(out_txt) > max_output_chars,
    }


def _mask_verify_receipt(v_res: dict[str, Any]) -> dict[str, Any]:
    """Return fixed neutral receipt preserving mandatory V1 AST security status while masking V2/V3 CAD feedback."""
    return {
        "v1_ok": bool(v_res.get("v1_ok", False)),
        "v1_errors": list(v_res.get("v1_errors", [])),
        "diagnostic_feedback": "MASKED_NEUTRAL_RECEIPT",
    }


def _safe_read_public_file(public_dir: Path, relpath: str, max_chars: int = 80_000) -> dict[str, Any]:
    """Read a public asset strictly confined inside `public_dir` (blocks traversal & private/)."""
    pub_root = Path(public_dir).resolve()
    rel = Path(relpath.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts or "private" in {p.lower() for p in rel.parts}:
        return {"ok": False, "error": f"Path outside public/ rejected: {relpath}"}
    target = (pub_root / rel).resolve()
    try:
        target.relative_to(pub_root)
    except ValueError:
        return {"ok": False, "error": f"Symlink/path escape outside public/ rejected: {relpath}"}
    if not target.exists() or not target.is_file():
        return {"ok": False, "error": f"Public file not found: {relpath}"}
    content = target.read_text(encoding="utf-8", errors="replace")
    truncated = len(content) > max_chars
    return {
        "ok": True,
        "relpath": rel.as_posix(),
        "chars": len(content),
        "truncated": truncated,
        "content": content[:max_chars],
    }


def _extract_reasoning_tokens(usage: dict[str, Any]) -> int:
    if not isinstance(usage, dict):
        return 0
    if isinstance(usage.get("reasoning_tokens"), int):
        return int(usage["reasoning_tokens"])
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
        return int(details["reasoning_tokens"])
    return 0


def _reconstruct_chat_from_sse(raw_lines: Iterable[bytes]) -> dict[str, Any]:
    """Reconstruct standard OpenAI `/chat/completions` JSON dict from SSE `data:` chunks."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    has_reasoning = False
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    resp_id = ""
    model = ""

    for raw in raw_lines:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if not body or body == "[DONE]":
            continue
        try:
            chunk = json.loads(body)
        except Exception:
            continue
        if isinstance(chunk.get("id"), str) and not resp_id:
            resp_id = chunk["id"]
        if isinstance(chunk.get("model"), str) and not model:
            model = chunk["model"]
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        ch = choices[0]
        if ch.get("finish_reason") is not None:
            finish_reason = ch["finish_reason"]
        delta = ch.get("delta") or {}
        if delta.get("content"):
            content_parts.append(str(delta["content"]))
        if delta.get("reasoning_content"):
            has_reasoning = True
            reasoning_parts.append(str(delta["reasoning_content"]))
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            slot = tool_calls_by_idx.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                slot["id"] = str(tc["id"])
            if tc.get("type"):
                slot["type"] = str(tc["type"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["function"]["arguments"] += str(fn["arguments"])

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if has_reasoning:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_by_idx:
        msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    return {
        "id": resp_id,
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": usage,
    }


def default_openai_chat_transport(
    gateway: GatewayConfig,
    payload: dict[str, Any],
    *,
    timeout_s: int = 180,
    max_retries: int = 7,
    use_stream: bool = True,
) -> dict[str, Any]:
    """Stdlib OpenAI-compatible `/chat/completions` caller with SSE streaming + jittered 429/5xx backoff.

    Uses SSE streaming (`stream=True`) by default so long reasoning turns (e.g., 10k-20k thinking tokens)
    never hit idle HTTP proxy timeouts, while transparently falling back to non-streaming JSON if needed.
    """
    import random

    if not gateway.base_url:
        raise RuntimeError("GatewayConfig.base_url is empty (set CAD_BENCH_BASE_URL).")
    if "dashscope.aliyuncs.com" in gateway.base_url.lower():
        raise ValueError("Refusing delinquent Aliyun Bailian endpoint.")
    api_key = os.environ.get(gateway.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Environment variable `{gateway.api_key_env}` is not set.")

    url = gateway.base_url.rstrip("/") + "/chat/completions"
    stream_enabled = bool(use_stream)
    include_stream_opts = True
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        req_payload = dict(payload)
        if stream_enabled:
            req_payload["stream"] = True
            if include_stream_opts:
                req_payload["stream_options"] = {"include_usage": True}
        else:
            req_payload.pop("stream", None)
            req_payload.pop("stream_options", None)

        raw_body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                ctype = str(resp.headers.get("Content-Type") or "").lower()
                if stream_enabled and "text/event-stream" in ctype:
                    return _reconstruct_chat_from_sse(resp)
                raw_bytes = resp.read()
                if stream_enabled and raw_bytes.lstrip().startswith(b"data:"):
                    return _reconstruct_chat_from_sse(raw_bytes.splitlines())
                return json.loads(raw_bytes.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {exc.code} from {gateway.model_id}: {err_body}")
            if exc.code == 400 and stream_enabled:
                if include_stream_opts and "stream_options" in err_body.lower():
                    include_stream_opts = False
                    continue
                stream_enabled = False
                continue
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                base_wait = min(5.0 * attempt, 30.0) if exc.code == 429 else min(2.0 ** attempt, 15.0)
                time.sleep(base_wait + random.uniform(0.5, 3.5))
                continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = RuntimeError(f"Network/timeout error calling {gateway.model_id}: {exc}")
            if attempt < min(max_retries, 3):
                time.sleep(min(2.0 ** attempt, 12.0))
                continue
            raise last_err from None
    raise last_err or RuntimeError("Unknown API transport failure")


class ApiToolLoopRunner(RunnerAdapter):
    """Production multi-mode OpenAI-compatible CAD Agent Runner supporting H0 / H1 / H3.

    Modes:
      - `H0_one_shot`: Single completion turn, zero tools, zero verify (extracts Python block).
      - `H1_generic_react`: Multi-round tool loop with ONLY `read_public_file`, `write_solution`,
        `check_python_syntax`, `submit_final` (generic coding agent without CAD Verify).
      - `H3_cad_harness`: Multi-round tool loop with Layer 4 `verify_submission` (V1 AST/whitelist
        + V2 runtime/smoke-ECO + V3 read-only B-Rep topology summary, strictly <1.5KB JSON).
    """

    def __init__(
        self,
        gateway: GatewayConfig,
        *,
        mode: str = "H3_cad_harness",
        max_rounds: int = 6,
        max_total_tokens: int = 300_000,
        max_wall_s: float = 900.0,
        temperature: float | None = 0.2,
        max_completion_tokens: int = 8192,
        request_timeout_s: int = 180,
        mask_public_verify_feedback: bool = False,
        enable_rollback: bool = True,
        enable_public_geometry_inspector: bool = True,
        max_public_fea_calls: int = 4,
        transport_fn: Callable[[GatewayConfig, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        if mode not in ("H0_one_shot", "H1_generic_react", "H3_cad_harness"):
            raise ValueError(f"Unsupported runner mode: {mode!r}")
        self.gateway = gateway
        self.mode = mode
        self.harness_id = mode
        self.max_rounds = 1 if mode == "H0_one_shot" else int(max_rounds)
        self.max_total_tokens = int(max_total_tokens)
        self.max_wall_s = float(max_wall_s)
        self.temperature = temperature
        self.max_completion_tokens = int(max_completion_tokens)
        self.request_timeout_s = int(request_timeout_s)
        self.mask_public_verify_feedback = bool(mask_public_verify_feedback)
        self.enable_rollback = bool(enable_rollback)
        self.enable_public_geometry_inspector = bool(enable_public_geometry_inspector)
        self.max_public_fea_calls = int(max_public_fea_calls)
        self._transport = transport_fn or (
            lambda gw, pl: default_openai_chat_transport(gw, pl, timeout_s=self.request_timeout_s)
        )

    def _tool_definitions(self, has_verify: bool, has_public_fea: bool = False) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "read_public_file",
                    "description": "Read a text file inside the task public/ workspace (e.g., assets/baseline_nominal.py or spec.json).",
                    "parameters": {
                        "type": "object",
                        "properties": {"relpath": {"type": "string", "description": "Relative path under public/."}},
                        "required": ["relpath"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_solution",
                    "description": "Write or update the full Python source of `solution.py` in your workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string", "description": "Complete Python code for solution.py."}},
                        "required": ["code"],
                    },
                },
            },
        ]
        if self.mode == "H3_cad_harness" and has_verify:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "write_and_verify_solution",
                        "description": (
                            "Preferred 1-turn edit-and-verify tool: writes `solution.py` AND immediately runs offline "
                            "CAD self-check (V1 AST/whitelist + V2 build & public smoke-ECO + V3 read-only topology: "
                            "n_faces, n_shells, shared_edges, free_edges, surface_area_mm2, bbox). "
                            "Never raise debug exceptions in `solution.py`; use this tool to inspect geometry cleanly."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "code": {"type": "string", "description": "Complete runnable Python code for solution.py."}
                            },
                            "required": ["code"],
                        },
                    },
                }
            )
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "patch_and_verify_solution",
                        "description": (
                            "Preferred 1-turn surgical edit-and-verify tool (especially for S3 baseline editing): "
                            "replaces one exact verbatim `old_text` block with `new_text` in `solution.py` "
                            "(initializing from `init_from_public_relpath`, e.g. 'assets/baseline_nominal.py', "
                            "if `solution.py` has not been created yet) AND immediately runs offline V1-V3 CAD self-check. "
                            "Saves tokens and prevents corrupting large coordinate/station tables."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "old_text": {"type": "string", "description": "Exact verbatim substring currently in solution.py (must match uniquely)."},
                                "new_text": {"type": "string", "description": "Replacement text."},
                                "init_from_public_relpath": {
                                    "type": "string",
                                    "description": "Optional public asset path (e.g. 'assets/baseline_nominal.py') to load as starting code if solution.py is empty.",
                                },
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                }
            )
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "verify_submission",
                        "description": (
                            "Run offline CAD self-check (V1 AST/whitelist + V2 build & public smoke-delta + "
                            "V3 read-only B-Rep topology, surface_area_mm2 & bbox summary) on your current `solution.py`."
                        ),
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            )
        elif self.mode == "H1_generic_react":
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "check_python_syntax",
                        "description": "Check whether your current `solution.py` parses as valid Python syntax.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            )
        if self.enable_public_geometry_inspector and self.mode in ("H1_generic_react", "H3_cad_harness"):
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "inspect_public_geometry",
                        "description": (
                            "Run a short read-only `build123d`/`OCP`/`numpy` Python measurement script against "
                            "public STEP assets (use pre-injected `load_public_step('assets/neighbor.step')` and `print(...)`) "
                            "to measure exact bounding boxes, mating face normals/centroids, hole axes, or cross-sections. "
                            "Note: `import_step` is allowed ONLY here for inspecting public inputs, NOT in `solution.py`."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "python_code": {
                                    "type": "string",
                                    "description": "Short read-only Python snippet printing measurements of public STEP assets.",
                                }
                            },
                            "required": ["python_code"],
                        },
                    },
                }
            )
        if has_public_fea and self.mode in ("H1_generic_react", "H3_cad_harness"):
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_public_nominal_fea",
                        "description": (
                            "Run bounded public nominal structural FEA check (Gmsh + CalculiX on the public duty case) "
                            "against your current `solution.py` to inspect mass, max displacement, and P99 von Mises stress."
                        ),
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            )
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "submit_final",
                    "description": "Freeze and submit your final `solution.py` for independent offline evaluation.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {
                                "type": "string",
                                "description": "Optional full Python code; omit to submit the latest `solution.py` written via write_solution.",
                            }
                        },
                    },
                },
            }
        )
        return tools

    def run_episode(
        self,
        context: ContextPackage,
        *,
        public_dir: Path,
        vault_root: Path,
        episode_id: str,
        seed: int = 0,
        verify_fn: Callable[[Path], dict[str, Any]] | None = None,
        public_fea_fn: Callable[[Path], dict[str, Any]] | None = None,
        inspector_sandbox: SandboxBackend | None = None,
    ) -> EvalVaultRecord:
        ep_dir = Path(vault_root).resolve() / episode_id
        ledger = BudgetLedger(
            ledger_path=ep_dir / "ledger.json",
            max_total_tokens=self.max_total_tokens,
            max_rounds=self.max_rounds,
            max_wall_s=self.max_wall_s,
        )
        ledger.transition(EpisodeState.GEN_RUN)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": context.system_prompt},
            {"role": "user", "content": context.user_prompt},
        ]
        if self.mode == "H0_one_shot":
            messages[-1]["content"] += (
                "\n\n[ONE-SHOT MODE] Output the complete, runnable `solution.py` inside a single ```python ... ``` block."
            )
        elif self.mode == "H3_cad_harness" and verify_fn:
            messages[-1]["content"] += (
                "\n\nUse the provided tools (`read_public_file`, `write_and_verify_solution`, "
                "`patch_and_verify_solution`, `submit_final`) "
                "to inspect assets, iteratively build or surgically patch & verify `solution.py` "
                "(V1-V3 returns `surface_area_mm2`, `bbox`, `n_shells`, `shared_edges`, `free_edges`, "
                "and smoke-ECO status — NEVER raise debug exceptions inside `solution.py`), "
                "and call `submit_final()` once verified."
            )
        else:
            messages[-1]["content"] += (
                "\n\nUse the provided tools (`read_public_file`, `write_solution`, `check_python_syntax`, `submit_final`) "
                "to inspect assets, draft `solution.py`, self-check, and submit."
            )

        tools = (
            []
            if self.mode == "H0_one_shot"
            else self._tool_definitions(verify_fn is not None, has_public_fea=(public_fea_fn is not None))
        )
        events: list[dict[str, Any]] = []
        current_code = ""
        last_verified_code = ""
        last_verify_ok = False
        reasoning_tokens_total = 0
        verify_calls = 0
        inspect_calls = 0
        public_fea_calls = 0
        termination = "max_rounds"
        error_msg: str | None = None

        with tempfile.TemporaryDirectory(prefix="cad_harness_api_gen_") as tmp:
            draft_py = Path(tmp) / "solution.py"
            for rnd in range(1, self.max_rounds + 1):
                payload: dict[str, Any] = {
                    "model": self.gateway.model_id,
                    "messages": messages,
                    "max_tokens": self.max_completion_tokens,
                }
                if self.temperature is not None:
                    payload["temperature"] = self.temperature
                if tools:
                    payload["tools"] = tools
                    payload["tool_choice"] = "auto"

                t0 = time.perf_counter()
                try:
                    resp = self._transport(self.gateway, payload)
                except Exception as exc:
                    dt = time.perf_counter() - t0
                    termination = "api_error"
                    error_msg = str(exc)
                    events.append({"round": rnd, "event": "api_error", "error": error_msg, "elapsed_s": round(dt, 3)})
                    ledger.transition(EpisodeState.ERR)
                    break

                dt = time.perf_counter() - t0
                usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
                p_tok = int(usage.get("prompt_tokens", 0) or 0)
                c_tok = int(usage.get("completion_tokens", 0) or 0)
                r_tok = _extract_reasoning_tokens(usage)
                reasoning_tokens_total += r_tok

                choices = resp.get("choices", []) if isinstance(resp, dict) else []
                choice = choices[0] if choices else {}
                msg = choice.get("message", {}) if isinstance(choice, dict) else {}
                assistant_text = str(msg.get("content") or "")
                tool_calls = msg.get("tool_calls") or []

                # Fallback extraction if assistant wrote code directly in prose
                extracted = extract_python_code_from_text(assistant_text)
                if extracted:
                    current_code = extracted
                    draft_py.write_text(current_code, encoding="utf-8")

                ev: dict[str, Any] = {
                    "round": rnd,
                    "elapsed_s": round(dt, 3),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "reasoning_tokens": r_tok,
                    "finish_reason": choice.get("finish_reason"),
                    "tool_calls": [tc.get("function", {}).get("name") for tc in tool_calls] if tool_calls else [],
                    "assistant_chars": len(assistant_text),
                }
                events.append(ev)

                try:
                    ledger.record_turn(prompt_tokens=p_tok, completion_tokens=c_tok, elapsed_s=dt)
                except RuntimeError as exc:
                    termination = "budget_exceeded"
                    error_msg = str(exc)
                    events.append({"round": rnd, "event": "budget_exceeded", "error": error_msg})
                    break

                if self.mode == "H0_one_shot":
                    termination = "submitted" if current_code else "empty_output"
                    break

                # Append assistant message to conversation history (preserve reasoning_content for DeepSeek/Kimi)
                assist_msg: dict[str, Any] = {"role": "assistant", "content": assistant_text}
                if msg.get("reasoning_content") is not None:
                    assist_msg["reasoning_content"] = msg["reasoning_content"]
                if tool_calls:
                    assist_msg["tool_calls"] = tool_calls
                messages.append(assist_msg)

                if not tool_calls:
                    # Only terminate via text when THIS turn actually emitted code or cleanly stopped (not length-truncated thinking!)
                    if extracted and "def build" in extracted:
                        termination = "submitted_via_text"
                        break
                    if choice.get("finish_reason") != "length" and current_code and "def build" in current_code:
                        termination = "submitted_via_text"
                        break
                    if choice.get("finish_reason") == "length" and not assistant_text.strip():
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Your previous turn hit the token limit during internal reasoning before calling a tool "
                                    "or emitting code. Keep your reasoning brief and directly call `write_solution(code=...)` "
                                    "(or `submit_final()` if your current `solution.py` already passed verify) now."
                                ),
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": "Please write your complete `solution.py` using `write_solution` (or `submit_final`) and finish.",
                            }
                        )
                    continue

                submitted = False
                for tc in tool_calls:
                    tc_id = str(tc.get("id") or f"call_{rnd}")
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name") or "")
                    raw_args = fn_obj.get("arguments") or "{}"
                    try:
                        fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        fn_args = {}

                    tool_out: dict[str, Any]
                    if fn_name == "read_public_file":
                        tool_out = _safe_read_public_file(public_dir, str(fn_args.get("relpath", "")))
                    elif fn_name == "write_solution":
                        code_arg = str(fn_args.get("code", ""))
                        if code_arg.strip():
                            current_code = code_arg
                            last_verify_ok = False
                            draft_py.write_text(current_code, encoding="utf-8")
                            tool_out = {"ok": True, "chars": len(current_code), "lines": current_code.count("\n") + 1}
                        else:
                            tool_out = {"ok": False, "error": "Empty `code` passed to write_solution."}
                    elif fn_name == "write_and_verify_solution":
                        code_arg = str(fn_args.get("code", ""))
                        if not code_arg.strip():
                            tool_out = {"ok": False, "error": "Empty `code` passed to write_and_verify_solution."}
                        elif verify_fn is None or self.mode != "H3_cad_harness":
                            tool_out = {"ok": False, "error": "write_and_verify_solution is disabled in this harness mode."}
                        else:
                            current_code = code_arg
                            draft_py.write_text(current_code, encoding="utf-8")
                            verify_calls += 1
                            v_res = verify_fn(draft_py)
                            last_verify_ok = bool(v_res.get("v1_ok") and v_res.get("v2_ok") and v_res.get("v3_ok"))
                            if last_verify_ok:
                                last_verified_code = current_code
                            shown_v = _mask_verify_receipt(v_res) if self.mask_public_verify_feedback else v_res
                            tool_out = {"written_chars": len(current_code), **shown_v}
                            events.append({
                                "round": rnd,
                                "event": "verify",
                                "call_index": verify_calls,
                                "masked": self.mask_public_verify_feedback,
                                "verify": v_res,
                            })
                    elif fn_name == "patch_and_verify_solution":
                        old_txt = str(fn_args.get("old_text", ""))
                        new_txt = str(fn_args.get("new_text", ""))
                        init_rel = fn_args.get("init_from_public_relpath")
                        if verify_fn is None or self.mode != "H3_cad_harness":
                            tool_out = {"ok": False, "error": "patch_and_verify_solution is disabled in this harness mode."}
                        elif not old_txt:
                            tool_out = {"ok": False, "error": "Empty `old_text` passed to patch_and_verify_solution."}
                        else:
                            if not current_code:
                                rel_to_load = str(init_rel or "assets/baseline_nominal.py")
                                loaded = _safe_read_public_file(public_dir, rel_to_load, max_chars=200_000)
                                if loaded.get("ok"):
                                    current_code = str(loaded["content"])
                                else:
                                    tool_out = {
                                        "ok": False,
                                        "error": f"No solution.py exists yet and failed to init from {rel_to_load!r}: {loaded.get('error')}",
                                    }
                                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(tool_out, ensure_ascii=False)})
                                    continue
                            n_matches = current_code.count(old_txt)
                            if n_matches == 0:
                                tool_out = {"ok": False, "error": "old_text not found in current solution.py; verify exact indentation and snippet."}
                            elif n_matches > 1:
                                tool_out = {"ok": False, "error": f"old_text matched {n_matches} times; include more surrounding context for a unique match."}
                            else:
                                current_code = current_code.replace(old_txt, new_txt, 1)
                                draft_py.write_text(current_code, encoding="utf-8")
                                verify_calls += 1
                                v_res = verify_fn(draft_py)
                                last_verify_ok = bool(v_res.get("v1_ok") and v_res.get("v2_ok") and v_res.get("v3_ok"))
                                if last_verify_ok:
                                    last_verified_code = current_code
                                shown_v = _mask_verify_receipt(v_res) if self.mask_public_verify_feedback else v_res
                                tool_out = {"ok": True, "patched_chars": len(current_code), **shown_v}
                                events.append({
                                    "round": rnd,
                                    "event": "verify",
                                    "call_index": verify_calls,
                                    "masked": self.mask_public_verify_feedback,
                                    "verify": v_res,
                                })
                    elif fn_name == "check_python_syntax":
                        if not draft_py.exists():
                            tool_out = {"ok": False, "error": "No solution.py written yet."}
                        else:
                            try:
                                compile(draft_py.read_text(encoding="utf-8"), "solution.py", "exec")
                                tool_out = {"ok": True, "syntax": "valid"}
                            except SyntaxError as exc:
                                tool_out = {"ok": False, "error": f"SyntaxError line {exc.lineno}: {exc.msg}"}
                    elif fn_name == "verify_submission":
                        if verify_fn is None or self.mode != "H3_cad_harness":
                            tool_out = {"ok": False, "error": "verify_submission is disabled in this harness mode."}
                        elif not draft_py.exists():
                            tool_out = {"ok": False, "error": "No solution.py written yet. Call write_solution first."}
                        else:
                            verify_calls += 1
                            v_res = verify_fn(draft_py)
                            last_verify_ok = bool(v_res.get("v1_ok") and v_res.get("v2_ok") and v_res.get("v3_ok"))
                            if last_verify_ok:
                                last_verified_code = current_code
                            tool_out = _mask_verify_receipt(v_res) if self.mask_public_verify_feedback else v_res
                            events.append({
                                "round": rnd,
                                "event": "verify",
                                "call_index": verify_calls,
                                "masked": self.mask_public_verify_feedback,
                                "verify": v_res,
                            })
                    elif fn_name == "inspect_public_geometry":
                        if not self.enable_public_geometry_inspector:
                            tool_out = {"ok": False, "error": "inspect_public_geometry is disabled."}
                        else:
                            inspect_calls += 1
                            tool_out = run_public_geometry_inspector(
                                str(fn_args.get("python_code", "")),
                                public_dir,
                                sandbox=inspector_sandbox,
                                timeout_s=30,
                            )
                            events.append({"round": rnd, "event": "inspect_public_geometry", "call_index": inspect_calls, "ok": tool_out.get("ok")})
                    elif fn_name == "run_public_nominal_fea":
                        if public_fea_fn is None:
                            tool_out = {"ok": False, "error": "Public nominal FEA is not enabled for this task."}
                        elif not draft_py.exists():
                            tool_out = {"ok": False, "error": "No solution.py written yet. Write solution.py first."}
                        elif public_fea_calls >= self.max_public_fea_calls:
                            tool_out = {"ok": False, "error": f"Public nominal FEA call budget ({self.max_public_fea_calls}) reached."}
                        else:
                            public_fea_calls += 1
                            tool_out = public_fea_fn(draft_py)
                            events.append({"round": rnd, "event": "public_nominal_fea", "call_index": public_fea_calls, "result": tool_out})
                    elif fn_name == "submit_final":
                        code_arg = str(fn_args.get("code") or "")
                        if code_arg.strip():
                            current_code = code_arg
                            draft_py.write_text(current_code, encoding="utf-8")
                        tool_out = {"ok": bool(current_code.strip()), "status": "frozen_for_judge"}
                        submitted = True
                    else:
                        tool_out = {"ok": False, "error": f"Unknown tool: {fn_name}"}

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": json.dumps(tool_out, ensure_ascii=False),
                        }
                    )

                if submitted:
                    termination = "submitted"
                    break

        # Public-Verify rollback guard: if episode hit round/budget cap while latest draft failed Verify,
        # freeze the last code that passed public V1-V3 Verify rather than a broken mid-edit/probe draft.
        final_code = current_code
        rolled_back_to_last_verified = False
        has_distinct_last_verified = bool(last_verified_code and last_verified_code != current_code)
        if has_distinct_last_verified:
            ep_dir.mkdir(parents=True, exist_ok=True)
            (ep_dir / "last_verified_solution.py").write_text(last_verified_code, encoding="utf-8")
        if (
            self.enable_rollback
            and termination in ("max_rounds", "budget_exceeded")
            and not last_verify_ok
            and last_verified_code
        ):
            final_code = last_verified_code
            rolled_back_to_last_verified = True
            events.append({"event": "rollback_to_last_verified", "chars": len(final_code)})

        ledger.transition(EpisodeState.VAULT_FROZEN if termination != "api_error" else EpisodeState.ERR)
        usage_summary = {
            "mode": self.mode,
            "model_id": self.gateway.model_id,
            "seed": seed,
            "termination": termination,
            "mask_public_verify_feedback": self.mask_public_verify_feedback,
            "enable_rollback": self.enable_rollback,
            "rolled_back_to_last_verified": rolled_back_to_last_verified,
            "has_distinct_last_verified": has_distinct_last_verified,
            "error": error_msg,
            "rounds_used": ledger.rounds_used,
            "verify_calls": verify_calls,
            "inspect_calls": inspect_calls,
            "public_fea_calls": public_fea_calls,
            "prompt_tokens": ledger.prompt_tokens,
            "completion_tokens": ledger.completion_tokens,
            "reasoning_tokens": reasoning_tokens_total,
            "total_tokens": ledger.total_tokens(),
            "wall_s": ledger.wall_s,
            "code_chars": len(final_code),
        }
        return freeze_submission_to_vault(
            vault_root,
            episode_id=episode_id,
            task_id=context.task_id,
            model_id=self.gateway.model_id,
            harness_id=self.harness_id,
            seed=seed,
            solution_code=final_code,
            trajectory_events=events,
            usage_summary=usage_summary,
        )
