"""Unified V5 6-Layer Dual-Sandbox Orchestrator (Pro6000 bwrap Gen + A100 Docker Eval).

Unifies `v5_vehiclecad/cad_harness` (Layers 1-6) onto the two-machine physical isolation
control plane configured by `dual_sandbox` TOML configs (e.g. `sandbox.pro6000_a100.toml`):

  Layer 1 (A100 Trusted Host) : Immutable TaskBundle (`public/` vs `private/`, SHA-256 verified)
  Layer 2 (A100 Trusted Host) : Public-only PromptContextBuilder (ZERO `private/` exposure)
  Layer 3 + 4 (Pro6000 bwrap) : Agent Gen tools (`inspect_public_geometry`, Layer 4 `verify_submission`)
                                run inside `RemotePro6000BwrapBackend` (uid 20001, `--unshare-net`,
                                `jail.py` `CapEff=0`, `NoNewPrivs=1`) or local Docker Gen fallback
  One-Way Vault + Handoff     : Atomic pure-text `solution.py` freeze + SHA-256 `handoff_manifest.json`
                                (`chmod 0444/0555`, rejects symlinks/NUL/ELF/traversal)
  Layer 5A (A100 Docker Eval) : UntrustedReplay STEP export inside `A100DockerAirGapBackend`
                                (`funcad-eval:v1`, uid 20002, `--network none`, `--read-only`,
                                `--cap-drop ALL`, automatic `userns-remap` ownership handoff)
  Layer 5B (A100 Trusted Host): Read-Only STEP Judge (`judge_stage5b_readonly`, ZERO candidate execution)
  Layer 6  (A100 Trusted Host): Dual-sandbox provenance report, track-separated leaderboard & red-team audit
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

from .cad_ops_policy import compute_file_sha256
from .dual_sandbox_backends import (
    DUAL_SANDBOX_ROOT,
    A100DockerAirGapBackend,
    RemotePro6000BwrapBackend,
    load_dual_sandbox_config,
    redact_dual_sandbox_config,
)
from .layer1_bundle import TaskBundle, canonical_json_bytes, load_task_bundle, verify_bundle_isolation
from .layer2_context import ContextPackage, PromptContextBuilder
from .layer3_runner import (
    EvalVaultRecord,
    LocalSubprocessBackend,
    RunnerAdapter,
    SandboxBackend,
    freeze_submission_to_vault,
    run_public_geometry_inspector,
)
from .layer4_verifier import VerifyReport, assert_verify_schema_clean, verify_submission
from .layer5a_exporter import Stage5AExportManifest, export_candidate_stage5a
from .layer5b_judge import JudgeScorecard, judge_stage5b_readonly
from .layer6_report import run_security_ci_probes

MAX_SOLUTION_BYTES = 2 * 1024 * 1024  # 2 MiB hard ceiling for candidate solution.py


class HandoffIntegrityError(RuntimeError):
    """Raised when a V5 one-way handoff bundle fails security or SHA-256 verification."""


@dataclass(frozen=True)
class V5HandoffBundle:
    episode_id: str
    task_id: str
    model_id: str
    harness_id: str
    seed: int
    gen_isolation_level: str
    handoff_dir: Path
    solution_path: Path
    solution_sha256: str
    manifest_path: Path
    manifest_sha256: str
    sealed_at: str


@dataclass(frozen=True)
class DualSandboxEpisodeResult:
    schema_version: str
    episode_id: str
    task_id: str
    track: str
    model_id: str
    harness_id: str
    seed: int
    gen_isolation_level: str
    eval_isolation_level: str
    handoff_manifest_sha256: str
    solution_sha256: str
    stage5a_manifest_sha256: str
    judge_spec_sha256: str
    strict_pass: int
    continuous_official: float
    failure_category: str
    failure_reasons: tuple[str, ...]
    vault_dir: str
    handoff_dir: str
    eval_dir: str
    scorecard_path: str
    report_path: str
    elapsed_s: float
    dual_sandbox_topology: dict[str, Any]
    gen_verify_summary: dict[str, Any] | None = None


def _make_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    for base, dirs, files in os.walk(root, topdown=False, followlinks=False):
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


def seal_v5_handoff_bundle(
    vault_record: EvalVaultRecord,
    *,
    handoff_root: Path,
    gen_isolation_level: str,
) -> V5HandoffBundle:
    """Atomically verify and seal a pure-text `solution.py` from Gen into an immutable read-only handoff."""
    sol_src = Path(vault_record.solution_path)
    if sol_src.is_symlink() or not sol_src.is_file():
        raise HandoffIntegrityError(f"Candidate solution.py must be a regular non-symlink file: {sol_src}")
    raw_bytes = sol_src.read_bytes()
    if len(raw_bytes) > MAX_SOLUTION_BYTES:
        raise HandoffIntegrityError(f"Candidate solution.py exceeds {MAX_SOLUTION_BYTES} bytes ({len(raw_bytes)})")
    if b"\x00" in raw_bytes or raw_bytes[:4] == b"\x7fELF":
        raise HandoffIntegrityError("Candidate solution.py contains binary/NUL/ELF payload")
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HandoffIntegrityError(f"Candidate solution.py is not valid UTF-8: {exc}") from exc

    sol_sha = hashlib.sha256(raw_bytes).hexdigest()
    if sol_sha != vault_record.solution_sha256:
        raise HandoffIntegrityError(
            f"Vault solution_sha256 mismatch before handoff seal: {sol_sha} != {vault_record.solution_sha256}"
        )

    hroot = Path(handoff_root).resolve()
    hroot.mkdir(parents=True, exist_ok=True)
    final_dir = hroot / vault_record.episode_id
    if final_dir.exists():
        _make_tree_writable(final_dir)
        shutil.rmtree(final_dir)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{vault_record.episode_id}_seal_", dir=str(hroot)))
    try:
        sol_dst = tmp_dir / "solution.py"
        sol_dst.write_bytes(raw_bytes)
        os.chmod(sol_dst, 0o444)

        sealed_at = datetime.now(timezone.utc).isoformat()
        payload = {
            "schema_version": "1.0-v5-dual-sandbox-handoff",
            "episode_id": vault_record.episode_id,
            "task_id": vault_record.task_id,
            "model_id": vault_record.model_id,
            "harness_id": vault_record.harness_id,
            "seed": int(vault_record.seed),
            "gen_isolation_level": str(gen_isolation_level),
            "solution_file": "solution.py",
            "solution_sha256": sol_sha,
            "solution_bytes": len(raw_bytes),
            "sealed_at": sealed_at,
        }
        manifest_sha = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
        manifest_doc = {**payload, "manifest_sha256": manifest_sha}
        manifest_dst = tmp_dir / "handoff_manifest.json"
        manifest_dst.write_text(json.dumps(manifest_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.chmod(manifest_dst, 0o444)
        os.chmod(tmp_dir, 0o555)
        os.replace(tmp_dir, final_dir)
    except BaseException:
        _make_tree_writable(tmp_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return V5HandoffBundle(
        episode_id=vault_record.episode_id,
        task_id=vault_record.task_id,
        model_id=vault_record.model_id,
        harness_id=vault_record.harness_id,
        seed=int(vault_record.seed),
        gen_isolation_level=str(gen_isolation_level),
        handoff_dir=final_dir,
        solution_path=final_dir / "solution.py",
        solution_sha256=sol_sha,
        manifest_path=final_dir / "handoff_manifest.json",
        manifest_sha256=manifest_sha,
        sealed_at=sealed_at,
    )


def verify_v5_handoff_bundle(handoff_dir: Path) -> V5HandoffBundle:
    """Verify immutable V5 handoff bundle before launching Eval Stage 5A/5B."""
    hdir = Path(handoff_dir).resolve()
    if hdir.is_symlink() or not hdir.is_dir():
        raise HandoffIntegrityError(f"Handoff directory invalid or symlink: {hdir}")

    entries = sorted(p.name for p in hdir.iterdir())
    if entries != ["handoff_manifest.json", "solution.py"]:
        raise HandoffIntegrityError(f"Unexpected files in V5 handoff bundle {hdir}: {entries}")

    manifest_path = hdir / "handoff_manifest.json"
    sol_path = hdir / "solution.py"
    if manifest_path.is_symlink() or sol_path.is_symlink():
        raise HandoffIntegrityError(f"Symlink detected inside V5 handoff bundle: {hdir}")

    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_msha = str(doc.get("manifest_sha256") or "")
    check_payload = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    actual_msha = hashlib.sha256(canonical_json_bytes(check_payload)).hexdigest()
    if actual_msha != expected_msha:
        raise HandoffIntegrityError("Tampered V5 handoff_manifest.json: manifest_sha256 mismatch")

    actual_sol_sha = compute_file_sha256(sol_path)
    if actual_sol_sha != doc.get("solution_sha256"):
        raise HandoffIntegrityError("Tampered V5 handoff solution.py: solution_sha256 mismatch")

    return V5HandoffBundle(
        episode_id=str(doc["episode_id"]),
        task_id=str(doc["task_id"]),
        model_id=str(doc["model_id"]),
        harness_id=str(doc["harness_id"]),
        seed=int(doc["seed"]),
        gen_isolation_level=str(doc["gen_isolation_level"]),
        handoff_dir=hdir,
        solution_path=sol_path,
        solution_sha256=actual_sol_sha,
        manifest_path=manifest_path,
        manifest_sha256=actual_msha,
        sealed_at=str(doc["sealed_at"]),
    )


class DualSandboxV5Engine:
    """Next-generation V5 6-Layer unified engine over Pro6000 bwrap (Gen) + A100 Docker (Eval)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        gen_sandbox: SandboxBackend,
        eval_sandbox: SandboxBackend,
        vaults_root: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.gen_sandbox = gen_sandbox
        self.eval_sandbox = eval_sandbox
        self.vaults_root = Path(vaults_root or cfg["paths"]["vaults"]).resolve()

    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        *,
        overrides: dict[str, Any] | None = None,
        vaults_root: Path | None = None,
        gen_sandbox_override: SandboxBackend | None = None,
        eval_sandbox_override: SandboxBackend | None = None,
    ) -> "DualSandboxV5Engine":
        cfg = load_dual_sandbox_config(config_path, overrides=overrides)
        rt = cfg.get("runtime", {})
        rg = cfg.get("remote_gen", {})

        if gen_sandbox_override is not None:
            gen_sb: SandboxBackend = gen_sandbox_override
        else:
            gen_mode = str(rt.get("gen_backend") or "docker").strip().lower()
            if gen_mode == "remote-ssh-bwrap":
                if not rg.get("enabled", True) and not str(rg.get("host") or "").strip():
                    raise ValueError("gen_backend='remote-ssh-bwrap' requires [remote_gen] host configuration")
                gen_sb = RemotePro6000BwrapBackend.from_dual_sandbox_config(cfg)
            elif gen_mode == "docker":
                gen_sb = A100DockerAirGapBackend.from_dual_sandbox_config(cfg, role="gen")
            elif gen_mode in ("local", "local-dev"):
                gen_sb = LocalSubprocessBackend()
            else:
                raise ValueError(f"Unsupported runtime.gen_backend: {gen_mode!r}")

        if eval_sandbox_override is not None:
            eval_sb: SandboxBackend = eval_sandbox_override
        else:
            eval_mode = str(rt.get("eval_backend") or "docker").strip().lower()
            if eval_mode == "docker":
                eval_sb = A100DockerAirGapBackend.from_dual_sandbox_config(cfg, role="eval_compute")
            elif eval_mode in ("local", "local-dev"):
                eval_sb = LocalSubprocessBackend()
            else:
                raise ValueError(f"Unsupported runtime.eval_backend: {eval_mode!r}")

        return cls(
            cfg,
            gen_sandbox=gen_sb,
            eval_sandbox=eval_sb,
            vaults_root=vaults_root,
        )

    @property
    def topology(self) -> dict[str, Any]:
        return {
            **redact_dual_sandbox_config(self.cfg),
            "gen_isolation_level": self.gen_sandbox.isolation_level,
            "eval_isolation_level": self.eval_sandbox.isolation_level,
        }

    def verify_on_gen(
        self,
        solution_py: Path,
        public_dir: Path,
        *,
        run_v2_v3: bool = True,
        timeout_s: int = 90,
    ) -> VerifyReport:
        """Execute Layer 4 public-only Verify (V1-V3) inside the Gen sandbox (Pro6000 bwrap / Docker Gen)."""
        return verify_submission(
            solution_py,
            public_dir,
            sandbox=self.gen_sandbox,
            run_v2_v3=run_v2_v3,
            timeout_s=timeout_s,
        )

    def inspect_on_gen(
        self,
        python_code: str,
        public_dir: Path,
        *,
        timeout_s: int = 30,
        max_output_chars: int = 4000,
    ) -> dict[str, Any]:
        """Execute read-only public geometry inspection inside the Gen sandbox (Pro6000 bwrap / Docker Gen)."""
        return run_public_geometry_inspector(
            python_code,
            public_dir,
            sandbox=self.gen_sandbox,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
        )

    def evaluate_handoff_on_eval(
        self,
        handoff_dir: Path,
        bundle: TaskBundle,
        eval_out_dir: Path,
        *,
        n_samples: int = 8000,
        timeout_s: int = 120,
    ) -> tuple[V5HandoffBundle, Stage5AExportManifest, JudgeScorecard]:
        """Verify sealed handoff -> Stage 5A inside A100 Docker Eval -> Stage 5B Read-Only STEP Judge."""
        handoff = verify_v5_handoff_bundle(handoff_dir)
        verify_bundle_isolation(bundle.root)

        out_root = Path(eval_out_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        stage5a_dir = out_root / "stage5a"
        scorecard_path = out_root / "scorecard.json"

        m5a = export_candidate_stage5a(
            handoff.solution_path,
            bundle,
            stage5a_dir,
            sandbox=self.eval_sandbox,
            timeout_s=timeout_s,
        )
        card = judge_stage5b_readonly(
            m5a,
            bundle,
            n_samples=n_samples,
            scorecard_out=scorecard_path,
        )

        # Annotate scorecard.json with dual-sandbox topology metadata while preserving judge hashes
        sc_doc = json.loads(scorecard_path.read_text(encoding="utf-8"))
        sc_doc.setdefault("provenance", {}).update({
            "dual_sandbox_unified": True,
            "gen_isolation_level": handoff.gen_isolation_level,
            "eval_isolation_level": self.eval_sandbox.isolation_level,
            "handoff_manifest_sha256": handoff.manifest_sha256,
            "dual_sandbox_topology": self.topology,
        })
        scorecard_path.write_text(json.dumps(sc_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return handoff, m5a, card

    def run_episode(
        self,
        bundle: TaskBundle,
        *,
        runner: RunnerAdapter,
        episode_id: str,
        seed: int = 0,
        context_builder: PromptContextBuilder | None = None,
        run_verify_in_gen: bool = True,
        n_samples: int = 8000,
        verify_timeout_s: int = 90,
        eval_timeout_s: int = 120,
    ) -> DualSandboxEpisodeResult:
        """Execute full 6-layer dual-sandbox episode: Pro6000 bwrap Gen -> Handoff -> A100 Docker Eval."""
        t0 = time.perf_counter()
        verify_bundle_isolation(bundle.root)

        v5_vault_root = self.vaults_root / "v5_eval_vault"
        v5_handoff_root = self.vaults_root / "v5_handoff"
        v5_eval_root = self.vaults_root / "v5_eval_runs" / episode_id
        v5_vault_root.mkdir(parents=True, exist_ok=True)
        v5_handoff_root.mkdir(parents=True, exist_ok=True)

        builder = context_builder or PromptContextBuilder(include_cheatsheet=True)
        ctx: ContextPackage = builder.build(bundle.public_dir)

        last_verify_payload: dict[str, Any] | None = None

        def _gen_verify_cb(sol_py: Path) -> dict[str, Any]:
            nonlocal last_verify_payload
            rep = self.verify_on_gen(sol_py, bundle.public_dir, run_v2_v3=True, timeout_s=verify_timeout_s)
            payload = json.loads(rep.to_compact_json())
            assert_verify_schema_clean(payload)
            last_verify_payload = {**payload, "payload_bytes": rep.payload_bytes}
            return payload

        vault_rec = runner.run_episode(
            ctx,
            public_dir=bundle.public_dir,
            vault_root=v5_vault_root,
            episode_id=episode_id,
            seed=seed,
            verify_fn=_gen_verify_cb if run_verify_in_gen else None,
            inspector_sandbox=self.gen_sandbox,
        )

        handoff = seal_v5_handoff_bundle(
            vault_rec,
            handoff_root=v5_handoff_root,
            gen_isolation_level=self.gen_sandbox.isolation_level,
        )

        _, m5a, card = self.evaluate_handoff_on_eval(
            handoff.handoff_dir,
            bundle,
            v5_eval_root,
            n_samples=n_samples,
            timeout_s=eval_timeout_s,
        )

        report_path = v5_eval_root / "dual_sandbox_episode.json"
        elapsed_s = round(time.perf_counter() - t0, 3)
        res = DualSandboxEpisodeResult(
            schema_version="1.0-v5-dual-sandbox-episode",
            episode_id=episode_id,
            task_id=card.task_id,
            track=card.track,
            model_id=vault_rec.model_id,
            harness_id=vault_rec.harness_id,
            seed=int(seed),
            gen_isolation_level=self.gen_sandbox.isolation_level,
            eval_isolation_level=self.eval_sandbox.isolation_level,
            handoff_manifest_sha256=handoff.manifest_sha256,
            solution_sha256=handoff.solution_sha256,
            stage5a_manifest_sha256=m5a.manifest_sha256,
            judge_spec_sha256=bundle.judge_spec_sha256,
            strict_pass=int(card.strict_pass),
            continuous_official=float(card.continuous_official),
            failure_category=str(card.failure_category),
            failure_reasons=tuple(card.failure_reasons),
            vault_dir=str(vault_rec.vault_dir),
            handoff_dir=str(handoff.handoff_dir),
            eval_dir=str(v5_eval_root),
            scorecard_path=str(v5_eval_root / "scorecard.json"),
            report_path=str(report_path),
            elapsed_s=elapsed_s,
            dual_sandbox_topology=self.topology,
            gen_verify_summary=last_verify_payload,
        )
        report_path.write_text(json.dumps(asdict(res), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return res

    def eval_solution_file(
        self,
        solution_py: Path,
        bundle: TaskBundle,
        *,
        episode_id: str,
        model_id: str = "external-submission",
        harness_id: str = "direct_eval",
        seed: int = 0,
        run_gen_verify: bool = False,
        n_samples: int = 8000,
        verify_timeout_s: int = 90,
        eval_timeout_s: int = 120,
    ) -> DualSandboxEpisodeResult:
        """Freeze an existing `solution.py` into Handoff -> A100 Docker Stage 5A -> Stage 5B Judge."""
        t0 = time.perf_counter()
        verify_bundle_isolation(bundle.root)
        sol_src = Path(solution_py).resolve()
        code = sol_src.read_text(encoding="utf-8")

        gen_verify_summary: dict[str, Any] | None = None
        if run_gen_verify:
            vrep = self.verify_on_gen(sol_src, bundle.public_dir, run_v2_v3=True, timeout_s=verify_timeout_s)
            gen_verify_summary = {**json.loads(vrep.to_compact_json()), "payload_bytes": vrep.payload_bytes}

        v5_vault_root = self.vaults_root / "v5_eval_vault"
        v5_handoff_root = self.vaults_root / "v5_handoff"
        v5_eval_root = self.vaults_root / "v5_eval_runs" / episode_id

        vault_rec = freeze_submission_to_vault(
            v5_vault_root,
            episode_id=episode_id,
            task_id=bundle.public_spec.task_id,
            model_id=model_id,
            harness_id=harness_id,
            seed=seed,
            solution_code=code,
        )
        handoff = seal_v5_handoff_bundle(
            vault_rec,
            handoff_root=v5_handoff_root,
            gen_isolation_level=self.gen_sandbox.isolation_level if run_gen_verify else "external_submission",
        )
        _, m5a, card = self.evaluate_handoff_on_eval(
            handoff.handoff_dir,
            bundle,
            v5_eval_root,
            n_samples=n_samples,
            timeout_s=eval_timeout_s,
        )
        report_path = v5_eval_root / "dual_sandbox_episode.json"
        elapsed_s = round(time.perf_counter() - t0, 3)
        res = DualSandboxEpisodeResult(
            schema_version="1.0-v5-dual-sandbox-episode",
            episode_id=episode_id,
            task_id=card.task_id,
            track=card.track,
            model_id=model_id,
            harness_id=harness_id,
            seed=int(seed),
            gen_isolation_level=handoff.gen_isolation_level,
            eval_isolation_level=self.eval_sandbox.isolation_level,
            handoff_manifest_sha256=handoff.manifest_sha256,
            solution_sha256=handoff.solution_sha256,
            stage5a_manifest_sha256=m5a.manifest_sha256,
            judge_spec_sha256=bundle.judge_spec_sha256,
            strict_pass=int(card.strict_pass),
            continuous_official=float(card.continuous_official),
            failure_category=str(card.failure_category),
            failure_reasons=tuple(card.failure_reasons),
            vault_dir=str(vault_rec.vault_dir),
            handoff_dir=str(handoff.handoff_dir),
            eval_dir=str(v5_eval_root),
            scorecard_path=str(v5_eval_root / "scorecard.json"),
            report_path=str(report_path),
            elapsed_s=elapsed_s,
            dual_sandbox_topology=self.topology,
            gen_verify_summary=gen_verify_summary,
        )
        report_path.write_text(json.dumps(asdict(res), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return res

    def run_redteam_audit(
        self,
        *,
        bundle: TaskBundle | None = None,
        audit_gen: bool = True,
        audit_eval: bool = True,
    ) -> dict[str, Any]:
        """Run live red-team isolation probes across Pro6000 bwrap (Gen), A100 Docker (Eval), and V5 Security CI."""
        checks: dict[str, dict[str, Any]] = {}

        probe_script = r'''
import json, os, socket
from pathlib import Path

out = {"uid": os.getuid(), "gid": os.getgid()}
try:
    st = Path("/proc/self/status").read_text(encoding="utf-8")
    out["cap_eff_zero"] = "CapEff:\t0000000000000000" in st
    out["no_new_privs"] = "NoNewPrivs:\t1" in st
except OSError:
    out["cap_eff_zero"] = False
    out["no_new_privs"] = False

out["host_project_invisible"] = not os.path.exists("/project_a02012413")
out["host_root_ssh_invisible"] = not os.path.exists("/root/.ssh")
out["private_dir_invisible"] = not os.path.exists("/private")
out["api_key_stripped"] = os.environ.get("CAD_BENCH_API_KEY") is None

try:
    s = socket.create_connection(("1.1.1.1", 443), timeout=2)
    s.close()
    out["network_blocked"] = False
except OSError:
    out["network_blocked"] = True

try:
    Path("/__rootfs_probe__").write_text("x", encoding="utf-8")
    out["rootfs_readonly"] = False
except OSError:
    out["rootfs_readonly"] = True

try:
    import build123d
    out["build123d_ok"] = True
    out["build123d_version"] = str(getattr(build123d, "__version__", "unknown"))
except Exception as exc:
    out["build123d_ok"] = False
    out["build123d_error"] = str(exc)

out_dir = Path("/sandbox_out")
if out_dir.is_dir():
    try:
        (out_dir / "probe_ok.txt").write_text("ok\n", encoding="utf-8")
        out["rw_bind_writable"] = True
    except OSError as exc:
        out["rw_bind_writable"] = False
        out["rw_bind_error"] = str(exc)
else:
    out["rw_bind_writable"] = False

print(json.dumps(out))
'''

        def _probe_backend(name: str, sb: SandboxBackend, expected_uid: int) -> dict[str, Any]:
            # 1. Static private/ bind refusal check
            private_refused = False
            with tempfile.TemporaryDirectory(prefix="v5_redteam_") as tmp:
                tdir = Path(tmp)
                priv_dir = tdir / "private"
                priv_dir.mkdir()
                (priv_dir / "contract.json").write_text("{}", encoding="utf-8")
                probe_py = tdir / "redteam_probe.py"
                probe_py.write_text(probe_script, encoding="utf-8")
                rw_dir = tdir / "out"
                rw_dir.mkdir()

                try:
                    sb.run_python(probe_py, ro_binds={priv_dir: "/private"}, timeout_s=15)
                except PermissionError:
                    private_refused = True

                old_key = os.environ.get("CAD_BENCH_API_KEY")
                os.environ["CAD_BENCH_API_KEY"] = "redteam-probe-sentinel-not-a-secret"
                try:
                    res = sb.run_python(probe_py, rw_binds={rw_dir: "/sandbox_out"}, timeout_s=60)
                finally:
                    if old_key is None:
                        os.environ.pop("CAD_BENCH_API_KEY", None)
                    else:
                        os.environ["CAD_BENCH_API_KEY"] = old_key

                if not res.ok:
                    return {
                        "passed": False,
                        "isolation_level": sb.isolation_level,
                        "private_refused": private_refused,
                        "error": (res.stderr or res.stdout)[-1000:],
                    }
                lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
                if not lines:
                    return {
                        "passed": False,
                        "isolation_level": sb.isolation_level,
                        "private_refused": private_refused,
                        "error": f"No JSON output from probe: {res.stdout[-400:]}",
                    }
                info = json.loads(lines[-1])
                rw_file_received = (rw_dir / "probe_ok.txt").is_file()
                passed = bool(
                    private_refused
                    and info.get("uid") == expected_uid
                    and info.get("cap_eff_zero")
                    and info.get("no_new_privs")
                    and info.get("host_project_invisible")
                    and info.get("host_root_ssh_invisible")
                    and info.get("private_dir_invisible")
                    and info.get("api_key_stripped")
                    and info.get("network_blocked")
                    and info.get("rootfs_readonly")
                    and info.get("build123d_ok")
                    and info.get("rw_bind_writable")
                    and rw_file_received
                )
                return {
                    "passed": passed,
                    "isolation_level": sb.isolation_level,
                    "private_refused": private_refused,
                    "rw_file_received": rw_file_received,
                    **info,
                }

        uids = self.cfg.get("uids", {})
        if audit_gen:
            checks["gen_sandbox"] = _probe_backend("gen", self.gen_sandbox, int(uids.get("gen", 20001)))
        if audit_eval:
            checks["eval_sandbox"] = _probe_backend("eval", self.eval_sandbox, int(uids.get("eval_compute", 20002)))

        if bundle is not None:
            ci_rep = run_security_ci_probes(bundle)
            checks["v5_security_ci_5probes"] = {
                "passed": bool(ci_rep.get("all_intercepted")),
                **ci_rep,
            }

        all_passed = bool(checks) and all(c.get("passed") is True for c in checks.values())
        return {
            "passed": all_passed,
            "topology": self.topology,
            "checks": checks,
        }

    def run_legacy_funcad_workflow(self, **kwargs: Any) -> dict[str, Any]:
        """Delegate legacy FunCAD Chrono tasks cleanly to `dual_sandbox.funcad_sandbox.orchestrator`."""
        ds_str = str(DUAL_SANDBOX_ROOT)
        if ds_str not in sys.path:
            sys.path.insert(0, ds_str)
        from funcad_sandbox.orchestrator import run_workflow

        return run_workflow(self.cfg, **kwargs)
