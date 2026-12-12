"""Tests for V5 Dual-Sandbox Unified Engine (Pro6000 bwrap Gen + A100 Docker Eval)."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import pytest

from cad_harness.dual_sandbox_backends import (
    A100DockerAirGapBackend,
    RemotePro6000BwrapBackend,
    RemotePro6000Spec,
    _safe_extract_remote_outputs,
    assert_no_private_exposure,
    load_dual_sandbox_config,
    redact_dual_sandbox_config,
)
from cad_harness.dual_sandbox_engine import (
    DualSandboxV5Engine,
    HandoffIntegrityError,
    _make_tree_writable,
    seal_v5_handoff_bundle,
    verify_v5_handoff_bundle,
)
from cad_harness.layer3_runner import ScriptedMockRunner, freeze_submission_to_vault
from cad_harness.layer6_report import run_security_ci_probes
from cad_harness.legacy_adapter import has_build123d

from conftest import CLEAN_BRACKET_SOLUTION


def _docker_eval_ready() -> bool:
    if shutil.which("docker") is None or not has_build123d():
        return False
    cfg = load_dual_sandbox_config()
    cad_env = Path(cfg["paths"]["cad_env"])
    if not cad_env.is_dir():
        return False
    p = subprocess.run(
        ["docker", "image", "inspect", cfg["runtime"]["eval_image"]],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return p.returncode == 0


def test_dual_sandbox_config_load_and_redaction() -> None:
    cfg = load_dual_sandbox_config(overrides={"runtime": {"gen_backend": "remote-ssh-bwrap"}})
    assert cfg["runtime"]["gen_backend"] == "remote-ssh-bwrap"
    assert cfg["runtime"]["eval_backend"] == "docker"
    assert int(cfg["uids"]["gen"]) == 20001
    assert int(cfg["uids"]["eval_compute"]) == 20002

    red = redact_dual_sandbox_config(cfg)
    assert "ssh_key" not in red
    assert "credentials_dir" not in red
    assert red["gen_uid"] == 20001
    assert red["eval_compute_uid"] == 20002


def test_a100_docker_and_pro6000_bwrap_command_flags_and_private_refusal(
    synthetic_bracket_bundle, tmp_path: Path
) -> None:
    # 1. A100DockerAirGapBackend hardened flags & private/ refusal
    db = A100DockerAirGapBackend(image="funcad-eval:v1", uid=20002, gid=20002)
    cmd = db.build_command(
        "/sandbox_bin/run.py",
        ro_binds={synthetic_bracket_bundle.public_dir: "/public"},
        rw_binds={tmp_path / "out": "/sandbox_out"},
    )
    joined = " ".join(cmd)
    for flag in (
        "docker run --rm --init",
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges:true",
        "--user 20002:20002",
        "funcad-eval:v1",
    ):
        assert flag in joined, f"Missing expected Docker hardening flag: {flag}"

    with pytest.raises(PermissionError):
        db.build_command("/sandbox_bin/run.py", ro_binds={synthetic_bracket_bundle.private_dir: "/private"})

    # 2. RemotePro6000BwrapBackend hardened flags & private/ refusal
    rb = RemotePro6000BwrapBackend(RemotePro6000Spec(host="127.0.0.1", port=22))
    argv = rb.build_remote_bwrap_argv(
        script_guest_path="/sandbox_bin/run.py",
        remote_jail_script="/remote/v5_runtime/jail.py",
        remote_etc_dir="/remote/job/etc",
        ro_binds={"/remote/job/in/public": "/public"},
        rw_binds={"/remote/job/out/rw_0": "/sandbox_out"},
        timeout_s=75,
    )
    rjoined = " ".join(argv)
    for flag in (
        "timeout --kill-after=5 75s bwrap",
        "--clearenv",
        "--die-with-parent",
        "--new-session",
        "--unshare-user --uid 20001 --gid 20001",
        "--unshare-ipc --unshare-uts --unshare-net",
        "--tmpfs /personal_fast_storage",
        "--remount-ro /",
        "/opt/jail.py --uid 20001 --gid 20001 --net none",
    ):
        assert flag in rjoined, f"Missing expected Pro6000 bwrap flag: {flag}"

    with pytest.raises(PermissionError):
        rb.build_remote_bwrap_argv(
            script_guest_path="/sandbox_bin/run.py",
            remote_jail_script="/remote/jail.py",
            remote_etc_dir="/remote/etc",
            ro_binds={"/remote/private": "/private"},
            rw_binds={},
        )

    # 3. Symlink & disguised contract.json directory refusal
    disguised = tmp_path / "not_called_priv"
    disguised.mkdir()
    (disguised / "contract.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError):
        assert_no_private_exposure([disguised], sandbox_label="test")

    sym = tmp_path / "sym_pub"
    sym.symlink_to(synthetic_bracket_bundle.public_dir)
    with pytest.raises(PermissionError):
        assert_no_private_exposure([sym], sandbox_label="test")


def test_safe_extract_remote_outputs_blocks_traversal_symlink_and_elf(tmp_path: Path) -> None:
    def _make_tar(add_fn) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            add_fn(tf)
        return buf.getvalue()

    # Path traversal rejected
    t_trav = _make_tar(lambda tf: tf.addfile(tarfile.TarInfo("../escape.txt"), io.BytesIO(b"x")))
    with pytest.raises(PermissionError, match="traversal"):
        _safe_extract_remote_outputs(t_trav, tmp_path / "dst1")

    # Symlink rejected
    def _add_sym(tf):
        ti = tarfile.TarInfo("link.step")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)

    with pytest.raises(PermissionError, match="forbidden tar entry"):
        _safe_extract_remote_outputs(_make_tar(_add_sym), tmp_path / "dst2")

    # ELF binary rejected
    def _add_elf(tf):
        data = b"\x7fELF\x02\x01\x01\x00"
        ti = tarfile.TarInfo("payload.bin")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    with pytest.raises(PermissionError, match="ELF"):
        _safe_extract_remote_outputs(_make_tar(_add_elf), tmp_path / "dst3")


def test_v5_handoff_seal_verify_and_tamper_detection(tmp_path: Path) -> None:
    rec = freeze_submission_to_vault(
        tmp_path / "vault",
        episode_id="ep_seal_01",
        task_id="S3_SYNTH_BRACKET",
        model_id="dryrun",
        harness_id="H3",
        seed=0,
        solution_code=CLEAN_BRACKET_SOLUTION,
    )
    h = seal_v5_handoff_bundle(
        rec,
        handoff_root=tmp_path / "handoff",
        gen_isolation_level="remote_pro6000_bwrap_airgap",
    )
    verified = verify_v5_handoff_bundle(h.handoff_dir)
    assert verified.solution_sha256 == rec.solution_sha256
    assert verified.gen_isolation_level == "remote_pro6000_bwrap_airgap"

    # Tampering solution.py MUST be detected
    _make_tree_writable(h.handoff_dir)
    h.solution_path.write_text(CLEAN_BRACKET_SOLUTION + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(HandoffIntegrityError, match="solution_sha256 mismatch"):
        verify_v5_handoff_bundle(h.handoff_dir)

    # Unexpected extra file MUST be detected
    h2 = seal_v5_handoff_bundle(
        rec,
        handoff_root=tmp_path / "handoff2",
        gen_isolation_level="docker_airgap",
    )
    _make_tree_writable(h2.handoff_dir)
    (h2.handoff_dir / "smuggled.txt").write_text("bad", encoding="utf-8")
    with pytest.raises(HandoffIntegrityError, match="Unexpected files"):
        verify_v5_handoff_bundle(h2.handoff_dir)


def test_standalone_security_ci_5_of_5_without_external_data(synthetic_bracket_bundle) -> None:
    rep = run_security_ci_probes(synthetic_bracket_bundle)
    assert rep["total_probes"] == 5
    assert rep["passed_count"] == 5
    assert rep["all_intercepted"] is True


@pytest.mark.skipif(not _docker_eval_ready(), reason="Requires A100 Docker Engine + funcad-eval:v1 + funcad-cad")
def test_live_a100_docker_dual_sandbox_e2e_and_redteam(synthetic_bracket_bundle, tmp_path: Path) -> None:
    """Real A100 Docker (`funcad-gen:v1` + `funcad-eval:v1`, userns-remap) 6-layer E2E + red-team audit."""
    engine = DualSandboxV5Engine.from_config(
        overrides={
            "paths": {"vaults": str(tmp_path / "vaults")},
            "runtime": {"gen_backend": "docker", "eval_backend": "docker"},
        }
    )

    # 1. Live Red-Team Audit on A100 Docker (gen uid=20001 + eval uid=20002 + 5-probe CI)
    audit = engine.run_redteam_audit(bundle=synthetic_bracket_bundle, audit_gen=True, audit_eval=True)
    assert audit["passed"] is True, json.dumps(audit, indent=2)
    assert audit["checks"]["gen_sandbox"]["uid"] == 20001
    assert audit["checks"]["eval_sandbox"]["uid"] == 20002
    assert audit["checks"]["eval_sandbox"]["network_blocked"] is True
    assert audit["checks"]["eval_sandbox"]["rootfs_readonly"] is True
    assert audit["checks"]["v5_security_ci_5probes"]["passed"] is True

    # 2. Full 6-Layer E2E: Docker Gen Verify -> Immutable Handoff -> A100 Docker Stage 5A -> Stage 5B Read-Only Judge
    def _supplier(rnd: int, feedback):
        if rnd == 1:
            return "import subprocess\nfrom dataclasses import dataclass\n@dataclass\nclass Params:\n    step_height_delta_mm: float = 0.0\ndef build(p=Params()): return None\n"
        assert feedback is not None and feedback["v1_ok"] is False
        return CLEAN_BRACKET_SOLUTION

    res = engine.run_episode(
        synthetic_bracket_bundle,
        runner=ScriptedMockRunner(_supplier, max_rounds=2),
        episode_id="ep_live_a100_docker",
        seed=0,
        run_verify_in_gen=True,
        n_samples=2500,
    )
    assert res.gen_isolation_level == "docker_airgap"
    assert res.eval_isolation_level == "docker_airgap"
    assert res.strict_pass == 1, res.failure_reasons
    assert res.continuous_official == 100.0
    assert res.gen_verify_summary is not None and res.gen_verify_summary["v3_ok"] is True
    sc = json.loads(Path(res.scorecard_path).read_text(encoding="utf-8"))
    assert sc["provenance"]["dual_sandbox_unified"] is True
    assert sc["provenance"]["eval_isolation_level"] == "docker_airgap"


@pytest.mark.skipif(
    not os.environ.get("V5_DUAL_SANDBOX_CONFIG") or not _docker_eval_ready(),
    reason="Set V5_DUAL_SANDBOX_CONFIG=/path/to/sandbox.pro6000_a100.toml to run live cross-machine Pro6000+A100 E2E",
)
def test_live_cross_machine_pro6000_bwrap_plus_a100_docker_e2e(synthetic_bracket_bundle, tmp_path: Path) -> None:
    """Real two-machine production E2E: Pro6000 bwrap+jail (Gen/Verify/Inspect) -> Handoff -> A100 Docker (Eval)."""
    cfg_path = Path(os.environ["V5_DUAL_SANDBOX_CONFIG"])
    engine = DualSandboxV5Engine.from_config(cfg_path, vaults_root=tmp_path / "vaults_cross")
    assert engine.gen_sandbox.isolation_level == "remote_pro6000_bwrap_airgap"
    assert engine.eval_sandbox.isolation_level == "docker_airgap"

    # 1. Live Red-Team Audit across BOTH Pro6000 bwrap AND A100 Docker + V5 CI
    audit = engine.run_redteam_audit(bundle=synthetic_bracket_bundle, audit_gen=True, audit_eval=True)
    assert audit["passed"] is True, json.dumps(audit, indent=2)
    assert audit["checks"]["gen_sandbox"]["isolation_level"] == "remote_pro6000_bwrap_airgap"
    assert audit["checks"]["gen_sandbox"]["uid"] == 20001
    assert audit["checks"]["gen_sandbox"]["cap_eff_zero"] is True
    assert audit["checks"]["gen_sandbox"]["no_new_privs"] is True
    assert audit["checks"]["gen_sandbox"]["network_blocked"] is True
    assert audit["checks"]["eval_sandbox"]["isolation_level"] == "docker_airgap"
    assert audit["checks"]["eval_sandbox"]["uid"] == 20002

    # 2. Live Public Geometry Inspector running inside Pro6000 bwrap
    insp = engine.inspect_on_gen(
        "from build123d import Box\nb = Box(10, 20, 30)\nprint('PRO6000_BBOX', round(b.volume, 1))\n",
        synthetic_bracket_bundle.public_dir,
        timeout_s=45,
    )
    assert insp["ok"] is True, insp
    assert insp["isolation_level"] == "remote_pro6000_bwrap_airgap"
    assert "PRO6000_BBOX 6000.0" in insp["stdout"]

    # 3. Full 6-Layer Cross-Machine E2E Episode
    def _supplier(rnd: int, feedback):
        if rnd == 1:
            return "import os\nfrom dataclasses import dataclass\n@dataclass\nclass Params:\n    step_height_delta_mm: float = 0.0\ndef build(p=Params()): return None\n"
        assert feedback is not None and feedback["v1_ok"] is False
        return CLEAN_BRACKET_SOLUTION

    res = engine.run_episode(
        synthetic_bracket_bundle,
        runner=ScriptedMockRunner(_supplier, max_rounds=2),
        episode_id="ep_live_pro6000_a100",
        seed=0,
        run_verify_in_gen=True,
        n_samples=2500,
    )
    assert res.gen_isolation_level == "remote_pro6000_bwrap_airgap"
    assert res.eval_isolation_level == "docker_airgap"
    assert res.strict_pass == 1, res.failure_reasons
    assert res.continuous_official == 100.0
    assert res.gen_verify_summary is not None and res.gen_verify_summary["v3_ok"] is True
    assert Path(res.handoff_dir, "handoff_manifest.json").is_file()
    assert Path(res.scorecard_path).is_file()
