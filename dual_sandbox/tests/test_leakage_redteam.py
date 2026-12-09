"""Live red-team isolation and leakage tests across Docker (gen/eval_compute/eval_reviewer)
and optionally remote Pro6000 bwrap gen sandbox."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from funcad_sandbox.config import load_config
from funcad_sandbox.orchestrator import run_leakage_audit


def _docker_available() -> bool:
    return shutil.which("docker") is not None


@unittest.skipUnless(_docker_available(), "Requires Docker Engine")
class LeakageRedTeamTests(unittest.TestCase):
    def test_docker_three_role_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(overrides={"paths": {"vaults": str(Path(tmp) / "vaults")}})
            report = run_leakage_audit(cfg, backend="docker")
            self.assertTrue(report["passed"], f"Docker leakage audit failed: {report}")
            self.assertTrue(report["checks"]["docker_gen_20001"]["passed"])
            self.assertTrue(report["checks"]["docker_eval_compute_20002"]["passed"])
            self.assertTrue(report["checks"]["docker_eval_reviewer_20003"]["passed"])

    @unittest.skipUnless(os.environ.get("FUNCAD_TEST_REMOTE_CONFIG"), "Set FUNCAD_TEST_REMOTE_CONFIG to audit remote Pro6000 bwrap")
    def test_remote_pro6000_bwrap_gen_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(
                os.environ["FUNCAD_TEST_REMOTE_CONFIG"],
                overrides={"paths": {"vaults": str(Path(tmp) / "vaults")}},
            )
            report = run_leakage_audit(cfg, backend="remote-bwrap")
            self.assertTrue(report["passed"], f"Pro6000 bwrap leakage audit failed: {report}")
            self.assertTrue(report["checks"]["pro6000_bwrap_gen_20001"]["passed"])


if __name__ == "__main__":
    unittest.main()
