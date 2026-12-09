"""Real build123d + PyChrono + 10Hz STEP B-Rep audit + publication_valid() + funcad_scoring
E2E tests running through the hardened dual-sandbox pipeline."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from funcad_sandbox.config import DS_ROOT, load_config
from funcad_sandbox.orchestrator import run_workflow, score_batch

HARNESS_ROOT = DS_ROOT.parent


def _e2e_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    cfg = load_config()
    return Path(cfg["paths"]["cad_env"]).is_dir() and Path(cfg["paths"]["chrono_env"]).is_dir()


@unittest.skipUnless(_e2e_ready(), "Requires Docker Engine and FunCAD cad/chrono environments")
class DualSandboxE2ETests(unittest.TestCase):
    def _make_cfg(self, tmp_dir: str) -> dict:
        config_override = os.environ.get("FUNCAD_E2E_CONFIG")
        vaults = str(Path(tmp_dir) / "vaults")
        return load_config(config_override, overrides={"paths": {"vaults": vaults}})

    def test_oneshot_pass_block_no_draft_sim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(tmp)
            res = run_workflow(
                cfg,
                run_id="e2e_oneshot_pass",
                task_text=(
                    "Drop a 10 mm block under gravity. At 0.05 s require at least 0.002 m "
                    "in the first trial and 0.004 m in the second."
                ),
                task_difficulty="medium",
                max_revisions=1,
                no_draft_sim=True,
                deterministic_fixture="oneshot_pass_block",
            )
            self.assertEqual(res["latest_score"], 100.0, res)
            self.assertEqual(res["best_verified_score"], 100.0, res)
            self.assertTrue(res["publication_valid"], res)
            self.assertEqual(res["input_warnings"], [], res)
            self.assertEqual(res["task_difficulty"], "medium")
            self.assertEqual(res["trial_count_range"], [2, 3])
            self.assertEqual(res["revision_curve"], [100.0])

    def test_closedloop_repair_block_72_5_to_100(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(tmp)
            res = run_workflow(
                cfg,
                run_id="e2e_closedloop_repair",
                task_text=(
                    "Drop a 10 mm block under gravity. At 0.05 s verify vertical drop "
                    "across first and second trials."
                ),
                task_difficulty="medium",
                max_revisions=2,
                no_draft_sim=True,
                deterministic_fixture="closedloop_repair_block",
            )
            self.assertEqual(res["revision_curve"], [72.5, 100.0], res)
            self.assertEqual(res["latest_score"], 100.0, res)
            self.assertEqual(res["best_verified_score"], 100.0, res)
            self.assertTrue(res["publication_valid"], res)
            self.assertEqual(res["input_warnings"], [], res)
            self.assertFalse(res["revisions"][0]["publication_valid"])
            self.assertTrue(res["revisions"][0].get("feedback_delivered"))
            self.assertTrue(res["revisions"][1]["publication_valid"])

    def test_difficulty_trial_count_bounds_simple_and_hard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(tmp)

            # simple (1..1): 1 trial passes
            s_ok = run_workflow(
                cfg,
                run_id="e2e_simple_ok",
                task_text="Drop a 10 mm block under gravity in one check.",
                task_difficulty="simple",
                max_revisions=1,
                no_draft_sim=True,
                deterministic_fixture="simple_pass_block",
            )
            self.assertEqual(s_ok["latest_score"], 100.0, s_ok)
            self.assertTrue(s_ok["publication_valid"], s_ok)
            self.assertEqual(s_ok["trial_count_range"], [1, 1])

            # simple (1..1): 2 trials rejected by Harness trial ceiling
            s_bad = run_workflow(
                cfg,
                run_id="e2e_simple_reject_2",
                task_text="Drop a 10 mm block under gravity in one check.",
                task_difficulty="simple",
                max_revisions=1,
                no_draft_sim=True,
                deterministic_fixture="difficulty_too_many_trials",
            )
            self.assertFalse(s_bad["publication_valid"], s_bad)
            self.assertEqual(s_bad["revisions"][0]["eval_status"], "NEEDS_REVISION")

            # hard (3..5): 2 trials rejected by Harness trial floor
            h_bad = run_workflow(
                cfg,
                run_id="e2e_hard_reject_2",
                task_text="Drop a 10 mm block under gravity.",
                task_difficulty="hard",
                max_revisions=1,
                no_draft_sim=True,
                deterministic_fixture="difficulty_too_few_trials",
            )
            self.assertFalse(h_bad["publication_valid"], h_bad)
            self.assertEqual(h_bad["revisions"][0]["eval_status"], "NEEDS_REVISION")

            # hard (3..5): 3 trials pass
            h_ok = run_workflow(
                cfg,
                run_id="e2e_hard_ok",
                task_text="Drop a 10 mm block under gravity.",
                task_difficulty="hard",
                max_revisions=1,
                no_draft_sim=True,
                deterministic_fixture="hard_pass_block",
            )
            self.assertEqual(h_ok["latest_score"], 100.0, h_ok)
            self.assertTrue(h_ok["publication_valid"], h_ok)
            self.assertEqual(h_ok["trial_count_range"], [3, 5])

    def test_offline_batch_score_parity_vs_host_native(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(tmp)
            res = run_workflow(
                cfg,
                run_id="e2e_score_parity",
                task_text="Drop a 10 mm block under gravity across first and second trials.",
                task_difficulty="medium",
                max_revisions=1,
                no_draft_sim=True,
                deterministic_fixture="oneshot_pass_block",
            )
            projects_root = Path(res["project_dir"]).parent
            sandbox_out = Path(tmp) / "sandbox_reports"
            native_out = Path(tmp) / "native_reports"

            score_batch(cfg, input_dir=projects_root, output_dir=sandbox_out)

            if str(HARNESS_ROOT) not in sys.path:
                sys.path.append(str(HARNESS_ROOT))
            from funcad_scoring.reporting import generate as native_generate

            native_generate(projects_root, native_out)

            sb_json = json.loads((sandbox_out / "batch_scoreboard.json").read_text(encoding="utf-8"))
            nv_json = json.loads((native_out / "batch_scoreboard.json").read_text(encoding="utf-8"))
            self.assertEqual(sb_json, nv_json)


if __name__ == "__main__":
    unittest.main()
