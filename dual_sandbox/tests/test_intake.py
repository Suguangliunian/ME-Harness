"""Unit tests for Intake Gatekeeper (URL/path scrubbing, attachments, trial_difficulty)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from funcad_sandbox.config import DS_ROOT
from funcad_sandbox.intake import sanitize_task_input, sanitize_task_text

HARNESS_ROOT = DS_ROOT.parent


class IntakeGatekeeperTests(unittest.TestCase):
    def test_sanitize_task_text_strips_urls_paths_and_provenance(self) -> None:
        raw = (
            "Source URL: https://fcapp.run/bench/task_42\n"
            "Reference Link: https://github.com/org/repo/blob/main/truth.py\n"
            "Design a gravity block using /project_a02012413/public/secret/part.step "
            "and /personal_fast_storage/qwen35/weights or C:\\Users\\admin\\secret.txt.\n"
        )
        clean, counts = sanitize_task_text(raw)
        self.assertNotIn("fcapp.run", clean)
        self.assertNotIn("github.com", clean)
        self.assertNotIn("/project_a02012413", clean)
        self.assertNotIn("/personal_fast_storage", clean)
        self.assertNotIn("C:\\Users", clean)
        self.assertGreaterEqual(counts["provenance_lines"], 2)
        self.assertGreaterEqual(counts["unix_paths"], 2)
        self.assertGreaterEqual(counts["win_paths"], 1)

    def test_attachment_copy_and_symlink_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vaults = root / "vaults"
            att = root / "spec.txt"
            att.write_text("Dimension A = 10mm\n", encoding="utf-8")

            audit = sanitize_task_input(
                f"Build a 10mm cube according to {att}.",
                run_id="intake_test_01",
                vaults_root=vaults,
                harness_root=HARNESS_ROOT,
                attachments=[att],
                task_difficulty="simple",
            )
            sanitized = Path(audit["sanitized_task_path"]).read_text(encoding="utf-8")
            self.assertIn("input/spec.txt", sanitized)
            self.assertNotIn(str(att), sanitized)
            copied = vaults / "gen_vault" / "intake_test_01" / "input" / "spec.txt"
            self.assertTrue(copied.is_file())
            self.assertEqual(audit["policy"]["difficulty"], "simple")
            self.assertEqual(audit["policy"]["min_trials"], 1)
            self.assertEqual(audit["policy"]["max_trials"], 1)

            # Symlink attachment must be rejected
            sym = root / "sym_spec.txt"
            os.symlink(att, sym)
            with self.assertRaises(ValueError):
                sanitize_task_input(
                    "Build a block.",
                    run_id="intake_test_sym",
                    vaults_root=vaults,
                    harness_root=HARNESS_ROOT,
                    attachments=[sym],
                )

    def test_difficulty_modes_single_source_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vaults = Path(tmp) / "vaults"
            for diff, exp_min, exp_max in [("simple", 1, 1), ("medium", 2, 3), ("hard", 3, 5)]:
                audit = sanitize_task_input(
                    "Design a mechanical assembly.",
                    run_id=f"diff_{diff}",
                    vaults_root=vaults,
                    harness_root=HARNESS_ROOT,
                    task_difficulty=diff,
                )
                policy = json.loads(Path(audit["policy_path"]).read_text(encoding="utf-8"))
                self.assertEqual(policy["difficulty"], diff)
                self.assertEqual(policy["min_trials"], exp_min)
                self.assertEqual(policy["max_trials"], exp_max)
                self.assertEqual(policy["selection_mode"], "manual")

            # Auto classification on a complex planetary gearbox prompt -> hard
            auto_audit = sanitize_task_input(
                "Design a multi-speed planetary gearbox with self-locking clutch that engages and disengages "
                "sequentially across 4 trials under 50 N load, first shifting forward then reversing.",
                run_id="diff_auto_hard",
                vaults_root=vaults,
                harness_root=HARNESS_ROOT,
                task_difficulty="auto",
            )
            self.assertEqual(auto_audit["policy"]["selection_mode"], "auto")
            self.assertEqual(auto_audit["policy"]["difficulty"], "hard")
            self.assertEqual((auto_audit["policy"]["min_trials"], auto_audit["policy"]["max_trials"]), (3, 5))


if __name__ == "__main__":
    unittest.main()
