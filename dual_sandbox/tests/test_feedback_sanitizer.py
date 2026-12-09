"""Unit tests for Feedback Sanitizer and role-separated Providers."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from funcad_sandbox.providers import load_role_provider_env
from funcad_sandbox.sanitizer import (
    FeedbackLeakError,
    assert_feedback_clean,
    build_sanitized_feedback,
)


class FeedbackSanitizerTests(unittest.TestCase):
    def test_extracts_engineering_feedback_and_scrubs_internal_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            r1 = proj / "runs" / "r01"
            r1.mkdir(parents=True)
            (r1 / "result.json").write_text(
                json.dumps({
                    "status": "NEEDS_REVISION",
                    "issues": [
                        "Check failed inside /eval_workspace/.runtime_runs/projects/p1/runs/r01/template_runs/a001/reviewer_binding/binding.py; see scorecard.json"
                    ],
                    "trials": [
                        {
                            "trial_id": "first",
                            "status": "passed",
                            "confirmed_time_s": 0.05,
                            "duration_s": 0.05,
                            "geometry_pass": True,
                            "checks": [{"check_id": "drop", "state": "passed", "passed": True}],
                        },
                        {
                            "trial_id": "second",
                            "status": "failed",
                            "confirmed_time_s": 0.05,
                            "duration_s": 0.05,
                            "geometry_pass": True,
                            "checks": [
                                {
                                    "check_id": "drop",
                                    "state": "failed",
                                    "passed": False,
                                    "expression": "first(signal('block.y_m'))-last(signal('block.y_m')) >= 0.02",
                                    "comparison": {"left": 0.0122, "operator": ">=", "right": 0.02},
                                }
                            ],
                        },
                    ],
                }),
                encoding="utf-8",
            )
            fb = build_sanitized_feedback(
                proj,
                1,
                policy={"difficulty": "medium", "min_trials": 2, "max_trials": 3, "trial_count_label": "2-3"},
            )
            assert_feedback_clean(fb)
            self.assertEqual(fb["status"], "NEEDS_REVISION")
            self.assertEqual(len(fb["failed_checks"]), 1)
            self.assertEqual(fb["failed_checks"][0]["trial_id"], "second")
            raw = json.dumps(fb)
            self.assertNotIn("binding.py", raw)
            self.assertNotIn("scorecard.json", raw)
            self.assertNotIn("/eval_workspace", raw)

    def test_assert_feedback_clean_rejects_forbidden_keys_and_text(self) -> None:
        for bad in [
            {"score": 72.5},
            {"nested": {"stage_points": {"S1": 20}}},
            {"nested": {"publication_valid": False}},
            {"nested": {"binding_py": "code"}},
            {"summary": "Check funcad_scoring output"},
            {"issues": ["Read /opt/funcad-release/funcad_scoring/scoring.py"]},
            {"issues": ["Inspect vaults/eval_vault/workspace"]},
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(FeedbackLeakError):
                    assert_feedback_clean(bad)

    def test_role_separated_provider_credentials_block_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            creds = Path(tmp) / "credentials"
            (creds / "gen").mkdir(parents=True)
            (creds / "eval").mkdir(parents=True)
            (creds / "gen" / "codex.toml").write_text('OPENAI_API_KEY = "gen-secret"\n', encoding="utf-8")
            (creds / "eval" / "codex.toml").write_text('OPENAI_API_KEY = "eval-secret"\n', encoding="utf-8")

            gen_env = load_role_provider_env(credentials_dir=creds, role="gen", provider="codex")
            eval_env = load_role_provider_env(credentials_dir=creds, role="eval", provider="codex")
            self.assertEqual(gen_env["OPENAI_API_KEY"], "gen-secret")
            self.assertEqual(eval_env["OPENAI_API_KEY"], "eval-secret")

            with self.assertRaises(ValueError):
                load_role_provider_env(
                    credentials_dir=creds,
                    role="gen",
                    provider="codex",
                    credential_file="../eval/codex.toml",
                )


if __name__ == "__main__":
    unittest.main()
