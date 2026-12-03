"""Tests for task-difficulty-based trial count allocation (1 / 2-3 / 3-5, auto default + manual selection)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from funcad_scoring.scoring import score_project
from ..cold_start.worker import CodexCliWorker
from ..slim_harness import cli, modes
from ..slim_harness.construction import budget_for, policy_prompt
from ..slim_harness.template_workflow import publication_valid
from ..slim_harness.trial_difficulty import (
    DIFFICULTY_PROFILES,
    classify_task_difficulty,
    resolve_trial_policy,
    reviewer_trial_guidance,
    trial_limits_from_mode,
)
from .test_dashboard_launch import AUTH, CAD_PYTHON, _call, _launch_server, _popen

PREFIX = "simulation_ready_cad_workflow.validation_pipeline.slim_harness."
REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_n_trial_design(workspace: Path, project_name: str, trial_count: int) -> Path:
    from build123d import Box, export_step

    design = workspace / "input" / project_name
    design.mkdir(parents=True, exist_ok=False)
    export_step(Box(10, 10, 10), str(design / "block.step"))
    scene = {
        "schema_version": "slim_scene_v1",
        "units": "mm",
        "gravity_m_s2": [0, -9.81, 0],
        "bodies": [{"id": "block", "source": "block.step", "fixed": False}],
        "joints": [],
        "tests": [],
    }
    (design / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    (design / "parts.json").write_text(
        json.dumps({"body_sources": {"block": "block.step"}, "parts": [{"name": "block", "body": "block", "quantity": 1}]}),
        encoding="utf-8",
    )
    names = [f"trial_{i + 1}" for i in range(trial_count)]
    (design / "task_template.py").write_text(
        "from benchmark_templates.runtime import Check, Trial, Template\n"
        "PARAMETERS = ()\n"
        "def build(p):\n"
        f"    names = {names!r}\n"
        "    trials = tuple(Trial(name, 0.05, (), (Check('drop', (name,), "
        "\"first(signal('block.y_m')) - last(signal('block.y_m')) >= 0.002\", 'vertical drop'),)) for name in names)\n"
        "    return Template('gravity_block', tuple(names), ('block.y_m',), trials)\n",
        encoding="utf-8",
    )
    return design


def _deterministic_bind(worker, directory, prompt, turn_dir, *args, **kwargs):
    assert Path(directory).name == "reviewer_binding"
    Path(turn_dir).mkdir(parents=True, exist_ok=True)
    (directory / "binding.py").write_text(
        "from benchmark_templates import cad_native\n"
        "from benchmark_templates.native import Signal\n"
        "PROTOCOL = {}\n"
        "def build_model(source_dir, step_s, protocol):\n"
        "    model = cad_native.build_native(source_dir)\n"
        "    model.signals['block.y_m'] = Signal(model.objects['bodies']['block'], 'body_position', axis=(0, 1, 0))\n"
        "    return model\n",
        encoding="utf-8",
    )
    (directory / "parameter_sources.json").write_text("{}", encoding="utf-8")
    return {"status": "ready", "summary": "Deterministic test binding", "issues": [], "evidence_paths": []}


class TrialDifficultyUnitTests(unittest.TestCase):
    def test_profiles_scale_strictly_with_difficulty(self) -> None:
        s, m, h = DIFFICULTY_PROFILES["simple"], DIFFICULTY_PROFILES["medium"], DIFFICULTY_PROFILES["hard"]
        self.assertEqual((s.min_trials, s.max_trials, s.trial_count_label), (1, 1, "1"))
        self.assertEqual((m.min_trials, m.max_trials, m.trial_count_label), (2, 3, "2-3"))
        self.assertEqual((h.min_trials, h.max_trials, h.trial_count_label), (3, 5, "3-5"))
        self.assertLess(s.max_trials, m.max_trials)
        self.assertLess(m.max_trials, h.max_trials)

    def test_auto_classification_covers_examples_and_bilingual_tasks(self) -> None:
        expected_examples = {
            "pulley_hoist.md": ("simple", 1, 1),
            "cam_follower_toy.md": ("simple", 1, 1),
            "screw_jack.md": ("medium", 2, 3),
            "folding_stool.md": ("hard", 3, 5),
        }
        for filename, (diff, lo, hi) in expected_examples.items():
            text = (REPO_ROOT / "examples/tasks" / filename).read_text(encoding="utf-8")
            got = classify_task_difficulty(text)
            self.assertEqual((got["difficulty"], got["min_trials"], got["max_trials"]), (diff, lo, hi), filename)
            self.assertEqual(got["selection_mode"], "auto")

        bilingual = [
            ("simple", "Design a simple single-axis hinged lid that swings open 90 degrees."),
            ("simple", "设计一个简单的单轴滑块，沿导轨平滑移动 30 mm。"),
            ("medium", "设计一个肘节夹具，按下手柄后夹紧工件并保持锁紧，抬起手柄后松开。"),
            ("medium", "Drop a block under gravity; require 2 mm in the first trial and 20 mm in the second."),
            ("hard", "设计一把六骨折叠雨伞：推动滑块展开伞面并卡扣自锁；在 15 N 载荷下保持撑开；按下解锁按钮收拢折叠。"),
            ("hard", "Design a Torsen differential assembly with asymmetric traction load and reverse driving."),
        ]
        for expected_diff, text in bilingual:
            got = classify_task_difficulty(text)
            self.assertEqual(got["difficulty"], expected_diff, (text, got))

    def test_manual_selection_and_validation(self) -> None:
        hard_text = "Design a Torsen differential gearbox with clutch engagement and lock/unlock phases."
        manual_simple = resolve_trial_policy(hard_text, "simple")
        self.assertEqual(manual_simple["selection_mode"], "manual")
        self.assertEqual((manual_simple["difficulty"], manual_simple["min_trials"], manual_simple["max_trials"]), ("simple", 1, 1))

        simple_text = "Design a simple hinged lid."
        manual_hard = resolve_trial_policy(simple_text, "hard")
        self.assertEqual(manual_hard["selection_mode"], "manual")
        self.assertEqual((manual_hard["difficulty"], manual_hard["min_trials"], manual_hard["max_trials"]), ("hard", 3, 5))

        capped = resolve_trial_policy(hard_text, "hard", max_tests_override=2)
        self.assertEqual((capped["min_trials"], capped["max_trials"]), (2, 2))

        with self.assertRaises(ValueError):
            resolve_trial_policy(simple_text, "extreme")

    def test_legacy_mode_json_remains_compatible(self) -> None:
        legacy = trial_limits_from_mode({"mode": "free"}, fallback_max=4)
        self.assertTrue(legacy["legacy"])
        self.assertEqual((legacy["min_trials"], legacy["max_trials"]), (1, 4))
        self.assertEqual(reviewer_trial_guidance(legacy), "")


class TrialDifficultyCliAndPromptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name)

    def test_cli_auto_default_and_manual_override_persist_in_mode_workflow_and_prompts(self) -> None:
        simple_task = "Design a simple single-axis hinged lid that opens 90 degrees."
        hard_task = "Design a Torsen differential with asymmetric wheel load and reverse drive."

        with patch(PREFIX + "construction_supervisor.supervise_project", return_value={"status": "RUNNING"}):
            cli.main([
                "--workspace", str(self.workspace), "--tier", "high",
                "create", "--mode", "free", "--project", "auto_simple", "--brief", simple_task,
            ])
            cli.main([
                "--workspace", str(self.workspace), "--tier", "light",
                "create", "--mode", "free", "--construction", "--project", "manual_hard", "--task-difficulty", "hard", "--brief", simple_task,
            ])
            cli.main([
                "--workspace", str(self.workspace), "--tier", "high",
                "create", "--mode", "free", "--project", "auto_hard", "--brief", hard_task,
            ])
            cli.main([
                "--workspace", str(self.workspace), "--tier", "high",
                "create", "--mode", "free", "--project", "manual_medium", "--difficulty", "medium", "--brief", simple_task,
            ])

        # auto_simple: auto-classified simple -> 1 trial even on high tier
        p_simple = self.workspace / ".runtime_runs/projects/auto_simple"
        m_simple = modes.settings(p_simple)
        w_simple = json.loads((p_simple / "workflow.json").read_text(encoding="utf-8"))
        self.assertEqual((m_simple["task_difficulty_mode"], m_simple["task_difficulty"], m_simple["min_trials"], m_simple["max_trials"]),
                         ("auto", "simple", 1, 1))
        self.assertEqual((w_simple["request"]["task_difficulty"], w_simple["request"]["min_trials"], w_simple["request"]["max_trials"]),
                         ("simple", 1, 1))
        self.assertEqual(budget_for(p_simple).snapshot()["config"]["max_tests"], 1)
        self.assertIn("EXACTLY 1 formal trial", modes.author_instructions(p_simple))
        self.assertIn("1 trial(s)", policy_prompt(p_simple))

        # manual_hard on light tier: manual hard -> 3-5 trials (not clamped to 2 by light tier)
        p_mhard = self.workspace / ".runtime_runs/projects/manual_hard"
        m_mhard = modes.settings(p_mhard)
        self.assertEqual((m_mhard["task_difficulty_mode"], m_mhard["task_difficulty"], m_mhard["min_trials"], m_mhard["max_trials"]),
                         ("manual", "hard", 3, 5))
        self.assertIn("between 3 and 5 distinct formal trials", modes.author_instructions(p_mhard))

        # auto_hard: auto-classified hard -> 3-5
        p_ahard = self.workspace / ".runtime_runs/projects/auto_hard"
        m_ahard = modes.settings(p_ahard)
        self.assertEqual((m_ahard["task_difficulty_mode"], m_ahard["task_difficulty"], m_ahard["min_trials"], m_ahard["max_trials"]),
                         ("auto", "hard", 3, 5))
        self.assertEqual(budget_for(p_ahard).snapshot()["config"]["max_tests"], 5)

        # manual_medium via --difficulty alias -> 2-3
        p_mmed = self.workspace / ".runtime_runs/projects/manual_medium"
        m_mmed = modes.settings(p_mmed)
        self.assertEqual((m_mmed["task_difficulty_mode"], m_mmed["task_difficulty"], m_mmed["min_trials"], m_mmed["max_trials"]),
                         ("manual", "medium", 2, 3))
        self.assertEqual(budget_for(p_mmed).snapshot()["config"]["max_tests"], 3)


class TrialDifficultyDashboardTests(unittest.TestCase):
    def test_launch_options_classify_and_manual_argv(self) -> None:
        from ..dashboard import launcher
        with _launch_server() as (root, server), _popen() as calls, patch.object(
            launcher, "_checks", return_value={"ready": False, "items": []}
        ):
            server.launch_limit = 2
            status, opts = _call(server, "GET", "/api/launch/options")
            self.assertEqual(status, 200)
            self.assertEqual(opts["default_task_difficulty"], "auto")
            self.assertEqual([item["id"] for item in opts["task_difficulties"]], ["auto", "simple", "medium", "hard"])

            status, classified = _call(server, "POST", "/api/launch/classify",
                                       {"task": "设计一把带锁紧螺钉的精密游标卡尺，滑动测量并锁紧抗推力。"}, AUTH)
            self.assertEqual(status, 200, classified)
            self.assertEqual((classified["difficulty"], classified["min_trials"], classified["max_trials"]), ("hard", 3, 5))

            status, bad = _call(server, "POST", "/api/launch",
                                {"mode": "free", "project": "bad_diff", "task": "x", "task_difficulty": "impossible"}, AUTH)
            self.assertEqual((status, bad["error"]), (400, "LAUNCH_FIELD_INVALID"))

            # Auto (default) omits --task-difficulty from argv because CLI defaults to auto
            status, ok_auto = _call(server, "POST", "/api/launch",
                                    {"mode": "free", "project": "auto_gui", "task": "Design a hinged lid.",
                                     "provider": "codex", "model": "gpt-test", "reasoning": "medium", "tier": "light",
                                     "task_difficulty": "auto"}, AUTH)
            self.assertEqual(status, 200, ok_auto)
            self.assertNotIn("--task-difficulty", calls[-1].argv)

            # Manual selection forwards --task-difficulty hard
            status, ok_manual = _call(server, "POST", "/api/launch",
                                      {"mode": "free", "project": "manual_gui", "task": "Design a hinged lid.",
                                       "provider": "codex", "model": "gpt-test", "reasoning": "medium", "tier": "light",
                                       "task_difficulty": "hard"}, AUTH)
            self.assertEqual(status, 200, ok_manual)
            idx = calls[-1].argv.index("--task-difficulty")
            self.assertEqual(calls[-1].argv[idx + 1], "hard")


@unittest.skipUnless(os.environ.get("SIMREADY_TEST_CHRONO_PYTHON"), "requires the project Chrono interpreter")
class TrialDifficultyNativeGateTests(unittest.TestCase):
    def _run_native(self, workspace: Path, name: str, trial_count: int, difficulty: str) -> tuple[dict, Path]:
        design = _make_n_trial_design(workspace, name, trial_count)
        chrono = os.environ["SIMREADY_TEST_CHRONO_PYTHON"]
        import_path = os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")]))
        with patch.dict(os.environ, {"PYTHONPATH": import_path, "PYTHONDONTWRITEBYTECODE": "1"}), \
             patch.object(CodexCliWorker, "run_turn", _deterministic_bind):
            res = cli.start(
                workspace,
                name,
                "Drop a 10 mm block under gravity and verify downward displacement.",
                scene_path=design / "scene.json",
                construction=False,
                mode="free",
                task_difficulty=difficulty,
                chrono_python=chrono,
            )
        return res, workspace / ".runtime_runs/projects" / name

    def test_native_gate_enforces_min_and_max_trials_per_difficulty(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp).resolve()
            # simple (1): 1 passes, 2 rejected
            res_s1, proj_s1 = self._run_native(root, "simple_1", 1, "simple")
            self.assertEqual(res_s1["status"], "PASS", res_s1)
            self.assertTrue(publication_valid(res_s1, proj_s1 / "runs/r01"))
            card = score_project(proj_s1)
            self.assertEqual(card["latest"]["score"], 100.0)
            self.assertEqual(card["task_difficulty"], "simple")
            self.assertEqual(card["trial_count_range"], [1, 1])

            res_s2, _ = self._run_native(root, "simple_2", 2, "simple")
            self.assertEqual(res_s2["status"], "NEEDS_REVISION")
            self.assertIn("above maximum 1", " ".join(res_s2["issues"]))

            # medium (2-3): 1 rejected as below minimum
            res_m1, _ = self._run_native(root, "medium_1", 1, "medium")
            self.assertEqual(res_m1["status"], "NEEDS_REVISION")
            self.assertIn("below the required minimum 2", " ".join(res_m1["issues"]))

            # hard (3-5): 2 rejected as below minimum, 3 passes
            res_h2, _ = self._run_native(root, "hard_2", 2, "hard")
            self.assertEqual(res_h2["status"], "NEEDS_REVISION")
            self.assertIn("below the required minimum 3", " ".join(res_h2["issues"]))

            res_h3, proj_h3 = self._run_native(root, "hard_3", 3, "hard")
            self.assertEqual(res_h3["status"], "PASS", res_h3)
            self.assertTrue(publication_valid(res_h3, proj_h3 / "runs/r01"))
            card_h = score_project(proj_h3)
            self.assertEqual(card_h["latest"]["score"], 100.0)
            self.assertEqual(card_h["task_difficulty"], "hard")
            self.assertEqual(card_h["trial_count_range"], [3, 5])
