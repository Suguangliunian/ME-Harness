"""An actual STEP/Chrono regression. Only the model-provider turn is replaced by a fixed binding."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from funcad_scoring.scoring import score_project
from ..cold_start.worker import CodexCliWorker
from ..slim_harness.cli import start


def native_example(workspace, project_name, second_minimum_m):
    from build123d import Box, export_step
    design = workspace / "input" / project_name
    design.mkdir(parents=True, exist_ok=False)
    export_step(Box(10, 10, 10), str(design / "block.step"))
    scene = {"schema_version": "slim_scene_v1", "units": "mm", "gravity_m_s2": [0,-9.81,0],
             "bodies": [{"id":"block","source":"block.step","fixed":False}], "joints":[], "tests":[]}
    (design/"scene.json").write_text(json.dumps(scene))
    (design/"parts.json").write_text(json.dumps({"body_sources":{"block":"block.step"},
                                                 "parts":[{"name":"block","body":"block","quantity":1}]}))
    (design/"task_template.py").write_text(
        "from benchmark_templates.runtime import Check, Trial, Template\n"
        "PARAMETERS = ()\n"
        "def build(p):\n"
        "    limits = [('first', 0.002), ('second', "+repr(second_minimum_m)+")]\n"
        "    trials = tuple(Trial(name, 0.05, (), (Check('drop', (name,), "
        "f\"first(signal('block.y_m'))-last(signal('block.y_m')) >= {target}\", 'vertical drop'),)) "
        "for name, target in limits)\n"
        "    return Template('gravity_block', ('first','second'), ('block.y_m',), trials)\n")
    def bind(worker, directory, prompt, turn_dir, *args, **kwargs):
        assert Path(directory).name == "reviewer_binding"
        Path(turn_dir).mkdir(parents=True, exist_ok=True)
        (directory/"binding.py").write_text(
            "from benchmark_templates import cad_native\nfrom benchmark_templates.native import Signal\n"
            "PROTOCOL = {}\ndef build_model(source_dir, step_s, protocol):\n"
            "    model = cad_native.build_native(source_dir)\n"
            "    model.signals['block.y_m'] = Signal(model.objects['bodies']['block'], 'body_position', axis=(0,1,0))\n"
            "    return model\n")
        (directory/"parameter_sources.json").write_text("{}")
        return {"status":"ready", "summary":"Deterministic integration-test binding", "issues":[], "evidence_paths":[]}
    chrono = os.environ["SIMREADY_TEST_CHRONO_PYTHON"]
    repo = str(Path(__file__).resolve().parents[3])
    import_path = os.pathsep.join(filter(None, [repo, os.environ.get("PYTHONPATH")]))
    with patch.dict(os.environ, {"PYTHONPATH":import_path, "PYTHONDONTWRITEBYTECODE":"1"}), patch.object(CodexCliWorker, "run_turn", bind):
        start(workspace, project_name, f"Drop a 10 mm block under gravity. At 0.05 s require at least 0.002 m "
              f"in the first trial and {second_minimum_m} m in the second.", scene_path=design/"scene.json",
              construction=False, mode="free", chrono_python=chrono)
    return workspace / ".runtime_runs/projects" / project_name


@unittest.skipUnless(os.environ.get("SIMREADY_TEST_CHRONO_PYTHON"), "requires the project Chrono interpreter")
class NativeScoreTests(unittest.TestCase):
    def test_actual_certificate_and_mixed_trial(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for name, minimum, expected in [("pass_block", .004, 100.), ("mixed_block", .020, 72.5)]:
                with self.subTest(name=name):
                    card = score_project(native_example(root, name, minimum))
                    self.assertEqual(card["latest"]["score"], expected, card["input_warnings"])
                    self.assertEqual(card["latest"]["publication_valid"], name == "pass_block")
                    self.assertEqual(card["best_verified_score"], expected)
