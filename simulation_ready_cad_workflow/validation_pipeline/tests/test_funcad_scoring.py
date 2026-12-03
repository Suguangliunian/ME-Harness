"""Regression cases for interrupted, conflicting and partial formal ledgers."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from funcad_scoring import RUBRIC
from funcad_scoring.reporting import compare, csv_report, generate
from funcad_scoring.scoring import score_project


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf8")


def raw(p, content):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf8")


class Fixture:
    def __init__(self, project, groups):
        self.project = project
        self.run = project/"runs/r01"
        self.design = self.run/"design"
        self.attempt = self.run/"template_runs/a001"
        self.groups = groups
        raw(project/"task.md", "Scorecard regression fixture")
        write(project/"workflow.json", {"revision":1, "request":{"project_id":project.name}})
        write(project/"mode.json", {"mode":"free"})
        self.bodies = [{"id":"block","source":"block.step","fixed":False}]
        write(self.design/"scene.json", {"schema_version":"slim_scene_v1","units":"mm","bodies":self.bodies,"joints":[]})
        raw(self.design/"block.step", "ISO-10303-21;\nUNIT-TEST-PLACEHOLDER\nEND-ISO-10303-21;\n")
        for t in [self.design, self.attempt/"template"]:
            raw(t/"task_template.py", "PARAMETERS = ()\ndef build(p): return p\n")
        write(self.attempt/"physical-part-inventory.json", {"status":"ready","machine_part_count":1,"issues":[]})
        write(self.attempt/"prepared/prepared.json", {"bodies":self.bodies})
        write(self.attempt/"initial-geometry-audit.json", {"passed":True,"violations":[]})
        write(self.attempt/"floating-parts.json", {"advisory":True,"findings":[]})
        write(self.attempt/"template-review.json", {"ready":True,"responses":[{"status":"ready"}]})
        raw(self.attempt/"reviewer_binding/binding.py", "# Unit fixture\n")
        write(self.attempt/"reviewer_binding/parameter_sources.json", {"limit":{"value":1,"source":"task.md"}})
        trials = []
        for tid, verdicts in groups.items():
            checks = [{"id": "c"+str(i), "task_ids":[tid], "expression":"max(signal('x')) >= 1"} for i in range(len(verdicts))]
            trials.append({"id":tid, "duration_s":1., "checks":checks})
            observed = []
            for i, value in enumerate(verdicts):
                row = {"id":"c"+str(i),"task_ids":[tid],"observed_operands":[0.8 if value is False else 1.1,1],
                       "passed":value if isinstance(value,bool) else None}
                if value in ("gap","numeric_fail"):
                    row.update(status="unavailable_physical_evidence", numerical_passed=value == "gap",
                               evidence_gaps={tid:"BOM missing from drawing"})
                if value == "manual":
                    row.update(status="awaiting_manual_evidence")
                observed.append(row)
            self.trial(tid, observed)
        write(self.attempt/"plan.json", {"trials":trials,"protocol":{"limit":1}, "source_task_ids":list(groups)})
        write(self.attempt/"binding_checks/fill01/precheck.json", {"status":"ready","stepped":False,
              "trials":[{"trial_id":t,"status":"bindings_ready","stepped":False} for t in groups]})
        self.finalize()

    def trial(self, tid, checks):
        p = self.attempt/"tests"/tid
        passed = bool(checks) and all(c["passed"] is True for c in checks)
        audit = {"passed":True,"violations":[]} if passed else {"passed":False,"status":"not_completed_for_rejected_test"}
        write(self.attempt/"tests"/(tid+".outcome.json"), {"test_id":tid,"execution_started":True,
              "execution_status":"completed","assertions":checks, "physical_pass":passed,"geometry_audit":audit,
              "simulation_wall_seconds":10.})
        write(p/"summary.json", {"trials":[{"id":tid,"status":"completed","checks":checks,"functional_pass":passed}]})
        write(p/tid/"report.json", {"status":"completed","actual_time_s":1.,"steps":2})
        raw(p/tid/"motion.csv", "time_s,native_time_s,x\n0,0,0\n.5,.5,1\n1,1,1\n")
        raw(p/tid/"body_poses.jsonl", "".join(json.dumps({"time_s":t,"bodies":{"block":{
            "position_m":[0,0,0],"rotation_wxyz":[1,0,0,0]}}})+"\n" for t in (0.,1.)))
        if passed:
            write(p/tid/"geometry-audit.json",audit)

    def finalize(self, extra=None):
        value = {"template_result":True,"status":"NEEDS_REVISION","attempt":str(self.attempt),"tests":[
            json.loads(p.read_text()) for p in sorted((self.attempt/"tests").glob("*.outcome.json"))]}
        value.update(extra or {})
        write(self.attempt/"template-result.json", value)
        write(self.run/"result.json",dict(value,revision=1,schema_version="slim_harness_result_v1"))

    def card(self):
        return score_project(self.project)

    def detail(self):
        return self.card()["revision_curve"][0]["attempts"][0]


class StageScoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root/"batch"/"measure"

    def test_trials_equal_weight_caps_and_latest_partial(self):
        f = Fixture(self.project, {"travel":[True], "lock":[True]*9+[False]})
        write(f.project/"workflow.json",{"revision":2})
        write(f.project/"runs/r02/result.json", {"revision":2, "status":"INCOMPLETE_EVIDENCE","tests":[],
              "completed_tests": [{"test_id":"travel","physical_pass":True}],"stop_reason":"agent_chose_partial_delivery"})
        c = f.card()
        self.assertEqual(c["latest"]["score"], 0)
        self.assertEqual(c["best_verified_score"], 80)
        self.assertEqual(c["best_verified"]["stage_points"]["S4"], 22.5)
        self.assertEqual(len(c["revision_curve"]), 2)

    def test_scope_gap_separate_from_physics_and_audit(self):
        a = Fixture(self.project, {"bend":["gap"]*4}).detail()
        self.assertEqual(a["score"],60)
        self.assertEqual(a["stage_points"]["S4"],10)
        self.assertEqual(a["numerical_only_score"],100.)
        self.assertEqual(a["evidence_gap_loss_points"],10.)
        self.assertEqual(a["score_if_numerical_evidence_accepted"],70.)
        self.assertCountEqual([d["code"] for d in a["findings"]],
                              ["INPUT_SPEC_CONFLICT"]*4 + ["AUDIT_SKIPPED_BY_EVIDENCE_GAP"])
        self.assertEqual(a["blocked_stage"],"S4")

    def test_missing_check_and_unrun_trial_stay_in_denominator(self):
        f = Fixture(self.project, {"measured":[True,True], "unrun":[True]})
        plan = json.loads((f.attempt/"plan.json").read_text())
        plan["trials"][0]["checks"].append({"id":"absent","task_ids":["measured"]})
        write(f.attempt/"plan.json",plan)
        (f.attempt/"tests/unrun.outcome.json").unlink()
        f.finalize()
        a = f.detail()
        self.assertAlmostEqual(a["stage_points"]["S4"],20/3)
        self.assertEqual(a["stage_points"]["S3"],7.5)
        self.assertEqual(a["stage_points"]["S5"],0.)
        self.assertEqual(a["planned_trials"],2)

    def test_timeout_prefix_reads_simulator_clock_and_caps_40_percent(self):
        f = Fixture(self.project, {"motion":[False]})
        p = f.attempt/"tests/motion/motion"
        raw(p/"motion.csv", "time_s,native_time_s,x\n0,0,0\n.8,.8,1\n.9,")
        (p/"report.json").unlink()
        (p/"body_poses.jsonl").unlink()
        write(f.attempt/"tests/motion.outcome.json",{"test_id":"motion","execution_started":True,
              "execution_status":"SIMULATION_TIMEOUT", "assertions":[], "simulation_wall_seconds":1800})
        (p.parent/"summary.json").unlink()
        f.finalize()
        c = f.card()
        a = c["revision_curve"][0]["attempts"][0]
        self.assertEqual(a["score"],41.)
        self.assertEqual(a["root_cause_code"],"SIM_TIMEOUT")
        self.assertEqual(a["trials"][0]["confirmed_time_s"],.8)
        self.assertEqual(c["budget_efficiency"]["timeout_fraction_of_trial_wall"],1)
        self.assertTrue(c["input_warnings"])

    def test_advisory_deduction_is_not_a_gate(self):
        f = Fixture(self.project, {"full":[True]})
        write(f.attempt/"floating-parts.json", {"findings":[{"kind":"FLOATING_PART"}]})
        a = f.detail()
        self.assertEqual(a["stage_points"]["S1"],12)
        self.assertEqual(a["stage_points"]["S2"],10)
        self.assertEqual(a["stage_points"]["S5"],15)
        self.assertTrue(any(x["advisory"] for x in a["findings"]))

    def test_precheck_wrong_trial_prevents_downstream_points(self):
        f = Fixture(self.project, {"x":[True]})
        write(f.attempt/"binding_checks/fill01/precheck.json",{"status":"ready","stepped":False,"trials":[]})
        a = f.detail()
        self.assertEqual(a["stage_points"]["S2"],5.)
        self.assertEqual(a["score"],30.)

    def test_stale_hash_and_false_pass_cannot_receive_certificate(self):
        f = Fixture(self.project, {"all":[True]})
        f.finalize({"status":"PASS","source_bindings":{str(f.design/"block.step"):"changed"}})
        c = f.card()
        self.assertFalse(c["latest"]["publication_valid"])
        self.assertIsNone(c["best_verified"])
        self.assertTrue(c["input_warnings"])
        self.assertLessEqual(c["latest"]["score"],5)

    def test_refusals_provider_and_first_pass_are_not_mechanical_failures(self):
        f = Fixture(self.project, {"x":[True]})
        write(f.project/"workflow.json",{"revision":2})
        write(f.project/"runs/r02/result.json",{"revision":2,"status":"unsupported","tests":[],
              "first_pass_blocked":True})
        for i in range(5):
            dest = f.project/"worker_turns"/f"t{i:03d}_author"
            write(dest/"response.json",{"status":"unsupported" if i!=4 else "provider_error"})
            raw(dest/"prompt.txt",str(f.project/"runs/r02/design"))
        c = f.card()
        codes = [d["code"] for d in c["revision_curve"][1]["delivery"]["findings"]]
        self.assertIn("MODEL_REFUSAL",codes)
        self.assertIn("UNBOUNDED_REFUSAL_RETRY",codes)
        self.assertIn("PROVIDER_ERROR",codes)
        self.assertIn("FIRST_PASS_RESERVE_BLOCKED",codes)
        self.assertEqual(c["budget_efficiency"]["longest_refusal_streak"],4)
        self.assertNotIn("MODEL_REFUSAL",[d["code"] for d in c["revision_curve"][0]["attempts"][0]["findings"]])

    def test_cli_outputs_readonly_diff_and_colliding_project_names(self):
        f = Fixture(self.project, {"one":[True]})
        def hashes():
            return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.project.rglob("*") if p.is_file()}
        before = hashes()
        out = self.root/"first"
        b = generate(self.project, out)
        self.assertEqual(b["projects"][0]["latest"]["score"],95.)
        self.assertTrue((out/"scorecard.json").is_file())
        self.assertEqual(hashes(),before)
        with self.assertRaises(ValueError):
            generate(self.project,self.project/"bad")
        alt = Fixture(self.root/"batch"/"nested"/"measure",{"one":[False]})
        raw(alt.project/"task.md","A different task")
        other = self.root/"second"
        batch = generate(self.root/"batch",other,out)
        self.assertCountEqual([d["status"] for d in batch["diff"]],["matched","added"])
        self.assertTrue((other/"projects/nested/measure/scorecard.json").is_file())
        with (other/"batch_scoreboard.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))),2)
        self.assertIn("阶段漏斗",(other/"batch_scoreboard.md").read_text(encoding="utf8"))
        self.assertIn("最佳正式轮的工况明细",(other/"batch_scoreboard.md").read_text(encoding="utf8"))

    def test_diff_reports_changed_removed_and_ambiguous_without_fabricating_deltas(self):
        Fixture(self.project, {"one":[True]})
        report = generate(self.project, self.root/"report")
        row = report["projects"][0]
        def project(key, digest):
            return {**row, "key":key, "task_sha256":digest}
        previous = [project("same-path", "old"), project("gone", "retired"),
                    project("old-a", "duplicate"), project("old-b", "duplicate")]
        current = [project("same-path", "new"), project("renamed", "duplicate")]
        changes = compare(current, {"rubric":RUBRIC, "projects":previous})
        self.assertEqual({d["key"]:d["status"] for d in changes},
                         {"same-path":"task_changed", "gone":"removed", "renamed":"ambiguous",
                          "old-a":"ambiguous_baseline", "old-b":"ambiguous_baseline"})
        self.assertEqual(len(changes), 5)
        data = list(csv.DictReader(csv_report({"projects":current,"diff":changes}).splitlines()))
        self.assertEqual(len(data), 5)
        self.assertTrue(all(not r["best_delta"] for r in data))

    def test_missing_provenance_invalidates_precheck_and_downstream(self):
        f = Fixture(self.project, {"one":[True]})
        write(f.attempt/"reviewer_binding/parameter_sources.json", {"limit":{"value":2,"source":"task.md"}})
        a = f.detail()
        self.assertEqual(a["stage_points"]["S2"],0.)
        self.assertEqual(a["score"],25.)

    def test_budget_mismatch_and_task_index(self):
        f = Fixture(self.project, {"motion":[True,False], "bend":["gap","manual"]})
        plan = json.loads((f.attempt/"plan.json").read_text())
        plan["source_task_ids"].append("task_without_a_check")
        write(f.attempt/"plan.json", plan)
        report = json.loads((f.run/"result.json").read_text())
        report["test_coverage"] = {"declared_test_ids":[]}
        write(f.run/"result.json",report)
        a = f.detail()
        self.assertIn("TEST_BUDGET_LEDGER_MISMATCH",[d["code"] for d in a["findings"]])
        self.assertEqual(a["requirements"]["motion"]["counts"], {"passed":1,"failed":1})
        self.assertEqual(a["requirements"]["bend"]["counts"]["awaiting_manual_evidence"],1)
        self.assertEqual(a["requirements"]["task_without_a_check"]["status"], "no_planned_check")
        self.assertNotIn("AUDIT_SKIPPED_BY_EVIDENCE_GAP",[d["code"] for d in a["findings"]])

    def test_last_partial_in_same_revision_keeps_earlier_formal_attempt(self):
        f = Fixture(self.project, {"x":[True]})
        write(f.run/"result.json", {"revision":1, "status":"INCOMPLETE_EVIDENCE","tests":[],
                                  "budget_decision":{"budget_decision":{"action":"finish_partial"}}})
        card = f.card()
        self.assertEqual(card["latest"]["score"],5.)
        self.assertEqual(card["best_verified_score"],95.)
        self.assertIsNone(card["latest"]["attempt"])
        self.assertEqual(card["best_verified"]["attempt"],"a001")
