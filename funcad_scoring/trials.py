"""Grade one planned formal trial, retaining the denominator when tests are missing."""
from __future__ import annotations

import ast
import math
from .evidence import attempt_files, clock, number, rows, unique_index, signature_matches


def scalar_comparison(expression, operands):
    if not isinstance(operands, list) or len(operands) != 2 or any(number(x) is None for x in operands):
        return {}
    try:
        tree = ast.parse(expression, mode="eval").body
    except (TypeError, ValueError, SyntaxError):
        return {}
    if not isinstance(tree, ast.Compare) or len(tree.ops) != 1:
        return {}
    operators = {ast.GtE: ">=", ast.Gt: ">", ast.LtE: "<=", ast.Lt: "<", ast.Eq: "=="}
    op = operators.get(type(tree.ops[0]))
    if not op:
        return {}
    left, right = map(float, operands)
    return {"left": left, "right": right, "operator": op, "left_minus_right": left-right}


def grade_check(spec, result, usable, evidence):
    passed = result.get("passed")
    numeric = result.get("numerical_passed")
    state = result.get("status")
    if not usable or not result:
        state, credit, numerical = "not_measured", 0., 0.
    elif state in {"assessment_error", "awaiting_manual_evidence"}:
        credit, numerical = 0., 0.
    elif passed is None and (state == "unavailable_physical_evidence" or (state is None and isinstance(numeric, bool))):
        state = "unavailable_physical_evidence"
        credit, numerical = (.5, 1.) if numeric is True else (0., 0.)
    elif passed is True:
        state, credit, numerical = "passed", 1., 1.
    elif passed is False:
        state, credit, numerical = "failed", 0., 0.
    else:
        state, credit, numerical = state or "unassessed", 0., 0.
    expression = spec.get("expression", result.get("expression", ""))
    operands = result.get("observed_operands")
    return {"check_id": spec["id"], "task_ids": spec.get("task_ids", result.get("task_ids", [])),
            "description": spec.get("description", result.get("description", "")), "expression": expression,
            "state": state, "passed": passed, "numerical_passed": numeric,
            "observed_operands": operands, "comparison": scalar_comparison(expression, operands),
            "evidence_gaps": result.get("evidence_gaps", {}), "error": result.get("error"),
            "credit": credit, "numerical_credit": numerical, "evidence": evidence}


def score_trial(ev, run, attempt, spec, prepared, result_row, formal, enabled):
    tid = spec["id"]
    f = attempt_files(attempt, tid)
    stored = ev.obj(f["outcome"])
    row = stored or result_row
    consistent = bool(row) and row.get("test_id") == tid
    if stored and result_row and stored != result_row:
        consistent = False
        ev.warn(f["outcome"], "outcome disagrees with the formal result")
    if stored and not result_row and formal.get("template_result") and "tests" in formal:
        consistent = False
        ev.warn(f["outcome"], "trial outcome is absent from the finalized attempt")
    summary = ev.obj(f["summary"])
    trials = rows(summary.get("trials"))
    native = trials[0] if len(trials) == 1 and trials[0].get("id") == tid else {}
    actual_checks = row.get("assertions", [])
    actual = unique_index(actual_checks, "id")
    planned = unique_index(spec.get("checks"), "id")
    if actual is None or not planned or (actual and not set(actual).issubset(planned or {})):
        consistent = False
        ev.warn(f["outcome"], "unidentified, duplicate, or unplanned checks")
    if native and native.get("checks", []) != actual_checks:
        ev.warn(f["summary"], "native checks disagree with the outcome")
        consistent = False
    if not signature_matches(ev, formal, run, f.values()):
        consistent = False

    bodies = {body["id"] for body in rows(prepared.get("bodies")) if isinstance(body.get("id"), str)}
    report = ev.obj(f["report"])
    duration = number(spec.get("duration_s"))
    stamp = clock(ev, f["csv"])
    poses = clock(ev, f["poses"], poses=True, body_ids=bodies)
    elapsed = number(report.get("actual_time_s"))
    sec = max(stamp["last_s"] or 0., poses["last_s"] or 0.)
    if elapsed is not None:
        sec = min(sec, max(0., elapsed))
    status = row.get("execution_status", "not_run")
    # An interrupted worker may have flushed clocks just before publishing its outcome.
    observed_start = row.get("execution_started") is True or bool(stamp["rows"] or poses["rows"])
    basis_ok = enabled and (consistent or (not row and not formal.get("template_result")
                                             and observed_start))
    reached = bool(duration and duration > 0 and elapsed is not None and
                   all(t is not None and math.isclose(t, duration, rel_tol=0, abs_tol=1e-9)
                       for t in (elapsed, stamp["last_s"], poses["last_s"])))
    complete = bool(basis_ok and status == "completed" and native.get("status") == "completed"
                    and report.get("status") == "completed" and reached and poses["clean"] and stamp["clean"]
                    and report.get("steps") == stamp["rows"]-1)
    partial_execution = status not in {"completed", "not_run", "not_started"} or not row and not formal.get("template_result")
    execution = 1. if complete else (
        min(.4, sec/duration) if partial_execution and basis_ok and duration and duration > 0 and observed_start else 0.)
    evidence = {key: ev.rel(path) for key, path in f.items() if ev.file(path)}
    check_path = evidence.get("outcome") or (ev.rel(attempt / "template-result.json") if result_row else None)
    checks = [grade_check(item, (actual or {}).get(cid, {}), complete, check_path)
              for cid, item in (planned or {}).items()]
    native_gaps = native.get("task_evidence_gaps")
    if isinstance(native_gaps, dict):
        for check in checks:
            if check["state"] == "unavailable_physical_evidence" and not check["evidence_gaps"]:
                check["evidence_gaps"] = {k:native_gaps[k] for k in check["task_ids"] if k in native_gaps}
    denom = max(len(checks), 1)
    uncapped = sum(c["credit"] for c in checks) / denom
    numerical = sum(c["numerical_credit"] for c in checks) / denom
    hard_failure = any(c["state"] == "failed" for c in checks)
    cap = .75 if hard_failure else 1.
    physical = bool(complete and row.get("physical_pass") is True and native.get("functional_pass") is True
                    and checks and all(c["state"] == "passed" for c in checks))
    audit = ev.obj(f["audit"])
    audit_outcome = row.get("geometry_audit")
    audit_outcome = audit_outcome if isinstance(audit_outcome, dict) else {}
    audited = bool(physical and audit.get("passed") is True and not audit.get("violations")
                   and audit_outcome.get("passed") is True and audit == audit_outcome)
    return {"trial_id": tid, "status": status, "execution_started": observed_start, "complete": complete,
            "duration_s": duration, "confirmed_time_s": sec, "csv_samples": stamp["rows"],
            "pose_samples": poses["rows"], "execution_fraction": execution, "checks": checks,
            "assertion_fraction": min(cap, uncapped), "uncapped_assertion_fraction": uncapped,
            "numerical_assertion_fraction": numerical, "numerical_fraction_with_cap": min(cap, numerical),
            "hard_failure": hard_failure, "physical_pass": physical, "geometry_pass": audited,
            "geometry_status": audit.get("status") or audit_outcome.get("status") or
                               ("passed" if audited else "failed" if audit else "not_run"),
            "geometry_violations": rows(audit.get("violations")),
            "geometry_issues": audit.get("issues") or audit_outcome.get("issues") or [],
            "failure": row.get("failure"), "native_error": native.get("error") or report.get("error"),
            "simulation_wall_seconds": number(row.get("simulation_wall_seconds", report.get("wall_s"))),
            "evidence_consistent": consistent, "evidence": evidence}
