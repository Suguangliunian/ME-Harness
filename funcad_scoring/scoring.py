"""Score a single revision/attempt at a time, then select latest and historical views."""
from __future__ import annotations

import ast
import hashlib
from . import LIMITS, RUBRIC
from .diagnostics import budget_efficiency, findings, text_of, turns
from .evidence import Evidence, delivered_model, number, numbered, rows, signature_matches, unique_index
from .trials import score_trial


def partial_delivery(value):
    decision = value.get("budget_decision")
    if isinstance(decision, dict):
        nested = decision.get("budget_decision", decision)
        if isinstance(nested, dict) and nested.get("action") == "finish_partial":
            return True
    return value.get("stop_reason") == "agent_chose_partial_delivery" or (
        value.get("status") == "INCOMPLETE_EVIDENCE" and not value.get("attempt") and not value.get("tests"))


def valid_template(ev, original, snapshot):
    if not ev.file(original) or not ev.file(snapshot) or ev.digest(original) != ev.digest(snapshot):
        return False
    try:
        ast.parse(snapshot.read_text(encoding="utf-8-sig"))
        return snapshot.stat().st_size > 0
    except (ValueError, SyntaxError, OSError, RecursionError) as exc:
        ev.warn(snapshot, str(exc))
        return False


def claim_certificate(ev, run, attempt, value):
    if value.get("status") != "PASS" or not attempt or ev.mapped(value.get("attempt"), run) != attempt:
        return False
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness.template_workflow import publication_valid
    try:
        return bool(publication_valid(value, run))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, AttributeError, ImportError, IndexError) as exc:
        ev.warn(attempt / "template-result.json", f"certificate verifier: {exc}")
        return False


def requirements(trials, source_task_ids):
    declared = source_task_ids if isinstance(source_task_ids, list) else []
    index = {tid: {"counts": {}, "checks": []} for tid in declared if isinstance(tid, str) and tid}
    for trial in trials:
        for check in trial["checks"]:
            for task_id in check["task_ids"] or []:
                if not isinstance(task_id, str):
                    continue
                entry = index.setdefault(task_id, {"counts": {}, "checks": []})
                counts = entry["counts"]
                state = check["state"]
                counts[state] = counts.get(state, 0) + 1
                entry["checks"].append({"trial": trial["trial_id"], "check": check["check_id"],
                                        "state": state, "evidence": check["evidence"]})
    for entry in index.values():
        states = set(entry["counts"])
        entry["status"] = ("no_planned_check" if not states else "failed" if "failed" in states else "passed" if states == {"passed"}
                           else "partially_measured" if "passed" in states else "awaiting_evidence")
    return index


def assess(ev, run, attempt, published, author_turns):
    design = run / "design"
    scene_file, template_file = design / "scene.json", design / "task_template.py"
    model_ok, assets = delivered_model(ev, design)
    # For a terminal delivery without a formal attempt, these paths always denote absent receipts.
    base = attempt or (run / "template_runs" / "_no_formal_attempt")
    invp, prepp = base / "physical-part-inventory.json", base / "prepared/prepared.json"
    initp, fp = base / "initial-geometry-audit.json", base / "floating-parts.json"
    reviewp, planp = base / "template-review.json", base / "plan.json"
    copied = base / "template/task_template.py"
    bindings = base / "reviewer_binding"
    inventory, prepared = ev.obj(invp), ev.obj(prepp)
    initial, floating = ev.obj(initp), ev.obj(fp)
    review, plan = ev.obj(reviewp), ev.obj(planp)
    saved = ev.obj(base / "template-result.json")
    formal = saved or published
    static_ok = bool(model_ok and inventory.get("status") == "ready" and not inventory.get("issues")
                     and valid_template(ev, template_file, copied))
    # This snapshot is written by the harness only after part limits and registered static checks succeed.
    body_index = unique_index(prepared.get("bodies"), "id") or {}
    prepared_ok = bool(static_ok and body_index)
    initial_ok = prepared_ok and initial.get("passed") is True and not initial.get("violations")
    fs = floating.get("findings")
    advisory = initial_ok and isinstance(fs, list) and not floating.get("error")
    floating_ratio = len(fs) / len(body_index) if advisory else None
    trials_by_id = unique_index(plan.get("trials"), "id")
    plan_ok = bool(trials_by_id) and all(number(t.get("duration_s")) is not None and float(t["duration_s"]) > 0
                                        and unique_index(t.get("checks"), "id") for t in trials_by_id.values())
    protocol = plan.get("protocol")
    pp = bindings / "parameter_sources.json"
    sources = ev.obj(pp)
    sourced = isinstance(protocol, dict) and ev.file(pp) and all(
        isinstance(sources.get(k), dict) and sources[k].get("source") and sources[k].get("value") == v
        for k, v in protocol.items())
    fills = numbered(base / "binding_checks", "fill")
    precheck_path = (fills[-1] if fills else base / "binding_checks/fill01") / "precheck.json"
    precheck = ev.obj(precheck_path)
    snapshots_ok = signature_matches(ev, formal, run, [
        scene_file, template_file, copied, *assets, invp, prepp, initp, fp, reviewp, planp, pp,
        bindings / "binding.py", precheck_path, ev.project/"criteria.json", ev.project/"mode.json", ev.project/"task.md"])
    if formal.get("criteria_sha256") and ev.digest(ev.project/"criteria.json") != formal["criteria_sha256"]:
        snapshots_ok = False
        ev.warn(ev.project/"criteria.json", "criteria differ from formal attempt")
    binding_ok = bool(initial_ok and snapshots_ok and plan_ok and sourced and ev.file(bindings / "binding.py")
                      and review.get("ready") is True and rows(review.get("responses"))
                      and review["responses"][-1].get("status") == "ready")
    checked = unique_index(precheck.get("trials"), "trial_id")
    prechecked = bool(binding_ok and precheck.get("status") == "ready" and precheck.get("stepped") is False
                      and checked and checked.keys() == trials_by_id.keys()
                      and all(r.get("status") == "bindings_ready" and r.get("stepped") is False for r in checked.values()))
    if not snapshots_ok:
        static_ok = prepared_ok = initial_ok = advisory = False
    result_rows = unique_index(formal.get("tests", []), "test_id")
    rows_ok = result_rows is not None and set(result_rows or {}).issubset(trials_by_id or {})
    trials = [score_trial(ev, run, base, spec, prepared, (result_rows or {}).get(tid, {}), formal,
                          prechecked and rows_ok) for tid, spec in (trials_by_id or {}).items()]
    count = len(trials)
    def avg(key):
        return sum(t[key] for t in trials) / count if count else 0.
    paid = {}
    details = {}
    def stage(key, parts):
        # Keep full precision for aggregation and ordering. Round only in human-facing reports.
        details[key] = [{"criterion": name, "points": points, "max": maximum, "evidence": evidence}
                        for name, points, maximum, evidence in parts]
        paid[key] = sum(x["points"] for x in details[key])
    stage("S0", [("valid_scene_and_step", 5.*model_ok, 5, ev.rel(scene_file)),
                 ("template_inventory_and_static_delivery", 5.*static_ok, 5, ev.rel(invp) if attempt else None)])
    stage("S1", [("prepared", 6.*prepared_ok, 6, ev.rel(prepp) if attempt else None),
                 ("initial_audit", 6.*initial_ok, 6, ev.rel(initp) if attempt else None),
                 ("advisory_health", 3.*max(0., 1.-floating_ratio) if advisory else 0., 3, ev.rel(fp) if attempt else None)])
    stage("S2", [("review_plan_and_provenance", 5.*binding_ok, 5, ev.rel(reviewp) if attempt else None),
                 ("binding_precheck", 5.*prechecked, 5, ev.rel(precheck_path) if attempt else None)])
    trial_ref = ev.rel(base / "tests") if attempt else None
    stage("S3", [("native_duration", 15.*avg("execution_fraction"), 15, trial_ref)])
    stage("S4", [("planned_checks", 20.*avg("assertion_fraction"), 20, trial_ref),
                 ("whole_trial_physical", 10.*avg("physical_pass"), 10, trial_ref)])
    certificate = claim_certificate(ev, run, attempt, formal)
    stage("S5", [("original_motion_audit", 15.*avg("geometry_pass"), 15, trial_ref),
                 ("publication_valid", 5.*(certificate and bool(count) and all(t["geometry_pass"] for t in trials)),
                  5, ev.rel(base / "template-result.json") if attempt else None)])
    gates = {"S0": static_ok, "S1": initial_ok, "S2": prechecked,
             "S3": bool(count) and all(t["complete"] for t in trials),
             "S4": bool(count) and all(t["physical_pass"] for t in trials),
             "S5": bool(count) and certificate and all(t["geometry_pass"] for t in trials)}
    blocked = next((s for s, ok in gates.items() if not ok), None)
    total = sum(paid.values())
    loss = 20.*(avg("numerical_fraction_with_cap") - avg("assertion_fraction"))
    static_failures = inventory.get("issues") or []
    if inventory and not static_ok and "allows at most" in text_of(formal.get("issues")):
        static_failures = formal.get("issues")
    receipt_mismatch = not rows_ok or not snapshots_ok or any(
        not t["evidence_consistent"] and t["status"] != "not_run" for t in trials)
    coverage_records = [(ev.rel(run/"result.json")+"#"+key, published.get(key))
                        for key in ("test_coverage", "first_pass_coverage", "coverage")]
    notes = {"delivery": model_ok, "partial": partial_delivery(published) and not attempt,
             "part_rejected": static_failures, "inventory_path": ev.rel(invp),
             "initial_bad": initial.get("violations"), "initial_path": ev.rel(initp),
             "floating_ratio": floating_ratio or 0., "floating_path": ev.rel(fp),
             "certificate": certificate, "inconsistent": receipt_mismatch,
             "coverage_sources": [base / "test-coverage.json", run / "test-coverage.json"],
             "coverage_records": coverage_records}
    diagnosis_source = dict(formal)
    for k in ("first_pass_blocked", "stop_reason", "reported_status", "provider_error"):
        if k in published:
            diagnosis_source[k] = published[k]
    diagnoses = findings(ev, run, attempt, diagnosis_source, trials, blocked, notes, author_turns)
    primary = next((d for d in diagnoses if not d["advisory"] and d["stage"] == blocked), None)
    formal_started = bool(attempt and (inventory or prepared or saved or (base / "tests").is_dir()))
    return {"revision": run.name, "attempt": attempt.name if attempt else None,
            "formal_attempt": formal_started, "eligible_for_best": formal_started and not receipt_mismatch,
            "harness_status": published.get("status") or formal.get("status"), "publication_valid": certificate,
            "score": total, "stage_points": paid, "stage_details": details, "stage_gates": gates,
            "blocked_stage": blocked, "root_cause_code": primary["code"] if primary else None,
            "owner_bucket": primary["owner_bucket"] if primary else None,
            "next_iteration_target": primary["next_iteration_target"] if primary else None, "findings": diagnoses,
            "numerical_only_score": 100.*avg("numerical_assertion_fraction") if count and prechecked else None,
            "evidence_gap_loss_points": loss, "score_if_numerical_evidence_accepted": total+loss,
            "static_vs_dynamic_split": {"delivery_geometry_binding_out_of_35": sum(paid[k] for k in ("S0","S1","S2")),
                                        "execution_checks_audit_out_of_65": sum(paid[k] for k in ("S3","S4","S5")),
                                        "initial_geometry_pass": initial_ok, "full_trials":sum(t["complete"] for t in trials),
                                        "physical_pass_trials":sum(t["physical_pass"] for t in trials),
                                        "motion_audits_passed":sum(t["geometry_pass"] for t in trials)},
            "protocol": protocol if isinstance(protocol, dict) else None, "variant":plan.get("variant"),
            "planned_trials": count if plan_ok else None, "trials": trials,
            "requirements": requirements(trials, plan.get("source_task_ids")),
            "floating_health": {"findings": len(fs) if advisory else None, "bodies": len(body_index),
                                "advisory_only": True}, "criteria_sha256": formal.get("criteria_sha256")}


def compact(attempt):
    return {k: v for k, v in attempt.items() if k not in {"trials", "stage_details", "findings", "requirements"}}


def score_project(project):
    ev = Evidence(project)
    state = ev.obj(ev.project / "workflow.json")
    mode_cfg = ev.obj(ev.project / "mode.json")
    mode = mode_cfg.get("mode")
    if mode and mode != "free":
        raise ValueError(f"unsupported execution mode {mode!r} in {project}")
    runs = numbered(ev.project / "runs", "r")
    current = state.get("revision")
    if isinstance(current, int) and current > 0 and not any(int(r.name[1:]) == current for r in runs):
        runs.append(ev.project / "runs" / f"r{current:02d}")
    runs.sort(key=lambda r: int(r.name[1:]))
    if not runs:
        runs = [ev.project / "runs/r01"]
    authors = turns(ev, [r.name for r in runs])
    curve, candidates, all_attempts = [], [], []
    for run in runs:
        pub = ev.obj(run / "result.json")
        if pub and ("revision" in pub and str(pub["revision"]) != str(int(run.name[1:]))):
            ev.warn(run / "result.json", "revision ID differs from directory")
            pub = {}
        if run == runs[-1] and state.get("stop_reason"):
            pub = {**pub, "stop_reason": pub.get("stop_reason") or state["stop_reason"]}
        recent_authors = [t for t in authors if t["revision"] == run.name]
        attempts = numbered(run / "template_runs", "a")
        chosen = ev.mapped(pub.get("attempt"), run)
        scored = []
        for a in attempts:
            rec = assess(ev, run, a, pub if a == chosen else {}, recent_authors)
            scored.append(rec)
            if rec["eligible_for_best"]:
                candidates.append(rec)
        all_attempts.extend(scored)
        selected = next((r for r in scored if chosen and r["attempt"] == chosen.name
                         and chosen.parent == run / "template_runs"), None)
        if partial_delivery(pub) or (not selected and (not scored or pub.get("attempt"))):
            latest = assess(ev, run, None, pub, recent_authors)
        else:
            latest = selected or scored[-1]
        previous = curve[-1]["latest"] if curve else None
        curve.append({"revision": run.name, "latest": compact(latest), "attempts": scored,
                      "delta_from_previous":latest["score"]-previous["score"] if previous else None,
                      "stage_deltas":{s:latest["stage_points"][s]-previous["stage_points"][s] for s in LIMITS} if previous else None,
                      "delivery": latest if latest["attempt"] is None else None})
    last = curve[-1]["latest"]
    best = max(candidates, key=lambda r: (r["score"], int(r["revision"][1:]), int(r["attempt"][1:])), default=None)
    changes = ev.project / "construction-evidence"
    hints = [p for p in changes.glob("*.json") if ev.file(p)]
    recent = max(hints, key=lambda p: p.stat().st_mtime_ns, default=None)
    formal_files = [p for run in runs for a in numbered(run/"template_runs", "a")
                    for p in (a/"template-result.json", *a.glob("tests/*.outcome.json")) if ev.file(p)]
    last_formal = max((p.stat().st_mtime_ns for p in formal_files), default=None)
    task = ev.project / "task.md"
    request = state.get("request") if isinstance(state.get("request"), dict) else {}
    brief = task.read_text(encoding="utf-8-sig") if ev.file(task) else str(request.get("brief") or "")
    return {"rubric": RUBRIC, "project_id": request.get("project_id") or ev.project.name, "project_dir": str(ev.project),
            "title": request.get("title") or ev.project.name, "task_sha256": hashlib.sha256(brief.encode()).hexdigest() if brief else None,
            "latest": last, "best_verified": compact(best) if best else None,
            "best_verified_score": best["score"] if best else 0., "revision_curve": curve,
            "dev_diagnostic_hint": {"file_count": len(hints), "latest_file": ev.rel(recent) if recent else None,
                                    "last_modified_epoch": recent.stat().st_mtime if recent else None,
                                    "newer_than_last_formal": recent.stat().st_mtime_ns > last_formal if recent and last_formal is not None else None,
                                    "contributes_points": False},
            "task_difficulty": mode_cfg.get("task_difficulty"),
            "task_difficulty_mode": mode_cfg.get("task_difficulty_mode"),
            "trial_count_range": ([mode_cfg["min_trials"], mode_cfg["max_trials"]]
                                  if isinstance(mode_cfg.get("min_trials"), int) and isinstance(mode_cfg.get("max_trials"), int)
                                  else None),
            "budget_efficiency": budget_efficiency(ev, authors, all_attempts),
            "input_warnings": ev.warnings, "stage_maxima": LIMITS}
