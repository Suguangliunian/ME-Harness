"""Translate retained observations into attributed findings. Every finding cites its source."""
from __future__ import annotations

import json
import re
from .evidence import number, rows

RULES = {
    "MODEL_REFUSAL": ("author_model", "记录拒答或 unsupported 的原始状态，缩短重复调用。"),
    "PROVIDER_ERROR": ("author_model", "核查模型服务的登录、连接或配额回执。"),
    "UNBOUNDED_REFUSAL_RETRY": ("harness_infra", "给连续 unsupported 且无新增交付的循环增加早停。"),
    "DELIVERY_INVALID": ("author_model", "检查缺失的交付文件和场景合同错误。"),
    "PART_LIMIT_OR_INVENTORY": ("mechanical_design", "核对具名零件、源实体和本题零件上限。"),
    "INITIAL_INTERPENETRATION": ("mechanical_design", "查看初始审计中的零件对、姿态和交叠量。"),
    "FLOATING_PARTS_SEVERE": ("mechanical_design", "核查悬空提示涉及的装配件与支撑。"),
    "FUNCTIONAL_ASSERTION_FAIL": ("mechanical_design", "对照失败断言、实测操作数和该段运动轨迹。"),
    "MISSING_LOCKING_PHYSICS": ("mechanical_design", "核查正式运动记录中的锁紧自由度和漂移。"),
    "DYNAMIC_STEP_INTERPENETRATION": ("mechanical_design", "定位审计记录的时间与原始实体对。"),
    "SIM_TIMEOUT": ("physics_solver", "检查最后有效仿真时刻、工况时长和计算耗时。"),
    "SOLVER_NONCONVERGENCE": ("physics_solver", "核查求解器错误、最后有效步和接触条件。"),
    "EQUIVALENT_DOMAIN_ERROR": ("physics_solver", "核查声明的等效模型适用范围与实测工作区间。"),
    "REVIEWER_BINDING_ERROR": ("reviewer_binding", "核对绑定的真实信号、施力端口和参数来源。"),
    "ASSESSMENT_ERROR": ("reviewer_binding", "复核判据表达式和绑定的测量通道。"),
    "AUDIT_SKIPPED_BY_EVIDENCE_GAP": ("harness_infra", "复核数值证据与运动审计的调度依赖。"),
    "AUDIT_ERROR": ("harness_infra", "查看原始几何审计的执行错误与所需资源。"),
    "TEST_BUDGET_LEDGER_MISMATCH": ("harness_infra", "对照同一修订的正式执行记录与首轮用例账本。"),
    "FIRST_PASS_RESERVE_BLOCKED": ("harness_infra", "核对首轮预留时间、剩余工时与收尾决策。"),
    "INPUT_SPEC_CONFLICT": ("task_input_spec", "核对图纸 BOM、任务清单与验收依据。"),
    "AMBIGUOUS_EVAL_POSE": ("task_input_spec", "明确验收姿态、参考坐标和测量窗口。"),
    "PHYSICS_SCOPE_OUT_OF_RIGID_BODY": ("task_input_spec", "标明刚体模型能力范围和需要的额外物证。"),
    "UNAVAILABLE_PHYSICAL_EVIDENCE": (None, "补齐该断言列出的物理证据。"),
    "MANUAL_EVIDENCE_PENDING": (None, "补充这项检查要求的人工证据。"),
    "EVIDENCE_INCONSISTENT": ("harness_infra", "核对产物归属、散列和同轮结果。"),
    "CERTIFICATE_UNVERIFIED": ("harness_infra", "使用匹配的 Harness 实现与完整归档核对发布证书。"),
    "EVIDENCE_MISSING": (None, "查看该阶段缺失的正式回执。"),
    "PARTIAL_DELIVERY": (None, "查看本轮交付与历史最佳正式尝试的差异。"),
}


def text_of(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def turns(ev, run_names):
    state = ev.obj(ev.project / "workflow.json")
    events = {}
    for event in rows(state.get("events")):
        response = event.get("result")
        if isinstance(response, dict) and event.get("kind") == "author":
            key = str(response.get("turn_directory", "")).replace("\\", "/").split("/")[-1]
            if key:
                events[key] = response
    directory = ev.project / "worker_turns"
    names = set(events) | {p.name for p in directory.glob("t*_author") if p.is_dir()}
    output = []
    for name in sorted((n for n in names if re.fullmatch(r"t\d+_author", n)),
                       key=lambda n: int(n[1:n.index("_")])):
        file = directory / name / "response.json"
        response = ev.obj(file) or events.get(name, {})
        revision = response.get("revision")
        if isinstance(revision, int):
            revision = f"r{revision:02d}"
        if revision not in run_names:
            prompt = file.with_name("prompt.txt")
            revision = None
            if ev.file(prompt):
                with prompt.open(encoding="utf-8", errors="replace") as stream:
                    hit = re.search(r"[/\\]runs[/\\](r\d+)[/\\]design\b", stream.read(8192))
                if hit:
                    revision = hit[1]
            if revision is None and len(run_names) == 1:
                revision = run_names[0]
        status = response.get("status")
        refusal = status == "unsupported" or bool(re.search(
            r"\b(?:I cannot (?:help|assist)|I can't (?:help|assist)|unable to assist)\b|无法协助|不能协助|拒绝提供",
            str(response.get("summary", "")), re.I))
        output.append({"turn": name, "revision": revision, "status": status, "refusal": refusal,
                       "source": ev.rel(file) if ev.file(file) else "workflow.json#events"})
    return output


def retry_stats(turn_list):
    streak = longest = repeated = 0
    retried_after_three = False
    for t in turn_list:
        retried_after_three |= streak >= 3
        if t["refusal"]:
            repeated += int(streak > 0)
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
    return {"author_calls": len(turn_list), "refusal_calls": sum(t["refusal"] for t in turn_list),
            "longest_refusal_streak": longest, "repeated_refusal_calls": repeated,
            "retry_after_three_refusals": retried_after_three,
            "repeated_refusal_call_fraction": repeated / len(turn_list) if turn_list else None}


def findings(ev, run, attempt, formal, trials, stage, notes, author_turns):
    result = []
    def add(code, where, detail, target_stage=None, advisory=False):
        owner, target = RULES[code]
        item = {"code": code, "owner_bucket": owner, "stage": target_stage or stage,
                "observation": detail, "evidence": where, "advisory": advisory,
                "next_iteration_target": target}
        if item not in result:
            result.append(item)
    source = ev.rel(attempt / "template-result.json") if attempt and ev.file(attempt / "template-result.json") else ev.rel(run / "result.json")
    issues = text_of(formal.get("issues", []))
    if stage == "S0" and not notes["delivery"]:
        for t in author_turns:
            if t["refusal"]:
                add("MODEL_REFUSAL", t["source"], t["status"] or "refusal text", "S0")
                break
        if retry_stats(author_turns)["retry_after_three_refusals"]:
            add("UNBOUNDED_REFUSAL_RETRY", [author_turns[0]["source"], author_turns[-1]["source"]],
                retry_stats(author_turns), "S0")
    if formal.get("status") == "provider_error" or formal.get("provider_error"):
        add("PROVIDER_ERROR", source, "provider_error")
    elif any(t["status"] == "provider_error" for t in author_turns):
        t = next(t for t in author_turns if t["status"] == "provider_error")
        add("PROVIDER_ERROR", t["source"], "provider_error")
    if notes.get("part_rejected"):
        add("PART_LIMIT_OR_INVENTORY", notes["inventory_path"], notes["part_rejected"], "S0")
    if notes.get("initial_bad"):
        add("INITIAL_INTERPENETRATION", notes["initial_path"], notes["initial_bad"], "S1")
    if notes.get("floating_ratio", 0) >= 1/3:
        add("FLOATING_PARTS_SEVERE", notes["floating_path"], notes["floating_ratio"], "S1", True)
    if formal.get("template_binding_error") or re.search("precheck|missing required observables|missing actuators", issues, re.I):
        add("REVIEWER_BINDING_ERROR", source, "binding/precheck failure", "S2")
    for trial in trials:
        tid = trial["trial_id"]
        e = trial["evidence"]
        where = e.get("outcome", source)
        failure = text_of([trial["failure"], trial["native_error"]])
        if trial["status"] == "SIMULATION_TIMEOUT":
            add("SIM_TIMEOUT", where, {"trial": tid, "last_s": trial["confirmed_time_s"]}, "S3")
        if re.search(r"did not establish convergence|non.?converg|NONFINITE_BODY_STATE", failure, re.I):
            add("SOLVER_NONCONVERGENCE", where, {"trial": tid, "last_s": trial["confirmed_time_s"]}, "S3")
        if re.search(r"EQUIVALENT_(?:WORKING_RANGE_EXCEEDED|CONNECTION_RELEASED|DOMAIN)", failure, re.I):
            add("EQUIVALENT_DOMAIN_ERROR", where, tid, "S3")
        if trial["status"] == "assessment_error" or any(c["state"] == "assessment_error" for c in trial["checks"]):
            add("ASSESSMENT_ERROR", where, tid, "S4")
        gaps = [c for c in trial["checks"] if c["state"] == "unavailable_physical_evidence"]
        for c in trial["checks"]:
            if c["state"] == "failed":
                add("FUNCTIONAL_ASSERTION_FAIL", where, {"trial": tid, "check": c["check_id"],
                    "task_ids": c["task_ids"], "observed_operands": c["observed_operands"]}, "S4")
            elif c["state"] == "awaiting_manual_evidence":
                add("MANUAL_EVIDENCE_PENDING", where, {"trial": tid, "check": c["check_id"]}, "S4")
        for c in gaps:
            description = text_of(c["evidence_gaps"])
            patterns = [
                ("INPUT_SPEC_CONFLICT", r"(?:BOM|bill of materials|图纸|物料).{0,110}(?:missing|conflict|mismatch|omit|缺|矛盾)|(?:missing|conflict|omit).{0,50}(?:BOM|bill of materials)"),
                ("PHYSICS_SCOPE_OUT_OF_RIGID_BODY", r"(?:rigid.body|rigid model|刚体).{0,110}(?:bend|deform|flexur|弯曲|变形)|(?:bend|deformation|flexural).{0,80}rigid|finite.element|有限元"),
                ("AMBIGUOUS_EVAL_POSE", r"ambiguous.{0,60}(?:pose|position)|(?:pose|姿态).{0,60}(?:ambiguous|unspecified|歧义|未定义)"),
            ]
            matched = [code for code, pattern in patterns if re.search(pattern, description, re.I)]
            for code in matched or ["UNAVAILABLE_PHYSICAL_EVIDENCE"]:
                add(code, where, {"trial": tid, "check": c["check_id"], "gap": c["evidence_gaps"]}, "S4")
        if (gaps and not trial["hard_failure"] and trial["complete"] and
            all(c["state"] in {"passed", "unavailable_physical_evidence"} for c in trial["checks"]) and
            trial["geometry_status"] == "not_completed_for_rejected_test"):
            add("AUDIT_SKIPPED_BY_EVIDENCE_GAP", where, tid, "S5")
        if trial["geometry_violations"]:
            add("DYNAMIC_STEP_INTERPENETRATION", e.get("audit", where), trial["geometry_violations"][:3], "S5")
        if trial["geometry_status"] == "audit_error":
            add("AUDIT_ERROR", where, {"trial": tid, "issues": trial["geometry_issues"]}, "S5")
        if re.search(r"zero[- ](?:lead|pitch).{0,80}(?:lock|screw)|(?:lock|screw).{0,80}zero[- ](?:lead|pitch)|锁紧.{0,40}零导程", failure + issues, re.I):
            add("MISSING_LOCKING_PHYSICS", where, tid, "S4")
    if any(t["execution_started"] for t in trials):
        for marker in notes.get("coverage_sources", []):
            if ev.obj(marker).get("declared_test_ids") == []:
                add("TEST_BUDGET_LEDGER_MISMATCH", ev.rel(marker), "formal trials started with empty declared_test_ids", "S3")
        for origin, value in notes.get("coverage_records", []):
            if isinstance(value, dict) and value.get("declared_test_ids") == []:
                add("TEST_BUDGET_LEDGER_MISMATCH", origin, "formal trials started with empty declared_test_ids", "S3")
    stop = text_of([formal.get("stop_reason"), formal.get("first_pass_blocked"), formal.get("status")]) + issues
    if formal.get("first_pass_blocked") or re.search("first_pass_blocked|no_author_time_after_first_pass|FirstPassReserveReached", stop, re.I):
        add("FIRST_PASS_RESERVE_BLOCKED", source, "first-pass reserve blocked work", "S3")
    if notes.get("inconsistent"):
        add("EVIDENCE_INCONSISTENT", source, "formal records or hashes disagree")
    if formal.get("status") == "PASS" and not notes.get("certificate"):
        add("CERTIFICATE_UNVERIFIED", source, "publication_valid did not confirm PASS", "S5")
    if notes.get("partial"):
        add("PARTIAL_DELIVERY", ev.rel(run / "result.json"), "agent_chose_partial_delivery")
    if stage and not any(not d["advisory"] and d["stage"] == stage for d in result):
        delivered = ev.file(run / "design/scene.json") or any(t["status"] == "ready" for t in author_turns)
        add("DELIVERY_INVALID" if stage == "S0" and delivered and not notes["delivery"] and not result else "EVIDENCE_MISSING",
            notes.get("missing_path") or source, "no qualifying program receipt for "+stage)
    return sorted(result, key=lambda d: (d["advisory"], d["stage"] != stage, d["code"] == "EVIDENCE_MISSING"))


def budget_efficiency(ev, author_turns, attempts):
    ledger = ev.obj(ev.project / "construction_budget.json")
    elapsed = [t for a in attempts for t in a["trials"] if t["execution_started"]]
    wall = [t["simulation_wall_seconds"] for t in elapsed]
    timeout_wall = [t["simulation_wall_seconds"] for t in elapsed if t["status"] == "SIMULATION_TIMEOUT"]
    total = sum(wall) if wall and all(x is not None and x >= 0 for x in wall) else None
    timeout = sum(timeout_wall) if elapsed and all(x is not None and x >= 0 for x in timeout_wall) else None
    return {**retry_stats(author_turns), "charged_active_seconds": number(ledger.get("active_seconds")),
            "excluded_by_reason_seconds": ledger.get("excluded_by_reason"), "all_trial_wall_seconds": total,
            "timeout_wall_seconds": timeout, "timeout_fraction_of_trial_wall": timeout / total if total and timeout is not None else None,
            "unscoped_author_calls": sum(t["revision"] is None for t in author_turns),
            "source": ev.rel(ev.project / "construction_budget.json") if ledger else None}
