"""Make batch reports and compare like tasks between runs of the same rubric."""
from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import quote
from . import LIMITS, RUBRIC
from .scoring import score_project


def discover(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"expected a project or batch directory: {root}")
    found = []
    for base, dirs, files in os.walk(root, followlinks=False):
        directory = Path(base)
        if "workflow.json" in files or ("runs" in dirs and any((directory / "runs").glob("r[0-9]*"))):
            found.append(directory)
            dirs.clear()
        else:
            dirs[:] = sorted(d for d in dirs if d not in {".git", ".snapshots", "__pycache__", "node_modules",
                                                          "worker_turns", "template_runs", "construction-evidence"}
                            and not (directory / d).is_symlink())
    if not found:
        raise ValueError(f"no FunCAD project directories found under {root}")
    return sorted(found)


def details(card, summary):
    if not summary:
        return {}
    rev = next(r for r in card["revision_curve"] if r["revision"] == summary["revision"])
    if not summary["attempt"]:
        return rev["delivery"] or {}
    return next((a for a in rev["attempts"] if a["attempt"] == summary["attempt"]), {})


def trial_summary(trial):
    counts = Counter(check["state"] for check in trial["checks"])
    return {"id": trial["trial_id"], "execution_status": trial["status"], "started": trial["execution_started"],
            "confirmed_s": trial["confirmed_time_s"], "duration_s": trial["duration_s"],
            "checks": len(trial["checks"]), "passed": counts["passed"], "failed": counts["failed"],
            "evidence_gaps": counts["unavailable_physical_evidence"], "geometry_status": trial["geometry_status"],
            "geometry_pass": trial["geometry_pass"]}


def summarize(card, key, path):
    latest, best = card["latest"], card["best_verified"]
    by_view = {}
    for name, view in (("latest", latest), ("best", best)):
        selected = view or latest
        detail = details(card, selected)
        first_failed = next(({"trial": t["trial_id"], "check": c["check_id"], "comparison": c["comparison"],
                              "operands": c["observed_operands"], "evidence": c["evidence"]}
                             for t in detail.get("trials", []) for c in t["checks"] if c["state"] == "failed"), None)
        # In a project without any formal receipt, only the latest delivery has engineering points.
        by_view[name] = {"revision": selected["revision"] if view else None,
                         "attempt": selected["attempt"] if view else None, "score": view["score"] if view else 0.,
                         "stages": view["stage_points"] if view else dict.fromkeys(LIMITS, 0.),
                         "gates": view["stage_gates"] if view else dict.fromkeys(LIMITS, False),
                         "blocked_stage": selected["blocked_stage"] if view else "S0",
                         "publication_valid": bool(view and view["publication_valid"]),
                         "root_cause_code": selected["root_cause_code"], "owner_bucket": selected["owner_bucket"],
                         "owner_buckets": sorted({d["owner_bucket"] for d in detail.get("findings", []) if d["owner_bucket"]}),
                         "root_cause_codes": list(dict.fromkeys(d["code"] for d in detail.get("findings", []))),
                         "next_iteration_target": selected["next_iteration_target"],
                         "first_failed_check": first_failed,
                         "trial_summary": [trial_summary(t) for t in detail.get("trials", [])] if view else [],
                         "numerical_only_score": selected["numerical_only_score"] if view else None,
                         "evidence_gap_loss_points": selected["evidence_gap_loss_points"] if view else 0.}
    return {"key": key, "project_id": card["project_id"], "task_sha256": card["task_sha256"], "title": card["title"],
            "scorecard": path, **by_view, "revisions": len(card["revision_curve"]),
            "curve": [{"revision": r["revision"], "score": r["latest"]["score"]} for r in card["revision_curve"]],
            "input_warnings": len(card["input_warnings"]), "budget_efficiency": card["budget_efficiency"]}


def compare(current, baseline):
    if baseline.get("rubric") != RUBRIC or not isinstance(baseline.get("projects"), list):
        raise ValueError("baseline must be a batch_scoreboard.json using the same rubric")
    previous = baseline["projects"]
    by_key = {row["key"]: i for i, row in enumerate(previous)}
    if len(by_key) != len(previous):
        raise ValueError("duplicate project paths in baseline")
    previous_tasks = {}
    for i, row in enumerate(previous):
        if row.get("task_sha256"):
            previous_tasks.setdefault(row["task_sha256"], []).append(i)
    tasks_now = Counter(p["task_sha256"] for p in current)
    remaining = set(range(len(previous)))
    matches = {}
    # Give identical paths their matches before considering renamed projects.
    for row in current:
        digest = row["task_sha256"]
        idx = by_key.get(row["key"])
        if idx is not None and (not digest or not previous[idx].get("task_sha256") or previous[idx]["task_sha256"] == digest):
            matches[row["key"]] = idx
            remaining.remove(idx)
    for row in current:
        digest = row["task_sha256"]
        candidates = previous_tasks.get(digest, [])
        if row["key"] not in matches and tasks_now[digest] == 1 and len(candidates) == 1 and candidates[0] in remaining:
            matches[row["key"]] = candidates[0]
            remaining.remove(candidates[0])

    diff = []
    uncertain = set()
    for row in current:
        key = row["key"]
        match = matches.get(key)
        item = {"key": key, "status": "matched", "previous_key": None}
        if match is not None:
            prior = previous[match]
            item["previous_key"] = prior["key"]
            for kind in ("latest", "best"):
                old, new = prior[kind], row[kind]
                item[kind] = {"old": old["score"], "new": new["score"], "delta": new["score"]-old["score"],
                              "stage_deltas": {k:new["stages"][k]-old["stages"][k] for k in LIMITS},
                              "previous_blocker": old["root_cause_code"], "current_blocker": new["root_cause_code"]}
        elif by_key.get(key) in remaining:
            remaining.remove(by_key[key])
            item.update(status="task_changed", previous_key=key)
        else:
            possible = remaining.intersection(previous_tasks.get(row["task_sha256"], []))
            item["status"] = "ambiguous" if possible else "added"
            uncertain.update(possible)
        diff.append(item)
    for i in sorted(remaining):
        key = previous[i]["key"]
        diff.append({"key": key, "status": "ambiguous_baseline" if i in uncertain else "removed", "previous_key": key})
    return diff


def batch_report(projects, baseline=None):
    stats = {}
    for kind in ("latest", "best"):
        matrix = {}
        primary_matrix = {}
        for p in projects:
            view = p[kind]
            stage = view["blocked_stage"] or "PASS"
            if stage != "PASS":
                primary_matrix.setdefault(view["owner_bucket"] or "unattributed", Counter())[stage] += 1
            for owner in view["owner_buckets"] or (["unattributed"] if stage != "PASS" else []):
                matrix.setdefault(owner, Counter())[stage] += 1
        stats[kind] = {"gate_funnel": {s: sum(bool(p[kind]["gates"][s]) for p in projects) for s in LIMITS},
                       "blocked_stage_counts": dict(Counter(p[kind]["blocked_stage"] or "PASS" for p in projects)),
                       "owner_by_blocked_stage": matrix, "primary_owner_by_blocked_stage":primary_matrix}
    return {"rubric": RUBRIC, "project_count": len(projects), "projects": projects, "statistics": stats,
            "diff": compare(projects, baseline) if baseline is not None else []}


def flat(project, diff):
    latest, best = project["latest"], project["best"]
    row = {k:project[k] for k in ("key","project_id","title","scorecard","revisions","input_warnings")}
    for name, view in (("latest",latest), ("best",best)):
        for k in ("score","revision","attempt","publication_valid","blocked_stage","root_cause_code","owner_bucket",
                  "next_iteration_target","numerical_only_score","evidence_gap_loss_points"):
            row[name+"_"+k] = view[k]
        row[name+"_all_owners"] = ",".join(view["owner_buckets"])
        row[name+"_all_codes"] = ",".join(view["root_cause_codes"])
        fail = view["first_failed_check"] or {}
        row[name+"_failed_trial"] = fail.get("trial")
        row[name+"_failed_check"] = fail.get("check")
        row[name+"_observed_operands"] = json.dumps(fail["operands"]) if fail else None
        row.update({name+"_"+k:v for k,v in view["stages"].items()})
        delta = diff.get(name, {})
        row[name+"_delta"] = delta.get("delta")
        row.update({name+"_delta_"+k:delta.get("stage_deltas",{}).get(k) for k in LIMITS})
    row["diff_status"] = diff.get("status")
    for k in ("charged_active_seconds","repeated_refusal_call_fraction","timeout_fraction_of_trial_wall"):
        row[k] = project["budget_efficiency"][k]
    return row


def csv_report(batch):
    lookup = {d["key"]: d for d in batch["diff"] if d["status"] not in {"removed", "ambiguous_baseline"}}
    data = [flat(p, lookup.get(p["key"], {})) for p in batch["projects"]]
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=data[0].keys())
    writer.writeheader()
    writer.writerows(data)
    for change in batch["diff"]:
        if change["status"] in {"removed", "ambiguous_baseline"}:
            writer.writerow({"key": change["key"], "diff_status": change["status"]})
    return out.getvalue()


def md(value):
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def markdown(batch):
    lines = ["# FunCAD 批次评分", "", f"量表 {RUBRIC}，共 {batch['project_count']} 题。分数来自单个修订的单次正式尝试。", "",
             "| 项目 | 最新轮 | 最新分 | 最佳正式轮 | 最佳分 | S0 | S1 | S2 | S3 | S4 | S5 | 阻断 | 归因 |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for p in batch["projects"]:
        a,b = p["latest"],p["best"]
        ref = (b["revision"]+"/"+b["attempt"]) if b["attempt"] else "无正式回执"
        fields = [f"[{md(p['title'])}]({quote(p['scorecard'], safe='/')})", a["revision"], f"{a['score']:.1f}",
                  ref, f"{b['score']:.1f}", *[f"{b['stages'][s]:.1f}" for s in LIMITS],
                  b["blocked_stage"] or "PASS", md(", ".join(b["root_cause_codes"]) or "—")]
        lines.append("| "+" | ".join(fields)+" |")
    lines += ["", "S0–S5 各列使用最佳正式轮。成绩单保留所有工况、任务 ID、断言、实测值与证据路径。", "", "## 阶段漏斗", "",
              "| 视图 | "+" | ".join(LIMITS)+" |","|---|"+"---:|"*6]
    for label, stats in batch["statistics"].items():
        lines.append("| "+label+" | "+" | ".join(str(stats["gate_funnel"][s]) for s in LIMITS)+" |")
    lines += ["", "## 责任归属与主阻断阶段", "", "| 视图 | 归属方 | "+" | ".join(LIMITS)+" | PASS |",
              "|---|---|"+"---:|"*7]
    for kind, stats in batch["statistics"].items():
        for owner, values in sorted(stats["owner_by_blocked_stage"].items()):
            lines.append("| "+kind+" | "+owner+" | "+" | ".join(str(values.get(s,0)) for s in (*LIMITS,"PASS"))+" |")
    lines += ["", "同题可以有多个归属标签。JSON 另含仅计主归属的矩阵。", "", "## 逐题定位", ""]
    for p in batch["projects"]:
        best = p["best"]
        curve = " → ".join(r["revision"]+" "+format(r["score"],".1f") for r in p["curve"])
        hint = best["next_iteration_target"] or "正式证书已核验。"
        failure = best["first_failed_check"]
        if failure:
            cmp = failure["comparison"]
            values = (f"{cmp['left']:.6g} {cmp['operator']} {cmp['right']:.6g}" if cmp else str(failure["operands"]))
            hint = f"{failure['trial']} / {failure['check']} 的比较为 {values}。"+hint
        lines.append(f"- [{md(p['title'])}]({quote(p['scorecard'], safe='/')})　{curve}。{md(hint)}")
    trial_rows = [(p, t) for p in batch["projects"] for t in p["best"]["trial_summary"]]
    if trial_rows:
        lines += ["", "## 最佳正式轮的工况明细", "",
                  "| 项目 | 工况 | 仿真时长（实际 / 计划，秒） | 通过 / 计划检查 | 硬失败 | 缺物证 | 其余未评定 | 运动审计 |",
                  "|---|---|---:|---:|---:|---:|---:|---|"]
        for project, trial in trial_rows:
            actual = format(trial["confirmed_s"], ".6g") if trial["started"] else "未运行"
            duration = format(trial["duration_s"], ".6g") if trial["duration_s"] is not None else "未知"
            other = trial["checks"] - trial["passed"] - trial["failed"] - trial["evidence_gaps"]
            geometry = "通过" if trial["geometry_pass"] else {
                "not_completed_for_rejected_test": "工况未通过，已跳过", "not_run": "未执行",
                "failed": "失败", "audit_error": "审计执行异常"
            }.get(trial["geometry_status"], trial["geometry_status"])
            fields = [md(project["title"]), md(trial["id"]), f"{actual} / {duration}",
                      f"{trial['passed']} / {trial['checks']}", str(trial["failed"]),
                      str(trial["evidence_gaps"]), str(other), md(geometry)]
            lines.append("| " + " | ".join(fields) + " |")
    if batch["diff"]:
        lines += ["", "## 与基线比较", "", "| 项目 | 配对 | 最新分变化 | 最佳分变化 |", "|---|---|---:|---:|"]
        for d in batch["diff"]:
            cells = [md(d["key"]), d["status"]]+[f"{d[k]['delta']:+.2f}" if k in d else "—" for k in ("latest","best")]
            lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)+"\n"


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n"


def generate(root, output, baseline_path=None):
    from simulation_ready_cad_workflow.validation_pipeline.runtime.file_lock import lock_file, unlock_file
    root, output = Path(root).resolve(), Path(output).resolve()
    projects = discover(root)
    if output == root or any(output.is_relative_to(p) for p in projects):
        raise ValueError("use a separate report output directory outside all evidence projects")
    baseline = None
    if baseline_path:
        path = Path(baseline_path)
        if path.is_dir():
            path = path / "batch_scoreboard.json"
        baseline = json.loads(path.read_text(encoding="utf-8-sig"))
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".funcad-scoring.lock"
    if lock.is_symlink():
        raise ValueError("report lock must be a local file")
    with lock.open("a+b") as lock_stream, tempfile.TemporaryDirectory(prefix=".score-", dir=output) as staging:
        lock_file(lock_stream.fileno())
        try:
            stage = Path(staging)
            summaries, paths = [], []
            for project in projects:
                card = score_project(project)
                key = project.relative_to(root).as_posix() if project != root else project.name
                path = Path("scorecard.json") if project == root else Path("projects") / key / "scorecard.json"
                (stage/path).parent.mkdir(parents=True, exist_ok=True)
                (stage/path).write_text(dump(card), encoding="utf8")
                summaries.append(summarize(card, key, path.as_posix()))
                paths.append(path)
            batch = batch_report(summaries, baseline)
            reports = {"batch_scoreboard.csv": csv_report(batch), "batch_scoreboard.md": markdown(batch),
                       "batch_scoreboard.json": dump(batch)}
            for name, content in reports.items():
                (stage/name).write_bytes(content.encode("utf-8-sig" if name.endswith(".csv") else "utf-8"))
                paths.append(Path(name))
            for path in paths:
                target = (output/path).resolve()
                if not target.is_relative_to(output) or any(target.is_relative_to(p) for p in projects):
                    raise ValueError(f"report target leaves output directory: {path}")
            for path in paths:
                target = output/path
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage/path, target)
            return batch
        finally:
            unlock_file(lock_stream.fileno())
