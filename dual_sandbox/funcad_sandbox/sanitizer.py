"""Trusted host Feedback Sanitizer: extracts ONLY engineering repair facts from Eval
outputs and double-asserts zero leakage of scores, rubrics, binding.py, reviewer prompts,
or host/eval filesystem paths before delivering feedback back to Gen."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

FORBIDDEN_FEEDBACK_KEYS = frozenset({
    "score",
    "scores",
    "stage_points",
    "stage_gates",
    "best_verified",
    "best_verified_score",
    "rubric",
    "numerical_only_score",
    "evidence_gap_loss_points",
    "budget_efficiency",
    "publication_valid",
    "publication_certificate",
    "certificate",
    "binding_py",
    "binding_source",
    "binding_file",
    "parameter_sources",
    "protocol_source",
    "reviewer_prompt",
    "reviewer_raw",
    "reviewer_transcript",
    "worker_turns",
    "owner_bucket",
    "owner_buckets",
    "root_cause_code",
    "root_cause_codes",
    "scorecard",
    "scorecard_path",
    "batch_scoreboard",
    "funcad_scoring",
    "input_warnings",
})

_SCRUB_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Host / eval container paths
    (re.compile(r"/(?:personal_fast_storage|project_[A-Za-z0-9_-]+|eval_workspace|opt/funcad-release|root|home|ebs|var/lib|tmp)(?:/[^\s\"'`<>)\],;]+)*"), "[REDACTED_PATH]"),
    (re.compile(r"\b[A-Za-z]:\\(?:[^\s\"'`<>)\],;]+)"), "[REDACTED_PATH]"),
    # Vault / reviewer / scoring internals
    (re.compile(r"\b(?:vaults/)?(?:eval_vault|handoff|reports|audit)/[^\s\"'`<>)\],;]+", re.I), "[REDACTED_PATH]"),
    (re.compile(r"\b(?:funcad_scoring|batch_scoreboard(?:\.(?:json|csv|md))?|scorecard\.json)\b", re.I), "[REDACTED_SCORING]"),
    (re.compile(r"\b(?:reviewer_binding|binding\.py|parameter_sources\.json|worker_turns)\b", re.I), "[REDACTED_REVIEWER]"),
    (re.compile(r"\b(?:publication_valid|best_verified_score|stage_points|stage_gates|numerical_only_score|evidence_gap_loss_points)\b", re.I), "[REDACTED_METRIC]"),
)

FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("funcad_scoring", re.compile(r"funcad_scoring", re.I)),
    ("scorecard.json", re.compile(r"scorecard\.json", re.I)),
    ("batch_scoreboard", re.compile(r"batch_scoreboard", re.I)),
    ("binding.py", re.compile(r"binding\.py", re.I)),
    ("parameter_sources.json", re.compile(r"parameter_sources\.json", re.I)),
    ("reviewer_binding", re.compile(r"reviewer_binding", re.I)),
    ("eval_vault", re.compile(r"eval_vault", re.I)),
    ("eval_workspace", re.compile(r"/eval_workspace", re.I)),
    ("opt_funcad_release", re.compile(r"/opt/funcad-release", re.I)),
    ("personal_fast_storage", re.compile(r"/personal_fast_storage", re.I)),
    ("project_a02012413", re.compile(r"/project_[A-Za-z0-9_-]+", re.I)),
    ("publication_valid", re.compile(r"\bpublication_valid\b", re.I)),
    ("best_verified", re.compile(r"\bbest_verified(?:_score)?\b", re.I)),
    ("stage_points", re.compile(r"\bstage_points\b", re.I)),
    ("numerical_only_score", re.compile(r"\bnumerical_only_score\b", re.I)),
    ("worker_turns", re.compile(r"\bworker_turns\b", re.I)),
)


class FeedbackLeakError(RuntimeError):
    """Raised if sanitized feedback still contains forbidden keys or text."""


def scrub_text(text: str, *, max_len: int = 1200) -> str:
    out = str(text or "")
    for pat, repl in _SCRUB_PATTERNS:
        out = pat.sub(repl, out)
    out = re.sub(r"\s+", " ", out).strip()
    if len(out) > max_len:
        out = out[: max_len - 3] + "..."
    return out


def assert_feedback_clean(obj: Any, _path: str = "$") -> None:
    """Recursively assert zero forbidden keys and zero forbidden text patterns."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl in FORBIDDEN_FEEDBACK_KEYS:
                raise FeedbackLeakError(f"Forbidden key {k!r} at {_path}.{k}")
            for label, pat in FORBIDDEN_TEXT_PATTERNS:
                if pat.search(str(k)):
                    raise FeedbackLeakError(f"Forbidden key pattern {label!r} in key {k!r} at {_path}")
            assert_feedback_clean(v, f"{_path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_feedback_clean(item, f"{_path}[{i}]")
    elif isinstance(obj, str):
        for label, pat in FORBIDDEN_TEXT_PATTERNS:
            if pat.search(obj):
                raise FeedbackLeakError(f"Forbidden text pattern {label!r} at {_path}: {obj[:160]!r}")


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _latest_attempt_dir(run_dir: Path) -> Path | None:
    for sub in ("template_runs", "attempts"):
        d = run_dir / sub
        if d.is_dir():
            cands = sorted(p for p in d.glob("a[0-9]*") if p.is_dir())
            if cands:
                return cands[-1]
    return None


def build_sanitized_feedback(
    project_dir: Path | str,
    revision: int,
    *,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract engineering-only repair feedback from an Eval revision directory.

    Reads ONLY result.json, geometry audit, and check comparison outcomes.
    NEVER reads scorecard.json, binding.py, parameter_sources.json, or worker_turns.
    """
    pdir = Path(project_dir)
    rev_tag = f"r{int(revision):02d}"
    run_dir = pdir / "runs" / rev_tag
    result = _read_json_if_exists(run_dir / "result.json") or {}
    attempt_dir = _latest_attempt_dir(run_dir)

    status = str(result.get("status") or "NEEDS_REVISION")
    issues: list[str] = []
    for item in result.get("issues") or []:
        if isinstance(item, dict):
            msg = item.get("summary") or item.get("message") or json.dumps(item, ensure_ascii=False)
            issues.append(scrub_text(msg))
        else:
            issues.append(scrub_text(str(item)))

    geometry_findings: list[dict[str, Any]] = []
    geom = result.get("geometry")
    if isinstance(geom, dict):
        if geom.get("passed") is False or geom.get("status") == "failed":
            for issue in geom.get("issues") or []:
                geometry_findings.append({"message": scrub_text(str(issue))})
    if attempt_dir is not None:
        ga = _read_json_if_exists(attempt_dir / "geometry.audit.json")
        if ga and (ga.get("passed") is False or ga.get("status") == "failed"):
            for issue in ga.get("issues") or ga.get("errors") or []:
                msg = scrub_text(str(issue))
                if not any(f["message"] == msg for f in geometry_findings):
                    geometry_findings.append({"message": msg})

    failed_checks: list[dict[str, Any]] = []
    trial_outcomes: list[dict[str, Any]] = []

    def _collect_trials(trials_obj: Any) -> None:
        if not isinstance(trials_obj, list):
            return
        for tr in trials_obj:
            if not isinstance(tr, dict):
                continue
            tid = scrub_text(str(tr.get("trial_id") or tr.get("test_id") or tr.get("id") or "unknown"), max_len=120)
            tstatus = scrub_text(str(tr.get("status") or tr.get("execution_status") or "unknown"), max_len=80)
            gpass = tr.get("geometry_pass")
            if gpass is None and isinstance(tr.get("geometry"), dict):
                gpass = tr["geometry"].get("passed")
            if gpass is None and isinstance(tr.get("geometry_audit"), dict):
                gpass = tr["geometry_audit"].get("passed")
            entry: dict[str, Any] = {
                "trial_id": tid,
                "status": tstatus,
            }
            if tr.get("confirmed_time_s") is not None:
                entry["confirmed_time_s"] = tr["confirmed_time_s"]
            if tr.get("duration_s") is not None:
                entry["duration_s"] = tr["duration_s"]
            if gpass is not None:
                entry["geometry_pass"] = bool(gpass)
            trial_outcomes.append(entry)

            for chk in (tr.get("checks") or tr.get("assertions") or []):
                if not isinstance(chk, dict):
                    continue
                passed = chk.get("passed")
                state = str(chk.get("state") or "").lower()
                if passed is False or state in ("failed", "unavailable_physical_evidence", "error"):
                    fc: dict[str, Any] = {
                        "trial_id": tid,
                        "check_id": scrub_text(str(chk.get("check_id") or chk.get("id") or "check"), max_len=120),
                        "outcome": "failed" if (passed is False or state == "failed") else scrub_text(state or "failed", max_len=64),
                    }
                    if chk.get("expression"):
                        fc["expression"] = scrub_text(str(chk["expression"]), max_len=300)
                    cmp_data = chk.get("comparison")
                    if isinstance(cmp_data, dict):
                        fc["comparison"] = {
                            k: cmp_data[k]
                            for k in ("left", "operator", "right")
                            if k in cmp_data and isinstance(cmp_data[k], (int, float, str, bool))
                        }
                    if chk.get("description"):
                        fc["description"] = scrub_text(str(chk["description"]), max_len=300)
                    elif chk.get("message"):
                        fc["description"] = scrub_text(str(chk["message"]), max_len=300)
                    failed_checks.append(fc)

    # Check result.json first (template runs embed trial results under "trials" or "tests")
    if isinstance(result.get("trials"), list):
        _collect_trials(result["trials"])
    elif isinstance(result.get("tests"), list):
        _collect_trials(result["tests"])
    elif attempt_dir is not None:
        receipt = _read_json_if_exists(attempt_dir / "receipt.json")
        if receipt and isinstance(receipt.get("trials"), list):
            _collect_trials(receipt["trials"])
        else:
            # Inspect per-trial result.json files under template_runs/aNNN/trials/<id>/result.json
            troot = attempt_dir / "trials"
            if troot.is_dir():
                collected = []
                for tdir in sorted(p for p in troot.iterdir() if p.is_dir()):
                    tr = _read_json_if_exists(tdir / "result.json")
                    if tr:
                        tr.setdefault("trial_id", tdir.name)
                        collected.append(tr)
                _collect_trials(collected)

    policy_view: dict[str, Any] = {}
    if policy:
        for k in ("difficulty", "min_trials", "max_trials", "trial_count_label"):
            if k in policy:
                policy_view[k] = policy[k]

    summary_parts = [f"Revision {revision} status: {status}."]
    if failed_checks:
        summary_parts.append(f"{len(failed_checks)} functional check(s) did not pass.")
    if geometry_findings:
        summary_parts.append(f"{len(geometry_findings)} geometry check finding(s) reported.")
    if issues and not failed_checks and not geometry_findings:
        summary_parts.append(issues[0])

    feedback: dict[str, Any] = {
        "schema_version": "dual_sandbox_feedback_v1",
        "revision": int(revision),
        "status": scrub_text(status, max_len=80),
        "summary": scrub_text(" ".join(summary_parts), max_len=600),
        "trial_policy": policy_view,
        "issues": issues[:20],
        "geometry_findings": geometry_findings[:20],
        "failed_checks": failed_checks[:30],
        "trial_outcomes": trial_outcomes[:20],
    }

    # Double assertion: MUST be clean before returning to Gen
    assert_feedback_clean(feedback)
    return feedback
