"""Trusted host Intake Gatekeeper: strips URL/path provenance, copies safe attachments,
and resolves a single-source trial_difficulty policy shared by Gen and Eval."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024
MAX_ATTACHMENTS = 32
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_URL_RE = re.compile(
    r"(?:https?|ftp|file)://[^\s<>'\"\)\]]+|"
    r"\b(?:[A-Za-z0-9-]+\.)?(?:fcapp\.run|github\.com|gitlab\.com|huggingface\.co|"
    r"feishu\.cn|notion\.so|drive\.google\.com)(?:/[^\s<>'\"\)\]]*)?",
    re.IGNORECASE,
)

_UNIX_HOST_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:project_[A-Za-z0-9_-]+|personal_fast_storage|root|home|"
    r"mnt|data|ebs|opt/funcad-release|eval_workspace|var/lib|etc|tmp/[A-Za-z0-9_.-]+)"
    r"(?:/[A-Za-z0-9._@%+-]+)*"
)

_WIN_HOST_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\s<>'\"|*?\\]+\\)*[^\s<>'\"|*?\\]*")

_PROVENANCE_LINE_RE = re.compile(
    r"(?im)^\s*(?:source\s*url|provenance|dataset\s*id|benchmark\s*url|reference\s*link|"
    r"eval\s*archive|ground\s*truth|rubric\s*path)\s*[:=].*$"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_resolve_trial_policy(harness_root: Path | None):
    if harness_root is not None:
        hr = str(Path(harness_root).resolve())
        if hr not in sys.path:
            sys.path.append(hr)
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness.trial_difficulty import (
        resolve_trial_policy,
    )
    return resolve_trial_policy


def sanitize_task_text(raw_text: str) -> tuple[str, dict[str, int]]:
    """Strip URL provenance, host filesystem paths, and dataset-leakage headers."""
    counts = {"urls": 0, "unix_paths": 0, "win_paths": 0, "provenance_lines": 0}

    def _sub_prov(_m: re.Match[str]) -> str:
        counts["provenance_lines"] += 1
        return "[REDACTED_PROVENANCE]"

    def _sub_url(_m: re.Match[str]) -> str:
        counts["urls"] += 1
        return "[REDACTED_URL]"

    def _sub_unix(_m: re.Match[str]) -> str:
        counts["unix_paths"] += 1
        return "[REDACTED_PATH]"

    def _sub_win(_m: re.Match[str]) -> str:
        counts["win_paths"] += 1
        return "[REDACTED_PATH]"

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _PROVENANCE_LINE_RE.sub(_sub_prov, text)
    text = _URL_RE.sub(_sub_url, text)
    text = _UNIX_HOST_PATH_RE.sub(_sub_unix, text)
    text = _WIN_HOST_PATH_RE.sub(_sub_win, text)
    text = text.strip() + "\n"
    return text, counts


def _validate_run_id(run_id: str) -> str:
    if not run_id or not SAFE_NAME_RE.match(run_id) or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return run_id


def sanitize_task_input(
    task_text: str,
    *,
    run_id: str,
    vaults_root: Path | str,
    harness_root: Path | str | None = None,
    attachments: list[Path | str] | None = None,
    task_difficulty: str | None = "auto",
    max_tests_override: int | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Run the Intake Gatekeeper for a new run_id.

    Writes:
      - vaults/gen_vault/<run_id>/task.md          (0444)
      - vaults/gen_vault/<run_id>/policy.json      (0444)
      - vaults/gen_vault/<run_id>/input/<file>     (0444)
      - vaults/audit/intake_<run_id>.json          (trusted host record)
    """
    _validate_run_id(run_id)
    if not task_text or not task_text.strip():
        raise ValueError("Task text must not be empty")

    vaults = Path(vaults_root).resolve()
    gen_dir = vaults / "gen_vault" / run_id
    input_dir = gen_dir / "input"
    audit_dir = vaults / "audit"
    gen_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Copy & validate optional attachments (reject symlinks, directories, traversal, oversize)
    copied_attachments: list[dict[str, Any]] = []
    att_list = list(attachments or [])
    if len(att_list) > MAX_ATTACHMENTS:
        raise ValueError(f"Too many attachments ({len(att_list)} > {MAX_ATTACHMENTS})")

    attachment_path_map: dict[str, str] = {}
    used_names: set[str] = set()
    for raw_att in att_list:
        att_path = Path(raw_att)
        if att_path.is_symlink():
            raise ValueError(f"Symlink attachment rejected: {att_path}")
        if not att_path.is_file():
            raise ValueError(f"Attachment is not a regular file: {att_path}")
        size = att_path.stat().st_size
        if size > MAX_ATTACHMENT_BYTES:
            raise ValueError(f"Attachment exceeds {MAX_ATTACHMENT_BYTES} bytes: {att_path}")
        name = att_path.name
        if not SAFE_NAME_RE.match(name) or ".." in name:
            raise ValueError(f"Unsafe attachment filename: {name!r}")
        if name.lower() in used_names:
            raise ValueError(f"Duplicate attachment filename: {name!r}")
        used_names.add(name.lower())

        dst = input_dir / name
        if dst.exists():
            os.chmod(dst, 0o644)
        shutil.copyfile(att_path, dst)
        os.chmod(dst, 0o444)
        rel_ref = f"input/{name}"
        attachment_path_map[str(att_path)] = rel_ref
        attachment_path_map[str(att_path.resolve())] = rel_ref
        copied_attachments.append({
            "filename": name,
            "relative_path": rel_ref,
            "size": size,
            "sha256": sha256_file(dst),
        })

    # Rewrite explicit attachment host paths to relative input/<name> BEFORE general host path scrub
    prepared_text = task_text
    for host_str, rel_ref in sorted(attachment_path_map.items(), key=lambda kv: -len(kv[0])):
        prepared_text = prepared_text.replace(host_str, rel_ref)

    sanitized_text, redactions = sanitize_task_text(prepared_text)
    if not sanitized_text.strip():
        raise ValueError("Task text became empty after sanitization")

    resolve_trial_policy = _import_resolve_trial_policy(
        Path(harness_root).resolve() if harness_root else None
    )
    policy = resolve_trial_policy(
        sanitized_text,
        "auto" if task_difficulty in (None, "") else task_difficulty,
        max_tests_override=max_tests_override,
    )
    policy_doc = {
        "schema_version": "dual_sandbox_policy_v1",
        "run_id": run_id,
        "title": title or run_id,
        "selection_mode": policy["selection_mode"],
        "requested_difficulty": policy["requested_difficulty"],
        "difficulty": policy["difficulty"],
        "min_trials": int(policy["min_trials"]),
        "max_trials": int(policy["max_trials"]),
        "trial_count_label": policy["trial_count_label"],
        "reason": policy.get("reason", ""),
        "max_tests_override": max_tests_override,
    }

    task_path = gen_dir / "task.md"
    if task_path.exists():
        os.chmod(task_path, 0o644)
    task_bytes = sanitized_text.encode("utf-8")
    task_path.write_bytes(task_bytes)
    os.chmod(task_path, 0o444)

    policy_path = gen_dir / "policy.json"
    if policy_path.exists():
        os.chmod(policy_path, 0o644)
    policy_bytes = (json.dumps(policy_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    policy_path.write_bytes(policy_bytes)
    os.chmod(policy_path, 0o444)

    audit_doc = {
        "schema_version": "dual_sandbox_intake_audit_v1",
        "run_id": run_id,
        "title": title or run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "raw_task_sha256": sha256_bytes(task_text.encode("utf-8")),
        "sanitized_task_sha256": sha256_bytes(task_bytes),
        "policy_sha256": sha256_bytes(policy_bytes),
        "redactions": redactions,
        "attachments": copied_attachments,
        "policy": policy_doc,
        "sanitized_task_path": str(task_path),
        "policy_path": str(policy_path),
    }
    audit_path = audit_dir / f"intake_{run_id}.json"
    audit_path.write_text(json.dumps(audit_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return audit_doc
