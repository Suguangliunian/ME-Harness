"""Trusted host Handoff Gatekeeper: enforces strict whitelist extraction,
forbidden-artifact rejection, STEP/JSON validation, SHA-256 manifest sealing,
atomic commit, and immutable read-only locking between Gen and Eval."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_TOTAL_BYTES = 500 * 1024 * 1024
MAX_FILE_COUNT = 500

FORBIDDEN_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "node_modules",
    ".runtime_runs",
    "worker_turns",
    "attempts",
    "template_runs",
    "reviewer_binding",
    "construction-evidence",
    "funcad_scoring",
})

# 16+ forbidden evaluator / reviewer / scoring artifacts that Gen must NEVER smuggle across handoff.
FORBIDDEN_FILES = frozenset({
    "binding.py",
    "parameter_sources.json",
    "result.json",
    "scorecard.json",
    "workflow.json",
    "criteria.json",
    "criteria.lock.json",
    "mode.json",
    "plan.json",
    "receipt.json",
    "review.json",
    "prepared.json",
    "geometry.audit.json",
    "physical.trace.json",
    "batch_scoreboard.json",
    "manifest.json",
    "publication.json",
    "acceptance-policy.json",
    "budget.json",
})

ALLOWED_EXTENSIONS = frozenset({
    ".step",
    ".stp",
    ".py",
    ".json",
    ".txt",
    ".md",
    ".csv",
    ".yaml",
    ".yml",
    ".toml",
    ".stl",
})

FORBIDDEN_MAGIC_PREFIXES = (
    b"\x7fELF",      # Linux ELF binary
    b"MZ",           # PE/Windows executable
    b"\xfe\xed\xfa", # Mach-O
    b"\xcf\xfa\xed", # Mach-O 64
    b"PK\x03\x04",   # ZIP / wheel / jar
)


class HandoffViolation(ValueError):
    """Raised when a Gen design output violates handoff security rules."""

    def __init__(self, message: str, violations: list[str] | None = None):
        super().__init__(message)
        self.violations = list(violations or [message])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_load(path: Path) -> Any:
    def _reject_constant(val: str) -> Any:
        raise HandoffViolation(f"Non-standard JSON constant {val!r} in {path.name}")

    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text, parse_constant=_reject_constant)
    except HandoffViolation:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HandoffViolation(f"Invalid strict JSON in {path.name}: {exc}") from exc


def _validate_step_file(path: Path, rel_posix: str) -> None:
    try:
        with path.open("rb") as fh:
            head = fh.read(512)
    except OSError as exc:
        raise HandoffViolation(f"Cannot read STEP file {rel_posix}: {exc}") from exc
    if b"ISO-10303-21;" not in head:
        raise HandoffViolation(f"STEP file missing ISO-10303-21; header: {rel_posix}")


def _validate_rel_parts(rel_posix: str) -> list[str]:
    if not rel_posix or rel_posix.startswith("/") or "\\" in rel_posix:
        raise HandoffViolation(f"Unsafe relative path: {rel_posix!r}")
    parts = rel_posix.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise HandoffViolation(f"Path traversal component in {rel_posix!r}")
        if part.lower() in FORBIDDEN_DIRS:
            raise HandoffViolation(f"Forbidden directory component {part!r} in {rel_posix!r}")
    return parts


def _scan_design_tree(src_dir: Path) -> tuple[list[tuple[Path, str, int]], list[str]]:
    """Scan src_dir strictly without following symlinks. Collects (abs_path, rel_posix, size) and violations."""
    violations: list[str] = []
    files: list[tuple[Path, str, int]] = []
    total_bytes = 0

    if src_dir.is_symlink() or not src_dir.is_dir():
        raise HandoffViolation(f"Source design directory is missing or symlink: {src_dir}")

    def _walk(cur: Path, rel_prefix: str) -> None:
        nonlocal total_bytes
        try:
            entries = sorted(os.scandir(cur), key=lambda e: e.name)
        except OSError as exc:
            violations.append(f"Cannot scan {rel_prefix or '.'}: {exc}")
            return

        for entry in entries:
            name = entry.name
            rel = f"{rel_prefix}/{name}" if rel_prefix else name
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError as exc:
                violations.append(f"Cannot stat {rel}: {exc}")
                continue

            if stat.S_ISLNK(st.st_mode):
                violations.append(f"Symlink forbidden in design handoff: {rel}")
                continue

            if stat.S_ISDIR(st.st_mode):
                if name.lower() in FORBIDDEN_DIRS:
                    violations.append(f"Forbidden directory in design handoff: {rel}")
                    continue
                if name.startswith("."):
                    violations.append(f"Hidden directory forbidden in design handoff: {rel}")
                    continue
                _walk(Path(entry.path), rel)
                continue

            if not stat.S_ISREG(st.st_mode):
                violations.append(f"Non-regular file forbidden in design handoff: {rel}")
                continue

            low = name.lower()
            if low in FORBIDDEN_FILES:
                violations.append(f"Forbidden evaluation/scoring file in design handoff: {rel}")
                continue
            if name.startswith("."):
                violations.append(f"Hidden file forbidden in design handoff: {rel}")
                continue

            ext = Path(name).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                violations.append(f"Disallowed file extension {ext!r} in design handoff: {rel}")
                continue

            if st.st_size > MAX_FILE_BYTES:
                violations.append(f"File exceeds size limit ({st.st_size} > {MAX_FILE_BYTES}): {rel}")
                continue

            # Reject binary executables masquerading under allowed extensions
            try:
                with open(entry.path, "rb") as fh:
                    magic = fh.read(8)
            except OSError as exc:
                violations.append(f"Unreadable file {rel}: {exc}")
                continue
            if any(magic.startswith(pref) for pref in FORBIDDEN_MAGIC_PREFIXES):
                violations.append(f"Binary executable header forbidden: {rel}")
                continue

            total_bytes += st.st_size
            files.append((Path(entry.path), rel, st.st_size))

    _walk(src_dir, "")

    if len(files) > MAX_FILE_COUNT:
        violations.append(f"Too many files in handoff ({len(files)} > {MAX_FILE_COUNT})")
    if total_bytes > MAX_TOTAL_BYTES:
        violations.append(f"Total handoff size exceeds limit ({total_bytes} > {MAX_TOTAL_BYTES})")

    return files, violations


def _chmod_tree_readonly(root: Path) -> None:
    """Lock all files 0444 and all directories 0555 bottom-up."""
    for base, dirs, filenames in os.walk(root, topdown=False, followlinks=False):
        bpath = Path(base)
        for fname in filenames:
            os.chmod(bpath / fname, 0o444)
        for dname in dirs:
            os.chmod(bpath / dname, 0o555)
    os.chmod(root, 0o555)


def unlock_readonly_tree(root: Path) -> None:
    """Utility for trusted host teardown/cleanup of read-only handoff trees."""
    if not root.exists():
        return
    for base, dirs, filenames in os.walk(root, topdown=True, followlinks=False):
        bpath = Path(base)
        os.chmod(bpath, 0o755)
        for dname in dirs:
            os.chmod(bpath / dname, 0o755)
        for fname in filenames:
            os.chmod(bpath / fname, 0o644)


def create_handoff_bundle(
    src_design_dir: Path | str,
    *,
    vaults_root: Path | str,
    run_id: str,
    revision: int,
    task_sha256: str = "",
    policy_sha256: str = "",
    require_template: bool = True,
) -> Path:
    """Validate, whitelist-copy, SHA-256 seal, atomically commit, and lock a handoff bundle.

    Commits atomically to vaults/handoff/<run_id>/rXX BEFORE chmod 0444/0555.
    """
    src = Path(src_design_dir)
    files, violations = _scan_design_tree(src)
    if violations:
        raise HandoffViolation(
            f"Handoff rejected ({len(violations)} violation(s)): " + "; ".join(violations[:5]),
            violations=violations,
        )

    rel_map = {rel: (abs_p, size) for abs_p, rel, size in files}
    if "scene.json" not in rel_map:
        raise HandoffViolation("Handoff missing required scene.json")
    if require_template and "task_template.py" not in rel_map:
        raise HandoffViolation("Handoff missing required task_template.py")

    # Strict validation of scene.json and referenced STEP sources
    scene = _strict_json_load(rel_map["scene.json"][0])
    if not isinstance(scene, dict) or not isinstance(scene.get("bodies"), list) or not scene["bodies"]:
        raise HandoffViolation("scene.json must be a JSON object with a non-empty 'bodies' list")

    for idx, body in enumerate(scene["bodies"]):
        if not isinstance(body, dict) or not isinstance(body.get("source"), str):
            raise HandoffViolation(f"scene.json bodies[{idx}] missing string 'source'")
        rel_src = body["source"].replace("\\", "/")
        _validate_rel_parts(rel_src)
        if rel_src not in rel_map:
            raise HandoffViolation(f"scene.json body source not found in handoff: {rel_src}")
        if Path(rel_src).suffix.lower() in (".step", ".stp"):
            _validate_step_file(rel_map[rel_src][0], rel_src)

    # Validate any additional STEP files and JSON files in the bundle
    for abs_p, rel, _size in files:
        ext = Path(rel).suffix.lower()
        if ext in (".step", ".stp"):
            _validate_step_file(abs_p, rel)
        elif ext == ".json":
            _strict_json_load(abs_p)
        elif ext == ".py":
            try:
                abs_p.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise HandoffViolation(f"Python file is not valid UTF-8: {rel}: {exc}") from exc

    rev_tag = f"r{int(revision):02d}"
    handoff_parent = Path(vaults_root).resolve() / "handoff" / run_id
    handoff_parent.mkdir(parents=True, exist_ok=True)
    target_dir = handoff_parent / rev_tag
    if target_dir.exists():
        raise HandoffViolation(f"Handoff bundle already exists (immutable): {target_dir}")

    staging_dir = handoff_parent / f".{rev_tag}.staging.{os.getpid()}"
    if staging_dir.exists():
        unlock_readonly_tree(staging_dir)
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        manifest_files: dict[str, dict[str, Any]] = {}
        for abs_p, rel, size in sorted(files, key=lambda x: x[1]):
            dst = staging_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(abs_p, dst)
            manifest_files[rel] = {
                "sha256": _sha256_file(dst),
                "size": size,
            }

        manifest = {
            "schema_version": "dual_sandbox_handoff_v1",
            "run_id": run_id,
            "revision": int(revision),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "task_sha256": task_sha256,
            "policy_sha256": policy_sha256,
            "file_count": len(manifest_files),
            "files": manifest_files,
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # Atomic commit BEFORE locking permissions so rename cannot fail on read-only target/staging
        os.rename(staging_dir, target_dir)
        _chmod_tree_readonly(target_dir)
        return target_dir
    except BaseException:
        if staging_dir.exists():
            unlock_readonly_tree(staging_dir)
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def verify_handoff_bundle(bundle_dir: Path | str) -> dict[str, Any]:
    """Verify manifest integrity, SHA-256 digests, and absence of symlinks or extra files."""
    bdir = Path(bundle_dir)
    if bdir.is_symlink() or not bdir.is_dir():
        raise HandoffViolation(f"Handoff bundle missing or symlink: {bdir}")
    manifest_path = bdir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise HandoffViolation(f"Handoff bundle missing manifest.json: {bdir}")

    manifest = _strict_json_load(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "dual_sandbox_handoff_v1":
        raise HandoffViolation("Invalid handoff manifest schema_version")
    expected_files = manifest.get("files")
    if not isinstance(expected_files, dict) or not expected_files:
        raise HandoffViolation("Handoff manifest has empty files map")

    observed: dict[str, Path] = {}
    for base, dirs, filenames in os.walk(bdir, followlinks=False):
        bpath = Path(base)
        for d in dirs:
            dp = bpath / d
            if dp.is_symlink():
                raise HandoffViolation(f"Symlink directory inside handoff bundle: {dp}")
            if d.lower() in FORBIDDEN_DIRS:
                raise HandoffViolation(f"Forbidden directory inside handoff bundle: {dp}")
        for fname in filenames:
            fp = bpath / fname
            if fp.is_symlink():
                raise HandoffViolation(f"Symlink file inside handoff bundle: {fp}")
            rel = fp.relative_to(bdir).as_posix()
            if rel == "manifest.json":
                continue
            if fname.lower() in FORBIDDEN_FILES:
                raise HandoffViolation(f"Forbidden file inside handoff bundle: {rel}")
            observed[rel] = fp

    if set(observed.keys()) != set(expected_files.keys()):
        missing = sorted(set(expected_files.keys()) - set(observed.keys()))
        extra = sorted(set(observed.keys()) - set(expected_files.keys()))
        raise HandoffViolation(f"Handoff file set mismatch (missing={missing}, extra={extra})")

    for rel, meta in expected_files.items():
        fp = observed[rel]
        size = fp.stat().st_size
        if size != meta.get("size"):
            raise HandoffViolation(f"Handoff size mismatch for {rel}: {size} != {meta.get('size')}")
        digest = _sha256_file(fp)
        if digest != meta.get("sha256"):
            raise HandoffViolation(f"Handoff SHA-256 mismatch for {rel}")

    return manifest
