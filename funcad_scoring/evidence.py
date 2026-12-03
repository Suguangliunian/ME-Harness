"""Read program-owned artifacts in a single project; keep archive paths portable."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def rows(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def reject_nonfinite(token):
    raise ValueError(f"non-finite JSON number {token}")


def numbered(parent, prefix):
    return sorted((p for p in parent.glob(prefix + "*")
                   if p.is_dir() and not p.is_symlink() and re.fullmatch(prefix + r"\d+", p.name)),
                  key=lambda p: int(p.name[len(prefix):]))


def safe_id(value):
    return isinstance(value, str) and bool(value) and value not in {".", ".."} and not any(
        c in value for c in ("/", "\\", "\0", ":"))


def unique_index(items, key):
    if not isinstance(items, list):
        return None
    result = {}
    for item in items:
        if not isinstance(item, dict) or not safe_id(item.get(key)) or item[key] in result:
            return None
        result[item[key]] = item
    return result


class Evidence:
    def __init__(self, project):
        self.project = Path(project).resolve()
        self.warnings = []
        self._objects = {}
        self._hashes = {}
        self._bound = {}

    def rel(self, path):
        return Path(path).relative_to(self.project).as_posix()

    def allowed(self, path):
        return Path(path).resolve().is_relative_to(self.project)

    def warn(self, path, reason):
        msg = f"{self.rel(path)}: {reason}"
        if msg not in self.warnings:
            self.warnings.append(msg)

    def obj(self, path):
        path = Path(path)
        if path in self._objects:
            return self._objects[path]
        result = {}
        try:
            if not self.allowed(path):
                raise ValueError("path leaves project")
            with path.open(encoding="utf-8-sig") as stream:
                result = json.load(stream, parse_constant=reject_nonfinite)
            if not isinstance(result, dict):
                raise ValueError("expected JSON object")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, RecursionError) as exc:
            self.warn(path, str(exc))
            result = {}
        self._objects[path] = result
        return result

    def file(self, path):
        return self.allowed(path) and path.is_file()

    def digest(self, path):
        if path not in self._hashes:
            if not self.file(path):
                return None
            try:
                with path.open("rb") as stream:
                    self._hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError as exc:
                self.warn(path, str(exc))
                return None
        return self._hashes[path]

    def mapped(self, name, run):
        """Resolve only references inside this project, including relocated snapshots."""
        if not isinstance(name, str) or not name:
            return None
        normalized = name.replace("\\", "/")
        p = Path(normalized)
        if p.is_absolute() and self.allowed(p):
            return p
        anchor = "/runs/" + run.name + "/"
        if anchor in normalized:
            candidate = run / normalized.rsplit(anchor, 1)[1]
        elif "/" + self.project.name + "/" in normalized:
            candidate = self.project / normalized.rsplit("/" + self.project.name + "/", 1)[1]
        elif not p.is_absolute() and not re.match(r"^[A-Za-z]:", normalized):
            candidate = self.project / p
        else:
            return None
        return candidate if self.allowed(candidate) else None

    def bound_inputs(self, result, run):
        key = (run, id(result))
        if key not in self._bound:
            mapped = {}
            for field in ("source_bindings", "template_evidence_bindings"):
                table = result.get(field, {})
                if not isinstance(table, dict):
                    return None
                for recorded, expected in table.items():
                    path = self.mapped(recorded, run)
                    if path:
                        path = path.resolve()
                        if path in mapped and mapped[path] != expected:
                            return None
                        mapped[path] = expected
            # Hold result while using its identity as the cache key.
            self._bound[key] = (result, mapped)
        return self._bound[key][1]


def signature_matches(ev, result, run, paths):
    """Check supplied hashes of scoring inputs; publication_valid verifies the full certificate."""
    mapping = ev.bound_inputs(result, run)
    if mapping is None:
        return False
    for item in paths:
        path = item.resolve()
        if path in mapping and ev.digest(path) != mapping[path]:
            ev.warn(item, "content differs from the formal attempt digest")
            return False
    return True


def delivered_model(ev, design):
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness.contracts import load_model_scene
    path = design / "scene.json"
    if not ev.file(path):
        return False, []
    try:
        scene = load_model_scene(path)
        sources = []
        step = False
        for body in scene["bodies"]:
            p = (design / body["source"]).resolve()
            if not p.is_relative_to(design.resolve()) or not ev.file(p) or not p.stat().st_size:
                return False, sources
            if p in sources:
                continue
            sources.append(p)
            if p.suffix.lower() in {".step", ".stp"}:
                with p.open("rb") as stream:
                    if b"ISO-10303-21;" not in stream.read(4096).upper():
                        return False, sources
                step = True
        return step, sources
    except (ValueError, TypeError, KeyError, OSError, AttributeError, RuntimeError, IndexError) as exc:
        ev.warn(path, str(exc))
        return False, []


def clock(ev, path, poses=False, body_ids=()):
    """Validate a monotonically advancing time prefix without loading the trajectory into RAM."""
    last, count, clean = None, 0, True
    if not ev.file(path):
        return {"last_s": None, "rows": 0, "clean": False}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            records = (json.loads(line) for line in stream) if poses else csv.DictReader(stream)
            for row in records:
                t = number(row.get("time_s"))
                if t is None or (last is None and t != 0) or (last is not None and t <= last):
                    raise ValueError("invalid sample clock")
                if poses:
                    values = row.get("bodies")
                    if not isinstance(values, dict) or set(values) != body_ids:
                        raise ValueError("pose body inventory differs from prepared bodies")
                    for pose in values.values():
                        for field, size in (("position_m", 3), ("rotation_wxyz", 4)):
                            vector = pose[field]
                            if not isinstance(vector, list) or len(vector) != size or any(number(x) is None for x in vector):
                                raise ValueError("invalid pose coordinates")
                else:
                    native = number(row.get("native_time_s"))
                    if native is None or abs(native-t) > 1e-8 or None in row or None in row.values():
                        raise ValueError("incomplete or inconsistent native CSV row")
                count += 1
                last = t
    except (OSError, ValueError, TypeError, AttributeError, KeyError, csv.Error) as exc:
        ev.warn(path, str(exc))
        clean = False
    return {"last_s": last, "rows": count, "clean": clean and count > 0}


def attempt_files(attempt, tid):
    base = attempt / "tests" / tid
    inner = base / tid
    return {"outcome": base.with_name(tid + ".outcome.json"), "summary": base / "summary.json",
            "report": inner / "report.json", "csv": inner / "motion.csv", "poses": inner / "body_poses.jsonl",
            "audit": inner / "geometry-audit.json", "binding": base / "native-model-binding.json"}
