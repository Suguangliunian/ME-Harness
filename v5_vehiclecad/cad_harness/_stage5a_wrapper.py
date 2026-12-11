"""Trusted Thin In-Memory Wrapper executed inside Layer 4 / Stage 5A Sandbox.

Security & Multi-Part Contract (V4 Hardened):
  - Candidate `solution.py` is imported and invoked via `build(params)` in memory.
  - Supports BOTH:
      1. Single-part return: `Shape` -> exported to `{idx:03d}_{label}.step`.
      2. Multi-part persistent-ID return (T3 Coupled ECO): `dict[str, Shape]` -> validates
         persistent non-empty string `part_id` keys and non-None `Shape` values, exports each
         individual part to `{idx:03d}_{label}__part__{safe_pid}.step` (with individual SHA-256),
         AND exports the combined `Compound` assembly to `{idx:03d}_{label}.step`.
  - Candidate code NEVER receives output paths or write handles; ONLY this trusted wrapper
    writes pure `.step` geometry files (and optional V3 readback topology JSON for Layer 4).
  - Never accesses or imports `private/` contracts or reference GT STEP files.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_param_field(params_obj: Any, name: str, aliases: list[str]) -> str | None:
    for cand in [name, *aliases]:
        if hasattr(params_obj, cand):
            return cand
    return None


def _safe_part_token(part_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", part_id.strip())
    return cleaned[:64] or "unnamed_part"


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: _stage5a_wrapper.py <jobs_spec.json>", file=sys.stderr)
        sys.exit(2)

    spec_path = Path(sys.argv[1]).resolve()
    job = json.loads(spec_path.read_text(encoding="utf-8"))
    cand_py = Path(job["candidate_py"]).resolve()
    out_dir = Path(job["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = job.get("variants", [{"label": "nominal", "overrides": {}}])
    compute_v3_topo = bool(job.get("compute_v3_topo", False))

    t_load = time.perf_counter()
    mod_spec = importlib.util.spec_from_file_location("candidate_solution", str(cand_py))
    if mod_spec is None or mod_spec.loader is None:
        raise RuntimeError(f"Unable to load candidate script: {cand_py}")
    cand_mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = cand_mod
    mod_spec.loader.exec_module(cand_mod)

    meta: dict[str, Any] = {
        "has_params": hasattr(cand_mod, "Params") and dataclasses.is_dataclass(cand_mod.Params),
        "has_build": hasattr(cand_mod, "build"),
        "scalar_defaults": {},
        "load_s": round(time.perf_counter() - t_load, 3),
    }

    if not meta["has_params"] or not meta["has_build"]:
        raise RuntimeError("Candidate must define `@dataclass class Params` and `def build(params) -> Shape | dict[str, Shape]`")

    base_params = cand_mod.Params()
    for f in dataclasses.fields(base_params):
        v = getattr(base_params, f.name)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            meta["scalar_defaults"][f.name] = float(v)

    from build123d import Compound, export_step, import_step

    eval_mod = None
    if compute_v3_topo:
        from cad_harness.legacy_adapter import load_eval_adjustable_module

        eval_mod = load_eval_adjustable_module()

    variant_results: list[dict[str, Any]] = []
    for idx, var in enumerate(variants):
        label = str(var.get("label", f"var_{idx}"))
        overrides: dict[str, float] = dict(var.get("overrides", {}))
        aliases_map: dict[str, list[str]] = dict(var.get("aliases", {}))
        param_name = var.get("param_name")
        delta_val = var.get("delta")
        is_joint = bool(var.get("is_joint", False))

        t0 = time.perf_counter()
        step_file = out_dir / f"{idx:03d}_{label}.step"
        try:
            kw: dict[str, float] = {}
            matched_fields: dict[str, str] = {}
            for k, delta in overrides.items():
                field_name = _resolve_param_field(base_params, k, aliases_map.get(k, []))
                if field_name is None:
                    raise KeyError(f"Params missing required field `{k}` (aliases={aliases_map.get(k, [])})")
                base_val = getattr(base_params, field_name)
                if not isinstance(base_val, (int, float)) or isinstance(base_val, bool):
                    raise TypeError(f"Params.{field_name} is not numeric ({type(base_val).__name__})")
                kw[field_name] = float(base_val) + float(delta)
                matched_fields[k] = field_name

            p_inst = dataclasses.replace(base_params, **kw) if kw else base_params
            built = cand_mod.build(p_inst)
            if built is None:
                raise RuntimeError("build(params) returned None")

            part_steps: dict[str, dict[str, Any]] = {}
            if isinstance(built, dict):
                if not built:
                    raise RuntimeError("build(params) returned an empty dict")
                sub_shapes = []
                seen_tokens: set[str] = set()
                for raw_pid, sub_sh in built.items():
                    if not isinstance(raw_pid, str) or not raw_pid.strip():
                        raise TypeError(f"Multi-part dict key must be a non-empty string part_id, got {raw_pid!r}")
                    if sub_sh is None or not hasattr(sub_sh, "faces"):
                        raise TypeError(f"Multi-part entry `{raw_pid}` is not a valid build123d Shape")
                    pid = raw_pid.strip()
                    tok = _safe_part_token(pid)
                    if tok in seen_tokens:
                        tok = f"{tok}_{len(seen_tokens)}"
                    seen_tokens.add(tok)
                    p_step = out_dir / f"{idx:03d}_{label}__part__{tok}.step"
                    export_step(sub_sh, str(p_step))
                    if not p_step.exists() or p_step.stat().st_size == 0:
                        raise RuntimeError(f"export_step produced empty STEP file for part `{pid}`")
                    part_steps[pid] = {
                        "step_path": str(p_step),
                        "step_sha256": _sha256_file(p_step),
                        "step_bytes": p_step.stat().st_size,
                        "n_faces_pre_export": len(list(sub_sh.faces())),
                    }
                    sub_shapes.append(sub_sh)
                shape = Compound(children=sub_shapes)
            else:
                shape = built

            export_step(shape, str(step_file))
            if not step_file.exists() or step_file.stat().st_size == 0:
                raise RuntimeError("export_step produced empty STEP file")

            dt = round(time.perf_counter() - t0, 3)
            rec: dict[str, Any] = {
                "label": label,
                "param_name": param_name,
                "delta": delta_val,
                "is_joint": is_joint,
                "matched_fields": matched_fields,
                "ok": True,
                "step_path": str(step_file),
                "step_sha256": _sha256_file(step_file),
                "step_bytes": step_file.stat().st_size,
                "n_faces_pre_export": len(list(shape.faces())),
                "part_steps": part_steps,
                "elapsed_s": dt,
            }
            if compute_v3_topo and label == "nominal" and eval_mod is not None:
                rb = import_step(str(step_file))
                topo, _ = eval_mod._topology_stats(rb, sample_free_edges=False)
                _, _, _, _, mesh = eval_mod._sample_shape_surface(rb, n_points=2000)
                mesh.pop("_sample_face_idx", None)
                bb = rb.bounding_box()
                rec["v3_topology"] = {
                    **topo,
                    "valid_face_ratio": mesh["valid_face_ratio"],
                    "unmeshed_faces": mesh["unmeshed_faces"],
                    "spikes_gt_2mm": mesh["spikes_gt_2mm"],
                    "max_face_overshoot_mm": mesh["max_face_overshoot_mm"],
                    "bbox": [round(x, 2) for x in (bb.min.X, bb.min.Y, bb.min.Z, bb.max.X, bb.max.Y, bb.max.Z)],
                    "part_ids": sorted(part_steps.keys()) if part_steps else [],
                }
            variant_results.append(rec)
        except Exception as exc:
            variant_results.append(
                {
                    "label": label,
                    "param_name": param_name,
                    "delta": delta_val,
                    "is_joint": is_joint,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "part_steps": {},
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }
            )

    manifest = {
        "schema_version": "1.1-stage5a-raw",
        "meta": meta,
        "variants": variant_results,
    }
    (out_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
