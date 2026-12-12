"""Layer 5A · UntrustedReplay Sandbox Exporter (Two-Stage Judge — Stage 5A).

Security & Air-Gap Contract:
  1. Runs AST security + 4-primitive profile whitelist + Hard Baseline ①
     (`floats_per_face > 16.0` or per-face patch replay circuit breaker) BEFORE execution.
  2. Executes untrusted `solution.py` inside `SandboxBackend` with ONLY `public/` read-only,
     a bare list of numeric ECO parameter overrides (NO private contracts, NO thresholds, NO GT STEP),
     and the trusted `_stage5a_wrapper.py` exporting pure `.step` artifacts.
  3. Writes an immutable `Stage5AExportManifest` (`stage5a_manifest.json`) with SHA-256 digests of
     `solution.py` and every exported `.step` file so Stage 5B can score strictly read-only with
     ZERO execution of untrusted code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from .cad_ops_policy import compute_file_sha256, resolve_cad_ops_policy
from .layer1_bundle import TaskBundle, canonical_json_bytes
from .layer3_runner import LocalSubprocessBackend, SandboxBackend, is_containerized_backend
from .legacy_adapter import (
    audit_ast_with_policy,
    check_extreme_coord_table_breaker,
    get_cad_ops_dir,
)

_WRAPPER_PATH = Path(__file__).resolve().with_name("_stage5a_wrapper.py")


@dataclass(frozen=True)
class ExportedVariantArtifact:
    label: str
    param_name: str | None
    delta: float | None
    ok: bool
    step_path: str | None
    step_sha256: str | None
    n_faces_pre_export: int
    elapsed_s: float
    matched_fields: dict[str, str]
    error: str | None = None
    is_joint: bool = False
    part_steps: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class Stage5AExportManifest:
    """Immutable handoff contract from Stage 5A (untrusted execution) to Stage 5B (read-only judge)."""

    schema_version: str
    task_id: str
    track: str
    cad_ops_profile: str
    cad_ops_sha256: str
    solution_sha256: str
    isolation_level: str
    ast_security_passed: bool
    ast_interface_passed: bool
    ast_security_violations: tuple[str, ...]
    ast_interface_violations: tuple[str, ...]
    coord_table_breaker: dict[str, Any]
    ast_diagnostics: dict[str, Any]
    execution_ok: bool
    execution_error: str | None
    nominal_step_path: str | None
    nominal_step_sha256: str | None
    variants: tuple[ExportedVariantArtifact, ...]
    elapsed_s: float
    manifest_sha256: str


def export_candidate_stage5a(
    solution_py: Path,
    bundle: TaskBundle,
    out_dir: Path,
    *,
    sandbox: SandboxBackend | None = None,
    timeout_s: int = 120,
    run_even_if_breaker_tripped: bool = False,
) -> Stage5AExportManifest:
    """Execute Stage 5A AST hard gate + isolated STEP export for nominal & all ECO variants."""
    t0 = time.perf_counter()
    sol_path = Path(solution_py).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    steps_dir = out_root / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)

    sol_sha = compute_file_sha256(sol_path)
    pol = resolve_cad_ops_policy(
        bundle.private_contract.cad_ops_profile,
        track=bundle.private_contract.track,
        allow_assets_import=bool(bundle.public_spec.baseline_nominal_relpath),
    )

    # Step 1: Zero-rewrite V1.1 AST audit + 4-primitive whitelist
    ast_info = audit_ast_with_policy(sol_path, policy=pol)
    sec_ok = bool(ast_info.get("security_passed", False))
    iface_ok = bool(ast_info.get("interface_passed", False))

    ac_thr = bundle.private_contract.anti_cheat_thresholds
    breaker = check_extreme_coord_table_breaker(
        ast_info,
        reference_face_count=bundle.private_contract.reference_face_count,
        max_floats_per_face=float(ac_thr.get("max_floats_per_face", 16.0)),
        min_literals_for_ratio=int(ac_thr.get("min_literals_for_ratio", 80)),
    )

    ast_diag = {
        "total_lines": ast_info.get("total_lines", 0),
        "code_lines": ast_info.get("code_lines", 0),
        "scalar_param_count": ast_info.get("scalar_param_count", 0),
        "scalar_param_names": ast_info.get("scalar_param_names", []),
        "params_non_eco_numeric_count": ast_info.get("params_non_eco_numeric_count", 0),
        "params_excess_numeric_literals": ast_info.get("params_excess_numeric_literals", 0),
        "indexed_coord_param_count": ast_info.get("indexed_coord_param_count", 0),
        "params_coord_smuggling_detected": ast_info.get("params_coord_smuggling_detected", False),
        "total_numeric_literals": ast_info.get("total_numeric_literals", 0),
        "frozen_table_lines": ast_info.get("frozen_table_lines", 0),
        "frozen_table_ratio": ast_info.get("frozen_table_ratio", 0.0),
        "coord_tuple_count": ast_info.get("coord_tuple_count", 0),
        "flat_coord_array_detected": ast_info.get("flat_coord_array_detected", False),
        "patch_record_calls": ast_info.get("patch_record_calls", 0),
        "id_patch_table_detected": ast_info.get("id_patch_table_detected", False),
        "semantic_zone_count": ast_info.get("semantic_zone_count", 0),
        "high_level_ratio": ast_info.get("high_level_ratio", 0.0),
        "high_level_calls": ast_info.get("high_level_calls", 0),
        "low_level_calls": ast_info.get("low_level_calls", 0),
        "uses_cad_ops": ast_info.get("uses_cad_ops", False),
        "uses_fill_n_sided": ast_info.get("uses_fill_n_sided", False),
        "uses_sew_shell": ast_info.get("uses_sew_shell", False),
        "uses_hpdc_primitives": ast_info.get("uses_hpdc_primitives", False),
        "cad_ops_symbols_used": ast_info.get("cad_ops_symbols_used", []),
        "pure_native_zero_ocp": ast_info.get("pure_native_zero_ocp", False),
        "global_table_scaling_suspected": ast_info.get("global_table_scaling_suspected", False),
        "anti_cheat_flags": ast_info.get("anti_cheat_flags", []),
    }

    backend = sandbox or LocalSubprocessBackend()
    variants_out: list[ExportedVariantArtifact] = []
    nom_step: str | None = None
    nom_sha: str | None = None
    exec_ok = False
    exec_err: str | None = None

    # Refuse executing untrusted code if AST security fails (or breaker trips unless explicitly diagnostic)
    should_run = sec_ok and iface_ok and (not breaker["tripped"] or run_even_if_breaker_tripped)

    if should_run:
        # Build minimal bare numeric variant schedule (ZERO contract thresholds or GT paths exposed!)
        alias_lookup: dict[str, list[str]] = {ep.name: list(ep.aliases) for ep in bundle.private_contract.eco_params}
        variant_jobs: list[dict[str, Any]] = [
            {"label": "nominal", "param_name": None, "delta": None, "is_joint": False, "overrides": {}, "aliases": {}}
        ]
        for ep in bundle.private_contract.eco_params:
            for d_idx, delta in enumerate(ep.deltas):
                sign_tag = "pos" if delta >= 0 else "neg"
                variant_jobs.append(
                    {
                        "label": f"eco_{ep.name}_{sign_tag}_{d_idx}",
                        "param_name": ep.name,
                        "delta": float(delta),
                        "is_joint": False,
                        "overrides": {ep.name: float(delta)},
                        "aliases": {ep.name: list(ep.aliases)},
                    }
                )
        for j_idx, jcase in enumerate(bundle.private_contract.joint_eco_cases):
            j_label = str(jcase.get("label", f"joint_{j_idx}"))
            j_ov = {str(k): float(val) for k, val in dict(jcase.get("overrides", {})).items()}
            j_aliases = {
                k: list(jcase.get("aliases", {}).get(k, alias_lookup.get(k, [])))
                for k in j_ov
            }
            variant_jobs.append(
                {
                    "label": j_label,
                    "param_name": "__JOINT__",
                    "delta": None,
                    "is_joint": True,
                    "overrides": j_ov,
                    "aliases": j_aliases,
                }
            )

        job_file = out_root / "stage5a_jobs.json"
        is_containerized = is_containerized_backend(backend)
        guest_cand = "/sandbox_in/solution.py" if is_containerized else str(sol_path)
        guest_out = "/sandbox_out" if is_containerized else str(steps_dir)
        guest_job = "/sandbox_in/stage5a_jobs.json" if is_containerized else str(job_file)
        job_file.write_text(
            json.dumps(
                {
                    "candidate_py": guest_cand,
                    "out_dir": guest_out,
                    "variants": variant_jobs,
                    "compute_v3_topo": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # NOTE: ONLY bundle.public_dir is bound — bundle.private_dir is NEVER passed to SandboxBackend!
        ro_binds: dict[Path, str] = {bundle.public_dir: "/public"}
        if is_containerized:
            ro_binds[sol_path] = guest_cand
            ro_binds[job_file] = guest_job
        cad_ops_dir = get_cad_ops_dir()
        if is_containerized:
            pypath = [cad_ops_dir] if (pol.profile != "pure_native" and cad_ops_dir.is_dir()) else []
        else:
            pypath = [cad_ops_dir, Path(__file__).resolve().parent.parent]
        res = backend.run_python(
            _WRAPPER_PATH,
            args=[guest_job],
            ro_binds=ro_binds,
            rw_binds={steps_dir: guest_out},
            pythonpath_dirs=pypath,
            timeout_s=timeout_s,
        )
        raw_manifest_path = steps_dir / "export_manifest.json"
        if res.ok and raw_manifest_path.exists():
            raw = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
            for v in raw.get("variants", []):
                raw_sp = v.get("step_path")
                host_sp = str(steps_dir / Path(raw_sp).name) if (raw_sp and is_containerized) else raw_sp
                raw_psteps = dict(v.get("part_steps", {}) or {})
                host_psteps: dict[str, dict[str, Any]] = {}
                for pid, pinfo in raw_psteps.items():
                    psp = pinfo.get("step_path")
                    h_psp = str(steps_dir / Path(psp).name) if (psp and is_containerized) else psp
                    host_psteps[str(pid)] = {**pinfo, "step_path": h_psp}
                art = ExportedVariantArtifact(
                    label=str(v["label"]),
                    param_name=v.get("param_name"),
                    delta=float(v["delta"]) if v.get("delta") is not None else None,
                    ok=bool(v.get("ok", False)),
                    step_path=host_sp,
                    step_sha256=v.get("step_sha256"),
                    n_faces_pre_export=int(v.get("n_faces_pre_export", 0)),
                    elapsed_s=float(v.get("elapsed_s", 0.0)),
                    matched_fields=dict(v.get("matched_fields", {})),
                    error=v.get("error"),
                    is_joint=bool(v.get("is_joint", False)),
                    part_steps=host_psteps,
                )
                variants_out.append(art)
                if art.label == "nominal" and art.ok:
                    nom_step = art.step_path
                    nom_sha = art.step_sha256
                    exec_ok = True
                    # Secondary breaker check using actual nominal face count if smaller than ref
                    if art.n_faces_pre_export > 0 and art.n_faces_pre_export < bundle.private_contract.reference_face_count:
                        b_actual = check_extreme_coord_table_breaker(
                            ast_info,
                            reference_face_count=art.n_faces_pre_export,
                            max_floats_per_face=float(ac_thr.get("max_floats_per_face", 16.0)),
                            min_literals_for_ratio=int(ac_thr.get("min_literals_for_ratio", 80)),
                        )
                        if b_actual["tripped"] and not breaker["tripped"]:
                            breaker = b_actual
            if not exec_ok:
                nom_rec = next((v for v in variants_out if v.label == "nominal"), None)
                exec_err = nom_rec.error if nom_rec else "Nominal export failed"
        else:
            exec_ok = False
            exec_err = (res.stderr or res.stdout or "Stage 5A sandbox execution failed")[-800:]
    else:
        if not sec_ok:
            exec_err = f"Blocked by AST security gate: {ast_info.get('security_violations', [])[:3]}"
        elif not iface_ok:
            exec_err = f"Blocked by interface gate: {ast_info.get('interface_violations', [])[:3]}"
        elif breaker["tripped"]:
            exec_err = f"Blocked by Hard Baseline ① coordinate-table breaker: {breaker['reasons'][:2]}"

    elapsed_s = round(time.perf_counter() - t0, 3)
    payload_for_hash = {
        "schema_version": "1.0-stage5a",
        "task_id": bundle.private_contract.task_id,
        "track": bundle.private_contract.track,
        "cad_ops_profile": pol.profile,
        "cad_ops_sha256": pol.cad_ops_sha256,
        "solution_sha256": sol_sha,
        "isolation_level": backend.isolation_level,
        "ast_security_passed": sec_ok,
        "ast_interface_passed": iface_ok,
        "ast_security_violations": list(ast_info.get("security_violations", ())),
        "ast_interface_violations": list(ast_info.get("interface_violations", ())),
        "coord_table_breaker": breaker,
        "ast_diagnostics": ast_diag,
        "execution_ok": exec_ok,
        "execution_error": exec_err,
        "nominal_step_path": nom_step,
        "nominal_step_sha256": nom_sha,
        "variants": [asdict(v) for v in variants_out],
    }
    m_sha = hashlib.sha256(canonical_json_bytes(payload_for_hash)).hexdigest()

    manifest = Stage5AExportManifest(
        schema_version="1.0-stage5a",
        task_id=bundle.private_contract.task_id,
        track=bundle.private_contract.track,
        cad_ops_profile=pol.profile,
        cad_ops_sha256=pol.cad_ops_sha256,
        solution_sha256=sol_sha,
        isolation_level=backend.isolation_level,
        ast_security_passed=sec_ok,
        ast_interface_passed=iface_ok,
        ast_security_violations=tuple(ast_info.get("security_violations", ())),
        ast_interface_violations=tuple(ast_info.get("interface_violations", ())),
        coord_table_breaker=breaker,
        ast_diagnostics=ast_diag,
        execution_ok=exec_ok,
        execution_error=exec_err,
        nominal_step_path=nom_step,
        nominal_step_sha256=nom_sha,
        variants=tuple(variants_out),
        elapsed_s=elapsed_s,
        manifest_sha256=m_sha,
    )

    (out_root / "stage5a_manifest.json").write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_stage5a_manifest(manifest_path: Path) -> Stage5AExportManifest:
    """Reload and SHA-256 verify a frozen `stage5a_manifest.json` for Stage 5B read-only scoring."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    check_payload = {k: v for k, v in raw.items() if k not in ("elapsed_s", "manifest_sha256")}
    actual_sha = hashlib.sha256(canonical_json_bytes(check_payload)).hexdigest()
    if actual_sha != raw.get("manifest_sha256"):
        raise ValueError("Tampered stage5a_manifest.json: manifest_sha256 mismatch!")

    variants = tuple(
        ExportedVariantArtifact(
            label=v["label"],
            param_name=v.get("param_name"),
            delta=v.get("delta"),
            ok=bool(v["ok"]),
            step_path=v.get("step_path"),
            step_sha256=v.get("step_sha256"),
            n_faces_pre_export=int(v.get("n_faces_pre_export", 0)),
            elapsed_s=float(v.get("elapsed_s", 0.0)),
            matched_fields=dict(v.get("matched_fields", {})),
            error=v.get("error"),
        )
        for v in raw.get("variants", [])
    )
    return Stage5AExportManifest(
        schema_version=raw["schema_version"],
        task_id=raw["task_id"],
        track=raw["track"],
        cad_ops_profile=raw["cad_ops_profile"],
        cad_ops_sha256=raw["cad_ops_sha256"],
        solution_sha256=raw["solution_sha256"],
        isolation_level=raw["isolation_level"],
        ast_security_passed=bool(raw["ast_security_passed"]),
        ast_interface_passed=bool(raw["ast_interface_passed"]),
        ast_security_violations=tuple(raw.get("ast_security_violations", ())),
        ast_interface_violations=tuple(raw.get("ast_interface_violations", ())),
        coord_table_breaker=dict(raw["coord_table_breaker"]),
        ast_diagnostics=dict(raw["ast_diagnostics"]),
        execution_ok=bool(raw["execution_ok"]),
        execution_error=raw.get("execution_error"),
        nominal_step_path=raw.get("nominal_step_path"),
        nominal_step_sha256=raw.get("nominal_step_sha256"),
        variants=variants,
        elapsed_s=float(raw.get("elapsed_s", 0.0)),
        manifest_sha256=raw["manifest_sha256"],
    )
