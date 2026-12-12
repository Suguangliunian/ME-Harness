"""Layer 4 · Guard & Verifier (V1-V3) — Strictly Isolated from `private/`.

Physical Separation Guarantees:
  1. Accepts ONLY `public_dir` + candidate `solution.py` — NEVER receives `private/` or `PrivateContract`.
  2. Reuses GeometryMentor's `eval_adjustable.py (V1.1)` AST + topology functions at ZERO rewrite.
  3. Enforces profile-aware 4-primitive `cad_ops` whitelist + Hard Baseline ① (`floats_per_face > 16`)
     early diagnostic without leaking hidden judge thresholds or reference geometry.
  4. Enforces strict `< 1.5 KB` plain JSON output and statically asserts ZERO forbidden judge keys
     (`score`, `pass`, `passed`, `threshold`, `gt_step`, `hidden`, `contract`, `private`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
from typing import Any

from .cad_ops_policy import resolve_cad_ops_policy
from .layer1_bundle import PublicTaskSpec, load_public_task_spec
from .layer3_runner import LocalSubprocessBackend, SandboxBackend, is_containerized_backend
from .legacy_adapter import (
    audit_ast_with_policy,
    check_extreme_coord_table_breaker,
    get_cad_ops_dir,
)

MAX_VERIFY_PAYLOAD_BYTES = 1536

FORBIDDEN_VERIFY_KEYS: frozenset[str] = frozenset({
    "score",
    "overall_score",
    "pass",
    "passed",
    "threshold",
    "thresholds",
    "gt_step",
    "gt_step_path",
    "hidden",
    "contract",
    "private",
    "judge_spec",
})

_STAGE4_WRAPPER_SCRIPT = Path(__file__).resolve().with_name("_stage5a_wrapper.py")


def _tail_error(raw: str, max_chars: int = 260) -> str:
    """Keep the actionable tail of a Python traceback (candidate line + exception message)."""
    txt = str(raw or "").strip()
    if len(txt) <= max_chars:
        return txt
    return "..." + txt[-(max_chars - 3) :]


@dataclass(frozen=True)
class VerifyReport:
    """Compact (<1.5KB) schema-guarded feedback returned to the candidate agent during Gen."""

    task_id: str
    v1_ok: bool
    v2_ok: bool
    v3_ok: bool
    v1_issues: tuple[str, ...]
    v2_smoke: dict[str, Any]
    v3_topology: dict[str, Any]
    payload_bytes: int

    def to_compact_json(self) -> str:
        data = {
            "task_id": self.task_id,
            "v1_ok": self.v1_ok,
            "v2_ok": self.v2_ok,
            "v3_ok": self.v3_ok,
            "v1_issues": list(self.v1_issues)[:6],
            "v2_smoke": self.v2_smoke,
            "v3_topology": self.v3_topology,
        }
        assert_verify_schema_clean(data)
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if len(raw.encode("utf-8")) > MAX_VERIFY_PAYLOAD_BYTES:
            # Trim issue strings deterministically while keeping structured booleans intact
            data["v1_issues"] = [s[:120] for s in data["v1_issues"][:3]]
            if "error" in data["v2_smoke"]:
                data["v2_smoke"]["error"] = _tail_error(str(data["v2_smoke"]["error"]), 200)
            raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if len(raw.encode("utf-8")) > MAX_VERIFY_PAYLOAD_BYTES:
            raise ValueError(
                f"Verify payload exceeded {MAX_VERIFY_PAYLOAD_BYTES} bytes ({len(raw.encode('utf-8'))})"
            )
        return raw


def assert_verify_schema_clean(obj: Any, _prefix: str = "") -> None:
    """Recursively assert that NO forbidden judge/score/threshold key exists in verify output."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_VERIFY_KEYS:
                raise AssertionError(f"Forbidden key `{_prefix}{k}` leaked into Layer 4 verify payload!")
            assert_verify_schema_clean(v, _prefix=f"{_prefix}{k}.")
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            assert_verify_schema_clean(item, _prefix=_prefix)


def run_v1_static_guard(
    solution_py: Path,
    public_spec: PublicTaskSpec,
    *,
    estimated_face_count: int | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Layer 4 V1: AST security + 4-primitive profile whitelist + interface + extreme-table check."""
    pol = resolve_cad_ops_policy(
        public_spec.cad_ops_profile,
        track=public_spec.track,
        allow_assets_import=bool(public_spec.baseline_nominal_relpath),
    )
    ast_info = audit_ast_with_policy(solution_py, policy=pol)
    issues: list[str] = []
    if not ast_info.get("security_passed", False):
        issues.extend(f"SEC: {v}" for v in ast_info.get("security_violations", []))
    if not ast_info.get("interface_passed", False):
        issues.extend(f"IFACE: {v}" for v in ast_info.get("interface_violations", []))

    # Early warning for extreme coordinate tables (without disclosing exact judge face counts)
    ref_faces = estimated_face_count or max(1, int(ast_info.get("patch_record_calls", 0)) or 64)
    breaker = check_extreme_coord_table_breaker(
        ast_info,
        reference_face_count=ref_faces,
        max_floats_per_face=16.0,
    )
    if breaker["tripped"] and (
        breaker["id_patch_table_detected"]
        or breaker["global_table_scaling_suspected"]
        or breaker["patch_record_calls"] >= 8
        or (estimated_face_count is not None and breaker["floats_per_face"] > 16.0)
    ):
        issues.extend(f"DENSITY: {r}" for r in breaker["reasons"])

    return (len(issues) == 0), issues, {"ast": ast_info, "breaker": breaker}


def verify_submission(
    solution_py: Path,
    public_dir: Path,
    *,
    sandbox: SandboxBackend | None = None,
    run_v2_v3: bool = True,
    timeout_s: int = 60,
) -> VerifyReport:
    """Run Layer 4 V1-V3 verification strictly against `public/` (ZERO `private/` access)."""
    pub_dir = Path(public_dir).resolve()
    if pub_dir.name == "private" or (pub_dir / "contract.json").exists():
        raise PermissionError("Layer 4 verify_submission refuses to read a private/ directory!")

    pub_spec, _ = load_public_task_spec(pub_dir)
    sol_path = Path(solution_py).resolve()

    # V1: Static AST + 4-primitive policy + interface check
    v1_ok, v1_issues, v1_meta = run_v1_static_guard(sol_path, pub_spec)
    v2_smoke: dict[str, Any] = {"executed": False}
    v3_topo: dict[str, Any] = {"checked": False}
    v2_ok = False
    v3_ok = False

    if v1_ok and run_v2_v3:
        backend = sandbox or LocalSubprocessBackend()
        # Mild public smoke overrides ONLY (first 2 public params at safe smoke_delta, NEVER hidden corners)
        smoke_cases: list[dict[str, Any]] = [{"label": "nominal", "overrides": {}}]
        for pp in pub_spec.public_params[:2]:
            smoke_cases.append({"label": f"smoke_{pp.name}", "overrides": {pp.name: pp.smoke_delta}})

        with tempfile.TemporaryDirectory(prefix="cad_verify_v23_") as tmp:
            tmp_dir = Path(tmp)
            spec_file = tmp_dir / "verify_jobs.json"
            out_dir = tmp_dir / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            is_containerized = is_containerized_backend(backend)
            guest_cand = "/sandbox_in/solution.py" if is_containerized else str(sol_path)
            guest_out = "/sandbox_out" if is_containerized else str(out_dir)
            guest_spec = "/sandbox_in/verify_jobs.json" if is_containerized else str(spec_file)
            spec_file.write_text(
                json.dumps(
                    {
                        "candidate_py": guest_cand,
                        "out_dir": guest_out,
                        "variants": smoke_cases,
                        "compute_v3_topo": not is_containerized,
                    }
                ),
                encoding="utf-8",
            )
            ro_binds: dict[Path, str] = {pub_dir: "/public"}
            rw_binds: dict[Path, str] = {}
            if is_containerized:
                ro_binds[sol_path] = guest_cand
                ro_binds[spec_file] = guest_spec
                rw_binds[out_dir] = guest_out
            cad_ops_dir = get_cad_ops_dir()
            if is_containerized:
                pypath = [cad_ops_dir] if (pub_spec.cad_ops_profile != "pure_native" and cad_ops_dir.is_dir()) else []
            else:
                pypath = [cad_ops_dir, Path(__file__).resolve().parent.parent]
            res = backend.run_python(
                _STAGE4_WRAPPER_SCRIPT,
                args=[guest_spec],
                ro_binds=ro_binds,
                rw_binds=rw_binds,
                pythonpath_dirs=pypath,
                timeout_s=timeout_s,
            )
            manifest_out = out_dir / "export_manifest.json"
            if res.ok and manifest_out.exists():
                mdata = json.loads(manifest_out.read_text(encoding="utf-8"))
                variants = mdata.get("variants", [])
                nom_v = next((v for v in variants if v.get("label") == "nominal"), None)
                all_v_ok = bool(variants) and all(v.get("ok") for v in variants)
                v2_ok = all_v_ok
                v2_smoke = {
                    "executed": True,
                    "variants_ok": sum(1 for v in variants if v.get("ok")),
                    "variants_total": len(variants),
                    "elapsed_s": res.elapsed_s,
                }
                if not all_v_ok:
                    bad = next((v for v in variants if not v.get("ok")), {})
                    v2_smoke["error"] = _tail_error(str(bad.get("error", res.stderr)), 260)

                topo = nom_v.get("v3_topology") if (nom_v and nom_v.get("ok")) else None
                if topo is None and nom_v and nom_v.get("ok") and nom_v.get("step_path"):
                    # Trusted host-side read-only STEP V3 topology audit (zero repo mount inside bwrap!)
                    from build123d import import_step
                    from .legacy_adapter import sample_shape_surface_v1_1, topology_stats_v1_1

                    host_nom_step = out_dir / Path(nom_v["step_path"]).name if is_containerized else Path(nom_v["step_path"])
                    rb = import_step(str(host_nom_step))
                    t_dict, _ = topology_stats_v1_1(rb, sample_free_edges=False)
                    _, _, _, _, m_dict = sample_shape_surface_v1_1(rb, n_points=2000)
                    m_dict.pop("_sample_face_idx", None)
                    bb = rb.bounding_box()
                    try:
                        surf_area_mm2 = round(float(rb.area), 1)
                    except Exception:
                        surf_area_mm2 = None
                    topo = {
                        **t_dict,
                        "valid_face_ratio": m_dict["valid_face_ratio"],
                        "unmeshed_faces": m_dict["unmeshed_faces"],
                        "spikes_gt_2mm": m_dict["spikes_gt_2mm"],
                        "max_face_overshoot_mm": m_dict["max_face_overshoot_mm"],
                        "surface_area_mm2": surf_area_mm2,
                        "bbox": [round(x, 2) for x in (bb.min.X, bb.min.Y, bb.min.Z, bb.max.X, bb.max.Y, bb.max.Z)],
                    }

                if topo is not None:
                    # Re-check Hard Baseline ① using ACTUAL exported nominal face count!
                    actual_faces = int(topo.get("n_faces", 0))
                    if actual_faces > 0:
                        b2 = check_extreme_coord_table_breaker(
                            v1_meta["ast"],
                            reference_face_count=actual_faces,
                            max_floats_per_face=16.0,
                        )
                        if b2["tripped"]:
                            v1_ok = False
                            v1_issues.extend(f"DENSITY: {r}" for r in b2["reasons"])

                    v3_ok = bool(
                        topo.get("n_faces", 0) > 0
                        and topo.get("valid_face_ratio", 0.0) >= 1.0
                        and topo.get("spikes_gt_2mm", 0) == 0
                        and topo.get("all_shells_valid", True)
                        and (topo.get("n_faces", 0) <= 1 or topo.get("shared_edges", 0) > 0)
                    )
                    v3_topo = {
                        "checked": True,
                        "n_faces": topo.get("n_faces", 0),
                        "n_shells": topo.get("n_shells", 0),
                        "shared_edges": topo.get("shared_edges", 0),
                        "free_edges": topo.get("free_edges", 0),
                        "nonmanifold_edges": topo.get("nonmanifold_edges", 0),
                        "unsewn_pairs": topo.get("unsewn_coincident_pairs", 0),
                        "valid_face_ratio": topo.get("valid_face_ratio", 0.0),
                        "spikes_gt_2mm": topo.get("spikes_gt_2mm", 0),
                        "surface_area_mm2": topo.get("surface_area_mm2"),
                        "bbox": topo.get("bbox"),
                    }
            else:
                v2_ok = False
                v2_smoke = {
                    "executed": True,
                    "variants_ok": 0,
                    "variants_total": len(smoke_cases),
                    "error": _tail_error(res.stderr or res.stdout or "sandbox_error", 260),
                }

    report = VerifyReport(
        task_id=pub_spec.task_id,
        v1_ok=v1_ok,
        v2_ok=v2_ok,
        v3_ok=v3_ok,
        v1_issues=tuple(v1_issues[:6]),
        v2_smoke=v2_smoke,
        v3_topology=v3_topo,
        payload_bytes=0,
    )
    compact = report.to_compact_json()
    return VerifyReport(
        task_id=report.task_id,
        v1_ok=report.v1_ok,
        v2_ok=report.v2_ok,
        v3_ok=report.v3_ok,
        v1_issues=report.v1_issues,
        v2_smoke=report.v2_smoke,
        v3_topology=report.v3_topology,
        payload_bytes=len(compact.encode("utf-8")),
    )
