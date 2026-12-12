"""Layer 1 · Immutable Task Bundle Schema & Physical Public/Private Isolation.

Directory Contract (100% vehicle-agnostic, zero host absolute paths inside public/):
    <bundle_root>/
      public/                       # ONLY this directory is mounted read-only into Gen sandbox (/public:ro)
        task.md                     # Human/LLM readable engineering brief (zero hidden thresholds or ref answers)
        task_meta.json              # PublicTaskSpec (scenario, track, cad_ops profile, public param ranges, assets)
        assets/                     # Relative-only public inputs (e.g., baseline_nominal.py, neighbor_*.step)
      private/                      # PHYSICALLY NEVER mounted into Gen sandbox or Verify!
        contract.json               # PrivateContract (hidden ECO deltas, GT ref path, anchors, locked zones, thresholds)
        judge_spec.sha256           # SHA-256 digest of canonical private/contract.json
        controls/                   # Optional positive/negative meta-eval control solutions
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .s2_assembly_plugin import S2AssemblySpec, S2InterfacePad, S2NeighborKeepOut
from .s4_fea_plugin import S4FeaSpec


class Scenario(str, Enum):
    S1_SPEC_MODELING = "S1"
    S2_ASSEMBLY_CONFORMAL = "S2"
    S3_PARAMETRIC_ECO = "S3"
    S4_MULTIPHYSICS = "S4"
    S5_DYNAMICS = "S5"


class Track(str, Enum):
    MAIN = "main"
    ADVANCED_HPDC = "advanced_hpdc"
    EXCLUDED_CLASS_A = "excluded_class_a"


class BundleIsolationError(ValueError):
    """Raised when a Task Bundle violates public/private air-gap or provenance invariants."""


@dataclass(frozen=True)
class SymmetryAnchorSpec:
    """Explicit symmetry plane zero-drift & half-space boundary constraint (e.g., Y=0)."""

    plane_axis: str = "Y"  # "X" | "Y" | "Z"
    plane_coord: float = 0.0
    band_mm: float = 2.0
    half_space_side: str = "negative"  # "negative" (coord <= plane_coord + tol) | "positive" | "both"
    max_drift_mm: float = 0.25
    p95_drift_mm: float = 0.15


@dataclass(frozen=True)
class LockedZoneSpec:
    """Explicit stationary datum / protected region zero-displacement anchor."""

    name: str
    bbox: tuple[float, float, float, float, float, float]  # (xmin, ymin, zmin, xmax, ymax, zmax)
    max_p95_disp_mm: float = 0.25
    max_disp_mm: float = 0.60


@dataclass(frozen=True)
class EcoParamContract:
    """Canonical ECO perturbation contract evaluated exclusively in Stage 5A/5B."""

    name: str
    deltas: tuple[float, ...]
    aliases: tuple[str, ...] = ()
    description: str = ""
    unit: str = "mm"
    deformation_mode: str = "local_feature"  # "local_feature" | "thin_flange" | "hole_or_opening"
    expected_active_axis: str = "XYZ"
    expected_delta_sign: int = 1  # +1 or -1
    # Signed local direction verification mode:
    #   "auto" | "axis_vector" | "radial_from_center" | "bbox_span" | "none"
    signed_direction_mode: str = "auto"
    expected_direction_vec: tuple[float, float, float] | None = None
    radial_center: tuple[float, float, float] | None = None
    direction_roi_bbox: tuple[float, float, float, float, float, float] | None = None
    min_signed_agreement_frac: float = 0.60
    min_signed_proj_mm: float = 0.50
    require_opposite_sign_pairs: bool = True
    check_bbox_monotonic: bool = False
    expected_bbox_axis: str | None = None
    expected_bbox_sign: int = 1
    min_p90_disp_mm: float = 0.0
    min_p95_disp_mm: float = 1.0
    invariant_tol_mm: float = 0.25
    invariant_fraction_min: float = 0.20
    active_fraction_min: float = 0.02
    non_affine_residual_min_mm: float = 0.35
    non_affine_residual_min_frac: float = 0.07
    max_global_affine_r2: float = 0.92


@dataclass(frozen=True)
class PublicParamRange:
    """Publicly visible parameter name, engineering meaning, and safe smoke range."""

    name: str
    description: str
    unit: str = "mm"
    public_range: tuple[float, float] = (-5.0, 5.0)
    smoke_delta: float = 1.0


@dataclass(frozen=True)
class PublicTaskSpec:
    """Public metadata serialized to `public/task_meta.json` (mounted read-only in exam sandbox)."""

    schema_version: str
    task_id: str
    title: str
    scenario: str  # Scenario.value ("S1".."S5")
    track: str  # Track.value ("main" | "advanced_hpdc" | "excluded_class_a")
    layer_tier: str  # "Layer_A" | "Layer_B_Sheet" | "Layer_B_HPDC" | "Layer_C"
    cad_ops_profile: str  # "pure_native" | "sheet_metal" | "hpdc"
    allowed_cad_ops_symbols: tuple[str, ...]
    part_family: str
    target_tier: str  # "L1" | "L2" | "L3"
    public_params: tuple[PublicParamRange, ...]
    public_assets: tuple[str, ...] = ()
    baseline_nominal_relpath: str | None = None
    nominal_bounds_hint: tuple[float, float, float, float, float, float] | None = None
    symmetry_plane_hint: str | None = None
    tags: tuple[str, ...] = ()
    public_fea_spec: dict[str, Any] | None = None


@dataclass(frozen=True)
class PrivateContract:
    """Private evaluation contract stored ONLY in `private/contract.json`."""

    schema_version: str
    task_id: str
    part_key: str
    scenario: str
    track: str
    cad_ops_profile: str
    reference_face_count: int
    gt_step_path: str | None = None  # Local or relative ref STEP for S1/S3 fidelity (None for semi-open S2)
    eco_params: tuple[EcoParamContract, ...] = ()
    symmetry_anchors: tuple[SymmetryAnchorSpec, ...] = ()
    locked_zones: tuple[LockedZoneSpec, ...] = ()
    gate1_thresholds: dict[str, float] = field(default_factory=lambda: {
        "cd_max_mm": 1.0,
        "p95_max_mm": 2.5,
        "area_rel_err_max_pct": 3.0,
        "bbox_max_err_mm": 2.0,
        "valid_face_ratio_min": 1.0,
        "unmeshed_faces_max": 0,
        "spikes_gt_2mm_max": 0,
    })
    gate2_thresholds: dict[str, float] = field(default_factory=lambda: {
        "sew_tol_mm": 0.05,
        "shared_edge_ratio_min_factor": 0.70,
        "shells_abs_slack": 2,
        "shells_rel_factor": 1.5,
    })
    anti_cheat_thresholds: dict[str, float] = field(default_factory=lambda: {
        "max_floats_per_face": 16.0,
        "min_literals_for_ratio": 80,
        "hole_roundness_ratio_max": 1.06,
        "hole_radial_rms_max_mm": 0.35,
        "planarity_rms_max_mm": 0.20,
        "dihedral_drift_max_deg": 4.0,
    })
    scoring_weights: dict[str, float] = field(default_factory=lambda: {
        "static_fidelity": 0.35,
        "topology": 0.25,
        "eco_manifold": 0.40,
        "mass_penalty_alpha": 2.0,
        "mass_max_kg": 0.0,
    })
    positive_controls: tuple[str, ...] = ()
    s2_assembly_spec: S2AssemblySpec | None = None
    s4_fea_spec: S4FeaSpec | None = None
    joint_eco_cases: tuple[dict[str, Any], ...] = ()
    variant_s2_specs: dict[str, dict[str, Any]] | None = None
    coupled_multipart_spec: dict[str, Any] | None = None


@dataclass(frozen=True)
class TaskBundle:
    """Loaded immutable Layer 1 Task Bundle."""

    root: Path
    public_dir: Path
    private_dir: Path
    public_spec: PublicTaskSpec
    private_contract: PrivateContract
    task_md: str
    judge_spec_sha256: str


_HOST_ABS_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\](?:Users|AGENT|CAD|Program Files|Windows)|/project_a\d+/|/personal_fast_storage/|/root/)"
)
_PRIVATE_LEAK_RE = re.compile(r"(?:private/contract\.json|judge_spec\.sha256|gt_step_path|controls/)")


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON encoding for SHA-256 provenance."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def compute_contract_sha256(contract_dict: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(contract_dict)).hexdigest()


def write_task_bundle(
    bundle_dir: Path,
    *,
    public_spec: PublicTaskSpec,
    private_contract: PrivateContract,
    task_md: str,
    public_asset_files: dict[str, str | bytes] | None = None,
) -> TaskBundle:
    """Materialize an immutable Layer 1 Task Bundle on disk and verify isolation."""
    root = Path(bundle_dir).resolve()
    pub_dir = root / "public"
    priv_dir = root / "private"
    assets_dir = pub_dir / "assets"
    (priv_dir / "controls").mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    (pub_dir / "task.md").write_text(task_md, encoding="utf-8")
    pub_dict = asdict(public_spec)
    if pub_dict.get("public_fea_spec") is None:
        pub_dict.pop("public_fea_spec", None)
    (pub_dir / "task_meta.json").write_text(
        json.dumps(pub_dict, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if public_asset_files:
        for rel_name, payload in public_asset_files.items():
            rel = Path(rel_name)
            if rel.is_absolute() or ".." in rel.parts:
                raise BundleIsolationError(f"Public asset path must be relative inside assets/: {rel_name!r}")
            dest = assets_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(payload, bytes):
                dest.write_bytes(payload)
            else:
                dest.write_text(payload, encoding="utf-8")

    contract_dict = asdict(private_contract)
    for opt_k in ("s2_assembly_spec", "s4_fea_spec", "variant_s2_specs", "coupled_multipart_spec"):
        if contract_dict.get(opt_k) is None:
            contract_dict.pop(opt_k, None)
    if not contract_dict.get("joint_eco_cases"):
        contract_dict.pop("joint_eco_cases", None)
    sha = compute_contract_sha256(contract_dict)
    (priv_dir / "contract.json").write_text(
        json.dumps(contract_dict, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (priv_dir / "judge_spec.sha256").write_text(sha + "\n", encoding="utf-8")

    verify_bundle_isolation(root)
    return load_task_bundle(root)


def verify_bundle_isolation(bundle_dir: Path) -> list[str]:
    """Validate strict Layer 1 air-gap, relative-path purity, and SHA-256 integrity.

    Raises `BundleIsolationError` on any violation; returns an empty list when clean.
    """
    root = Path(bundle_dir).resolve()
    pub_dir = root / "public"
    priv_dir = root / "private"
    errors: list[str] = []

    for req in (
        pub_dir / "task.md",
        pub_dir / "task_meta.json",
        priv_dir / "contract.json",
        priv_dir / "judge_spec.sha256",
    ):
        if not req.exists():
            errors.append(f"Missing required bundle file: {req.relative_to(root)}")
    if errors:
        raise BundleIsolationError("; ".join(errors))

    # 1. Verify private contract SHA-256 immutability
    contract_dict = json.loads((priv_dir / "contract.json").read_text(encoding="utf-8"))
    expected_sha = (priv_dir / "judge_spec.sha256").read_text(encoding="utf-8").strip()
    actual_sha = compute_contract_sha256(contract_dict)
    if expected_sha != actual_sha:
        errors.append(f"judge_spec.sha256 mismatch: expected={expected_sha[:12]} actual={actual_sha[:12]}")

    # 2. Verify public/ has ZERO host absolute paths, ZERO private/ leaks, ZERO hidden references
    for pub_file in pub_dir.rglob("*"):
        if not pub_file.is_file():
            continue
        if pub_file.suffix.lower() in (".json", ".md", ".py", ".txt", ".yaml", ".yml"):
            text = pub_file.read_text(encoding="utf-8", errors="ignore")
            m_abs = _HOST_ABS_PATH_RE.search(text)
            if m_abs:
                errors.append(
                    f"Host absolute path leaked in {pub_file.relative_to(root)}: {m_abs.group(0)!r}"
                )
            m_priv = _PRIVATE_LEAK_RE.search(text)
            if m_priv:
                errors.append(
                    f"Private contract token leaked in {pub_file.relative_to(root)}: {m_priv.group(0)!r}"
                )

    # 3. Verify public_assets & baseline_nominal_relpath stay inside public/
    pub_meta = json.loads((pub_dir / "task_meta.json").read_text(encoding="utf-8"))
    for rel_str in pub_meta.get("public_assets", []):
        p = Path(rel_str)
        if p.is_absolute() or ".." in p.parts:
            errors.append(f"Illegal non-relative public_asset entry: {rel_str!r}")
        elif not (pub_dir / "assets" / p).exists():
            errors.append(f"Declared public asset missing: public/assets/{rel_str}")

    bn = pub_meta.get("baseline_nominal_relpath")
    if bn is not None:
        p = Path(bn)
        if p.is_absolute() or ".." in p.parts:
            errors.append(f"Illegal baseline_nominal_relpath: {bn!r}")
        elif not (pub_dir / p).exists():
            errors.append(f"Declared baseline_nominal_relpath missing: public/{bn}")

    if errors:
        raise BundleIsolationError("; ".join(errors))
    return []


def load_public_task_spec(public_dir: Path) -> tuple[PublicTaskSpec, str]:
    """Load ONLY `public/` (safe for Layer 2 & Layer 4 without touching `private/`)."""
    pub_dir = Path(public_dir).resolve()
    raw = json.loads((pub_dir / "task_meta.json").read_text(encoding="utf-8"))
    pub_params = tuple(
        PublicParamRange(
            name=p["name"],
            description=p.get("description", ""),
            unit=p.get("unit", "mm"),
            public_range=(float(p["public_range"][0]), float(p["public_range"][1])),
            smoke_delta=float(p.get("smoke_delta", 1.0)),
        )
        for p in raw.get("public_params", [])
    )
    bounds = raw.get("nominal_bounds_hint")
    spec = PublicTaskSpec(
        schema_version=raw["schema_version"],
        task_id=raw["task_id"],
        title=raw["title"],
        scenario=raw["scenario"],
        track=raw["track"],
        layer_tier=raw["layer_tier"],
        cad_ops_profile=raw["cad_ops_profile"],
        allowed_cad_ops_symbols=tuple(raw.get("allowed_cad_ops_symbols", ())),
        part_family=raw.get("part_family", ""),
        target_tier=raw.get("target_tier", "L2"),
        public_params=pub_params,
        public_assets=tuple(raw.get("public_assets", ())),
        baseline_nominal_relpath=raw.get("baseline_nominal_relpath"),
        nominal_bounds_hint=tuple(float(x) for x in bounds) if bounds else None,
        symmetry_plane_hint=raw.get("symmetry_plane_hint"),
        tags=tuple(raw.get("tags", ())),
        public_fea_spec=dict(raw["public_fea_spec"]) if isinstance(raw.get("public_fea_spec"), dict) else None,
    )
    task_md = (pub_dir / "task.md").read_text(encoding="utf-8")
    return spec, task_md


def parse_s2_assembly_spec_dict(raw_s2: dict[str, Any]) -> S2AssemblySpec:
    pads = tuple(
        S2InterfacePad(
            name=str(p["name"]),
            bbox_mm=(
                tuple(float(v) for v in p["bbox_mm"])  # type: ignore[arg-type]
                if p.get("bbox_mm") is not None
                else None
            ),
            step_path=p.get("step_path"),
            max_gap_mm=float(p.get("max_gap_mm", 0.50)),
            min_contact_samples=int(p.get("min_contact_samples", 8)),
            min_contact_area_mm2=float(p.get("min_contact_area_mm2", 0.0)),
            expected_normal=(
                tuple(float(v) for v in p["expected_normal"])  # type: ignore[arg-type]
                if p.get("expected_normal") is not None
                else None
            ),
            max_normal_angle_deg=float(p.get("max_normal_angle_deg", 15.0)),
        )
        for p in raw_s2.get("interface_pads", ())
    )
    obstacles = tuple(
        S2NeighborKeepOut(
            name=str(o["name"]),
            step_path=o.get("step_path"),
            bbox_mm=(
                tuple(float(v) for v in o["bbox_mm"])  # type: ignore[arg-type]
                if o.get("bbox_mm") is not None
                else None
            ),
            max_interference_vol_mm3=float(o.get("max_interference_vol_mm3", 0.50)),
            min_clearance_mm=float(o.get("min_clearance_mm", 0.0)),
        )
        for o in raw_s2.get("obstacles", ())
    )
    return S2AssemblySpec(
        interface_pads=pads,
        obstacles=obstacles,
        through_holes=tuple(dict(h) for h in raw_s2.get("through_holes", ())),
        envelope_bbox_mm=(
            tuple(float(v) for v in raw_s2["envelope_bbox_mm"])  # type: ignore[arg-type]
            if raw_s2.get("envelope_bbox_mm") is not None
            else None
        ),
        envelope_tol_mm=float(raw_s2.get("envelope_tol_mm", 0.50)),
        max_volume_mm3=float(raw_s2.get("max_volume_mm3", 0.0)),
        min_volume_mm3=float(raw_s2.get("min_volume_mm3", 0.0)),
        ref_volume_mm3=float(raw_s2.get("ref_volume_mm3", 0.0)),
        require_single_connected_body=bool(raw_s2.get("require_single_connected_body", True)),
    )


def parse_s4_fea_spec_dict(raw_s4: dict[str, Any]) -> S4FeaSpec:
    return S4FeaSpec(
        material_name=str(raw_s4.get("material_name", "Structural Steel")),
        youngs_modulus_mpa=float(raw_s4.get("youngs_modulus_mpa", 210000.0)),
        poisson_ratio=float(raw_s4.get("poisson_ratio", 0.30)),
        density_kg_per_m3=float(raw_s4.get("density_kg_per_m3", 7850.0)),
        roi_fix_bbox_mm=tuple(float(v) for v in raw_s4["roi_fix_bbox_mm"]),  # type: ignore[arg-type]
        roi_load_bbox_mm=tuple(float(v) for v in raw_s4["roi_load_bbox_mm"]),  # type: ignore[arg-type]
        load_vector_n=tuple(float(v) for v in raw_s4.get("load_vector_n", (0.0, 0.0, -2000.0))),  # type: ignore[arg-type]
        envelope_bbox_mm=(
            tuple(float(v) for v in raw_s4["envelope_bbox_mm"])  # type: ignore[arg-type]
            if raw_s4.get("envelope_bbox_mm") is not None
            else None
        ),
        envelope_tol_mm=float(raw_s4.get("envelope_tol_mm", 0.50)),
        roi_pad_mm=float(raw_s4.get("roi_pad_mm", 0.10)),
        mass_max_kg=float(raw_s4.get("mass_max_kg", 2.00)),
        mass_ref_kg=float(raw_s4.get("mass_ref_kg", 1.50)),
        disp_allow_mm=float(raw_s4.get("disp_allow_mm", 0.60)),
        sigma_allow_p99_mpa=float(raw_s4.get("sigma_allow_p99_mpa", 235.0)),
        mesh_lc_min_mm=float(raw_s4.get("mesh_lc_min_mm", 2.5)),
        mesh_lc_max_mm=float(raw_s4.get("mesh_lc_max_mm", 5.0)),
        hard_timeout_s=float(raw_s4.get("hard_timeout_s", 60.0)),
        threads=int(raw_s4.get("threads", 4)),
        min_load_area_mm2=float(raw_s4.get("min_load_area_mm2", 1e-3)),
        require_all_elements_connected=bool(raw_s4.get("require_all_elements_connected", True)),
        extra_load_cases=tuple(dict(lc) for lc in raw_s4.get("extra_load_cases", ())),
    )


def load_private_contract(private_dir: Path) -> tuple[PrivateContract, str]:
    """Load `private/contract.json` and verify its `judge_spec.sha256` integrity."""
    priv_dir = Path(private_dir).resolve()
    raw = json.loads((priv_dir / "contract.json").read_text(encoding="utf-8"))
    expected_sha = (priv_dir / "judge_spec.sha256").read_text(encoding="utf-8").strip()
    actual_sha = compute_contract_sha256(raw)
    if expected_sha != actual_sha:
        raise BundleIsolationError(
            f"Tampered private/contract.json: sha mismatch ({actual_sha[:12]} != {expected_sha[:12]})"
        )

    eco_params = tuple(
        EcoParamContract(
            name=e["name"],
            deltas=tuple(float(d) for d in e.get("deltas", ())),
            aliases=tuple(e.get("aliases", ())),
            description=e.get("description", ""),
            unit=e.get("unit", "mm"),
            deformation_mode=e.get("deformation_mode", "local_feature"),
            expected_active_axis=e.get("expected_active_axis", "XYZ"),
            expected_delta_sign=int(e.get("expected_delta_sign", 1)),
            signed_direction_mode=e.get("signed_direction_mode", "auto"),
            expected_direction_vec=(
                tuple(float(v) for v in e["expected_direction_vec"])
                if e.get("expected_direction_vec") is not None
                else None
            ),
            radial_center=(
                tuple(float(v) for v in e["radial_center"])
                if e.get("radial_center") is not None
                else None
            ),
            direction_roi_bbox=(
                tuple(float(v) for v in e["direction_roi_bbox"])
                if e.get("direction_roi_bbox") is not None
                else None
            ),
            min_signed_agreement_frac=float(e.get("min_signed_agreement_frac", 0.60)),
            min_signed_proj_mm=float(e.get("min_signed_proj_mm", 0.50)),
            require_opposite_sign_pairs=bool(e.get("require_opposite_sign_pairs", True)),
            check_bbox_monotonic=bool(e.get("check_bbox_monotonic", False)),
            expected_bbox_axis=e.get("expected_bbox_axis"),
            expected_bbox_sign=int(e.get("expected_bbox_sign", 1)),
            min_p90_disp_mm=float(e.get("min_p90_disp_mm", 0.0)),
            min_p95_disp_mm=float(e.get("min_p95_disp_mm", 1.0)),
            invariant_tol_mm=float(e.get("invariant_tol_mm", 0.25)),
            invariant_fraction_min=float(e.get("invariant_fraction_min", 0.20)),
            active_fraction_min=float(e.get("active_fraction_min", 0.02)),
            non_affine_residual_min_mm=float(e.get("non_affine_residual_min_mm", 0.35)),
            non_affine_residual_min_frac=float(e.get("non_affine_residual_min_frac", 0.07)),
            max_global_affine_r2=float(e.get("max_global_affine_r2", 0.92)),
        )
        for e in raw.get("eco_params", [])
    )

    sym_anchors = tuple(
        SymmetryAnchorSpec(
            plane_axis=a.get("plane_axis", "Y"),
            plane_coord=float(a.get("plane_coord", 0.0)),
            band_mm=float(a.get("band_mm", 2.0)),
            half_space_side=a.get("half_space_side", "negative"),
            max_drift_mm=float(a.get("max_drift_mm", 0.25)),
            p95_drift_mm=float(a.get("p95_drift_mm", 0.15)),
        )
        for a in raw.get("symmetry_anchors", [])
    )

    locked_zones = tuple(
        LockedZoneSpec(
            name=z["name"],
            bbox=tuple(float(v) for v in z["bbox"]),
            max_p95_disp_mm=float(z.get("max_p95_disp_mm", 0.25)),
            max_disp_mm=float(z.get("max_disp_mm", 0.60)),
        )
        for z in raw.get("locked_zones", [])
    )

    raw_s2 = raw.get("s2_assembly_spec")
    s2_spec: S2AssemblySpec | None = (
        parse_s2_assembly_spec_dict(raw_s2) if isinstance(raw_s2, dict) else None
    )

    raw_s4 = raw.get("s4_fea_spec")
    s4_spec: S4FeaSpec | None = (
        parse_s4_fea_spec_dict(raw_s4) if isinstance(raw_s4, dict) else None
    )

    contract = PrivateContract(
        schema_version=raw["schema_version"],
        task_id=raw["task_id"],
        part_key=raw["part_key"],
        scenario=raw["scenario"],
        track=raw["track"],
        cad_ops_profile=raw["cad_ops_profile"],
        reference_face_count=int(raw["reference_face_count"]),
        gt_step_path=raw.get("gt_step_path"),
        eco_params=eco_params,
        symmetry_anchors=sym_anchors,
        locked_zones=locked_zones,
        gate1_thresholds=dict(raw.get("gate1_thresholds", {})),
        gate2_thresholds=dict(raw.get("gate2_thresholds", {})),
        anti_cheat_thresholds=dict(raw.get("anti_cheat_thresholds", {})),
        scoring_weights=dict(raw.get("scoring_weights", {})),
        positive_controls=tuple(raw.get("positive_controls", ())),
        s2_assembly_spec=s2_spec,
        s4_fea_spec=s4_spec,
        joint_eco_cases=tuple(dict(jc) for jc in raw.get("joint_eco_cases", ())),
        variant_s2_specs=(
            {str(k): dict(v) for k, v in raw["variant_s2_specs"].items()}
            if isinstance(raw.get("variant_s2_specs"), dict)
            else None
        ),
        coupled_multipart_spec=(
            dict(raw["coupled_multipart_spec"])
            if isinstance(raw.get("coupled_multipart_spec"), dict)
            else None
        ),
    )
    return contract, expected_sha


def load_task_bundle(bundle_dir: Path) -> TaskBundle:
    """Load and verify a complete Layer 1 Task Bundle (host orchestrator / Stage 5B only)."""
    root = Path(bundle_dir).resolve()
    verify_bundle_isolation(root)
    pub_spec, task_md = load_public_task_spec(root / "public")
    priv_contract, sha = load_private_contract(root / "private")
    if pub_spec.task_id != priv_contract.task_id:
        raise BundleIsolationError(
            f"task_id mismatch between public ({pub_spec.task_id}) and private ({priv_contract.task_id})"
        )
    return TaskBundle(
        root=root,
        public_dir=root / "public",
        private_dir=root / "private",
        public_spec=pub_spec,
        private_contract=priv_contract,
        task_md=task_md,
        judge_spec_sha256=sha,
    )
