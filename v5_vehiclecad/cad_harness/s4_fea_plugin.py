"""Stage 5B Plugin · S4 Multiphysics CalculiX + Gmsh Read-Only STEP FEA Evaluator.

IRONCLAD AIR-GAP INVARIANT:
  - Consumes ONLY a read-only `.step` file exported by Stage 5A (verified SHA-256).
  - Executes ZERO untrusted candidate Python code.
  - Invokes isolated `gmsh` + `ccx` binaries from `env-fea` under strict wall-clock timeout.

Design calibrated directly from Exp 0 / Exp 1C (`EXP0_FEA_ROBUSTNESS_REPORT.md`):
  1. `C3D10` quadratic tetrahedra + `CPS6` surface consistent nodal load integration
     (generalized 3D vector `[Fx, Fy, Fz]` distributed to P2 midside nodes `A_tri * t / 3`).
  2. Hard stress criterion uses **`P99 von Mises`** (never single-point `Max`, which causes
     false positives on ribbed/filleted corners; `Max` is diagnostic-only).
  3. Anti-cheat gates:
       - `MassEnvelopeCap` (`mass_kg <= mass_max_kg`): 100% blocks solid-brick cheat.
       - Keep-in `envelope_bbox_mm`: blocks out-of-envelope overhang cheat.
       - Mesh BFS load-path connectivity (`fix_nodes <-> load_nodes` in same `C3D10` component):
         blocks disconnected floating-pad cheat and prevents misattribution to `INFRA_MESH_ERROR`.
       - Non-solid open-shell detection (`gmsh rc == 0`, `tris > 0`, `tets == 0`): attributed to
         candidate `EXEC_OR_TOPO`, NOT `INFRA_MESH_ERROR`.
  4. Explicit failure attribution isolates genuine mesher/solver failures (`INFRA_MESH_ERROR`)
     so infrastructure error rate can be tracked strictly below `<5%`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

DEFAULT_ENV_FEA_PREFIX = Path(
    os.environ.get("CAD_HARNESS_FEA_PREFIX", Path(__file__).resolve().parent.parent / ".venv-fea")
)


@dataclass(frozen=True)
class S4FeaSpec:
    """Frozen S4 static structural FEA contract stored inside `private/contract.json`."""

    material_name: str = "Structural Steel"
    youngs_modulus_mpa: float = 210000.0
    poisson_ratio: float = 0.30
    density_kg_per_m3: float = 7850.0
    roi_fix_bbox_mm: tuple[float, float, float, float, float, float] = (
        -0.5, -0.5, -0.5, 50.5, 60.5, 0.5
    )
    roi_load_bbox_mm: tuple[float, float, float, float, float, float] = (
        94.5, -0.5, 79.5, 120.5, 60.5, 80.5
    )
    load_vector_n: tuple[float, float, float] = (0.0, 0.0, -2000.0)
    envelope_bbox_mm: tuple[float, float, float, float, float, float] | None = None
    envelope_tol_mm: float = 0.50
    roi_pad_mm: float = 0.10
    mass_max_kg: float = 2.00
    mass_ref_kg: float = 1.50
    disp_allow_mm: float = 0.60
    sigma_allow_p99_mpa: float = 235.0
    mesh_lc_min_mm: float = 2.5
    mesh_lc_max_mm: float = 5.0
    hard_timeout_s: float = 60.0
    threads: int = 4
    min_load_area_mm2: float = 1e-3
    require_all_elements_connected: bool = True
    extra_load_cases: tuple[dict[str, Any], ...] = ()


def resolve_fea_binaries(
    *,
    gmsh_bin: str | Path | None = None,
    ccx_bin: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve `gmsh` and `ccx` executables without touching candidate environments."""
    g_cand = (
        Path(gmsh_bin)
        if gmsh_bin
        else (
            Path(os.environ["CAD_FEA_GMSH_BIN"])
            if os.environ.get("CAD_FEA_GMSH_BIN")
            else (
                DEFAULT_ENV_FEA_PREFIX / "bin" / "gmsh"
                if (DEFAULT_ENV_FEA_PREFIX / "bin" / "gmsh").exists()
                else Path(shutil.which("gmsh") or "gmsh")
            )
        )
    )
    c_cand = (
        Path(ccx_bin)
        if ccx_bin
        else (
            Path(os.environ["CAD_FEA_CCX_BIN"])
            if os.environ.get("CAD_FEA_CCX_BIN")
            else (
                DEFAULT_ENV_FEA_PREFIX / "bin" / "ccx"
                if (DEFAULT_ENV_FEA_PREFIX / "bin" / "ccx").exists()
                else Path(shutil.which("ccx") or "ccx")
            )
        )
    )
    return g_cand, c_cand


# ---------------------------------------------------------------------------
# Pure-Python Mesh, Load, Connectivity & FRD Math (100% unit-testable offline)
# ---------------------------------------------------------------------------

def in_bbox(
    pt: tuple[float, float, float],
    bbox: tuple[float, float, float, float, float, float],
    pad: float = 0.1,
) -> bool:
    x, y, z = pt
    xmin, ymin, zmin, xmax, ymax, zmax = bbox
    return (
        (xmin - pad) <= x <= (xmax + pad)
        and (ymin - pad) <= y <= (ymax + pad)
        and (zmin - pad) <= z <= (zmax + pad)
    )


def parse_gmsh_inp(
    inp_path: Path,
) -> tuple[
    dict[int, tuple[float, float, float]],
    list[tuple[int, tuple[int, ...]]],
    list[tuple[int, tuple[int, ...]]],
]:
    """Parse Gmsh-exported Abaqus `.inp` into `(nodes, C3D10_tets, CPS6_tris)`."""
    nodes: dict[int, tuple[float, float, float]] = {}
    tets: list[tuple[int, tuple[int, ...]]] = []
    tris: list[tuple[int, tuple[int, ...]]] = []

    mode: str | None = None
    with Path(inp_path).open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("**"):
                continue
            if line.startswith("*"):
                up = line.upper()
                if up.startswith("*NODE"):
                    mode = "NODE"
                elif up.startswith("*ELEMENT"):
                    if "TYPE=C3D10" in up:
                        mode = "C3D10"
                    elif "TYPE=CPS6" in up or "TYPE=STRI65" in up or "TYPE=S6" in up:
                        mode = "CPS6"
                    else:
                        mode = "OTHER"
                else:
                    mode = "OTHER"
                continue

            if mode == "NODE":
                parts = [p.strip() for p in line.split(",") if p.strip()]
                if len(parts) >= 4:
                    nodes[int(parts[0])] = (float(parts[1]), float(parts[2]), float(parts[3]))
            elif mode == "C3D10":
                parts = [int(p.strip()) for p in line.split(",") if p.strip()]
                if len(parts) >= 11:
                    tets.append((parts[0], tuple(parts[1:11])))
            elif mode == "CPS6":
                parts = [int(p.strip()) for p in line.split(",") if p.strip()]
                if len(parts) >= 7:
                    tris.append((parts[0], tuple(parts[1:7])))
    return nodes, tets, tris


def compute_tet_volume_mm3(
    nodes: dict[int, tuple[float, float, float]],
    tets: list[tuple[int, tuple[int, ...]]],
) -> float:
    """Compute total solid volume (mm^3) from C3D10 corner vertices."""
    if not tets:
        return 0.0
    total_vol = 0.0
    for _, conn in tets:
        p0 = np.asarray(nodes[conn[0]], dtype=np.float64)
        p1 = np.asarray(nodes[conn[1]], dtype=np.float64)
        p2 = np.asarray(nodes[conn[2]], dtype=np.float64)
        p3 = np.asarray(nodes[conn[3]], dtype=np.float64)
        total_vol += abs(float(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0)))) / 6.0
    return total_vol


def check_mesh_envelope(
    nodes: dict[int, tuple[float, float, float]],
    envelope_bbox_mm: tuple[float, float, float, float, float, float],
    tol_mm: float = 0.50,
) -> dict[str, Any]:
    """Verify all mesh nodes remain within the legal design keep-in envelope."""
    if not nodes:
        return {"passed": False, "max_overshoot_mm": 999.0, "mesh_bounds": None}
    pts = np.asarray(list(nodes.values()), dtype=np.float64)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    ex0, ey0, ez0, ex1, ey1, ez1 = envelope_bbox_mm
    overshoots = [
        float(ex0 - mn[0]),
        float(ey0 - mn[1]),
        float(ez0 - mn[2]),
        float(mx[0] - ex1),
        float(mx[1] - ey1),
        float(mx[2] - ez1),
    ]
    max_ov = max(0.0, max(overshoots))
    return {
        "passed": max_ov <= tol_mm,
        "max_overshoot_mm": round(max_ov, 4),
        "tol_mm": tol_mm,
        "mesh_bounds": [round(float(x), 3) for x in (*mn, *mx)],
    }


def check_mesh_bc_connectivity(
    tets: list[tuple[int, tuple[int, ...]]],
    fix_nids: list[int],
    load_nids: list[int],
    *,
    require_all_elements_connected: bool = True,
) -> dict[str, Any]:
    """Verify load nodes are structurally connected to fixed nodes AND no detached solid bodies float free.

    Fixes two Round-1 blind-audit flaws:
      1. Requires 100% (`frac >= 0.999`) of loaded nodes connected to fixed support AND zero fix/load node overlap.
      2. Requires `len(visited_elems) == len(tets)` (`all_elements_connected`) when `require_all_elements_connected=True`,
         so detached floating C3D10 blocks never pass silently.
    """
    if not tets or not fix_nids or not load_nids:
        return {
            "connected": False,
            "connected_load_frac": 0.0,
            "bc_node_overlap": 0,
            "all_elements_connected": False,
            "reachable_elements": 0,
            "total_c3d10": len(tets),
        }

    fix_set = set(fix_nids)
    load_set = set(load_nids)
    bc_overlap = len(fix_set & load_set)

    # Build node-to-element adjacency across C3D10 elements
    node_to_elems: dict[int, list[int]] = {}
    for idx, (_, conn) in enumerate(tets):
        for nid in conn:
            node_to_elems.setdefault(nid, []).append(idx)

    visited_nodes: set[int] = set(fix_set)
    visited_elems: set[int] = set()
    q: deque[int] = deque(fix_set)
    while q:
        nid = q.popleft()
        for eidx in node_to_elems.get(nid, ()):
            if eidx in visited_elems:
                continue
            visited_elems.add(eidx)
            for nb in tets[eidx][1]:
                if nb not in visited_nodes:
                    visited_nodes.add(nb)
                    q.append(nb)

    connected_load = len(load_set & visited_nodes)
    frac = connected_load / max(1, len(load_set))
    all_elems_ok = len(visited_elems) == len(tets)
    connected = (
        frac >= 0.999
        and bc_overlap == 0
        and (all_elems_ok if require_all_elements_connected else True)
    )
    return {
        "connected": connected,
        "connected_load_nodes": connected_load,
        "total_load_nodes": len(load_set),
        "connected_load_frac": round(frac, 4),
        "bc_node_overlap": bc_overlap,
        "all_elements_connected": all_elems_ok,
        "reachable_elements": len(visited_elems),
        "total_c3d10": len(tets),
    }


def compute_consistent_nodal_loads_3d(
    nodes: dict[int, tuple[float, float, float]],
    tris: list[tuple[int, tuple[int, ...]]],
    load_bbox: tuple[float, float, float, float, float, float],
    load_vector_n: tuple[float, float, float],
    *,
    pad: float = 0.10,
    min_area_mm2: float = 1e-3,
) -> tuple[dict[int, tuple[float, float, float]], float]:
    """Integrate uniform surface traction onto P2 (CPS6) midside nodes (`F_mid = A_tri * t / 3`).

    Round-1 audit fix: NEVER fall back to assigning point loads when surface area vanishes (`total_area < min_area_mm2`);
    explicitly return `({}, total_area)` so the evaluator rejects degenerate zero-area/edge/point contacts.
    """
    fx, fy, fz = float(load_vector_n[0]), float(load_vector_n[1]), float(load_vector_n[2])
    load_tris: list[tuple[int, ...]] = []
    areas: list[float] = []
    for _, conn in tris:
        c0, c1, c2 = nodes[conn[0]], nodes[conn[1]], nodes[conn[2]]
        if in_bbox(c0, load_bbox, pad=pad) and in_bbox(c1, load_bbox, pad=pad) and in_bbox(c2, load_bbox, pad=pad):
            p0 = np.asarray(c0, dtype=np.float64)
            p1 = np.asarray(c1, dtype=np.float64)
            p2 = np.asarray(c2, dtype=np.float64)
            area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
            if area > 1e-9:
                load_tris.append(conn)
                areas.append(area)

    total_area = float(sum(areas))
    if total_area < max(1e-9, float(min_area_mm2)):
        return {}, total_area

    tx, ty, tz = fx / total_area, fy / total_area, fz / total_area
    nodal_f: dict[int, list[float]] = {}
    for conn, area in zip(load_tris, areas):
        w = area / 3.0
        dfx, dfy, dfz = w * tx, w * ty, w * tz
        for nid in (conn[3], conn[4], conn[5]):
            acc = nodal_f.get(nid)
            if acc is None:
                nodal_f[nid] = [dfx, dfy, dfz]
            else:
                acc[0] += dfx
                acc[1] += dfy
                acc[2] += dfz

    return {nid: (v[0], v[1], v[2]) for nid, v in nodal_f.items()}, total_area


def write_ccx_inp(
    out_inp: Path,
    *,
    nodes: dict[int, tuple[float, float, float]],
    tets: list[tuple[int, tuple[int, ...]]],
    fix_nids: list[int],
    nodal_loads: dict[int, tuple[float, float, float]],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    heading: str = "VehicleCAD-Bench Stage 5B S4 Static FEA",
) -> None:
    """Write CalculiX `.inp` file with `C3D10` elastic solid, fixed BC, and 3D `*CLOAD`."""
    with Path(out_inp).open("w", encoding="utf-8") as f:
        f.write(f"*HEADING\n{heading}\n")
        f.write("*NODE, NSET=NALL\n")
        for nid in sorted(nodes):
            x, y, z = nodes[nid]
            f.write(f"{nid}, {x:.8g}, {y:.8g}, {z:.8g}\n")

        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for eid, conn in tets:
            f.write(f"{eid}, " + ", ".join(str(n) for n in conn) + "\n")

        f.write("*NSET, NSET=FIX_NODES\n")
        for i in range(0, len(fix_nids), 12):
            f.write(", ".join(str(n) for n in fix_nids[i : i + 12]) + "\n")

        f.write("*MATERIAL, NAME=MAT1\n")
        f.write("*ELASTIC\n")
        f.write(f"{youngs_modulus_mpa}, {poisson_ratio}\n")
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1\n")

        f.write("*STEP\n")
        f.write("*STATIC\n")
        f.write("*BOUNDARY\n")
        f.write("FIX_NODES, 1, 3, 0.0\n")
        f.write("*CLOAD\n")
        for nid in sorted(nodal_loads):
            fx, fy, fz = nodal_loads[nid]
            if abs(fx) > 1e-12:
                f.write(f"{nid}, 1, {fx:.10g}\n")
            if abs(fy) > 1e-12:
                f.write(f"{nid}, 2, {fy:.10g}\n")
            if abs(fz) > 1e-12:
                f.write(f"{nid}, 3, {fz:.10g}\n")
        f.write("*NODE FILE\nU\n")
        f.write("*EL FILE\nS\n")
        f.write("*END STEP\n")


def parse_frd(frd_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse CalculiX ASCII `.frd` nodal displacements and von Mises stresses (MPa)."""
    disp_mags: list[float] = []
    vm_stresses: list[float] = []
    lines = Path(frd_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i]
        if line.startswith(" -4  DISP"):
            i += 1
            while i < n_lines and not lines[i].startswith(" -3"):
                ln = lines[i]
                if ln.startswith(" -1") and len(ln) >= 49:
                    u1 = float(ln[13:25])
                    u2 = float(ln[25:37])
                    u3 = float(ln[37:49])
                    disp_mags.append(math.sqrt(u1 * u1 + u2 * u2 + u3 * u3))
                i += 1
        elif line.startswith(" -4  STRESS"):
            i += 1
            while i < n_lines and not lines[i].startswith(" -3"):
                ln = lines[i]
                if ln.startswith(" -1") and len(ln) >= 85:
                    sxx = float(ln[13:25])
                    syy = float(ln[25:37])
                    szz = float(ln[37:49])
                    sxy = float(ln[49:61])
                    syz = float(ln[61:73])
                    sxz = float(ln[73:85])
                    vm = math.sqrt(
                        max(
                            0.0,
                            0.5
                            * (
                                (sxx - syy) ** 2
                                + (syy - szz) ** 2
                                + (szz - sxx) ** 2
                                + 6.0 * (sxy * sxy + syz * syz + sxz * sxz)
                            ),
                        )
                    )
                    vm_stresses.append(vm)
                i += 1
        else:
            i += 1
    return np.asarray(disp_mags, dtype=np.float64), np.asarray(vm_stresses, dtype=np.float64)


def score_s4_fea_metrics(
    *,
    mass_kg: float,
    max_disp_mm: float,
    vm_stress_p99_mpa: float,
    vm_stress_p95_mpa: float,
    vm_stress_max_mpa: float,
    envelope_ok: bool,
    spec: S4FeaSpec,
) -> dict[str, Any]:
    """Compute S4 hard gates (`MassEnvelopeCap`, keep-in envelope, P99 stress, disp) and no-cliff utility."""
    mass_cap_passed = mass_kg <= spec.mass_max_kg
    disp_passed = max_disp_mm <= spec.disp_allow_mm
    stress_p99_passed = vm_stress_p99_mpa <= spec.sigma_allow_p99_mpa
    mech_passed = disp_passed and stress_p99_passed
    anti_cheat_passed = mass_cap_passed and envelope_ok
    s4_passed = anti_cheat_passed and mech_passed

    failures: list[str] = []
    if not envelope_ok:
        failures.append("Keep-in design envelope violated")
    if not mass_cap_passed:
        failures.append(f"MassEnvelopeCap exceeded: {mass_kg:.4f}kg > {spec.mass_max_kg:.4f}kg")
    if not disp_passed:
        failures.append(f"Max displacement exceeded: {max_disp_mm:.5f}mm > {spec.disp_allow_mm:.4f}mm")
    if not stress_p99_passed:
        failures.append(f"P99 von Mises exceeded: {vm_stress_p99_mpa:.3f}MPa > {spec.sigma_allow_p99_mpa:.2f}MPa")

    if not anti_cheat_passed:
        u_s4 = 0.0
        u_stress = 0.0
        u_disp = 0.0
        u_mass = 0.0
    else:
        u_stress = math.exp(-max(0.0, vm_stress_p99_mpa / max(spec.sigma_allow_p99_mpa, 1e-6) - 1.0))
        u_disp = math.exp(-max(0.0, max_disp_mm / max(spec.disp_allow_mm, 1e-6) - 1.0))
        mass_span = max(spec.mass_max_kg - spec.mass_ref_kg, 0.1 * spec.mass_max_kg, 1e-6)
        u_mass = math.exp(-max(0.0, (mass_kg - spec.mass_ref_kg) / mass_span))
        u_s4 = float(0.40 * u_stress + 0.35 * u_disp + 0.25 * u_mass)

    return {
        "passed": s4_passed,
        "anti_cheat_passed": anti_cheat_passed,
        "mechanical_passed": mech_passed,
        "mass_envelope_cap_passed": mass_cap_passed,
        "envelope_ok": envelope_ok,
        "utility": round(u_s4, 4),
        "sub_utilities": {
            "u_stress_p99": round(u_stress, 4),
            "u_disp": round(u_disp, 4),
            "u_mass": round(u_mass, 4),
        },
        "metrics": {
            "mass_kg": round(mass_kg, 4),
            "mass_cap_kg": spec.mass_max_kg,
            "mass_ref_kg": spec.mass_ref_kg,
            "max_disp_mm": round(max_disp_mm, 5),
            "disp_allow_mm": spec.disp_allow_mm,
            "vm_stress_p95_mpa": round(vm_stress_p95_mpa, 3),
            "vm_stress_p99_mpa": round(vm_stress_p99_mpa, 3),
            "sigma_allow_p99_mpa": spec.sigma_allow_p99_mpa,
            "vm_stress_max_mpa_diagnostic": round(vm_stress_max_mpa, 3),
        },
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Isolated Read-Only STEP FEA Execution (`gmsh` + `ccx`)
# ---------------------------------------------------------------------------

def run_s4_fea_on_step(
    step_path: Path,
    spec: S4FeaSpec,
    *,
    work_dir: Path | None = None,
    gmsh_bin: str | Path | None = None,
    ccx_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Execute read-only Gmsh C3D10 + CalculiX static FEA on a verified Stage 5A `.step`.

    Returns a structured dict with explicit `status` and `failure_category`:
      - `"OK"` (normal evaluation; check `passed` & `utility` & `anti_cheat_passed`)
      - `"CANDIDATE_NOT_SOLID"` (`EXEC_OR_TOPO`: open shell / zero solid volume)
      - `"CANDIDATE_BC_MISS"` (`STATIC_GEOMETRY`: zero nodes inside fix or load ROI)
      - `"CANDIDATE_DISCONNECTED"` (`EXEC_OR_TOPO`: fix & load ROIs not connected in C3D10 mesh)
      - `"INFRA_MESH_ERROR"` (`INFRA_MESH_ERROR`: missing binary / gmsh crash / timeout / ccx crash)
    """
    step = Path(step_path).resolve()
    t_start = time.perf_counter()
    g_bin, c_bin = resolve_fea_binaries(gmsh_bin=gmsh_bin, ccx_bin=ccx_bin)

    if not g_bin.exists() or not c_bin.exists():
        return {
            "status": "INFRA_MESH_ERROR",
            "failure_category": "INFRA_MESH_ERROR",
            "passed": False,
            "anti_cheat_passed": True,
            "utility": 0.0,
            "failures": [f"FEA binaries unavailable: gmsh={g_bin} (exists={g_bin.exists()}), ccx={c_bin} (exists={c_bin.exists()})"],
            "elapsed_s": round(time.perf_counter() - t_start, 3),
        }

    tmp_ctx = tempfile.TemporaryDirectory(prefix="cad_s4_fea_") if work_dir is None else None
    case_dir = Path(work_dir).resolve() if work_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
    case_dir.mkdir(parents=True, exist_ok=True)

    try:
        geo_path = case_dir / "mesh.geo"
        msh_inp = case_dir / "gmsh_raw.inp"
        step_posix = step.as_posix()
        inp_posix = msh_inp.as_posix()
        geo_path.write_text(
            f'SetFactory("OpenCASCADE");\n'
            f'Merge "{step_posix}";\n'
            f'Mesh.CharacteristicLengthMin = {spec.mesh_lc_min_mm};\n'
            f'Mesh.CharacteristicLengthMax = {spec.mesh_lc_max_mm};\n'
            f'Mesh.CharacteristicLengthFromCurvature = 12;\n'
            f'Mesh.MinimumCirclePoints = 16;\n'
            f'Mesh.ElementOrder = 2;\n'
            f'Mesh.SecondOrderIncomplete = 1;\n'
            f'Mesh.Algorithm = 6;\n'
            f'Mesh.Algorithm3D = 10;\n'
            f'Mesh.SaveAll = 1;\n'
            f'Mesh 3;\n'
            f'Save "{inp_posix}";\n',
            encoding="utf-8",
        )

        gmsh_budget = min(max(10.0, spec.hard_timeout_s * 0.45), spec.hard_timeout_s)
        t_m0 = time.perf_counter()
        try:
            gmsh_res = subprocess.run(
                [str(g_bin), str(geo_path), "-", "-nt", str(max(1, spec.threads))],
                capture_output=True,
                text=True,
                timeout=gmsh_budget,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "INFRA_MESH_ERROR",
                "failure_category": "INFRA_MESH_ERROR",
                "passed": False,
                "anti_cheat_passed": True,
                "utility": 0.0,
                "failures": [f"Gmsh timeout after {gmsh_budget:.1f}s"],
                "elapsed_s": round(time.perf_counter() - t_start, 3),
            }
        t_mesh = time.perf_counter() - t_m0

        if gmsh_res.returncode != 0 or not msh_inp.exists():
            return {
                "status": "INFRA_MESH_ERROR",
                "failure_category": "INFRA_MESH_ERROR",
                "passed": False,
                "anti_cheat_passed": True,
                "utility": 0.0,
                "gmsh_wall_s": round(t_mesh, 3),
                "failures": [f"Gmsh failed rc={gmsh_res.returncode}: {(gmsh_res.stderr or gmsh_res.stdout)[-300:]}"],
                "elapsed_s": round(time.perf_counter() - t_start, 3),
            }

        nodes, tets, tris = parse_gmsh_inp(msh_inp)
        if not tets:
            if tris:
                return {
                    "status": "CANDIDATE_NOT_SOLID",
                    "failure_category": "EXEC_OR_TOPO",
                    "passed": False,
                    "anti_cheat_passed": False,
                    "utility": 0.0,
                    "gmsh_wall_s": round(t_mesh, 3),
                    "nodes": len(nodes),
                    "surface_tris_cps6": len(tris),
                    "elements_c3d10": 0,
                    "failures": ["Candidate STEP has surface mesh only (0 C3D10 solid elements; not a closed solid)"],
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                }
            return {
                "status": "INFRA_MESH_ERROR",
                "failure_category": "INFRA_MESH_ERROR",
                "passed": False,
                "anti_cheat_passed": True,
                "utility": 0.0,
                "gmsh_wall_s": round(t_mesh, 3),
                "failures": ["Gmsh produced zero elements"],
                "elapsed_s": round(time.perf_counter() - t_start, 3),
            }

        # Check design keep-in envelope before solving
        env_info = (
            check_mesh_envelope(nodes, spec.envelope_bbox_mm, tol_mm=spec.envelope_tol_mm)
            if spec.envelope_bbox_mm is not None
            else {"passed": True, "max_overshoot_mm": 0.0}
        )

        # Mass from C3D10 volume
        vol_mm3 = compute_tet_volume_mm3(nodes, tets)
        rho_kg_per_mm3 = spec.density_kg_per_m3 * 1e-9
        mass_kg = vol_mm3 * rho_kg_per_mm3

        # Bind ROI fixed & loaded nodes
        fix_nids = [nid for nid, pt in nodes.items() if in_bbox(pt, spec.roi_fix_bbox_mm, pad=spec.roi_pad_mm)]
        if not fix_nids:
            return {
                "status": "CANDIDATE_BC_MISS",
                "failure_category": "STATIC_GEOMETRY",
                "passed": False,
                "anti_cheat_passed": False,
                "utility": 0.0,
                "mass_kg": round(mass_kg, 4),
                "envelope": env_info,
                "failures": ["Candidate geometry does not intersect roi_fix_bbox_mm (0 fixed nodes)"],
                "elapsed_s": round(time.perf_counter() - t_start, 3),
            }

        # Build unified list of load cases (primary + optional extra non-collinear service cases)
        load_cases: list[dict[str, Any]] = [
            {
                "name": "primary",
                "roi_load_bbox_mm": spec.roi_load_bbox_mm,
                "load_vector_n": spec.load_vector_n,
                "disp_allow_mm": spec.disp_allow_mm,
                "sigma_allow_p99_mpa": spec.sigma_allow_p99_mpa,
            }
        ]
        for idx_lc, raw_lc in enumerate(spec.extra_load_cases):
            load_cases.append(
                {
                    "name": str(raw_lc.get("name", f"extra_{idx_lc + 1}")),
                    "roi_load_bbox_mm": tuple(
                        float(v) for v in raw_lc.get("roi_load_bbox_mm", spec.roi_load_bbox_mm)
                    ),
                    "load_vector_n": tuple(float(v) for v in raw_lc["load_vector_n"]),
                    "disp_allow_mm": float(raw_lc.get("disp_allow_mm", spec.disp_allow_mm)),
                    "sigma_allow_p99_mpa": float(
                        raw_lc.get("sigma_allow_p99_mpa", spec.sigma_allow_p99_mpa)
                    ),
                }
            )

        lc_reports: list[dict[str, Any]] = []
        total_ccx_s = 0.0
        primary_conn_info: dict[str, Any] = {}
        primary_load_nodes = 0
        primary_load_area = 0.0
        primary_applied_sum: list[float] = [0.0, 0.0, 0.0]

        for idx_lc, lc in enumerate(load_cases):
            lc_bbox = lc["roi_load_bbox_mm"]
            lc_vec = lc["load_vector_n"]
            nodal_loads, load_area_mm2 = compute_consistent_nodal_loads_3d(
                nodes,
                tris,
                lc_bbox,
                lc_vec,
                pad=spec.roi_pad_mm,
                min_area_mm2=spec.min_load_area_mm2,
            )
            if not nodal_loads:
                raw_in_roi = sum(1 for pt in nodes.values() if in_bbox(pt, lc_bbox, pad=spec.roi_pad_mm))
                err_status = "CANDIDATE_INVALID_LOAD_SURFACE" if raw_in_roi > 0 else "CANDIDATE_BC_MISS"
                return {
                    "status": err_status,
                    "failure_category": "STATIC_GEOMETRY",
                    "passed": False,
                    "anti_cheat_passed": False,
                    "utility": 0.0,
                    "mass_kg": round(mass_kg, 4),
                    "envelope": env_info,
                    "failures": [
                        f"Load case `{lc['name']}` invalid load surface: area={load_area_mm2:.4f}mm^2 "
                        f"< min_load_area_mm2={spec.min_load_area_mm2:.4f}mm^2 (nodes_in_roi={raw_in_roi})"
                    ],
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                }

            conn_info = check_mesh_bc_connectivity(
                tets,
                fix_nids,
                list(nodal_loads.keys()),
                require_all_elements_connected=spec.require_all_elements_connected,
            )
            if not conn_info["connected"]:
                reasons_conn = []
                if conn_info["bc_node_overlap"] > 0:
                    reasons_conn.append(
                        f"Fixed and loaded ROIs overlap by {conn_info['bc_node_overlap']} mesh nodes"
                    )
                if conn_info["connected_load_frac"] < 0.999:
                    reasons_conn.append(
                        f"Only {conn_info['connected_load_frac']*100:.1f}% of loaded nodes reach fixed ROI"
                    )
                if spec.require_all_elements_connected and not conn_info["all_elements_connected"]:
                    reasons_conn.append(
                        f"Detached floating solid component detected: reachable_elements={conn_info['reachable_elements']}/{conn_info['total_c3d10']}"
                    )
                return {
                    "status": "CANDIDATE_DISCONNECTED",
                    "failure_category": "EXEC_OR_TOPO",
                    "passed": False,
                    "anti_cheat_passed": False,
                    "utility": 0.0,
                    "mass_kg": round(mass_kg, 4),
                    "connectivity": conn_info,
                    "envelope": env_info,
                    "failures": [f"Load case `{lc['name']}` connectivity failure: " + "; ".join(reasons_conn)],
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                }

            remaining_s = spec.hard_timeout_s - (time.perf_counter() - t_start)
            if remaining_s <= 2.0:
                return {
                    "status": "INFRA_MESH_ERROR",
                    "failure_category": "INFRA_MESH_ERROR",
                    "passed": False,
                    "anti_cheat_passed": True,
                    "utility": 0.0,
                    "failures": [f"Hard timeout budget ({spec.hard_timeout_s}s) exhausted before CalculiX ({lc['name']})"],
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                }

            job_stem = "solve" if idx_lc == 0 else f"solve_lc{idx_lc}"
            ccx_job = case_dir / job_stem
            write_ccx_inp(
                ccx_job.with_suffix(".inp"),
                nodes=nodes,
                tets=tets,
                fix_nids=fix_nids,
                nodal_loads=nodal_loads,
                youngs_modulus_mpa=spec.youngs_modulus_mpa,
                poisson_ratio=spec.poisson_ratio,
                heading=f"VehicleCAD-Bench Stage 5B S4 Static FEA ({lc['name']})",
            )

            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(max(1, spec.threads))
            t_c0 = time.perf_counter()
            try:
                ccx_res = subprocess.run(
                    [str(c_bin), "-i", job_stem],
                    cwd=str(case_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=max(5.0, remaining_s),
                )
            except subprocess.TimeoutExpired:
                return {
                    "status": "INFRA_MESH_ERROR",
                    "failure_category": "INFRA_MESH_ERROR",
                    "passed": False,
                    "anti_cheat_passed": True,
                    "utility": 0.0,
                    "gmsh_wall_s": round(t_mesh, 3),
                    "failures": [f"CalculiX timeout after {remaining_s:.1f}s ({lc['name']})"],
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                }
            t_solve = time.perf_counter() - t_c0
            total_ccx_s += t_solve

            frd_path = ccx_job.with_suffix(".frd")
            if ccx_res.returncode != 0 or not frd_path.exists():
                return {
                    "status": "INFRA_MESH_ERROR",
                    "failure_category": "INFRA_MESH_ERROR",
                    "passed": False,
                    "anti_cheat_passed": True,
                    "utility": 0.0,
                    "gmsh_wall_s": round(t_mesh, 3),
                    "ccx_wall_s": round(total_ccx_s, 3),
                    "failures": [f"CalculiX failed rc={ccx_res.returncode} ({lc['name']}): {(ccx_res.stderr or ccx_res.stdout)[-300:]}"],
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                }

            disp_mags, vm_stresses = parse_frd(frd_path)
            if len(disp_mags) == 0 or len(vm_stresses) == 0:
                return {
                    "status": "INFRA_MESH_ERROR",
                    "failure_category": "INFRA_MESH_ERROR",
                    "passed": False,
                    "anti_cheat_passed": True,
                    "utility": 0.0,
                    "failures": [f"CalculiX .frd missing DISP or STRESS blocks ({lc['name']})"],
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                }

            max_disp = float(np.max(disp_mags))
            vm_p95 = float(np.percentile(vm_stresses, 95))
            vm_p99 = float(np.percentile(vm_stresses, 99))
            vm_max = float(np.max(vm_stresses))

            lc_spec = S4FeaSpec(
                material_name=spec.material_name,
                youngs_modulus_mpa=spec.youngs_modulus_mpa,
                poisson_ratio=spec.poisson_ratio,
                density_kg_per_m3=spec.density_kg_per_m3,
                roi_fix_bbox_mm=spec.roi_fix_bbox_mm,
                roi_load_bbox_mm=lc_bbox,
                load_vector_n=lc_vec,
                envelope_bbox_mm=spec.envelope_bbox_mm,
                envelope_tol_mm=spec.envelope_tol_mm,
                roi_pad_mm=spec.roi_pad_mm,
                mass_max_kg=spec.mass_max_kg,
                mass_ref_kg=spec.mass_ref_kg,
                disp_allow_mm=lc["disp_allow_mm"],
                sigma_allow_p99_mpa=lc["sigma_allow_p99_mpa"],
            )
            lc_scored = score_s4_fea_metrics(
                mass_kg=mass_kg,
                max_disp_mm=max_disp,
                vm_stress_p99_mpa=vm_p99,
                vm_stress_p95_mpa=vm_p95,
                vm_stress_max_mpa=vm_max,
                envelope_ok=bool(env_info["passed"]),
                spec=lc_spec,
            )
            applied_sum = [round(sum(v[i] for v in nodal_loads.values()), 3) for i in range(3)]
            if idx_lc == 0:
                primary_conn_info = conn_info
                primary_load_nodes = len(nodal_loads)
                primary_load_area = load_area_mm2
                primary_applied_sum = applied_sum
            lc_reports.append(
                {
                    "name": lc["name"],
                    "load_vector_n": list(lc_vec),
                    "load_area_mm2": round(load_area_mm2, 3),
                    "applied_force_n": applied_sum,
                    **lc_scored,
                }
            )

        all_passed = all(bool(r["passed"]) for r in lc_reports)
        anti_cheat_passed = all(bool(r["anti_cheat_passed"]) for r in lc_reports)
        worst_utility = min(float(r["utility"]) for r in lc_reports)
        agg_failures: list[str] = []
        for r in lc_reports:
            for fl in r.get("failures", []):
                msg = fl if len(lc_reports) == 1 else f"[{r['name']}] {fl}"
                if msg not in agg_failures:
                    agg_failures.append(msg)

        primary = lc_reports[0]
        scored_out = dict(primary)
        scored_out.pop("name", None)
        scored_out.pop("load_vector_n", None)
        scored_out.pop("load_area_mm2", None)
        scored_out.pop("applied_force_n", None)
        scored_out["passed"] = all_passed
        scored_out["anti_cheat_passed"] = anti_cheat_passed
        scored_out["utility"] = round(worst_utility, 4)
        scored_out["failures"] = agg_failures
        if len(lc_reports) > 1:
            scored_out["load_cases"] = lc_reports

        fail_cat = (
            "PASS"
            if all_passed
            else ("ECO_OR_ANTI_CHEAT" if not anti_cheat_passed else "STATIC_GEOMETRY")
        )
        return {
            "status": "OK",
            "failure_category": fail_cat,
            **scored_out,
            "mesh_stats": {
                "nodes": len(nodes),
                "elements_c3d10": len(tets),
                "surface_tris_cps6": len(tris),
                "fix_nodes": len(fix_nids),
                "load_nodes": primary_load_nodes,
                "load_area_mm2": round(primary_load_area, 3),
                "applied_force_n": primary_applied_sum,
                "mesh_volume_mm3": round(vol_mm3, 2),
                "connectivity": primary_conn_info,
                "envelope": env_info,
                "n_load_cases": len(lc_reports),
            },
            "gmsh_wall_s": round(t_mesh, 3),
            "ccx_wall_s": round(total_ccx_s, 3),
            "elapsed_s": round(time.perf_counter() - t_start, 3),
            "spec": asdict(spec),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
