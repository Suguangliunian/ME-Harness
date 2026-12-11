"""Canonical 4-Primitive `cad_ops.py` Whitelist Policy & Frozen Provenance.

Implements the merged three-tier expressivity policy:
  - Layer A (`pure_native`): 100% pure build123d (0 cad_ops symbols)
  - Layer B Sheet (`sheet_metal`): 2 sheet/freeform OCCT escape hatches (`sew_shell`, `fill_n_sided`)
  - Layer B HPDC (`hpdc`, Advanced Track): 4 part-agnostic universal primitives
      (`sew_shell`, `fill_n_sided`, `build_stepped_shell` + `TerraceSpec`, `add_rib_network` + `RibSpec`)
  - Layer C (`excluded_class_a`): Class-A sculpted outer skins (e.g., B31__Part_070) & static keepout fences
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import FrozenSet

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DATA_ROOT = Path(os.environ.get("V5_EXTERNAL_DATA_DIR", REPO_ROOT / "_external_data"))
CANONICAL_CAD_OPS_PATH = (
    EXTERNAL_DATA_ROOT / "work" / "adjustable_cad_bench_v1" / "rib_api_exp" / "cad_ops.py"
)

CANONICAL_FOUR_PRIMITIVES: FrozenSet[str] = frozenset({
    "sew_shell",
    "fill_n_sided",
    "build_stepped_shell",
    "add_rib_network",
})

ALLOWED_CAD_OPS_PROFILES: dict[str, FrozenSet[str]] = {
    "pure_native": frozenset(),
    "sheet_metal": frozenset({"sew_shell", "fill_n_sided"}),
    "hpdc": frozenset({
        "sew_shell",
        "fill_n_sided",
        "TerraceSpec",
        "build_stepped_shell",
        "RibSpec",
        "add_rib_network",
    }),
}

# Standard Python & scientific libraries permitted in candidate solution.py
ALLOWED_SOLUTION_IMPORTS: FrozenSet[str] = frozenset({
    "__future__",
    "build123d",
    "cad_ops",
    "math",
    "dataclasses",
    "typing",
    "itertools",
    "functools",
    "collections",
    "copy",
    "statistics",
    "numbers",
    "numpy",
})

# Explicitly forbidden imports (redundant defense-in-depth beyond allowlist)
FORBIDDEN_MODULES: FrozenSet[str] = frozenset({
    "OCP",
    "os",
    "sys",
    "subprocess",
    "shutil",
    "pathlib",
    "socket",
    "urllib",
    "http",
    "requests",
    "ctypes",
    "importlib",
    "builtins",
    "PIL",
    "cv2",
    "pickle",
    "marshal",
    "inspect",
    "gc",
})

FORBIDDEN_CALLS: FrozenSet[str] = frozenset({
    "import_step",
    "import_brep",
    "import_stl",
    "import_svg",
    "export_step",
    "export_brep",
    "export_stl",
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "getattr",
    "setattr",
    "globals",
    "locals",
    "vars",
})

# High-level feature calls recognized across build123d + HPDC primitives
EXTENDED_HIGH_LEVEL_TOKENS: FrozenSet[str] = frozenset({
    "BuildPart",
    "BuildSketch",
    "BuildLine",
    "extrude",
    "loft",
    "make_loft",
    "fillet",
    "chamfer",
    "revolve",
    "sweep",
    "offset",
    "mirror",
    "make_face",
    "split",
    "project",
    "make_spline",
    "make_polyline",
    "make_three_point_arc",
    "make_circle",
    "Circle",
    "Rectangle",
    "Polyline",
    "Spline",
    "add_rib_network",
    "build_stepped_shell",
})


@dataclass(frozen=True)
class CadOpsPolicy:
    """Resolved per-task whitelist policy for `cad_ops.py` & AST security."""

    profile: str
    allowed_cad_ops_symbols: FrozenSet[str]
    allowed_imports: FrozenSet[str]
    track: str  # "main" | "advanced_hpdc" | "excluded_class_a"
    cad_ops_source_path: str
    cad_ops_sha256: str


def compute_file_sha256(path: Path) -> str:
    """Return hex SHA-256 of a file, or 'MISSING' when unavailable."""
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_cad_ops_policy(
    profile: str = "sheet_metal",
    *,
    track: str | None = None,
    cad_ops_path: Path | None = None,
    allow_assets_import: bool = False,
) -> CadOpsPolicy:
    """Build a frozen `CadOpsPolicy` for a given profile and benchmark track."""
    if profile not in ALLOWED_CAD_OPS_PROFILES:
        raise ValueError(
            f"Unknown cad_ops profile {profile!r}; expected one of {sorted(ALLOWED_CAD_OPS_PROFILES)}"
        )
    resolved_track = track or ("advanced_hpdc" if profile == "hpdc" else "main")
    allowed_imports = set(ALLOWED_SOLUTION_IMPORTS)
    if profile == "pure_native":
        allowed_imports.discard("cad_ops")
    if allow_assets_import:
        allowed_imports.add("assets")

    src_path = cad_ops_path or CANONICAL_CAD_OPS_PATH
    return CadOpsPolicy(
        profile=profile,
        allowed_cad_ops_symbols=ALLOWED_CAD_OPS_PROFILES[profile],
        allowed_imports=frozenset(allowed_imports),
        track=resolved_track,
        cad_ops_source_path=str(src_path),
        cad_ops_sha256=compute_file_sha256(src_path),
    )
